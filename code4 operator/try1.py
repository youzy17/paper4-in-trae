import sys
import traceback

# 恢复默认的 excepthook
sys.excepthook = sys.__excepthook__

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Conv1D, Flatten, Reshape, ReLU, Add, BatchNormalization, Dropout, Activation
# from tensorflow.keras.optimizers.schedules import CosineDecay
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

try:
    np.random.seed(42)
    tf.random.set_seed(42)
except:
    pass

# ===============================
# 1. 读取 Excel 数据
# ===============================
# 使用筛选后的数据文件
X_df = pd.read_excel("SBD-IVdata576-label_monotonic.xlsx", header=None, skiprows=1)
Y_df = pd.read_excel("aligned_iv_currents_monotonic.xlsx", header=None, skiprows=1)

# 已知样本量应该是 400
group = 400

X = X_df.values
Y = Y_df.values

# ===============================
# 2. 转置修正
# ===============================
if X.shape[0] != group:
    X = X.T

if Y.shape[0] != group:
    Y = Y.T

print("Fixed X shape:", X.shape)   # (400, 5)
print("Fixed Y shape:", Y.shape)   # (400, 1000)

# ===============================
# 2.5 数据预处理
# ===============================
from scipy.signal import savgol_filter

# 这里的 Y 是全范围电压 (0-4V) 的电流数据
full_voltage = np.linspace(0.0, 4.0, 1000)

# 只取 0-2V 的数据
# 0-4V 对应 1000 个点，所以 0-2V 对应前 500 个点
limit_idx = 500
Y = Y[:, :limit_idx]
voltage_grid = full_voltage[:limit_idx]
print(f"Sliced Y shape to 0-2V: {Y.shape}")

# Savitzky-Golay 平滑 (针对训练集)
# 对每条 I-V 曲线进行平滑处理，去除噪声
print("Applying Savitzky-Golay filtering...")
Y = savgol_filter(Y, window_length=31, polyorder=3, axis=1)
# 修正：S-G 滤波可能导致负值（下冲），需要截断为 0
Y = np.clip(Y, 0, None)

# ===============================
# 3. 数据归一化 + 对数变换
# ===============================
x_scaler = MinMaxScaler()
X_norm = x_scaler.fit_transform(X)

epsilon = 1e-12  # 避免 log(0)
# 对电流取对数，因为电流跨度很大
Y_log = np.log(Y + epsilon)
y_scaler = MinMaxScaler(feature_range=(0, 1))
Y_norm = y_scaler.fit_transform(Y_log)

# ===============================
# 4. 数据集划分
# ===============================
X_train, X_temp, Y_train, Y_temp = train_test_split(X_norm, Y_norm, test_size=0.3, random_state=42)
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42)

# ===============================
# 5. 损失函数: 平滑 MSE
# ===============================
def smooth_mse(y_true, y_pred):
    # 获取电压点数量
    n_points = tf.cast(tf.shape(y_pred)[1], dtype=tf.float32)
    
    # 创建权重向量：高压区权重更大
    # 线性权重：从 1.0 (0V) 增加到 10.0 (2V)
    # 稍微降低最大权重，避免过度拟合高压区噪声
    indices = tf.range(n_points, dtype=tf.float32)
    weights = 1.0 + 9.0 * (indices / n_points)
    
    # 1. 加权 MSE + 非对称惩罚
    diff = y_pred - y_true
    sq_error = K.square(diff)
    
    # 非对称惩罚：适当降低倍率，避免矫枉过正
    penalty_mask = K.cast(diff > 0, dtype=tf.float32)
    asymmetric_weight = 1.0 + 2.0 * penalty_mask 
    
    loss_mse = K.mean(sq_error * weights * asymmetric_weight)
    
    # 2. 梯度匹配损失 (Gradient Matching Loss)
    # 关键修改：直接惩罚预测斜率与真实斜率的差异
    # 这能有效区分“平坦”和“陡峭”的曲线特征
    true_grad = y_true[:, 1:] - y_true[:, :-1]
    pred_grad = y_pred[:, 1:] - y_pred[:, :-1]
    
    # 梯度也应用电压权重，强调高压区的形状匹配
    grad_weights = weights[:-1]
    loss_grad = K.mean(K.square(pred_grad - true_grad) * grad_weights)
    
    # 3. 平滑性正则化 (Smoothness Regularization)
    # 最小化预测曲线的二阶差分（曲率），保持曲线光顺
    pred_grad2 = pred_grad[:, 1:] - pred_grad[:, :-1]
    loss_smooth = K.mean(K.square(pred_grad2))
    
    # 权重系数
    # 梯度项数值较小，给予较大权重
    alpha_grad = 20.0 
    alpha_smooth = 0.5
    
    return loss_mse + alpha_grad * loss_grad + alpha_smooth * loss_smooth

# ===============================
# 5.5 Mixup 数据增强生成器
# ===============================
def mixup_generator(X, Y, batch_size=32, alpha=0.2):
    while True:
        indices = np.random.permutation(len(X))
        X_shuffled = X[indices]
        Y_shuffled = Y[indices]
        
        for i in range(0, len(X), batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            Y_batch = Y_shuffled[i:i+batch_size]
            
            # 确保 batch 不为空
            if len(X_batch) == 0:
                continue

            # Mixup
            lam = np.random.beta(alpha, alpha, size=(len(X_batch), 1))
            indices_mix = np.random.permutation(len(X_batch))
            
            X_mix = lam * X_batch + (1 - lam) * X_batch[indices_mix]
            Y_mix = lam * Y_batch + (1 - lam) * Y_batch[indices_mix]
            
            yield X_mix, Y_mix

# ===============================
# 6. 构建 ResMLP 网络
# ===============================
def build_model_resmlp():
    inp = Input(shape=(5,))
    
    # 初始投影
    x = Dense(512)(inp)
    x = BatchNormalization()(x)
    x = Activation('swish')(x)
    x = Dropout(0.1)(x)
    
    # 残差块 1
    shortcut = x
    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Activation('swish')(x)
    x = Dropout(0.1)(x)
    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Add()([x, shortcut])
    x = Activation('swish')(x)
    
    # 残差块 2
    shortcut = x
    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Activation('swish')(x)
    x = Dropout(0.1)(x)
    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Add()([x, shortcut])
    x = Activation('swish')(x)
    
    # 残差块 3
    shortcut = x
    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Activation('swish')(x)
    x = Dropout(0.1)(x)
    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Add()([x, shortcut])
    x = Activation('swish')(x)
    
    # 输出层
    out = Dense(Y.shape[1], activation='sigmoid')(x)
    
    model = Model(inputs=inp, outputs=out)
    return model

# ===============================
# 7. 模型训练
# ===============================
# 集成学习：训练 10 个模型取平均
n_models = 10
models = []
histories = []

print(f"开始训练 {n_models} 个集成模型...")

for i in range(n_models):
    print(f"Training Model {i+1}/{n_models}...")
    model = build_model_resmlp()
    
    # 使用简单的 Adam
    model.compile(optimizer=Adam(learning_rate=1e-3), loss=smooth_mse, metrics=['mae'])
    
    # 恢复 EarlyStopping
    es = EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)
    
    # 使用 Mixup 生成器训练
    train_gen = mixup_generator(X_train, Y_train, batch_size=32)
    steps_per_epoch = len(X_train) // 32
    
    # 确保至少有 1 个 step
    if steps_per_epoch == 0:
        steps_per_epoch = 1

    # print(f"Start training model {i+1}, steps_per_epoch={steps_per_epoch}")
    
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, Y_val),
        epochs=300,
        callbacks=[es],
        verbose=0  # 减少输出
    )
    models.append(model)
    histories.append(history)
    print(f"Model {i+1} Best Val Loss: {min(history.history['val_loss']):.6f}")

# ===============================
# 8. 预测 (集成平均)
# ===============================
print("开始集成预测...")
Y_pred_norm_ensemble = np.zeros_like(Y_test)

for model in models:
    pred = model.predict(X_test)
    Y_pred_norm_ensemble += pred

Y_pred_norm = Y_pred_norm_ensemble / n_models
Y_pred_norm = np.nan_to_num(Y_pred_norm, nan=0.0, posinf=1e6, neginf=-1e6)
Y_pred_norm = np.clip(Y_pred_norm, 0, 1)  # 对数归一化输出应该 >=0

# 逆归一化
Y_pred_log = y_scaler.inverse_transform(Y_pred_norm)
Y_pred = np.exp(Y_pred_log) - epsilon

Y_true_log = y_scaler.inverse_transform(Y_test)
Y_true = np.exp(Y_true_log) - epsilon

# 预测后再次平滑
print("Applying post-prediction smoothing...")
Y_pred = savgol_filter(Y_pred, window_length=51, polyorder=3, axis=1)
# 再次确保非负
Y_pred = np.clip(Y_pred, 0, None)

mse = mean_squared_error(Y_true, Y_pred)
mae = mean_absolute_error(Y_true, Y_pred)
print("Test MSE:", mse)
print("Test MAE:", mae)

# with open("debug_log.txt", "w") as f:
#     f.write(f"Test MSE: {mse}\n")
#     f.write(f"Test MAE: {mae}\n")

# ===============================
# 9. 绘制效果最好的16张预测图
# ===============================
# 计算每个样本的 MSE
sample_mses = np.mean((Y_true - Y_pred)**2, axis=1)

# 获取MSE最小的前16个样本的索引
# argsort 从小到大排序
best_indices = np.argsort(sample_mses)[:16]

plt.figure(figsize=(20, 16))

for i, idx in enumerate(best_indices):
    plt.subplot(4, 4, i + 1)
    
    # 获取真实值和预测值
    y_true_sample = Y_true[idx]
    y_pred_sample = Y_pred[idx]
    
    # 绘制曲线
    plt.plot(voltage_grid, y_true_sample, 'b-', label='True', linewidth=2)
    plt.plot(voltage_grid, y_pred_sample, 'r--', label='Predicted', linewidth=2)
    
    # 标题显示 MSE
    plt.title(f'Sample {idx}\nMSE: {sample_mses[idx]:.2e}')
    plt.xlabel('Voltage (V)')
    plt.ylabel('Current (A)')
    if i == 0:  # 只在第一个图显示图例，避免杂乱
        plt.legend()
    plt.grid(True)

plt.tight_layout()
plt.show()
