import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, Flatten, Reshape, Layer, ReLU,
    MultiHeadAttention, LayerNormalization, Add, GlobalAveragePooling1D, Multiply
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

np.random.seed(42)
tf.random.set_seed(42)

# ===============================
# 1. 读取 Excel 数据
# ===============================
X_df = pd.read_excel("SBD-IVdata576-label_monotonic.xlsx", header=None, skiprows=1)
Y_df = pd.read_excel("aligned_iv_currents_monotonic.xlsx", header=None, skiprows=1)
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

print("Fixed X shape:", X.shape)   # (576, 5)
print("Fixed Y shape:", Y.shape)   # (576, 1000)

# ===============================
# 2.5 截断 2V 以上数据
# ===============================
full_voltage = np.linspace(0.0, 4.0, 1000)
mask_2v = full_voltage <= 4.0
Y = Y[:, mask_2v]
voltage_grid = full_voltage[mask_2v]
#voltage_grid = full_voltage

print("Truncated Y shape (<=2V):", Y.shape)

# ===============================
# 3. 数据归一化 + 对数变换
# ===============================
x_scaler = MinMaxScaler()
X_norm = x_scaler.fit_transform(X)

epsilon = 1e-12  # 避免 log(0)
Y_log = np.log(Y + epsilon)
y_scaler = MinMaxScaler(feature_range=(0, 1))
Y_norm = y_scaler.fit_transform(Y_log)

# ===============================
# 4. 数据集划分
# ===============================
X_train, X_temp, Y_train, Y_temp = train_test_split(X_norm, Y_norm, test_size=0.3, random_state=42)
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42)


# ===============================
# 简化版I-V激活函数（显式近似）
# ===============================
class SimplifiedIVActivation(Layer):
    """
    最优I-V激活函数：基于Softplus的显式近似
    
    原理：
    原隐式方程: I = I_s [exp(q(V - I(R_s0 + kI)) / (n k_B T)) - 1]
    
    Softplus近似优势：
    1. 数值稳定性高：Softplus(x) = log(1 + exp(x))，在大值区间近似为线性，避免了指数溢出
    2. 物理特性符合：在正向偏置下表现出类二极管的导通特性，且自动包含串联电阻导致的线性化趋势
    3. 梯度平滑：处处可导，利于神经网络反向传播
    """
    def __init__(self, 
                 I_s=1e-3,      # 反向饱和电流
                 n=1.0,         # 理想因子
                 R_s0=0.071,    # 串联电阻
                 T=300.0,       # 温度(K)
                 **kwargs):
        super(SimplifiedIVActivation, self).__init__(**kwargs)
        
        # 物理常数
        self.q = 1.602176634e-19
        self.k_B = 1.380649e-23
        self.T = T
        
        # 计算热电压
        self.V_T = n * self.k_B * self.T / self.q
        
        # 可训练参数
        self.I_s = self.add_weight(
            name="I_s", shape=(), 
            initializer=tf.constant_initializer(I_s),
            dtype=tf.float32, trainable=True
        )
        self.n = self.add_weight(
            name="n", shape=(), 
            initializer=tf.constant_initializer(n),
            dtype=tf.float32, trainable=True
        )
        self.R_s0 = self.add_weight(
            name="R_s0", shape=(), 
            initializer=tf.constant_initializer(R_s0),
            dtype=tf.float32, trainable=True
        )
        
    def call(self, V):
        """
        显式近似计算I-V关系 (Softplus Mode)
        输入: 电压V
        输出: 电流I
        """
        # 更新热电压（如果n变化了）
        V_T = self.n * self.k_B * self.T / self.q
        
        # 1. 正向电流：使用Softplus近似指数特性
        # Softplus(x) = log(1+e^x)
        # 当V很大时，Softplus(V/VT) -> V/VT，电流 I -> Is * V/VT (线性)
        # 这正好模拟了串联电阻占主导时的大注入情况
        forward_current = self.I_s * tf.math.softplus(V / (V_T + 1e-8))
        
        # 2. 反向电流：使用Tanh平滑过渡到 -Is
        # 0.5 * (1 - tanh) 在 V<0 时趋向于 1，在 V>0 时趋向于 0
        reverse_current = -self.I_s * 0.5 * (1.0 - tf.tanh(V / (V_T + 1e-8)))
        
        # 3. 合并电流
        total_current = forward_current + reverse_current
        
        # 4. 串联电阻效应修正 (分母项)
        # 模拟隐式方程中的 I * Rs 项
        # I_corrected = I_total / (1 + I_total * Rs)
        resistance_effect = 1.0 + total_current * self.R_s0
        corrected_current = total_current / (resistance_effect + 1e-8)
        
        return corrected_current
    
    def get_config(self):
        config = super(SimplifiedIVActivation, self).get_config()
        config.update({
            'I_s': float(self.I_s.numpy()),
            'n': float(self.n.numpy()),
            'R_s0': float(self.R_s0.numpy()),
            'T': self.T
        })
        return config





# ===============================
# 5. 损失函数: 平滑 MSE
# ===============================
def smooth_mse(y_true, y_pred):
    # 1. 基础 MSE (针对归一化的对数电流)
    loss_mse = K.mean(K.square(y_pred - y_true))
    
    # 2. 平滑性惩罚 (一阶差分)
    # 抑制相邻点之间的剧烈跳变
    diff1 = y_pred[:, 1:] - y_pred[:, :-1]
    loss_smooth = K.mean(K.square(diff1))
    
    # 权重系数 (可调整，0.01~0.1 通常效果明显)
    alpha = 0.05
    
    return loss_mse + alpha * loss_smooth

# ===============================
# 6. 构建 CNN + 残差网络
# ===============================
def build_model_cnn_residual():
    inp = Input(shape=(5,))
    x = Dense(512, activation='relu')(inp)
    x = Reshape((512, 1))(x)
    
    # 第一残差块
    conv1 = Conv1D(64, 3, padding='same', activation='relu')(x)
    conv2 = Conv1D(64, 3, padding='same', activation='relu')(conv1)
    res1 = Add()([conv1, conv2])
    
    # 第二残差块
    conv3 = Conv1D(128, 3, padding='same', activation='relu')(res1)
    conv4 = Conv1D(128, 3, padding='same', activation='relu')(conv3)
    res2 = Add()([conv3, conv4])
    
    flat = Flatten()(res2)
    # out = Dense(1000, activation='linear')(flat)
    out = Dense(Y.shape[1], activation='sigmoid')(flat)
    
    model = Model(inputs=inp, outputs=out)
    return model

# ===============================
# 7. 模型训练
# ===============================
model = build_model_cnn_residual()
model.compile(optimizer=Adam(1e-3), loss=smooth_mse, metrics=['mae'])

es = EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)
rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10)

history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=200,
    batch_size=32,
    callbacks=[es, rlr],
    verbose=1
)

# ===============================
# 8. 预测 & 逆归一化 & 对数逆变换
# ===============================
Y_pred_norm = model.predict(X_test)
Y_pred_norm = np.nan_to_num(Y_pred_norm, nan=0.0, posinf=1e6, neginf=-1e6)
Y_pred_norm = np.clip(Y_pred_norm, 0, 1)  # 对数归一化输出应该 >=0

# 逆归一化
Y_pred_log = y_scaler.inverse_transform(Y_pred_norm)
Y_pred = np.exp(Y_pred_log) - epsilon

Y_true_log = y_scaler.inverse_transform(Y_test)
Y_true = np.exp(Y_true_log) - epsilon

mse = mean_squared_error(Y_true, Y_pred)
mae = mean_absolute_error(Y_true, Y_pred)
print("Test MSE:", mse)
print("Test MAE:", mae)



# ===============================
# 9. 电压轴（用于绘图）
# ===============================
# voltage = np.linspace(0.0, 4.0, 1000)
voltage = voltage_grid

# ===============================
# 10. 绘制四个预测例子
# ===============================
# 随机选择4个索引
indices = np.random.choice(range(len(Y_test)), 4, replace=False)

import matplotlib.pyplot as plt
plt.figure(figsize=(12, 10))

for i, idx in enumerate(indices):
    plt.subplot(2, 2, i + 1)
    
    # 获取真实值和预测值
    y_true_sample = Y_true[idx]
    y_pred_sample = Y_pred[idx]
    
    # 绘制曲线
    plt.plot(voltage, y_true_sample, 'b-', label='True', linewidth=2)
    plt.plot(voltage, y_pred_sample, 'r--', label='Predicted', linewidth=2)
    
    plt.title(f'Test Sample {idx}')
    plt.xlabel('Voltage (V)')
    plt.ylabel('Current (A)')
    plt.legend()
    plt.grid(True)

plt.tight_layout()
plt.show()
