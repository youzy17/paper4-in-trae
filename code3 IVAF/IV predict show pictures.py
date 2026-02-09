import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow._api.v2.nn import sigmoid
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, Flatten, Reshape, Layer, ReLU
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from tensorflow.keras.constraints import Constraint
np.random.seed(42)
tf.random.set_seed(42)

# ===============================
# 1. 读取 Excel 数据
# ===============================
X_df = pd.read_excel("SBD-IVdata576-label.xlsx", header=None, skiprows=1)
Y_df = pd.read_excel("aligned_iv_currents.xlsx", header=None, skiprows=1)

X = X_df.values
Y = Y_df.values

print("原始 X shape:", X.shape)
print("原始 Y shape:", Y.shape)

# ===============================
# 2. 转置修正（保证 576 组数据）
# ===============================
if X.shape[0] != 576:
    X = X.T

if Y.shape[0] != 576:
    Y = Y.T

print("修正后 X shape:", X.shape)  # (576, 5)
print("修正后 Y shape:", Y.shape)  # (576, 1000)

# ===============================
# 2.5 基于曲率的关键点采样 (1000 -> 50)
# ===============================
def curvature_sampling(Y_data, n_points=50):
    """
    基于平均曲率（二阶导数）采样关键点
    """
    # 假定电压是均匀的，二阶差分近似曲率
    # Y_data: (576, 1000)
    
    # 计算二阶导数 (N, 1000)
    # 使用 np.gradient 计算两次
    d1 = np.gradient(Y_data, axis=1)
    d2 = np.gradient(d1, axis=1)
    
    # 取绝对值并平均，得到全局平均曲率分布 (1000,)
    curvature = np.mean(np.abs(d2), axis=0)
    
    # 平滑一下避免噪点 (可选)
    # curvature = np.convolve(curvature, np.ones(5)/5, mode='same')
    
    # 累积分布函数 CDF
    cdf = np.cumsum(curvature)
    cdf = cdf / cdf[-1]  # 归一化到 [0, 1]
    
    # 在 CDF 上均匀采样
    target_cdf = np.linspace(0, 1, n_points)
    
    # 寻找对应的索引
    selected_indices = []
    for t in target_cdf:
        idx = np.searchsorted(cdf, t)
        selected_indices.append(idx)
        
    # 去重并排序，确保首尾都在
    selected_indices = np.unique(selected_indices)
    if 0 not in selected_indices:
        selected_indices = np.insert(selected_indices, 0, 0)
    if Y_data.shape[1]-1 not in selected_indices:
        selected_indices = np.append(selected_indices, Y_data.shape[1]-1)
        
    # 如果点数不够，插值补充 (简单处理：再次从剩余点中找曲率最大的)
    # 或者直接按目前的方法通常会略少于 n_points (因为 unique)，
    # 为保证严格等于 n_points，可以用 interp1d 反向查找
    
    # 简单实现：使用 searchsorted 得到的 indices 可能会重复，unique 后会变少
    # 改进：使用 interp 
    # x: indices (0..999), y: cdf
    # target_indices = interp(target_cdf, cdf, indices)
    
    x_indices = np.arange(len(cdf))
    sampled_float_indices = np.interp(target_cdf, cdf, x_indices)
    sampled_indices = np.round(sampled_float_indices).astype(int)
    
    # 强制包含首尾，去重
    sampled_indices = np.unique(sampled_indices)
    
    # 确保首尾
    if sampled_indices[0] != 0:
        sampled_indices = np.insert(sampled_indices, 0, 0)
    if sampled_indices[-1] != Y_data.shape[1] - 1:
        sampled_indices = np.append(sampled_indices, Y_data.shape[1] - 1)
        
    # 如果点数超过 n_points (很少见)，或者少于 n_points
    # 这里我们允许少量偏差，或者补齐。
    # 为简单起见，如果少于 100，在最空旷的区间插入中点
    while len(sampled_indices) < n_points:
        diffs = np.diff(sampled_indices)
        max_gap_idx = np.argmax(diffs)
        new_idx = sampled_indices[max_gap_idx] + diffs[max_gap_idx] // 2
        if new_idx not in sampled_indices:
            sampled_indices = np.insert(sampled_indices, max_gap_idx + 1, new_idx)
        else:
            # 无法插入（gap=1），找下一个gap
             # 这种情况极少，除非 n_points 接近总点数
             break
             
    # 如果多了，随机删（保留首尾）或者就这样
    if len(sampled_indices) > n_points:
        # 简单保留前 n_points，确保最后一个是 end
        # 更好的做法是重采样，这里简化
        keep_idxs = np.linspace(0, len(sampled_indices)-1, n_points).astype(int)
        sampled_indices = sampled_indices[keep_idxs]
        sampled_indices[-1] = Y_data.shape[1] - 1 # 修正最后一个
        
    return np.sort(sampled_indices)

# 执行采样
SELECTED_INDICES = curvature_sampling(Y, n_points=50)
Y = Y[:, SELECTED_INDICES]
print(f"采样后 Y shape: {Y.shape}")
print(f"采样索引: {SELECTED_INDICES}")

# ===============================
# 3. 归一化
# ===============================
x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

X_norm = x_scaler.fit_transform(X)
Y_norm = y_scaler.fit_transform(Y)

# ===============================
# 4. 数据集划分
# ===============================
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_norm, Y_norm, test_size=0.3, random_state=42
)

X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=42
)

print("Train:", X_train.shape, Y_train.shape)
print("Val  :", X_val.shape, Y_val.shape)
print("Test :", X_test.shape, Y_test.shape)

# ===============================
# 半导体I-V激活函数（基于图中公式）
# ===============================
class IVActivation(Layer):
    """
    I-V激活函数，基于公式：
    I = I_s [exp(q(V - I(R_s0 + kI)) / (n k_B T)) - 1]
    """
    def __init__(self, 
                 I_s=1e-12,      # 反向饱和电流
                 n=1.0,          # 理想因子
                 T=300.0,        # 温度(K)
                 R_s0=0.0,       # 零偏压串联电阻
                 k=0.0,          # 非线性电阻系数
                 max_iter=20,    # 最大迭代次数
                 tol=1e-6,       # 收敛容差
                 **kwargs):
        super(IVActivation, self).__init__(**kwargs)
        
        # 物理常数
        self.q = 1.602176634e-19     # 电子电荷 (C)
        self.k_B = 1.380649e-23      # 玻尔兹曼常数 (J/K)
        
        # 约束类，防止参数超出合理范围
        class ClipConstraint(Constraint):
            def __init__(self, low, high):
                self.low = low
                self.high = high
            def __call__(self, w):
                return tf.clip_by_value(w, self.low, self.high)
        # 可训练参数（加入约束）
        self.I_s = self.add_weight(
            name="I_s", shape=(), initializer=tf.constant_initializer(I_s),
            dtype=tf.float32, trainable=True, constraint=ClipConstraint(1e-12, 1e-3)
        )
        self.n = self.add_weight(
            name="n", shape=(), initializer=tf.constant_initializer(n),
            dtype=tf.float32, trainable=True, constraint=ClipConstraint(1.0, 2.5)
        )
        self.T = self.add_weight(
            name="T", shape=(), initializer=tf.constant_initializer(T),
            dtype=tf.float32, trainable=False
        )  # 通常温度固定
        self.R_s0 = self.add_weight(
            name="R_s0", shape=(), initializer=tf.constant_initializer(R_s0),
            dtype=tf.float32, trainable=True, constraint=ClipConstraint(0.0, 1.0)
        )
        self.k = self.add_weight(
            name="k", shape=(), initializer=tf.constant_initializer(k),
            dtype=tf.float32, trainable=True, constraint=ClipConstraint(0.0, 0.1)
        )
        
        # 数值求解参数
        self.max_iter = max_iter
        self.tol = tol
        
    def call(self, V):
        """
        输入: 电压V
        输出: 电流I，通过求解方程: I = I_s * [exp(alpha) - 1]
        其中 alpha = q(V - I(R_s0 + kI)) / (n k_B T)
        """
        # 获取批量大小
        batch_shape = tf.shape(V)
        
        # 为数值稳定性进行缩放
        V_scaled = V * 1.0  # 可根据需要调整缩放因子
        
        # 使用牛顿-拉夫森法求解方程
        I = self.newton_solve(V_scaled)
        
        return I
    
    def iv_equation(self, I, V):
        """计算方程 f(I) = I - I_s * [exp(alpha) - 1]"""
        # 计算 alpha
        alpha = (self.q * (V - I * (self.R_s0 + self.k * I))) / (self.n * self.k_B * self.T)
        
        # 限制指数输入范围，避免数值溢出
        alpha = tf.clip_by_value(alpha, -50.0, 50.0)
        
        # 计算方程值
        f = I - self.I_s * (tf.exp(alpha) - 1.0)
        return f
    
    def iv_derivative(self, I, V):
        """计算方程导数 f'(I)"""
        # 计算 alpha
        alpha = (self.q * (V - I * (self.R_s0 + self.k * I))) / (self.n * self.k_B * self.T)
        
        # 限制指数输入范围
        alpha = tf.clip_by_value(alpha, -50.0, 50.0)
        
        # 计算导数
        exp_alpha = tf.exp(alpha)
        d_alpha_dI = -self.q * (self.R_s0 + 2.0 * self.k * I) / (self.n * self.k_B * self.T)
        
        df_dI = 1.0 - self.I_s * exp_alpha * d_alpha_dI
        
        # 防止除零
        df_dI = tf.where(tf.abs(df_dI) < 1e-12, 1e-12, df_dI)
        return df_dI
    
    def newton_solve(self, V):
        """牛顿-拉夫森法求解"""
        # 初始猜测：基于简化的二极管方程
        V_T = self.n * self.k_B * self.T / self.q
        I_guess = self.I_s * (tf.exp(V / V_T) - 1.0)
        
        # 迭代求解
        I = I_guess
        for _ in range(self.max_iter):
            f_val = self.iv_equation(I, V)
            f_prime = self.iv_derivative(I, V)
            
            # 牛顿迭代步
            delta = f_val / f_prime
            
            # 限制步长，避免震荡
            delta = tf.clip_by_value(delta, -tf.abs(I)/2.0, tf.abs(I)/2.0)
            
            I = I - delta
            # 限制电流范围并清理非有限值
            I = tf.clip_by_value(I, -1e6, 1e6)
            I = tf.where(tf.math.is_finite(I), I, tf.zeros_like(I))
            
        
        return I
    
    def simple_approximation(self, V):
        """
        简化的解析近似，避免迭代计算
        当 |I| 较小时近似有效
        """
        V_T = self.n * self.k_B * self.T / self.q
        
        # 对正向和反向偏置分别处理
        def forward_bias(V_pos):
            """正向偏置近似"""
            # 线性化处理
            alpha = V_pos / (V_T + 1e-8)
            alpha = tf.clip_by_value(alpha, -20.0, 20.0)
            return self.I_s * tf.exp(alpha)
        
        def reverse_bias(V_neg):
            """反向偏置近似"""
            return -self.I_s * (1.0 - tf.exp(V_neg / (V_T + 1e-8)))
        
        # 组合两部分
        I_forward = tf.where(V >= 0, forward_bias(V), tf.zeros_like(V))
        I_reverse = tf.where(V < 0, reverse_bias(V), tf.zeros_like(V))
        
        return I_forward + I_reverse
    
    def get_config(self):
        config = super(IVActivation, self).get_config()
        config.update({
            'I_s': float(self.I_s.numpy()),
            'n': float(self.n.numpy()),
            'T': float(self.T.numpy()),
            'R_s0': float(self.R_s0.numpy()),
            'k': float(self.k.numpy()),
            'max_iter': self.max_iter,
            'tol': self.tol
        })
        return config

# ===============================
# 网络结构修改
# ===============================


def build_model_with_iv_activation():
    input_param = Input(shape=(5,), name="Input_Parameters")
    
    # FC: [1 x 512] - 使用IV激活函数
    x = Dense(512, activation=None)(input_param)
    x = ReLU()(x)
    #x = IVActivation(I_s=1e-3, n=1.5, R_s0=0.1, k=0.01)(x)  # 替换ReLU
    
    # reshape → [512 x 1]
    x = Reshape((512, 1))(x)
    
    # Conv1D 堆叠 - 使用IV激活函数
    x = Conv1D(filters=32, kernel_size=5, padding='same')(x)
    x= ReLU()(x)
    #x = sigmoid(x)
    #x = IVActivation(I_s=1e-5, n=1.0, R_s0=0.02, k=0.001)(x)  # 替换ReLU
    
    x = Conv1D(filters=32, kernel_size=5, padding='same')(x)
    x= ReLU()(x)
    #x = sigmoid(x)
    #x = IVActivation(I_s=1e-5, n=0.8, R_s0=0.1, k=0.001)(x)  # 替换ReLU
    
    x = Conv1D(filters=64, kernel_size=5, padding='same')(x)
    x= ReLU()(x)


    #x = sigmoid(x)
    #x = IVActivation(I_s=1e-5, n=0.8, R_s0=0.1, k=0.001)(x)  # 替换ReLU
    
    x = Conv1D(filters=64, kernel_size=5, padding='same')(x)
    x= ReLU()(x)
    #x = sigmoid(x)
    #x = IVActivation(I_s=4.6e-5, n=0.5, R_s0=0.071, k=0.0001   )(x)  # 替换ReLU
    
    # Flatten + FC 输出 50 点
    x = Flatten()(x)
    output_iv = Dense(50, activation='linear', name="IV_Output")(x)
    
    model = Model(inputs=input_param, outputs=output_iv)
    return model

# ===============================
# 使用示例
# ===============================
if __name__ == "__main__":
    # 测试激活函数
    print("测试I-V激活函数...")
    iv_act = IVActivation(I_s=1e-3, n=1.5, R_s0=0.1, k=0.01)
    
    # 测试不同电压输入
    V_test = tf.constant([-2.0, -1.0, 0.0, 0.5, 1.0, 2.0], dtype=tf.float32)
    I_test = iv_act(V_test)
    print(f"输入电压: {V_test.numpy()}")
    print(f"输出电流: {I_test.numpy()}")
    
    # 查看可训练参数
    print(f"\n可训练参数:")
    for var in iv_act.trainable_variables:
        print(f"{var.name}: {var.numpy()}")
    
    # 构建模型
    print("\n构建模型...")
    model = build_model_with_iv_activation()
    model.summary()
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='mse',
        metrics=['mae']
    )
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=5,
        batch_size=32,
        verbose=1
    )
    Y_pred_norm = model.predict(X_test)
    # 清理预测中的 NaN/Inf 并限幅
    Y_pred_norm = np.nan_to_num(Y_pred_norm, nan=0.0, posinf=1e6, neginf=-1e6)
    Y_pred_norm = np.clip(Y_pred_norm, -1e6, 1e6)
    Y_pred = y_scaler.inverse_transform(Y_pred_norm)
    Y_true = y_scaler.inverse_transform(Y_test)
    mse = mean_squared_error(Y_true, Y_pred)
    mae = mean_absolute_error(Y_true, Y_pred)
    print("Test MSE:", mse)
    print("Test MAE:", mae)

    # ===============================
    # 9. 绘图展示
    # ===============================
    import matplotlib.pyplot as plt
    from tensorflow.keras.utils import plot_model
    import matplotlib.image as mpimg

    # 设置中文字体（防止乱码，可选）
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

    # (1) 展示网络结构图
    print("绘制网络结构图...")
    try:
        plot_model(model, to_file='model_structure.png', show_shapes=True, show_layer_names=True, rankdir='TB')
        # 显示图片
        plt.figure(figsize=(10, 12))
        img = mpimg.imread('model_structure.png')
        plt.imshow(img)
        plt.axis('off')
        plt.title("Network Structure")
        plt.show()
    except Exception as e:
        print(f"无法绘制网络结构图 (可能是缺少 graphviz): {e}")

    # (2) 展示 Loss 变化
    print("绘制 Loss 变化图...")
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # (3) 对比四个随机的验证集数据
    print("绘制随机验证集对比图...")
    # 随机选择4个索引
    indices = np.random.choice(len(X_val), 4, replace=False)
    
    X_sample = X_val[indices]
    Y_sample_true_norm = Y_val[indices]
    
    # 预测
    Y_sample_pred_norm = model.predict(X_sample)
    
    # 反归一化
    Y_sample_true = y_scaler.inverse_transform(Y_sample_true_norm)
    Y_sample_pred = y_scaler.inverse_transform(Y_sample_pred_norm)
    
    # 原始电压范围
    voltage = np.linspace(0, 4, 1000)
    # 根据采样索引筛选电压点
    voltage_sampled = voltage[SELECTED_INDICES]
    
    plt.figure(figsize=(12, 10))
    for i in range(4):
        plt.subplot(2, 2, i+1)
        # 绘制散点图或连线
        plt.plot(voltage_sampled, Y_sample_true[i], 'b-o', markersize=3, linewidth=1, label='True (Sampled)')
        plt.plot(voltage_sampled, Y_sample_pred[i], 'r-x', markersize=3, linewidth=1, label='Predicted')
        plt.title(f'Validation Sample {indices[i]}')
        plt.xlabel('Voltage (V)')
        plt.ylabel('Current (A)')
        plt.legend()
        plt.grid(True)
    
    # ===============================
    # 10. 优化数据库 (Data Cleaning)
    # ===============================
    print("\n[Data Cleaning] 计算每条曲线的 MSE 并筛选...")

    # 对所有 576 条数据进行预测 (使用最佳模型)
    Y_all_pred_norm = model.predict(X_norm)
    
    # 反归一化
    Y_all_true = Y  # 已经是反归一化的原始采样数据 (576, 50)
    Y_all_pred = y_scaler.inverse_transform(Y_all_pred_norm)
    
    # 计算每条曲线的 MSE
    # Y_all_true shape: (576, 50)
    mse_list = np.mean((Y_all_true - Y_all_pred) ** 2, axis=1)  # (576,)

    # -------------------------------
    # 检查特定样本 (0 和 75)
    # -------------------------------
    print(f"\n[Check] Sample 0 MSE: {mse_list[0]:.6e}")
    print(f"[Check] Sample 75 MSE: {mse_list[75]:.6e}")
    
    # 绘制 MSE 分布直方图
    plt.figure(figsize=(10, 6))
    plt.hist(mse_list, bins=50, color='skyblue', edgecolor='black')
    plt.title("Histogram of Sample MSE")
    plt.xlabel("MSE")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.5)
    plt.show()

    # 确定阈值，保留 MSE 较小的前 N% (例如 70%，保证 > 50%)
    keep_ratio = 0.70
    threshold = np.percentile(mse_list, keep_ratio * 100)
    print(f"MSE 阈值 (Top {keep_ratio*100}%): {threshold:.6e}")
    
    # 筛选
    keep_indices = np.where(mse_list <= threshold)[0]
    
    # -------------------------------
    # 强制移除用户指定的样本 (0, 75) 如果它们在保留列表中
    # -------------------------------
    # 解释：用户可能观察到这些样本异常，或者之前的随机验证集中恰好抽到了它们且表现不佳
    indices_to_remove = [0, 75]
    final_keep_indices = []
    for idx in keep_indices:
        if idx in indices_to_remove:
            print(f"手动移除 Sample {idx} (MSE={mse_list[idx]:.6e})")
            continue
        final_keep_indices.append(idx)
    
    keep_indices = np.array(final_keep_indices)
    print(f"保留样本数: {len(keep_indices)} / {len(X)}")
    
    X_clean = X_norm[keep_indices]
    Y_clean = Y_norm[keep_indices]
    
    # 重新划分数据集
    X_train_c, X_temp_c, Y_train_c, Y_temp_c = train_test_split(
        X_clean, Y_clean, test_size=0.3, random_state=42
    )
    X_val_c, X_test_c, Y_val_c, Y_test_c = train_test_split(
        X_temp_c, Y_temp_c, test_size=0.5, random_state=42
    )
    
    print("\n[Retraining] 使用清洗后的数据集重新训练...")
    # 使用之前搜索到的最佳结构参数
    # model_clean = build_model_with_iv_activation(kernel_sizes=best_kernels, filters=best_filters)
    # 为方便直接调用 build...，需要把 kernel_sizes 和 filters 传进去，或者直接复用
    # 由于 best_kernels, best_filters 是局部变量，这里我们假设直接用刚搜索到的
    
    # 注意：best_kernels 和 best_filters 必须在之前的搜索步骤中被正确赋值
    # 如果搜索被注释掉或跳过，请确保它们有默认值
    if 'best_kernels' not in locals():
        best_kernels = [3, 2, 3, 2]
    if 'best_filters' not in locals():
        best_filters = [32, 32, 64, 64]
        
    model_clean = build_model_with_iv_activation(kernel_sizes=best_kernels, filters=best_filters)
    model_clean.compile(
        optimizer=Adam(learning_rate=1e-3, clipnorm=1.0),
        loss='mse',
        metrics=['mae']
    )
    
    history_clean = model_clean.fit(
        X_train_c, Y_train_c,
        validation_data=(X_val_c, Y_val_c),
        epochs=5,  # 可适当增加
        batch_size=32,
        verbose=1,
        callbacks=[tf.keras.callbacks.TerminateOnNaN()]
    )
    
    # 验证新模型效果
    print("\n[Evaluation] 清洗后模型在清洗测试集上的表现:")
    Y_pred_c_norm = model_clean.predict(X_test_c)
    Y_pred_c = y_scaler.inverse_transform(Y_pred_c_norm)
    Y_true_c = y_scaler.inverse_transform(Y_test_c)
    
    mse_c = mean_squared_error(Y_true_c, Y_pred_c)
    mae_c = mean_absolute_error(Y_true_c, Y_pred_c)
    print("Clean Test MSE:", mse_c)
    print("Clean Test MAE:", mae_c)
    
    # 绘制清洗后的 Loss 曲线
    plt.figure(figsize=(10, 6))
    plt.plot(history_clean.history['loss'], label='Train Loss (Clean)')
    plt.plot(history_clean.history['val_loss'], label='Val Loss (Clean)')
    plt.title('Training and Validation Loss (Clean Dataset)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()
