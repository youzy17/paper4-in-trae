import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow._api.v2.nn import sigmoid
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, Flatten, Reshape, Layer, ReLU, Lambda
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
Y_df = pd.read_excel("full_iv_currents.xlsx", header=None, skiprows=1)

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
print("修正后 Y shape:", Y.shape)  # (576, 2000)

# ===============================
# 3. 归一化
# ===============================
x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

X_norm = x_scaler.fit_transform(X)
Y_norm = y_scaler.fit_transform(Y)
X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)
Y_norm = np.nan_to_num(Y_norm, nan=0.0, posinf=0.0, neginf=0.0)
print("X_norm finite:", np.isfinite(X_norm).all(), "Y_norm finite:", np.isfinite(Y_norm).all())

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
    x = Conv1D(filters=32, kernel_size=3, padding='same')(x)
    x= ReLU()(x)
    x = Lambda(lambda t: tf.clip_by_value(t, -10.0, 10.0))(x)
    #x = sigmoid(x)
    #x = IVActivation(I_s=1e-5, n=1.0, R_s0=0.02, k=0.001)(x)  # 替换ReLU
    
    x = Conv1D(filters=32, kernel_size=2, padding='same')(x)
    x= ReLU()(x)
    x = Lambda(lambda t: tf.clip_by_value(t, -10.0, 10.0))(x)
    #x = sigmoid(x)
    #x = IVActivation(I_s=1e-5, n=0.8, R_s0=0.1, k=0.001)(x)  # 替换ReLU
    
    x = Conv1D(filters=64, kernel_size=3, padding='same')(x)
    x= ReLU()(x)
    x = Lambda(lambda t: tf.clip_by_value(t, -10.0, 10.0))(x)
    #x = sigmoid(x)
    #x = IVActivation(I_s=1e-5, n=0.8, R_s0=0.1, k=0.001)(x)  # 替换ReLU
    
    x = Conv1D(filters=64, kernel_size=2, padding='same')(x)
    iv_params = globals().get("IV_LAST_PARAMS", {"I_s":1e-5,"n":1.2,"R_s0":0.05,"k":0.001})
    x = IVActivation(I_s=iv_params["I_s"], n=iv_params["n"], R_s0=iv_params["R_s0"], k=iv_params["k"])(x)
    x = Lambda(lambda t: tf.clip_by_value(t, -10.0, 10.0))(x)
    #x = sigmoid(x)

    
    # Flatten + FC 输出 1000 点
    x = Flatten()(x)
    output_iv = Dense(2000, activation='linear', name="IV_Output")(x)
    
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
    def sample_params():
        I_s = 10 ** np.random.uniform(-6, -4)
        n = np.random.uniform(1.0, 2.2)
        R_s0 = np.random.uniform(0.02, 0.3)
        k = 10 ** np.random.uniform(-4, -2)
        return {"I_s":float(I_s), "n":float(n), "R_s0":float(R_s0), "k":float(k)}
    def evaluate_params(params, epochs=2):
        tf.keras.backend.clear_session()
        globals()["IV_LAST_PARAMS"] = params
        m = build_model_with_iv_activation()
        m.compile(optimizer=Adam(learning_rate=1e-3, clipnorm=1.0), loss='mse', metrics=['mae'])
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)]
        h = m.fit(X_train, Y_train, validation_data=(X_val, Y_val), epochs=epochs, batch_size=32, verbose=0, callbacks=cb)
        return float(h.history["val_loss"][-1])
    best_params = None
    best_score = np.inf
    print("开始超参数搜索 (共16轮)...", flush=True)
    for i in range(10):
        print(f"  随机搜索进度: {i+1}/10...", flush=True)
        p = sample_params()
        s = evaluate_params(p, epochs=2)
        if s < best_score:
            best_score = s
            best_params = p
            print(f"  Found new best loss: {best_score:.6f} at iter {i+1}", flush=True)
            
    print("\n进入精细搜索阶段...", flush=True)
    rng = np.random.default_rng(42)
    for i in range(6):
        print(f"  精细搜索进度: {i+1}/6...", flush=True)
        around = best_params
        I_s = np.clip(around["I_s"] * 10 ** rng.uniform(-0.5, 0.5), 1e-6, 1e-4)
        n = np.clip(around["n"] + rng.uniform(-0.3, 0.3), 1.0, 2.2)
        R_s0 = np.clip(around["R_s0"] + rng.uniform(-0.03, 0.03), 0.02, 0.3)
        k = np.clip(around["k"] * 10 ** rng.uniform(-0.5, 0.5), 1e-4, 1e-2)
        p = {"I_s":float(I_s), "n":float(n), "R_s0":float(R_s0), "k":float(k)}
        s = evaluate_params(p, epochs=3)
        if s < best_score:
            best_score = s
            best_params = p
            print(f"  Refined new best loss: {best_score:.6f} at iter {i+1}")
            
    globals()["IV_LAST_PARAMS"] = best_params
    print(f"\n搜索完成. Best Params: {best_params}, Best Val Loss: {best_score:.6f}")
    
    model = build_model_with_iv_activation()
    model.summary()
    model.compile(
        optimizer=Adam(learning_rate=1e-3, clipnorm=1.0),
        loss='mse',
        metrics=['mae']
    )
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=5,
        batch_size=32,
        verbose=1,
        callbacks=[
            tf.keras.callbacks.TerminateOnNaN(),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)
        ]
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
