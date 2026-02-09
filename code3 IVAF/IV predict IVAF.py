import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, Flatten, Reshape, ReLU
)
from tensorflow.keras.optimizers import Adam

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
# 5. 网络结构
# ===============================
input_param = Input(shape=(5,), name="Input_Parameters")

# FC: [1 x 512]
x = Dense(512, activation=None)(input_param)
x = ReLU()(x)

# reshape → [512 x 1]
x = Reshape((512, 1))(x)

# Conv1D 堆叠（对应 1×3 / 1×2）
x = Conv1D(filters=32, kernel_size=3, padding='same')(x)
x = ReLU()(x)

x = Conv1D(filters=32, kernel_size=2, padding='same')(x)
x = ReLU()(x)

x = Conv1D(filters=64, kernel_size=3, padding='same')(x)
x = ReLU()(x)

x = Conv1D(filters=64, kernel_size=2, padding='same')(x)
x = ReLU()(x)

# Flatten + FC 输出 1000 点
x = Flatten()(x)
output_iv = Dense(1000, activation='linear', name="IV_Output")(x)

model = Model(inputs=input_param, outputs=output_iv)
model.summary()

# ===============================
# 6. 编译与训练
# ===============================
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='mse',
    metrics=['mae']
)

history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=300,
    batch_size=32,
    verbose=1
)

# ===============================
# 7. 测试集预测
# ===============================
Y_pred_norm = model.predict(X_test)

# 反归一化
Y_pred = y_scaler.inverse_transform(Y_pred_norm)
Y_true = y_scaler.inverse_transform(Y_test)

# ===============================
# 8. 评估指标
# ===============================
mse = mean_squared_error(Y_true, Y_pred)
mae = mean_absolute_error(Y_true, Y_pred)

print("Test MSE:", mse)
print("Test MAE:", mae)

voltage = np.linspace(0, 4, 1000)
