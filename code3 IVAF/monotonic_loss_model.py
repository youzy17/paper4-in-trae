import sys

def log(msg):
    with open("debug_log_manual.txt", "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)

log("Script starting...")

import numpy as np
import pandas as pd
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Force CPU
import tensorflow as tf

try:
    log("Loading data...")
    if not os.path.exists("SBD-IVdata576-label_monotonic.xlsx"):
        log("File 1 missing")
    if not os.path.exists("aligned_iv_currents_monotonic.xlsx"):
        log("File 2 missing")
        
    X_df = pd.read_excel("SBD-IVdata576-label_monotonic.xlsx", header=None, skiprows=1)
    Y_df = pd.read_excel("aligned_iv_currents_monotonic.xlsx", header=None, skiprows=1)
    log(f"Data loaded. Shape: {X_df.shape}, {Y_df.shape}")
except Exception as e:
    log(f"Error loading data: {e}")
    sys.exit(1)

# ... rest of the imports ...
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, Flatten, Reshape, Layer, ReLU,
    MultiHeadAttention, LayerNormalization, Add, GlobalAveragePooling1D, Multiply
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K

np.random.seed(42)
tf.random.set_seed(42)

group = 400
X = X_df.values
Y = Y_df.values

if X.shape[0] != group:
    X = X.T
if Y.shape[0] != group:
    Y = Y.T

log("Data processed")

# ===============================
# 2. Normalize
# ===============================
x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler(feature_range=(0, 1))

X_norm = x_scaler.fit_transform(X)
Y_norm = y_scaler.fit_transform(Y)

# ===============================
# 3. Split Data
# ===============================
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_norm, Y_norm, test_size=0.3, random_state=42
)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=42
)

# ===============================
# 4. Define Layer & Model
# ===============================
class SimplifiedIVActivation(Layer):
    def __init__(self, I_s=1e-3, n=1.0, R_s0=0.071, T=300.0, **kwargs):
        super(SimplifiedIVActivation, self).__init__(**kwargs)
        self.q = 1.602176634e-19
        self.k_B = 1.380649e-23
        self.T = T
        self.I_s = self.add_weight(name="I_s", initializer=tf.constant_initializer(I_s), trainable=True)
        self.n = self.add_weight(name="n", initializer=tf.constant_initializer(n), trainable=True)
        self.R_s0 = self.add_weight(name="R_s0", initializer=tf.constant_initializer(R_s0), trainable=True)
        
    def call(self, V):
        V_T = self.n * self.k_B * self.T / self.q
        forward_current = self.I_s * tf.math.softplus(V / (V_T + 1e-8))
        reverse_current = -self.I_s * 0.5 * (1.0 - tf.tanh(V / (V_T + 1e-8)))
        total_current = forward_current + reverse_current
        resistance_effect = 1.0 + total_current * self.R_s0
        return total_current / (resistance_effect + 1e-8)
    
    def get_config(self):
        config = super(SimplifiedIVActivation, self).get_config()
        config.update({'I_s': float(self.I_s.numpy()), 'n': float(self.n.numpy()), 'R_s0': float(self.R_s0.numpy()), 'T': self.T})
        return config

def build_model():
    input_param = Input(shape=(5,), name="Input_Parameters")
    x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-6))(input_param)
    x = Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-6))(x)
    x = Reshape((256, 1))(x)
    x = Conv1D(filters=64, kernel_size=3, padding='same', activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-6))(x)
    x = Conv1D(filters=64, kernel_size=3, padding='same', activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-6))(x)
    x = Conv1D(filters=128, kernel_size=5, padding='same', activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-6))(x)
    x = Conv1D(filters=128, kernel_size=5, padding='same', activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-6))(x)
    
    attn_output = MultiHeadAttention(num_heads=8, key_dim=32)(x, x)
    x = Add()([x, attn_output])
    x = LayerNormalization(epsilon=1e-6)(x)
    
    se = GlobalAveragePooling1D()(x)
    se = Reshape((1, 128))(se)
    se = Dense(32, activation='relu')(se)
    se = Dense(128, activation='sigmoid')(se)
    x = Multiply()([x, se])
    
    x = SimplifiedIVActivation(I_s=6.6e-5, n=0.5, R_s0=0.071)(x)
    
    x = Flatten()(x)
    x = Dense(1000, activation='linear')(x)
    x = Reshape((1000, 1))(x)
    x = tf.keras.layers.AveragePooling1D(pool_size=5, strides=1, padding='same')(x)
    x = tf.keras.layers.AveragePooling1D(pool_size=5, strides=1, padding='same')(x)
    output_iv = Flatten(name="IV_Output")(x)
    
    return Model(inputs=input_param, outputs=output_iv)

# ===============================
# 5. Define New Loss Function
# ===============================
def monotonic_loss_function(y_true, y_pred):
    seq_len = 1000 
    half_len = 500
    
    w_first = tf.ones((half_len,), dtype=tf.float32)
    w_second = tf.ones((seq_len - half_len,), dtype=tf.float32) * 20.0
    weights = tf.concat([w_first, w_second], axis=0)
    weights = tf.reshape(weights, (1, seq_len))
    
    sq_diff = tf.square(y_true - y_pred)
    weighted_mse = tf.reduce_mean(sq_diff * weights)
    
    d1 = y_pred[:, 1:] - y_pred[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    smooth = tf.reduce_mean(tf.square(d2))
    
    # Monotonicity: Penalize negative slope
    monotonic_penalty = tf.reduce_mean(tf.square(tf.nn.relu(-d1)))
    
    return weighted_mse + 2e-3 * smooth + 1.0 * monotonic_penalty

# ===============================
# 6. Train New Model
# ===============================
log("\n--- Training Model with Monotonic Loss ---")
model = build_model()
model.compile(
    optimizer=Adam(learning_rate=5e-4, clipnorm=1.0),
    loss=monotonic_loss_function,
    metrics=['mae']
)

try:
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=100, 
        batch_size=16,
        verbose=1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
        ]
    )
    log("Training finished.")
except Exception as e:
    log(f"Training failed: {e}")
    sys.exit(1)

# ===============================
# 7. Evaluate
# ===============================
log("\n--- Evaluation ---")
try:
    Y_pred_norm = model.predict(X_test)
    Y_pred_norm = np.nan_to_num(Y_pred_norm, nan=0.0, posinf=1e6, neginf=-1e6)
    Y_pred_norm = np.clip(Y_pred_norm, -1e6, 1e6)

    Y_pred = y_scaler.inverse_transform(Y_pred_norm)
    Y_true = y_scaler.inverse_transform(Y_test)

    mse_new = mean_squared_error(Y_true, Y_pred)
    mae_new = mean_absolute_error(Y_true, Y_pred)

    log(f"New Model MSE: {mse_new:.6e}")
    log(f"New Model MAE: {mae_new:.6e}")
except Exception as e:
    log(f"Evaluation failed: {e}")
    sys.exit(1)

# ===============================
# 8. Compare with Original
# ===============================
ORIGINAL_RESULTS_FILE = 'training_results.npz'
if os.path.exists(ORIGINAL_RESULTS_FILE):
    try:
        data_orig = np.load(ORIGINAL_RESULTS_FILE)
        Y_true_orig = data_orig['Y_true']
        Y_pred_orig = data_orig['Y_pred']
        
        mse_orig = mean_squared_error(Y_true_orig, Y_pred_orig)
        mae_orig = mean_absolute_error(Y_true_orig, Y_pred_orig)
        
        log("Comparing results...")
        
        imp_mse = (mse_orig - mse_new) / mse_orig * 100
        
        with open("comparison_output.txt", "w") as f:
            f.write("===========================================\n")
            f.write("         Model Performance Comparison      \n")
            f.write("===========================================\n")
            f.write(f"{'Metric':<10} | {'Original (MSE+Smooth)':<25} | {'New (MSE+Smooth+Monotonic)':<25}\n")
            f.write("-" * 65 + "\n")
            f.write(f"{'MSE':<10} | {mse_orig:.6e}                  | {mse_new:.6e}\n")
            f.write(f"{'MAE':<10} | {mae_orig:.6e}                  | {mae_new:.6e}\n")
            f.write("-" * 65 + "\n")
            f.write(f"MSE Improvement: {imp_mse:.2f}%\n")
        log("Comparison written to comparison_output.txt")
        
    except Exception as e:
        log(f"Comparison failed: {e}")
else:
    log("Warning: Original results not found. Cannot compare.")
    with open("comparison_output.txt", "w") as f:
        f.write("Warning: Original results not found. Cannot compare.\n")
        f.write(f"New Model MSE: {mse_new:.6e}\n")
        f.write(f"New Model MAE: {mae_new:.6e}\n")

import matplotlib.pyplot as plt

# ===============================
# 9. Visualization
# ===============================
log("\n--- Visualization ---")
try:
    num_samples = 4
    indices = np.random.choice(len(Y_test), num_samples, replace=False)
    
    plt.figure(figsize=(15, 10))
    for i, idx in enumerate(indices):
        plt.subplot(2, 2, i+1)
        plt.plot(Y_true[idx], label='True', color='blue')
        plt.plot(Y_pred[idx], label='Predicted', color='red', linestyle='--')
        plt.title(f'Sample {idx}')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('monotonic_predictions.png')
    log("Visualization saved to monotonic_predictions.png")
except Exception as e:
    log(f"Visualization failed: {e}")

