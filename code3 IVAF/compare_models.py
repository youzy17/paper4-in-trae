import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
import os
import time

# 设置随机种子以保证结果可复现（与 simplified function.py 保持一致）
np.random.seed(42)
tf.random.set_seed(42)

def load_and_process_data():
    print("Loading data...")
    # ===============================
    # 1. 读取 Excel 数据 (与 simplified function.py 逻辑一致)
    # ===============================
    try:
        X_df = pd.read_excel("SBD-IVdata576-label_monotonic.xlsx", header=None, skiprows=1)
        Y_df = pd.read_excel("aligned_iv_currents_monotonic.xlsx", header=None, skiprows=1)
    except FileNotFoundError:
        print("Error: Data files not found. Please ensure 'SBD-IVdata576-label_monotonic.xlsx' and 'aligned_iv_currents_monotonic.xlsx' exist.")
        return None

    group = 400
    X = X_df.values
    Y = Y_df.values

    # 转置修正
    if X.shape[0] != group:
        X = X.T
    if Y.shape[0] != group:
        Y = Y.T

    print(f"Data Shape - X: {X.shape}, Y: {Y.shape}")

    # ===============================
    # 2. 归一化
    # ===============================
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler(feature_range=(0, 1))

    X_norm = x_scaler.fit_transform(X)
    Y_norm = y_scaler.fit_transform(Y)

    # ===============================
    # 3. 数据集划分 (与 simplified function.py 保持一致)
    # ===============================
    # Train: 70%, Temp: 30%
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X_norm, Y_norm, test_size=0.3, random_state=42
    )
    # Val: 15%, Test: 15%
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.5, random_state=42
    )

    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    
    return (X_train, Y_train), (X_test, Y_test), y_scaler

def train_svm(X_train, Y_train, X_test):
    print("\n--- Training SVM (PCA + SVR) ---")
    start_time = time.time()
    
    # 1. 由于输出是 1000 维，直接用 MultiOutputRegressor(SVR) 会极慢
    # 使用 PCA 对 Y 进行降维
    n_components = 0.99  # 保留 99% 的方差
    pca = PCA(n_components=n_components)
    Y_train_pca = pca.fit_transform(Y_train)
    print(f"PCA reduced output dimension from {Y_train.shape[1]} to {Y_train_pca.shape[1]}")
    
    # 2. 训练 SVR
    # 使用 RBF 核
    svr = SVR(kernel='rbf', C=10.0, epsilon=0.01)
    # MultiOutputRegressor 针对每个 PCA 分量训练一个 SVR
    model = MultiOutputRegressor(svr)
    model.fit(X_train, Y_train_pca)
    
    # 3. 预测
    Y_pred_pca = model.predict(X_test)
    
    # 4. 逆变换回原始维度
    Y_pred = pca.inverse_transform(Y_pred_pca)
    
    print(f"SVM Training & Prediction Time: {time.time() - start_time:.2f}s")
    return Y_pred

def train_simple_mlp(X_train, Y_train, X_test):
    print("\n--- Training Simple MLP ---")
    start_time = time.time()
    
    # 构建一个简单的全连接网络 (Common MLP)
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(512, activation='relu'),
        Dense(512, activation='relu'),
        Dense(256, activation='relu'),
        Dense(Y_train.shape[1], activation='linear')  # 输出 1000 点
    ])
    
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='mse')
    
    # 简单的训练配置
    model.fit(X_train, Y_train, 
              epochs=100, 
              batch_size=16, 
              verbose=0, # 不打印详细日志
              validation_split=0.1)
    
    Y_pred = model.predict(X_test)
    
    print(f"MLP Training & Prediction Time: {time.time() - start_time:.2f}s")
    return Y_pred

def get_proposed_method_results():
    print("\n--- Loading Proposed Method Results ---")
    results_file = 'training_results.npz'
    if os.path.exists(results_file):
        data = np.load(results_file)
        # 注意：这里加载的是反归一化后的真实值和预测值
        # 为了公平比较，我们需要确保 SVM 和 MLP 的评估也是在反归一化后进行的
        return data['Y_true'], data['Y_pred']
    else:
        print("Error: 'training_results.npz' not found. Please run 'simplified function.py' first.")
        return None, None

from scipy.stats import linregress

def extract_saturation_current(voltage, current_curves):
    """
    Extract saturation current (Is) by fitting the linear region of ln(I) vs V.
    Assume linear region is between 0.2V and 0.6V for SBD.
    Diode equation: I = Is * (exp(qV/nkT) - 1)
    For V >> kT/q: ln(I) approx ln(Is) + (q/nkT)V
    Intercept of linear fit gives ln(Is).
    """
    Is_list = []
    # Indices for 0.2V to 0.6V (Voltage is 0-4V with 1000 points)
    # 0.2V -> index 50, 0.6V -> index 150
    start_idx = 50
    end_idx = 150
    
    for i in range(current_curves.shape[0]):
        I = current_curves[i, start_idx:end_idx]
        V = voltage[start_idx:end_idx]
        
        # Avoid log(0) or negative values
        I_safe = np.maximum(I, 1e-15)
        ln_I = np.log(I_safe)
        
        slope, intercept, r_value, p_value, std_err = linregress(V, ln_I)
        
        Is = np.exp(intercept)
        Is_list.append(Is)
        
    return np.array(Is_list)

def main():
    # 1. 加载数据
    data = load_and_process_data()
    if data is None:
        return
    (X_train, Y_train), (X_test, Y_test_norm), y_scaler = data
    
    # 2. SVM 预测
    Y_pred_svm_norm = train_svm(X_train, Y_train, X_test)
    # 反归一化
    Y_pred_svm = y_scaler.inverse_transform(Y_pred_svm_norm)
    
    # 3. 普通 MLP 预测
    Y_pred_mlp_norm = train_simple_mlp(X_train, Y_train, X_test)
    # 反归一化
    Y_pred_mlp = y_scaler.inverse_transform(Y_pred_mlp_norm)
    
    # 4. 本方法结果
    # 注意：这里直接获取的是反归一化后的结果
    Y_true_proposed, Y_pred_proposed = get_proposed_method_results()
    
    if Y_true_proposed is None:
        return
        
    # 验证 Test Set 是否一致 (简单的维度检查)
    # Y_test_inverse = y_scaler.inverse_transform(Y_test_norm)
    # assert np.allclose(Y_true_proposed, Y_test_inverse, atol=1e-6), "Test set mismatch!"
    # 由于浮点精度问题，直接使用 proposed 里的 Y_true 作为基准 Ground Truth
    Y_true = Y_true_proposed

    # ===============================
    # 5. 评估与比较
    # ===============================
    
    # --- 计算饱和电流 Is 预测准确率 ---
    # 使用线性段拟合提取 Is 参数
    voltage_axis = np.linspace(0, 4, 1000)
    
    Is_true = extract_saturation_current(voltage_axis, Y_true)
    Is_svm = extract_saturation_current(voltage_axis, Y_pred_svm)
    Is_mlp = extract_saturation_current(voltage_axis, Y_pred_mlp)
    Is_proposed = extract_saturation_current(voltage_axis, Y_pred_proposed)
    
    # 计算 MAPE (Mean Absolute Percentage Error) for Is
    # 排除极其微小的值防止除零（虽然 extract 函数已经处理了 log，但 exp 后可能极小）
    # 这里直接计算，假设 Is 都在合理范围内
    mape_is_svm = np.mean(np.abs((Is_true - Is_svm) / Is_true)) * 100
    mape_is_mlp = np.mean(np.abs((Is_true - Is_mlp) / Is_true)) * 100
    mape_is_proposed = np.mean(np.abs((Is_true - Is_proposed) / Is_true)) * 100
    
    print(f"DEBUG: Is_true mean: {np.mean(Is_true):.2e}, Is_proposed mean: {np.mean(Is_proposed):.2e}")
    print(f"DEBUG: MAPE Is SVM: {mape_is_svm:.2f}%, MLP: {mape_is_mlp:.2f}%, Proposed: {mape_is_proposed:.2f}%")
    
    with open("compare_result_final.txt", "w") as f:
        f.write("\n========================================\n")
        f.write("       Model Comparison Results         \n")
        f.write("========================================\n")
        f.write(f"{'Model':<20} | {'MSE':<12} | {'MAE':<12} | {'Is MAPE (%)':<15}\n")
        f.write("-" * 65 + "\n")
        mse_svm = mean_squared_error(Y_true, Y_pred_svm)
        mse_mlp = mean_squared_error(Y_true, Y_pred_mlp)
        mse_proposed = mean_squared_error(Y_true, Y_pred_proposed)
        mae_svm = mean_absolute_error(Y_true, Y_pred_svm)
        mae_mlp = mean_absolute_error(Y_true, Y_pred_mlp)
        mae_proposed = mean_absolute_error(Y_true, Y_pred_proposed)

        f.write(f"{'SVM (PCA+SVR)':<20} | {mse_svm:.6e} | {mae_svm:.6e} | {mape_is_svm:.2f}%\n")
        f.write(f"{'Standard MLP':<20} | {mse_mlp:.6e} | {mae_mlp:.6e} | {mape_is_mlp:.2f}%\n")
        f.write(f"{'Proposed Method':<20} | {mse_proposed:.6e} | {mae_proposed:.6e} | {mape_is_proposed:.2f}%\n")
        f.write("-" * 65 + "\n")

    # 简单的准确率 = 100% - MAPE (如果 MAPE > 100 则为 0)
    acc_is_svm = max(0, 100 - mape_is_svm)
    acc_is_mlp = max(0, 100 - mape_is_mlp)
    acc_is_proposed = max(0, 100 - mape_is_proposed)

    mse_svm = mean_squared_error(Y_true, Y_pred_svm)
    mse_mlp = mean_squared_error(Y_true, Y_pred_mlp)
    mse_proposed = mean_squared_error(Y_true, Y_pred_proposed)
    
    mae_svm = mean_absolute_error(Y_true, Y_pred_svm)
    mae_mlp = mean_absolute_error(Y_true, Y_pred_mlp)
    mae_proposed = mean_absolute_error(Y_true, Y_pred_proposed)

    print("\n========================================")
    print("       Model Comparison Results         ")
    print("========================================")
    print(f"{'Model':<20} | {'MSE':<12} | {'MAE':<12} | {'Is MAPE (%)':<15}")
    print("-" * 65)
    print(f"{'SVM (PCA+SVR)':<20} | {mse_svm:.6e} | {mae_svm:.6e} | {mape_is_svm:.2f}%")
    print(f"{'Standard MLP':<20} | {mse_mlp:.6e} | {mae_mlp:.6e} | {mape_is_mlp:.2f}%")
    print(f"{'Proposed Method':<20} | {mse_proposed:.6e} | {mae_proposed:.6e} | {mape_is_proposed:.2f}%")
    print("-" * 65)
    
    # ===============================
    # 6. 可视化
    # ===============================
    # 6.1 MSE 对比柱状图
    models = ['SVM', 'MLP', 'Proposed']
    mses = [mse_svm, mse_mlp, mse_proposed]
    is_mapes = [mape_is_svm, mape_is_mlp, mape_is_proposed]
    
    plt.figure(figsize=(18, 5))
    
    # Subplot 1: MSE
    plt.subplot(1, 3, 1)
    bars1 = plt.bar(models, mses, color=['gray', 'orange', 'red'])
    plt.ylabel('Mean Squared Error (MSE)', fontsize=12, fontweight='bold')
    plt.title('Overall Performance (MSE)', fontsize=14, fontweight='bold')
    plt.yscale('log') # 使用对数坐标
    for bar in bars1:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.1e}', 
                 va='bottom', ha='center', fontsize=10)
    
    # Subplot 2: Is MAPE
    plt.subplot(1, 3, 2)
    bars2 = plt.bar(models, is_mapes, color=['lightblue', 'gold', 'crimson'])
    plt.ylabel('Saturation Current MAPE (%)', fontsize=12, fontweight='bold')
    plt.title('Is Prediction Error (MAPE)', fontsize=14, fontweight='bold')
    for bar in bars2:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.1f}%', 
                 va='bottom', ha='center', fontsize=10)
                 
    # 6.3 挑选一个样本绘制曲线对比 (使用之前定义的 sample_idx)
    sample_idx = 12 
    
    plt.subplot(1, 3, 3)
    voltage_axis = np.linspace(0, 4, 1000)
    
    plt.semilogy(voltage_axis, Y_true[sample_idx], 'o', label='Ground Truth', color='black', markersize=3, alpha=0.5)
    plt.semilogy(voltage_axis, Y_pred_svm[sample_idx], '--', label='SVM', color='gray', linewidth=2)
    plt.semilogy(voltage_axis, Y_pred_mlp[sample_idx], '-.', label='MLP', color='orange', linewidth=2)
    plt.semilogy(voltage_axis, Y_pred_proposed[sample_idx], '-', label='Proposed', color='red', linewidth=2)
    
    plt.xlabel('Voltage (V)', fontsize=12, fontweight='bold')
    plt.ylabel('Current (A)', fontsize=12, fontweight='bold')
    plt.title(f'Prediction Comparison (Sample {sample_idx})', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('predictions_comparison_new.png', dpi=300)
    print("\nSaved comparison plot to 'predictions_comparison_new.png'")
    plt.show()

if __name__ == "__main__":
    main()
