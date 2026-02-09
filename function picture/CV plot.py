import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 定义电压范围
# -----------------------------
V = np.linspace(-2, 1, 400)  # 电压 -2V 到 1V

# -----------------------------
# 1. 原始 C–V 特性
# -----------------------------
Vbi = 0.8  # 内建电势
Cj0 = 1  # 零偏结电容
eps_s, q, Nd, A = 11.7, 1.6e-19, 1e23, 1e-8
# C_raw = np.sqrt(q * eps_s * Nd * A**2 / (2 * np.maximum(Vbi - V, 1e-6)))
# C_raw = Cj0 * np.sqrt(1/(1-V/Vbi))
C_raw = Cj0 * np.sqrt(1/np.maximum(np.abs(1-V/Vbi), 1e-6))

# -----------------------------
# 2. 平滑幂函数型（避免奇点）
# -----------------------------
alpha, V0 = 2.0, 0.0
C_smooth = 1 / np.sqrt(1 + alpha * (V - V0)**2)

# -----------------------------
# 3. 可学习幂函数型
# -----------------------------
A_, beta, gamma = 1.0, 1.5, 0.5
C_learnable = A_ * np.power(1 + beta * V, -gamma)
C_learnable = np.nan_to_num(C_learnable, nan=np.nanmax(C_learnable))

# -----------------------------
# 4. 双区段混合型（正反偏平滑过渡）
# -----------------------------
A1, beta1, gamma1 = 1.0, 1.5, 0.5
A2, gamma2 = 0.8, 2.0
C_piecewise = np.where(V < 0,
                       A1 * np.power(1 + beta1 * V, -gamma1),
                       A2 * np.exp(-gamma2 * V))
C_piecewise = np.nan_to_num(C_piecewise, nan=np.nanmax(C_piecewise))

# -----------------------------
# 绘制所有曲线
# -----------------------------
plt.figure(figsize=(8, 6))
plt.plot(V, C_raw / np.max(C_raw), label=' C–V ', linewidth=2)
plt.plot(V, C_smooth / np.max(C_smooth), '--', label='C-V_smooth', linewidth=2)
plt.plot(V, C_learnable / np.max(C_learnable), '-.', label='C-V_learnable', linewidth=2)
plt.plot(V, C_piecewise / np.max(C_piecewise), ':', label='C-V_piecewise', linewidth=2)

plt.xlabel('Voltage V (V)', fontsize=12)
plt.ylabel('Normalized Capacitance C / Cmax', fontsize=12)
plt.title('Comparison of Original and Modified C–V Curves', fontsize=14)    
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
