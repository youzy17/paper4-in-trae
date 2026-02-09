import numpy as np
import matplotlib.pyplot as plt

Cj0 = 1.0       # 零偏结电容 (归一化)
Vbi = 0.8       # 内建电势 (V)
m = 0.5         # 掺杂类型相关指数（突变结 ~0.5，线性结 ~0.33）
alpha = 8.0     # 衰减系数，控制 V > Vbi 区域下降速度


def softplus(x, beta=10.0):
    # 避免溢出：对大值截断
    bx = beta * x
    return (1.0 / beta) * np.log1p(np.exp(np.clip(bx, -60, 60)))
def f_CV(V, Cj0, Vbi, m, alpha, beta=10.0):
    term1 = softplus(1 - V / Vbi, beta)
    term2 = softplus(V - Vbi, beta)
    return Cj0 * np.power(term1, -m) * np.exp(-alpha * term2)

def C_orig(V, Cj0, Vbi, m, alpha):
    return Cj0 * np.power(np.maximum(1 - V / Vbi, 3e-2), -m) * np.exp(-alpha * np.maximum(0, V - Vbi))
def C_fold(V, Cj0, Vbi, m, alpha):
    C = C_orig(V, Cj0, Vbi, m, alpha)
    C_bi = C_orig(Vbi, Cj0, Vbi, m, alpha)
    C[V > Vbi] = 2 * C_bi - C[V > Vbi]  # 对 V > Vbi 区间做镜像折叠
    return C

# 定义电压范围
# -----------------------------
V = np.linspace(-2, 1.2, 400)  # 电压从 -2V 到 1.2V


# -----------------------------
# 先计算反偏到正偏的幂函数部分
Cj = Cj0 * np.power(np.maximum(1 - V / Vbi, 3e-2), -m)

# 乘上指数衰减项，表示 V > Vbi 时电容下降
Cj *= np.exp(-alpha * np.maximum(0, V - Vbi))

C_smooth = f_CV(V, Cj0, Vbi, m, alpha, beta=15.0)
C_folded = C_fold(V, Cj0, Vbi, m, alpha)
C_origed = C_orig(V, Cj0, Vbi, m, alpha)
# -----------------------------
# 绘图
# -----------------------------
plt.figure(figsize=(8, 6))
plt.plot(V, Cj, color='darkred', linewidth=2.5, label=r'$C(V)=C_{j0}(1-\frac{V}{V_{bi}})^{-m} e^{-\alpha \max(0,V-V_{bi})}$')
plt.plot(V, C_smooth, '--', label='C-V_smooth', linewidth=2)
plt.plot(V, C_origed, ':', label='C-V_origed', linewidth=2)
plt.plot(V, C_folded, '-.', label='C-V_folded', linewidth=2)
# 辅助线与标注
plt.axvline(Vbi, color='k', linestyle='--', linewidth=1)
plt.text(Vbi+0.02, 0.8*np.max(Cj), r'$V_{bi}$', fontsize=12)
plt.xlabel('Voltage V (V)', fontsize=12)
plt.ylabel('Normalized Capacitance C / Cmax', fontsize=12)
plt.title('Comparison of Original and Modified C–V Curves', fontsize=14)  
plt.legend(fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.show()
