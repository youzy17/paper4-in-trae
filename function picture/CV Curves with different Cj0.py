import numpy as np
import matplotlib.pyplot as plt

Cj01 = 1.0       # 零偏结电容 (归一化)
Cj02 = 1.2       # 零偏结电容 (归一化)
Cj03 = 1.5       # 零偏结电容 (归一化)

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

# 定义电压范围
# -----------------------------
V = np.linspace(-2, 1.2, 400)  # 电压从 -2V 到 1.2V


# -----------------------------
# 先计算反偏到正偏的幂函数部分
Cj1 = Cj01 * np.power(np.maximum(1 - V / Vbi, 3e-2), -m)
# 乘上指数衰减项，表示 V > Vbi 时电容下降
Cj1 *= np.exp(-alpha * np.maximum(0, V - Vbi))

Cj2 = Cj02 * np.power(np.maximum(1 - V / Vbi, 3e-2), -m)
Cj2 *= np.exp(-alpha * np.maximum(0, V - Vbi))

Cj3 = Cj03 * np.power(np.maximum(1 - V / Vbi, 3e-2), -m)
Cj3 *= np.exp(-alpha * np.maximum(0, V - Vbi))

plt.figure(figsize=(8, 6))
plt.plot(V, Cj1, color='darkred', linewidth=2.5, label='CV1')
plt.plot(V, Cj2, color='darkblue', linewidth=2.5, label='CV2')
plt.plot(V, Cj3, color='darkgreen', linewidth=2.5, label='CV3')

plt.axvline(Vbi, color='k', linestyle='--', linewidth=1)
plt.text(Vbi+0.02, 0.8*np.max(Cj1), r'$V_{bi}$', fontsize=12)
plt.xlabel('Voltage V (V)', fontsize=12)
plt.ylabel('Normalized Capacitance C / Cmax', fontsize=12)
plt.title('Comparison of Different C–V Curves', fontsize=14)  
plt.legend(fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.show()
