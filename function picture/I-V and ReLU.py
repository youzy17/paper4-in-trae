import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# 设置中文字体和负号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 物理常数定义
# ===============================
q = 1.602176634e-19      # 电子电荷 (C)
k_B = 1.380649e-23       # 玻尔兹曼常数 (J/K)
T = 300.0                 # 温度 (K)

# ===============================
# 从图片中获取的参数
# ===============================
I_s = 4.6e-5              # 饱和电流 (A)
n = 0.5                   # 理想因子
R_s0 = 0.071              # 串联电阻 (Ω)
k = 0.0001                # 非线性电阻系数

# ===============================
# 定义半导体I-V方程
# ===============================
def iv_equation(I, V):
    """
    计算半导体I-V方程：
    I = I_s [exp(q(V - I(R_s0 + kI)) / (n k_B T)) - 1]
    
    参数:
    I: 电流 (A)
    V: 电压 (V)
    
    返回:
    方程残差: f(I) = I - I_s * [exp(...) - 1]
    """
    # 计算指数部分的参数
    exponent = q * (V - I * (R_s0 + k * I)) / (n * k_B * T)
    
    # 限制指数值范围，防止数值溢出
    exponent = np.clip(exponent, -50, 50)
    
    # 计算方程
    f = I - I_s * (np.exp(exponent) - 1.0)
    
    return f

def solve_iv_voltage_range(V_values):
    """
    求解I-V曲线，返回对应的电流值
    
    参数:
    V_values: 电压值数组 (V)
    
    返回:
    I_values: 电流值数组 (A)
    """
    I_values = np.zeros_like(V_values)
    
    for i, V in enumerate(V_values):
        # 使用数值方法求解隐式方程
        # 提供不同的初始猜测以提高收敛性
        initial_guesses = [
            I_s * (np.exp(q * V / (n * k_B * T)) - 1.0),  # 无串联电阻的近似
            V / (R_s0 + 1e-8),                           # 欧姆定律近似
            I_s * 10.0,                                   # 大电流猜测
            -I_s * 0.9                                    # 小反向电流猜测
        ]
        
        solution_found = False
        for guess in initial_guesses:
            try:
                I_solution = fsolve(iv_equation, guess, args=(V,), full_output=True)
                
                if I_solution[2] == 1:  # 收敛成功
                    I_values[i] = I_solution[0][0]
                    solution_found = True
                    break
            except:
                continue
        
        # 如果fsolve失败，使用迭代法
        if not solution_found:
            I_prev = initial_guesses[0]
            for _ in range(50):  # 最大迭代次数
                f = iv_equation(I_prev, V)
                f_prime = 1.0 - I_s * np.exp(q * (V - I_prev * (R_s0 + k * I_prev)) / (n * k_B * T)) * \
                         (-q * (R_s0 + 2 * k * I_prev) / (n * k_B * T))
                
                if np.abs(f_prime) < 1e-12:
                    f_prime = 1e-12 if f_prime >= 0 else -1e-12
                
                I_next = I_prev - f / f_prime
                
                if np.abs(I_next - I_prev) < 1e-8:  # 收敛条件
                    I_values[i] = I_next
                    break
                
                I_prev = I_next
            else:
                I_values[i] = I_prev
    
    return I_values

# ===============================
# 定义ReLU函数
# ===============================
def relu(x):
    """标准的ReLU激活函数"""
    return np.maximum(0, x)

# ===============================
# 简化I-V方程求解（用于绘图）
# ===============================
def simplified_iv_solution(V):
    """
    简化的I-V求解，用于快速绘图
    """
    # 计算热电压
    V_T = n * k_B * T / q  # 热电压 (V)
    
    # 对正向和反向偏置分别处理
    I = np.zeros_like(V)
    
    # 反向偏置 (V <= 0)
    mask_reverse = V <= 0
    if np.any(mask_reverse):
        V_rev = V[mask_reverse]
        # 简化的反向电流
        I_rev = -I_s * (1.0 - np.exp(V_rev / (V_T + 1e-8)))
        I[mask_reverse] = I_rev
    
    # 正向偏置 (V > 0)
    mask_forward = V > 0
    if np.any(mask_forward):
        V_fwd = V[mask_forward]
        
        # 使用迭代法求解正向电流
        for i, V_val in enumerate(V_fwd):
            # 初始猜测
            I_guess = V_val / (R_s0 + 1e-8)
            
            # 牛顿迭代
            for _ in range(20):
                exponent = q * (V_val - I_guess * (R_s0 + k * I_guess)) / (n * k_B * T)
                exponent = np.clip(exponent, -50, 50)
                
                f = I_guess - I_s * (np.exp(exponent) - 1.0)
                f_prime = 1.0 - I_s * np.exp(exponent) * \
                         (-q * (R_s0 + 2 * k * I_guess) / (n * k_B * T))
                
                if np.abs(f_prime) < 1e-12:
                    break
                
                delta = f / f_prime
                I_guess = I_guess - delta
                
                if np.abs(delta) < 1e-8:
                    break
            
            I_fwd_idx = np.where(mask_forward)[0][i]
            I[I_fwd_idx] = I_guess
    
    return I

# ===============================
# 生成数据
# ===============================
# 电压范围
V_min, V_max = -0.2, 1  # 适当的电压范围
V_values = np.linspace(V_min, V_max, 1000)

# 计算I-V曲线电流
print("计算半导体I-V曲线...")
I_iv_values = simplified_iv_solution(V_values)

# 计算ReLU曲线（需要缩放以进行对比）
# 找到I-V在正向区间的最大斜率，用于缩放ReLU
forward_mask = V_values > 0
if np.any(forward_mask):
    V_forward = V_values[forward_mask]
    I_forward = I_iv_values[forward_mask]
    
    # 计算I-V在V=0.1V附近的斜率
    idx_near_0_1 = np.argmin(np.abs(V_forward - 0.1))
    if idx_near_0_1 > 0:
        V1, V2 = V_forward[idx_near_0_1-1], V_forward[idx_near_0_1]
        I1, I2 = I_forward[idx_near_0_1-1], I_forward[idx_near_0_1]
        slope_iv = (I2 - I1) / (V2 - V1)
    else:
        slope_iv = 1.0
else:
    slope_iv = 1.0

# 缩放ReLU以匹配I-V的斜率
# relu_scaling = slope_iv
relu_scaling = 1
I_relu_values = relu(V_values) * relu_scaling

# ===============================
# 绘制图形
# ===============================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. 主图：I-V曲线与ReLU对比
ax1 = axes[0, 0]
ax1.plot(V_values, I_iv_values, 'b-', linewidth=3, label=f'I-V curve')
ax1.plot(V_values, I_relu_values, 'r--', linewidth=3, label='ReLU ')

ax1.set_xlabel('Input X', fontsize=12)
ax1.set_ylabel('Output Y', fontsize=12)
ax1.set_title('Comparison of I-V curves and ReLU activation function', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(loc='best', fontsize=10)
ax1.set_xlim([V_min, V_max])
ax1.set_ylim([min(I_iv_values.min(), I_relu_values.min())-0.1, 
              max(I_iv_values.max(), I_relu_values.max())*1.1])

# 2. 子图1：正向区域放大
ax2 = axes[0, 1]
V_positive = V_values[V_values >= 0]
I_iv_positive = I_iv_values[V_values >= 0]
I_relu_positive = I_relu_values[V_values >= 0]

ax2.plot(V_positive, I_iv_positive, 'b-', linewidth=2, label='I-V curve')
ax2.plot(V_positive, I_relu_positive, 'r--', linewidth=2, label='ReLU')

ax2.set_xlabel('Input X', fontsize=12)
ax2.set_ylabel('Output Y', fontsize=12)
ax2.set_title('Forward bias region (X ≥ 0)', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(loc='upper left', fontsize=10)
ax2.set_xlim([0, 0.2])  # 放大到0-0.2V范围
ax2.set_ylim([-0.1, 1.2]) 

# 3. 子图2：反向区域放大
ax3 = axes[1, 0]
V_negative = V_values[V_values <= 0]
I_iv_negative = I_iv_values[V_values <= 0]
I_relu_negative = I_relu_values[V_values <= 0]

ax3.plot(V_negative, I_iv_negative, 'b-', linewidth=2, label='I-V curve')
ax3.plot(V_negative, I_relu_negative, 'r--', linewidth=2, label='ReLU')

ax3.set_xlabel('Input X', fontsize=12)
ax3.set_ylabel('Output Y', fontsize=12)
ax3.set_title('Reverse bias region (X ≤ 0)', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.legend(loc='lower left', fontsize=10)
ax3.set_xlim([-0.2, 0])  # 放大到-0.2-0V范围

# 4. 子图3：对数坐标下的对比
ax4 = axes[1, 1]
# 只绘制正向区域的对数图
V_pos_log = V_values[V_values > 0.01]  # 避免log(0)
I_iv_pos_log = I_iv_values[V_values > 0.01]

ax4.semilogy(V_pos_log, np.abs(I_iv_pos_log), 'b-', linewidth=2, label='I-V curve')
ax4.semilogy(V_pos_log, np.abs(relu(V_pos_log) * relu_scaling), 'r--', linewidth=2, label='ReLU')

ax4.set_xlabel('Input X', fontsize=12)
ax4.set_ylabel('Output Y', fontsize=12)
ax4.set_title('Forward bias region (X > 0)', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3, linestyle='--', which='both')
ax4.legend(loc='upper left', fontsize=10)
ax4.set_xlim([0, V_max])



plt.tight_layout()
plt.show()

# ===============================
# 打印关键参数信息
# ===============================
print("=" * 70)
print("半导体I-V方程参数（来自图片）:")
print("=" * 70)
print(f"饱和电流 I_s = {I_s:.2e} A")
print(f"理想因子 n = {n}")
print(f"串联电阻 R_s0 = {R_s0} Ω")
print(f"非线性系数 k = {k}")
print(f"电子电荷 q = {q:.2e} C")
print(f"玻尔兹曼常数 k_B = {k_B:.2e} J/K")
print(f"温度 T = {T} K")
print()

# 计算一些关键点
print("关键点分析:")
print("-" * 40)
# 计算热电压
V_T = n * k_B * T / q
print(f"热电压 V_T = n k_B T / q = {V_T:.4f} V")

# 计算在V=0处的斜率
V_small = 1e-6
I_small = simplified_iv_solution(np.array([V_small]))[0]
slope_at_0 = I_small / V_small
print(f"在V=0处的近似斜率: {slope_at_0:.4f} A/V")

# 计算在V=0.1V处的电流
V_test = 0.1
I_test = simplified_iv_solution(np.array([V_test]))[0]
print(f"在V={V_test}V处的电流: {I_test:.6f} A")

# 比较与ReLU的差异
print(f"ReLU缩放因子: {relu_scaling:.4f}")
print(f"最大电流差异: {np.max(np.abs(I_iv_values - I_relu_values)):.6f} A")
print("=" * 70)