import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 稳定的指数截断（防溢出）
# -----------------------------
def safe_exp(x, clip_min=-100, clip_max=60):
    # 限幅后计算指数，避免数值溢出
    x_clip = np.clip(x, clip_min, clip_max)
    return np.exp(x_clip)

# -----------------------------
# 电流相关串联电阻 Rs(I) 模型
# Rs = Rs0 * (1 + k * I)  或者 Rs = Rs0 + k*I （后者更线性）
# 这里采用 Rs = Rs0 + k * I
# -----------------------------
def Rs_of_I(I, Rs0=5.0, k=1e6):
    # 注意 I 单位为 A，k 取值需要按量级调整（例: k ~ 1e6 * Ω/A 会快速增长）
    return Rs0 + k * I

# -----------------------------
# 改进的肖特基 I-V（含电流相关 Rs），用逐点牛顿迭代求解隐式方程
# I = Is * (exp(q*(V - I*Rs(I)) / (n*kT)) - 1)
# -----------------------------
def schottky_IV_current_dep_Rs(V_arr, Is=1e-12, n=1.05, T=300, Rs0=5.0, k=1e6, max_iter=60, tol=1e-12):
    """
    V_arr: 电压数组
    Is: 反向饱和电流
    n: 理想因子
    T: 温度 (K)
    Rs0: 基本串联电阻 (ohm)
    k: Rs 与 I 的线性系数 (ohm / A)
    返回 I_arr（A）
    """
    q = 1.602176634e-19
    kB = 1.380649e-23

    I_arr = np.zeros_like(V_arr, dtype=float)
    I_prev = 0.0  # 初值用上一点的解以保证连续性
    for idx, V in enumerate(V_arr):
        # 初猜值使用前一点或简单近似
        I_guess = max(I_prev, 0.0)  # 对于前向区优先非负初值

        # 牛顿法求解 f(I) = I - Is*(exp(q*(V - I*Rs(I))/(n kT)) - 1) = 0
        for it in range(max_iter):
            Rs_eff = Rs_of_I(I_guess, Rs0=Rs0, k=k)
            expo_arg = q * (V - I_guess * Rs_eff) / (n * kB * T)
            # 数值安全的指数
            expv = safe_exp(expo_arg, clip_min=-100, clip_max=60)
            f = I_guess - Is * (expv - 1.0)

            # 求导 df/dI
            # d/dI [Is * exp(q*(V - I*Rs(I))/(n kT))] =
            # Is * exp(...) * d(...)/dI
            # d(...)/dI = q/(n kT) * (-Rs(I) - I * dRs/dI)
            # 若 Rs = Rs0 + k * I, 则 dRs/dI = k
            dRs_dI = k
            deriv_exp_arg_dI = - (q / (n * kB * T)) * (Rs_eff + I_guess * dRs_dI)
            df_dI = 1.0 - Is * expv * deriv_exp_arg_dI

            # 防止导数为 0
            if abs(df_dI) < 1e-30:
                df_dI = np.sign(df_dI) * 1e-30 + 1e-30

            # 牛顿步
            I_new = I_guess - f / df_dI

            # 限制步长，避免跳动
            step = I_new - I_guess
            max_step = max(1e-6, abs(I_guess) * 0.5 + 1e-9)  # 限制相对步长
            if abs(step) > max_step:
                I_new = I_guess + np.sign(step) * max_step

            # 保证物理下界（不能小于 -Is）
            I_new = max(I_new, -Is)

            if abs(I_new - I_guess) < tol:
                I_guess = I_new
                break
            I_guess = I_new

        # 如果迭代未收敛，也使用最新值（仍比fsolve更稳定）
        I_arr[idx] = I_guess
        I_prev = I_guess

    return I_arr

# -----------------------------
# 绘图示例：不同阳极尺寸/Is对应的I-V族
# -----------------------------
if __name__ == "__main__":
    V = np.linspace(-0.6, 1.6, 800)

    # 以 Is 随阳极直径变化为例，生成一族曲线
    Is_list = [1e-12, 3e-12, 1e-11, 3e-11, 1e-10, 3e-10]  # 代表不同阳极直径/面积
    Rs0_list = [100000.0, 50000.0, 20000.0, 10000.0, 3000.0, 500.0]  # 不同 Rs0 对应不同电流相关电阻
    colors = ['k','r','b','g','m','orange']

    plt.figure(figsize=(7,6))
    for Is, Rs0, c in zip(Is_list, Rs0_list, colors):
        I = schottky_IV_current_dep_Rs(V, Is=Is, n=1.05, T=300, Rs0=Rs0, k=5e6)
        # 为便于比较，使用对数对称坐标绘制（显示反向电流）
        plt.plot(V, I, color=c, label=f'Is={Is:.0e}')

   # plt.yscale('symlog', linthresh=1e-12)
   # plt.ylim(-1e-8, 1e-1)
    plt.xlim(-0.6, 1.6)
    plt.xlabel('V (V)')
    plt.ylabel('I (A)')
    plt.title('SBD I-V (different Is)')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.legend()
    plt.show()
