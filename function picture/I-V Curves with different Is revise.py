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

def Rs_of_I(I, Rs0=5.0, k=1e5):
    return Rs0 + k * I**0.5  # 平滑增长

def Is_of_V(V, Is0=1e-12, alpha=1.2):
    return Is0 * np.exp(alpha * V)  # 随正向电压上升

def schottky_IV_current_dep_Rs_Is(V_arr, Is0=1e-12, n=1.05, T=300, Rs0=5.0, k=1e5, alpha=1.2, max_iter=60, tol=1e-12):
    q = 1.602176634e-19
    kB = 1.380649e-23
    I_arr = np.zeros_like(V_arr, dtype=float)
    I_prev = 0.0

    for idx, V in enumerate(V_arr):
        I_guess = max(I_prev, 0.0)
        Is = Is_of_V(V, Is0=Is0, alpha=alpha)

        for it in range(max_iter):
            Rs_eff = Rs_of_I(I_guess, Rs0=Rs0, k=k)
            expo_arg = q * (V - I_guess * Rs_eff) / (n * kB * T)
            expv = safe_exp(expo_arg)
            f = I_guess - Is * (expv - 1.0)

            dRs_dI = 0.5 * k * I_guess**(-0.5) if I_guess > 0 else 0.0
            deriv_exp_arg_dI = - (q / (n * kB * T)) * (Rs_eff + I_guess * dRs_dI)
            df_dI = 1.0 - Is * expv * deriv_exp_arg_dI

            if abs(df_dI) < 1e-30:
                df_dI = np.sign(df_dI) * 1e-30 + 1e-30

            I_new = I_guess - f / df_dI
            I_new = max(I_new, -Is)
            if abs(I_new - I_guess) < tol:
                I_guess = I_new
                break
            I_guess = I_new

        I_arr[idx] = I_guess
        I_prev = I_guess

    return I_arr

if __name__ == "__main__":
    V = np.linspace(-0.6, 1.6, 800)

    # 以 Is 随阳极直径变化为例，生成一族曲线
    Is_list = [1e-12, 3e-12, 1e-11, 3e-11, 1e-10, 3e-10]  # 代表不同阳极直径/面积
    colors = ['k','r','b','g','m','orange']

    plt.figure(figsize=(7,6))
    for Is, c in zip(Is_list, colors):
        I = schottky_IV_current_dep_Rs_Is(V, Is0=Is, n=1.05, T=300, Rs0=5.0, k=5e6)
        # 为便于比较，使用对数对称坐标绘制（显示反向电流）
        plt.plot(V, I, color=c, label=f'Is={Is:.0e}')

    plt.yscale('symlog', linthresh=1e-12)
    plt.ylim(-1e-8, 1e-1)
    plt.xlim(-0.6, 1.6)
    plt.xlabel('V (V)')
    plt.ylabel('I (A)')
    plt.title('SBD I-V (different Is)')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.legend()
    plt.show()
