import numpy as np
import matplotlib.pyplot as plt

# 设置参数
# Constants

q = 1.602e-19    # Elementary charge (C)
k = 1.381e-23    # Boltzmann constant (J/K)
T = 300          # Temperature (K)
n = 1.0         # Ideality factor
Is = 1e-12        # Saturation current (A)
Rs = 5           # Series resistance (Ohms) - Set to a visible value
Vt = k * T / q

# Generate Current values (I)
# To ensure the curve covers V=-2V, we use a hybrid approach.
# In reverse bias, V is explicit and stable, so we define V and calculate I.
# In forward bias, Real Diode I is implicit, so we define I and calculate V.

# 1. Reverse Bias (V from -2 to 0)
V_reverse = np.linspace(-2, 0, 1000)
I_reverse = Is * (np.exp(V_reverse / (n * Vt)) - 1)
# For Real Diode in reverse bias: V_real = V_ideal + I*Rs
V_real_reverse = V_reverse + I_reverse * Rs
V_ideal_reverse = V_reverse

# 2. Forward Bias (Positive Current)
# Ideally V=2V gives huge current.
# Real V=2V with Rs=5 means I approx 2/5 = 0.4A.
# So we generate I up to 0.5A to cover V=2V for the real case.
I_forward = np.linspace(0, 0.5, 2000)
# We calculate V from I
V_ideal_forward = n * Vt * np.log(I_forward / Is + 1)
V_real_forward = V_ideal_forward + I_forward * Rs

# Combine
I = np.concatenate((I_reverse, I_forward))
V_ideal = np.concatenate((V_ideal_reverse, V_ideal_forward))
V_real = np.concatenate((V_real_reverse, V_real_forward))

# Calculate ReLU
# ReLU definition: I = max(0, V/R)
# We choose R = Rs to match the slope at high voltages for comparison
# We generate a V array for plotting ReLU
V_relu = np.linspace(-2, 2, 1000)
I_relu = np.maximum(0, V_relu / Rs)

# --- Generate Separate Full-Range Data for Ideal Diode ---
# The previous Ideal curve was limited by the current range of the Real diode (approx 0.5A).
# Ideally, at V=2V, the current is huge. To show the Ideal curve extending to the top border,
# we generate data based on Voltage directly.
V_full = np.linspace(-2, 2, 2000)
I_ideal_full = Is * (np.exp(V_full / (n * Vt)) - 1)
G_ideal_full = (I_ideal_full + Is) / (n * Vt)

# Calculate Derivatives (Conductance G = dI/dV)

# 1. Ideal Derivative
# dI/dV = (I + Is) / (n * Vt)
G_ideal = (I + Is) / (n * Vt)

# 2. Real Derivative
# dV/dI = n*Vt/(I+Is) + Rs
# dI/dV = 1 / (dV/dI)
dV_dI = (n * Vt) / (I + Is) + Rs
G_real = 1 / dV_dI

# 3. ReLU Derivative
# G = 1/Rs for V > 0, else 0
G_relu = np.where(V_relu > 0, 1/Rs, 0)

# Plotting
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

# --- Subplot 1: Linear Scale ---
# Ideal Curve
# mask_ideal = (V_ideal >= -2) & (V_ideal <= 2)
# Use full range data for Ideal curve
ax1.plot(V_full, I_ideal_full, label='Ideal IV', color='blue', linestyle='--', linewidth=2)

# Real Curve
mask_real = (V_real >= -2) & (V_real <= 2)
ax1.plot(V_real[mask_real], I[mask_real], label='Real IV', color='red', linewidth=2)

# ReLU Curve
ax1.plot(V_relu, I_relu, label=f'ReLU', color='black', linestyle='-.', linewidth=2)


# Add (a) label
ax1.text(-0.05, 1.05, '(a)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

ax1.set_xlabel('Input', fontsize=12, fontweight='bold')
ax1.set_ylabel('Output', fontsize=12, fontweight='bold')
ax1.legend(fontsize=12, loc='upper left')
ax1.set_xlim(-2, 2)
ax1.set_ylim(-0.05, 0.5)
y_ticks = np.arange(0, 0.5, 0.1)  # 从-0.05到0.5，步长0.1
ax1.set_yticks(y_ticks)
 # 每两个刻度显示一个标签
y_labels = [f'{tick:.2f}' if j % 2 == 0 else '' for j, tick in enumerate(y_ticks)]
ax1.set_yticklabels(y_labels)
# 设置刻度线在框内
ax1.tick_params(axis='both', direction='in', length=5)
for spine in ax1.spines.values():
    spine.set_linewidth(2)
x_ticks = np.arange(-2, 2.1, 0.5)  # 从-2到2，步长0.5
ax1.set_xticks(x_ticks)
 # 每两个刻度显示一个标签
x_labels = [f'{tick:.1f}' if j % 2 == 0 else '' for j, tick in enumerate(x_ticks)]
ax1.set_xticklabels(x_labels)

# --- Subplot 2: SymLog Scale ---
# Use SymLog scale to make the small Is visible alongside large forward currents
ax2.set_yscale('symlog', linthresh=1e-10)

# Ideal Curve
ax2.plot(V_full, I_ideal_full, label='Ideal IV', color='blue', linestyle='--', linewidth=2)

# Real Curve
ax2.plot(V_real[mask_real], I[mask_real], label='Real IV', color='red', linewidth=2)

# ReLU Curve
ax2.plot(V_relu, I_relu, label=f'ReLU', color='black', linestyle='-.', linewidth=2)




# Add (b) label
ax2.text(-0.05, 1.05, '(b)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# Labels and Title
ax2.set_xlabel('Input', fontsize=12, fontweight='bold')
ax2.set_ylabel('Output', fontsize=12, labelpad=10, fontweight='bold')
ax2.legend(fontsize=12, loc='upper left')


ax2.set_xlim(-2, 2)
ax2.set_ylim(-1e-10, 1)
x_ticks = np.arange(-2, 2.1, 0.5)  # 从-2到2，步长0.5
ax2.set_xticks(x_ticks)
 # 每两个刻度显示一个标签
x_labels = [f'{tick:.1f}' if j % 2 == 0 else '' for j, tick in enumerate(x_ticks)]
ax2.set_xticklabels(x_labels)
# 正对数区域刻度
log_ticks = [0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
ax2.set_yticks(log_ticks)

# 设置刻度标签格式
def format_positive_log(tick):
    if tick == 0:
        return '0'
    else: 
        exp = int(np.log10(tick))
        return f'$10^{{{exp}}}$'


# 每两个刻度显示一个标签
tick_labels = []
for i, tick in enumerate(log_ticks):
    if i % 2 == 0:  # 只显示偶数索引的标签
        tick_labels.append(format_positive_log(tick))
    else:
        tick_labels.append('')

ax2.set_yticklabels(tick_labels)

# 刻度线在框内
ax2.tick_params(axis='both', direction='in', which='major', length=6)
ax2.tick_params(axis='both', direction='in', which='minor', length=3)
for spine in ax2.spines.values():
    spine.set_linewidth(2)



ax3.text(-0.05, 1.05, '(c)', transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# --- Subplot 3: Derivative (Conductance) Comparison ---
# Use SymLog to show the huge difference between Ideal (exponential) and Real (saturation) conductance
ax3.set_yscale('symlog', linthresh=1e-10)

# Ideal Curve
ax3.plot(V_full, G_ideal_full, label='Ideal I-V', color='blue', linestyle='--', linewidth=2)

# Real Curve
ax3.plot(V_real[mask_real], G_real[mask_real], label='Real I-V', color='red', linewidth=2)

# ReLU Curve
ax3.plot(V_relu, G_relu, label='ReLU', color='black', linestyle='-.', linewidth=2)


# Labels and Title
ax3.set_xlabel('Input', fontsize=12, fontweight='bold')        
ax3.set_ylabel('Derivative', fontsize=12, fontweight='bold')
ax3.legend(fontsize=12, loc='upper left')

# Adjust axes
ax3.set_xlim(-2, 2)
ax3.set_ylim(-1e-10, 50)
x_ticks = np.arange(-2, 2.1, 0.5)  # 从-2到2，步长0.5
ax3.set_xticks(x_ticks)
 # 每两个刻度显示一个标签
x_labels = [f'{tick:.1f}' if j % 2 == 0 else '' for j, tick in enumerate(x_ticks)]
ax3.set_xticklabels(x_labels)
# 正对数区域刻度
log_ticks = [0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
ax3.set_yticks(log_ticks)

# 设置刻度标签格式
def format_positive_log(tick):
    if tick == 0:
        return '0'
    else: 
        exp = int(np.log10(tick))
        return f'$10^{{{exp}}}$'


# 每两个刻度显示一个标签
tick_labels = []
for i, tick in enumerate(log_ticks):
    if i % 2 == 0:  # 只显示偶数索引的标签
        tick_labels.append(format_positive_log(tick))
    else:
        tick_labels.append('')

ax3.set_yticklabels(tick_labels)

# 刻度线在框内
ax3.tick_params(axis='both', direction='in', which='major', length=6)
ax3.tick_params(axis='both', direction='in', which='minor', length=3)
for spine in ax3.spines.values():
    spine.set_linewidth(2)

plt.tight_layout()

# Save the figure
save_path = 'iv_curve_comparison.png'
plt.savefig(save_path, dpi=300)
print(f"Plot saved to {save_path}")

# Show the plot
plt.show()
