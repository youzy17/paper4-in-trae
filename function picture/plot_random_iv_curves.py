import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import random
from scipy.interpolate import make_interp_spline

# --- Style Configuration ---
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
matplotlib.rcParams['font.weight'] = 'bold'
matplotlib.rcParams['axes.labelweight'] = 'bold'
matplotlib.rcParams['axes.titleweight'] = 'bold'
matplotlib.rcParams['axes.linewidth'] = 2
matplotlib.rcParams['xtick.major.width'] = 2
matplotlib.rcParams['ytick.major.width'] = 2
matplotlib.rcParams['xtick.major.size'] = 6
matplotlib.rcParams['ytick.major.size'] = 6
matplotlib.rcParams['xtick.direction'] = 'in'
matplotlib.rcParams['ytick.direction'] = 'in'
matplotlib.rcParams['xtick.top'] = True
matplotlib.rcParams['ytick.right'] = True

# Parameters
FILE_PATH = 'aligned_iv_currents.xlsx'
NUM_CURVES = 6  # Number of curves to plot on the same graph
VOLTAGE_MAX = 4.0
NUM_POINTS = 1000

# Load Data
try:
    df = pd.read_excel(FILE_PATH)
    # Filter for data columns
    data_cols = [c for c in df.columns if 'IV_' in c]
    if not data_cols:
        data_cols = df.columns.tolist()
except Exception as e:
    print(f"Error reading file: {e}")
    exit()

# Select Random Curves
# selected_cols = random.sample(data_cols, NUM_CURVES)

# Strategy to select distinct curves (non-overlapping):
# 1. Calculate a "feature" for each curve (e.g., sum of log currents, or max current)
# 2. Sort the curves by this feature.
# 3. Select curves at equal intervals from the sorted list.

curve_features = []
for col in data_cols:
    data = df[col].values
    # Use sum of log currents as feature (avoids bias from single high-current points)
    # Adding a small epsilon to avoid log(0)
    log_sum = np.sum(np.log10(data + 1e-20))
    curve_features.append((log_sum, col))

# Sort by feature
curve_features.sort(key=lambda x: x[0])

# Select indices evenly spaced
total_available = len(curve_features)
indices = np.linspace(0, total_available - 1, NUM_CURVES, dtype=int)
selected_cols = [curve_features[i][1] for i in indices]

# Generate Voltage Axis
V = np.linspace(0, VOLTAGE_MAX, NUM_POINTS)

# Setup Plot (Single Plot)
plt.figure(figsize=(5, 4))
ax = plt.gca()

# Color cycle or colormap
colors = plt.cm.viridis(np.linspace(0, 1, NUM_CURVES))

for i, col_name in enumerate(selected_cols):
    current_data = df[col_name].values
    
    # Plotting each curve
    # Using different colors for distinction
    # Scatter plot as requested ("改为散点图")
    # Downsample to make markers visible and not too crowded
    sample_rate = 30
    ax.plot(V[::sample_rate], current_data[::sample_rate], 
            marker='o', linestyle='None', 
            markerfacecolor='none', markeredgecolor=colors[i], markeredgewidth=2, 
            markersize=8, label=col_name)
    
# Axis Scales
ax.set_yscale('log')

# Limits
ax.set_xlim(0, 4)
ax.set_ylim(1e-15, 1e-1)

# Labels
ax.set_xlabel('Voltage (V)', fontsize=16, fontweight='bold')
ax.set_ylabel('Current (A)', fontsize=16, fontweight='bold')


# Tick Label formatting
ax.tick_params(axis='both', which='major', labelsize=14)


plt.tight_layout()
save_path = 'random_iv_curves_single_plot.png'
plt.savefig(save_path, dpi=300)
print(f"Plot saved to {save_path}")
# plt.show() # Comment out to continue execution

# --- Second Plot: Smooth Curves ---
plt.figure(figsize=(5, 4))
ax2 = plt.gca()

for i, col_name in enumerate(selected_cols):
    current_data = df[col_name].values
    
    # Use the same sampled points as the scatter plot
    # "不要用原始数据的散点来绘图，用挑选过的散点来绘图"
    # This implies interpolation based on the sampled points.
    
    # 1. Get sampled points
    x_sampled = V[::sample_rate]
    y_sampled = current_data[::sample_rate]
    
    # 2. Perform Spline Interpolation
    # We interpolate in Log space because IV curves are exponential (linear in Log-Linear plot)
    # This prevents oscillation artifacts that happen when interpolating exponential data directly
    log_y_sampled = np.log10(y_sampled + 1e-30) # Add epsilon to avoid log(0)
    
    # Create spline (k=3 for cubic smoothing)
    try:
        spl = make_interp_spline(x_sampled, log_y_sampled, k=3)
        
        # Generate smooth x axis
        x_smooth = np.linspace(x_sampled.min(), x_sampled.max(), 500)
        log_y_smooth = spl(x_smooth)
        
        # Convert back to linear current
        y_smooth = 10**log_y_smooth
        
        # Plotting smooth interpolated curve
        ax2.plot(x_smooth, y_smooth, linewidth=2.5, label=col_name, color=colors[i])
        
    except Exception as e:
        print(f"Interpolation failed for {col_name}: {e}. Falling back to linear connection.")
        ax2.plot(x_sampled, y_sampled, linewidth=2.5, label=col_name, color=colors[i])

# Axis Scales
ax2.set_yscale('log')

# Limits
ax2.set_xlim(0, 4)
ax2.set_ylim(1e-15, 1e-1)

# Labels
ax2.set_xlabel('Voltage (V)', fontsize=16, fontweight='bold')
ax2.set_ylabel('Current (A)', fontsize=16, fontweight='bold')



# Tick Label formatting
ax2.tick_params(axis='both', which='major', labelsize=14)



plt.tight_layout()
save_path_smooth = 'random_iv_curves_smooth.png'
plt.savefig(save_path_smooth, dpi=300)
print(f"Smooth plot saved to {save_path_smooth}")

plt.show()
