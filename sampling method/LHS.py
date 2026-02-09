import numpy as np
import pyDOE2 as doe
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec
import seaborn as sns

# ==========================================
# Helper Functions
# ==========================================

def generate_lhs_samples(n_samples, bounds, sampling_types=None):
    """
    Generate LHS samples with flexible scaling (Linear or Log).
    
    Args:
        n_samples (int): Number of samples.
        bounds (dict): Dictionary of {param_name: [min, max]}.
        sampling_types (dict): Dictionary of {param_name: 'linear' or 'log'}. 
                               Default is 'linear' for all.
    """
    if sampling_types is None:
        sampling_types = {}
        
    n_params = len(bounds)
    lhs_raw = doe.lhs(n=n_params, samples=n_samples, criterion='maximin')
    scaled_data = np.zeros_like(lhs_raw)
    
    for i, (param, (min_v, max_v)) in enumerate(bounds.items()):
        sType = sampling_types.get(param, 'linear')
        
        if sType == 'linear':
            # Eq. 1: Linear Scaling
            scaled_data[:, i] = min_v + lhs_raw[:, i] * (max_v - min_v)
            
        elif sType == 'log':
            # Eq. 2: Log Scaling (Two-step scaling)
            # S(x) = log10(x)
            # x = 10^(r * (log(max) - log(min)) + log(min))
            log_min = np.log10(min_v)
            log_max = np.log10(max_v)
            scaled_data[:, i] = 10**(log_min + lhs_raw[:, i] * (log_max - log_min))
            
    return pd.DataFrame(scaled_data, columns=bounds.keys())

def plot_pair_grid(fig, gs_row, df, v1, v2, label_v1, label_v2, title_prefix, color_kde='#f0a0a0'):
    """
    Helper to draw a 2x2 pair plot block (Linear & Log scales)
    """
    # Create 4 subplots for the block (2x2)
    # But wait, the original layout was 1 row of 4 cols (Linear Block | Log Block)
    # We will replicate that layout.
    pass

# ==========================================
# Main Task: Compare Original vs Modified LHS
# ==========================================

# Define Parameters
# Epi concentration: Large range (simulating orders of magnitude) -> Candidate for Log Sampling
# Epi thickness: Small range -> Linear Sampling
bounds = {
    'Epi concentration': [2, 20], # 10^17 cm^-3
    'Epi thickness': [0.1, 0.3]   # um
}

# Config 1: Original LHS (All Linear)
types_original = {
    'Epi concentration': 'linear',
    'Epi thickness': 'linear'
}

# Config 2: Modified LHS (Log for Concentration, Linear for Thickness)
types_modified = {
    'Epi concentration': 'log',
    'Epi thickness': 'linear'
}

# Generate Samples
n_samples = 500

df_orig = generate_lhs_samples(n_samples, bounds, types_original)
df_mod = generate_lhs_samples(n_samples, bounds, types_modified)

# Prepare Log Data for Visualization
def make_log_df(df):
    df_log = df.copy()
    df_log['Epi concentration'] = np.log10(df_log['Epi concentration'])
    # df_log['Epi thickness'] = np.log10(df_log['Epi thickness'])
    return df_log

df_orig_log = make_log_df(df_orig)
df_mod_log = make_log_df(df_mod)

# ==========================================
# Plotting
# ==========================================
# Layout: 2 Rows (Original, Modified) x 2 Blocks (Linear Scale, Log Scale)
# Each Block has 4 subplots (2x2 pair plot)
# Total grid: 4 rows x 4 cols? No, let's keep it simple.
# 2 Rows. Each row has the "Linear View" and "Log View" side-by-side.

fig = plt.figure(figsize=(14, 12))
# Outer Grid: 2 Rows (Methods)
gs_outer = plt.GridSpec(2, 1, hspace=0.3)

def draw_method_row(row_idx, method_name, df_lin, df_log, v1, v2, lbl1, lbl2):
    # Inner Grid: 1 Row x 2 Columns (Linear Scale | Log Scale)
    gs_inner = matplotlib.gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[row_idx], wspace=0.2)
    
    # Left Block: Linear Scale Visualization
    # Within this block: 2x2 pair plot
    gs_lin = matplotlib.gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_inner[0], wspace=0.05, hspace=0.05)
    
    # Right Block: Log Scale Visualization
    gs_log = matplotlib.gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_inner[1], wspace=0.05, hspace=0.05)
    
    # Helper to draw 2x2
    def draw_2x2(gs, data, x_col, y_col, x_lbl, y_lbl, title, color_fill='#a0c0f0', color_point='#4060e0', color_edge='#4060e0'):
        ax00 = fig.add_subplot(gs[0, 0])
        ax01 = fig.add_subplot(gs[0, 1])
        ax10 = fig.add_subplot(gs[1, 0])
        ax11 = fig.add_subplot(gs[1, 1])
        
        # 0,0: Dist Y
        sns.kdeplot(data=data, x=y_col, ax=ax00, fill=True, color=color_fill, edgecolor=color_edge, bw_adjust=0.6)
        ax00.set_ylabel(y_lbl)
        ax00.set_xlabel('')
        ax00.set_xticklabels([])
        ax00.set_title(title, fontsize=10)
        
        # 0,1: Scatter Y vs X (Empty/Contour?) - Standard PairPlot puts Y on Y-axis.
        # Top-Right is typically Y vs X.
        try:
            sns.kdeplot(data=data, x=x_col, y=y_col, ax=ax01, color='grey', levels=4, linewidths=1, bw_adjust=1.17)
        except: pass
        ax01.scatter(data[x_col], data[y_col], c=color_point, s=20, alpha=0.7, edgecolors='white', linewidth=1)
        # ax01.set_axis_off()
        ax01.tick_params(axis='both', which='both', length=0, labelbottom=False, labelleft=False)
        ax01.set_xlabel('')
        ax01.set_ylabel('')
        
        # 1,0: Scatter X vs Y? No, usually symmetric.
        # Let's follow the previous layout:
        # Row 1 (Bottom): X distribution on diagonal (1,1). Scatter Y vs X on (1,0).
        try:
            sns.kdeplot(data=data, x=x_col, y=y_col, ax=ax10, color='grey', levels=4, linewidths=1, bw_adjust=1.17)
        except: pass
        ax10.scatter(data[x_col], data[y_col], c=color_point, s=20, alpha=0.7, edgecolors='white', linewidth=1)
        ax10.set_xlabel(x_lbl)
        ax10.set_ylabel(y_lbl)
        
        # 1,1: Dist X
        sns.kdeplot(data=data, x=x_col, ax=ax11, fill=True, color=color_fill, edgecolor=color_edge, bw_adjust=0.6)
        ax11.set_xlabel(x_lbl)
        ax11.set_yticklabels([])
        ax11.set_ylabel('')
        
    # Draw Left (Linear) - Use Red for Original (Top Row)
    if row_idx == 0:
         # Original: Reddish
         c_fill = '#f0a0a0'
         c_point = 'red'
         c_edge = 'red'
         draw_2x2(gs_lin, df_lin, v2, v1, lbl2, lbl1, f"{method_name} ", color_fill=c_fill, color_point=c_point, color_edge=c_edge)
         
         # Log labels
         lbl1_log = "Log " + lbl1
         lbl2_log = "Log " + lbl2
         draw_2x2(gs_log, df_log, v2, v1, lbl2, lbl1_log, f"{method_name}", color_fill=c_fill, color_point=c_point, color_edge=c_edge)
    else:
         # Modified: Blueish (Like Fig 3)
         c_fill = '#b0c4de' # Light Steel Blue
         c_point = '#4169e1' # Royal Blue
         c_edge = '#4060e0'
         draw_2x2(gs_lin, df_lin, v2, v1, lbl2, lbl1, f"{method_name}", color_fill=c_fill, color_point=c_point, color_edge=c_edge)
         
         # Log labels
         lbl1_log = "Log " + lbl1
         lbl2_log = "Log " + lbl2
         draw_2x2(gs_log, df_log, v2, v1, lbl2, lbl1_log, f"{method_name}", color_fill=c_fill, color_point=c_point, color_edge=c_edge)

# Labels
label_conc = r'$N_{\mathrm{Epi}}$ ($10^{17}/cm^{3}$)'  
label_thick = r'$d_{\mathrm{Epi}}$ ($\mu$m)'

# Draw Row 1: Original
draw_method_row(0, "Original LHS (Linear Sampling)", df_orig, df_orig_log, 
               'Epi concentration', 'Epi thickness', label_conc, label_thick)

# Draw Row 2: Modified
draw_method_row(1, "Modified LHS (Log Sampling)", df_mod, df_mod_log, 
               'Epi concentration', 'Epi thickness', label_conc, label_thick)

plt.suptitle('Comparison of Sampling Strategies\nTop: Original (Linear) | Bottom: Modified (Log-Uniform)', fontsize=16)

output_file = 'LHS_comparison.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()
print(f"Comparison plot saved to {output_file}")
