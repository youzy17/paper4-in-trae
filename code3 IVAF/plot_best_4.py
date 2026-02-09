import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读取保存的数据
df = pd.read_excel('best_4_predictions_data.xlsx')

# 假设电压范围是 0 到 4V
# 数据长度为 1000
voltage_axis = np.linspace(0, 4, 1000)

# 创建画布
fig_best = plt.figure(figsize=(10, 8))

subplot_labels = ['(a)', '(b)', '(c)', '(d)']

for i in range(4):
    sample_id = i + 1
    ax = fig_best.add_subplot(2, 2, i + 1)
    
    # 获取数据
    y_true = df[f'Sample{sample_id}_True'].values
    y_pred = df[f'Sample{sample_id}_Pred'].values
    
    # 绘制 Label Data (蓝色圆圈)
    # 每隔 30 个点采样一个
    ax.semilogy(voltage_axis, y_true, 'o', color='blue', label='Label Data', 
                markersize=6, markerfacecolor='none', markeredgewidth=1.5, markevery=25)
    
    # 绘制 Predicted Data (红色实线)
    # 数据为原始预测数据（未平滑）
    ax.semilogy(voltage_axis, y_pred, '-', color='red', label='Predicted Data', linewidth=2.5)
    
    # 设置坐标轴标签和范围
    ax.set_xlabel('Voltage (V)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Current (A)', fontsize=14, fontweight='bold')
    
    # 设置刻度样式
    ax.tick_params(direction='in', which='both', top=True, right=True, labelsize=12)
    ax.tick_params(which='major', length=6, width=1.5)
    ax.tick_params(which='minor', length=3, width=1)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        
    # 添加图例
    # frameon=True 显示边框，bbox_to_anchor 调整位置以避免遮挡 (a), (b)...
    ax.legend(frameon=True, fontsize=12, loc='lower right')
    
    # 添加子图编号 (a), (b)...
    ax.text(0.05, 0.95, subplot_labels[i], transform=ax.transAxes, 
            fontsize=16, fontweight='bold', va='top')
    
 

plt.tight_layout()
plt.savefig('best_4_predictions_log_replot.png', dpi=300)
print("Saved best_4_predictions_log_replot.png")
plt.show()
