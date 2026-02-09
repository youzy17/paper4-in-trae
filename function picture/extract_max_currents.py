import pandas as pd
import numpy as np
import random

# 文件路径
file_path = 'aligned_iv_currents.xlsx'

try:
    # 读取 Excel 文件
    print(f"正在读取文件: {file_path} ...")
    df = pd.read_excel(file_path)
    
    # 筛选包含 IV 数据的列
    # 假设数据列名包含 'IV_'，如果不是，则使用所有列或根据实际情况调整
    data_cols = [col for col in df.columns if 'IV_' in col]
    
    if not data_cols:
        print("警告: 未找到包含 'IV_' 的列，将使用所有列进行抽样。")
        data_cols = df.columns.tolist()
    
    print(f"总共有 {len(data_cols)} 组数据列。")
    
    # 随机选择 60 组数据
    num_samples = 60
    if len(data_cols) < num_samples:
        print(f"警告: 数据列总数 ({len(data_cols)}) 少于请求的样本数 ({num_samples})。将使用所有可用列。")
        selected_cols = data_cols
    else:
        selected_cols = random.sample(data_cols, num_samples)
    
    print(f"已随机选择 {len(selected_cols)} 组数据。")
    
    # 提取每组数据的最大值
    max_values = []
    for col in selected_cols:
        max_val = df[col].max()
        max_values.append(max_val)
    
    # 转换为 numpy 数组
    max_values_array = np.array(max_values)
    
    print("\n提取的最大值数组 (前 10 个):")
    print(max_values_array[:10])
    print(f"\n数组形状: {max_values_array.shape}")
    
    # 可选：保存到文件
    # np.save('max_iv_values.npy', max_values_array)
    # print("数组已保存到 'max_iv_values.npy'")

except FileNotFoundError:
    print(f"错误: 找不到文件 {file_path}")
except Exception as e:
    print(f"发生错误: {e}")
