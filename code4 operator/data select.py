import pandas as pd
import numpy as np
import os

def filter_monotonic_data():
    # 文件路径
    iv_file = "aligned_iv_currents.xlsx"
    label_file = "SBD-IVdata576-label.xlsx"
    
    output_iv_file = "aligned_iv_currents_monotonic.xlsx"
    output_label_file = "SBD-IVdata576-label_monotonic.xlsx"

    print("正在读取数据...")
    # 读取数据，假设第一行是表头（被 skiprows=1 跳过），这里我们保留表头以便后续写入
    # 为了保险，我们先读取第一行作为列名，或者全读下来
    # 鉴于之前的代码是 header=None, skiprows=1，说明第一行存在但不需要。
    # 我们这里读取原始数据，不跳过，以便保留第一行
    df_iv_raw = pd.read_excel(iv_file, header=None)
    df_label_raw = pd.read_excel(label_file, header=None)

    # 分离表头和数据
    header_iv = df_iv_raw.iloc[0:1]
    data_iv = df_iv_raw.iloc[1:].values
    
    header_label = df_label_raw.iloc[0:1]
    data_label = df_label_raw.iloc[1:].values

    # 转换数据类型为 float
    data_iv = data_iv.astype(float)
    data_label = data_label.astype(float)

    # 检查形状并修正 (确保行是样本)
    # 已知样本量应该是 576 左右
    expected_samples = 576
    
    # 简单的转置逻辑：如果行数不接近 576 但列数接近，则转置
    # 或者根据之前的代码逻辑
    if data_iv.shape[0] != expected_samples and data_iv.shape[1] == expected_samples:
        print("转置 IV 数据...")
        data_iv = data_iv.T
        # 如果转置了数据，表头通常也需要调整，但这里我们假设表头只是简单的占位符
    
    if data_label.shape[0] != expected_samples and data_label.shape[1] == expected_samples:
        print("转置 Label 数据...")
        data_label = data_label.T

    print(f"IV 数据形状: {data_iv.shape}")
    print(f"Label 数据形状: {data_label.shape}")

    if data_iv.shape[0] != data_label.shape[0]:
        print("警告：两个文件的样本数不一致！将取交集部分。")
        min_len = min(data_iv.shape[0], data_label.shape[0])
        data_iv = data_iv[:min_len]
        data_label = data_label[:min_len]

    # 筛选单调递增的曲线
    # 单调递增：对于所有 i, x[i+1] >= x[i]
    valid_indices = []
    
    for i in range(data_iv.shape[0]):
        curve = data_iv[i, :]
        
        # 计算差分
        diff = np.diff(curve)
        
        # 检查是否所有差分都大于等于 0 (或者允许极小的误差 -1e-10)
        # 这里使用严格非递减
        if np.all(diff >= 0):
            valid_indices.append(i)
    
    print(f"原始样本数: {data_iv.shape[0]}")
    print(f"筛选后样本数: {len(valid_indices)}")
    
    if len(valid_indices) == 0:
        print("没有找到符合单调增条件的样本！请检查数据方向或噪声。")
        return

    # 提取筛选后的数据
    selected_iv = data_iv[valid_indices]
    selected_label = data_label[valid_indices]

    # 重构 DataFrame 并保存
    # 我们需要把表头加回去，以保持格式一致 (虽然转置后表头可能不再适用，但为了 skiprows=1 能工作，我们需要一行占位符)
    
    # 构造新的 IV DataFrame
    # 如果没转置，可以直接用原来的 header。如果转置了，header 维度对不上。
    # 为了安全起见，我们生成一个新的 DataFrame，第一行放一些占位符，或者直接不放 header 而是通过 to_excel(header=False)
    # 但为了兼容 skiprows=1，我们最好在第一行放一个 dummy header
    
    # 方法：创建一个 DataFrame，数据是 selected_iv
    df_iv_out = pd.DataFrame(selected_iv)
    df_label_out = pd.DataFrame(selected_label)
    
    # 保存时，我们不使用 pandas 的默认 header (0,1,2...)，也不使用 index
    # 但是我们需要模拟原文件的结构：第一行是无效信息 (skiprows=1)
    
    # 我们手动插入一行 dummy header
    dummy_header_iv = ["Header"] * df_iv_out.shape[1]
    dummy_header_label = ["Header"] * df_label_out.shape[1]
    
    # 这里比较简单的做法是：
    # 直接保存数据，不带 header 和 index。
    # 但是这样读取时如果用 skiprows=1 就会跳过第一行数据。
    # 所以我们需要先写入一行 Dummy header，再写入数据。
    
    # 使用 ExcelWriter
    with pd.ExcelWriter(output_iv_file, engine='openpyxl') as writer:
        # 先写一行 dummy
        pd.DataFrame([dummy_header_iv]).to_excel(writer, index=False, header=False, startrow=0)
        # 再写数据
        df_iv_out.to_excel(writer, index=False, header=False, startrow=1)
        
    with pd.ExcelWriter(output_label_file, engine='openpyxl') as writer:
        pd.DataFrame([dummy_header_label]).to_excel(writer, index=False, header=False, startrow=0)
        df_label_out.to_excel(writer, index=False, header=False, startrow=1)

    print(f"已保存筛选后的数据到:\n1. {output_iv_file}\n2. {output_label_file}")

if __name__ == "__main__":
    filter_monotonic_data()
