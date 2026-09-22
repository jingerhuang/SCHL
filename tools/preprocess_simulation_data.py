"""
模拟数据预处理脚本
用于处理 data/simulation 目录下的原始模拟数据，将其转换为标准的跨域标定数据集。

功能：
1. 读取所有 CSV 文件并重采样至标准格式 (8x400)。
2. 从文件名中提取标签信息（地层类型、流体类型、压裂指数）。
3. 将所有处理后的数据合并存储为单个 .npz 文件。
"""

import os
import sys
import re
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# 确保可以导入 core 模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 配置路径
INPUT_DIR = os.path.join('data', 'simulation')
OUTPUT_DIR = os.path.join('data', 'processed_cross_domain')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'cross_domain_calibration_data.npz')

# 标准格式参数
TARGET_POINTS = 400
TARGET_DT = 0.00036


def parse_filename(filename):
    """
    从文件名中解析标签信息。
    期望格式: {地层类型}_{流体类型}_{压裂指数}.csv
    例如: 煤岩_水_0.5.csv -> ('煤岩_水', 0.5)
    """
    base_name = os.path.splitext(filename)[0]
    parts = base_name.split('_')
    
    if len(parts) < 3:
        raise ValueError(f"无法解析文件名格式: {filename}")
    
    # 压裂指数是最后一部分
    fracture_index_str = parts[-1]
    # 地层和流体类型是前面的部分
    rock_fluid_type = '_'.join(parts[:-1])
    
    try:
        fracture_index = float(fracture_index_str)
    except ValueError:
        raise ValueError(f"无法将 '{fracture_index_str}' 转换为浮点数 (来自文件: {filename})")
    
    return rock_fluid_type, fracture_index


def convert_and_normalize(csv_path):
    """
    读取 CSV 文件，执行重采样和归一化。
    返回形状为 (8, 400) 的 numpy 数组。
    """
    df = pd.read_csv(csv_path, header=None)
    
    # 提取时间轴和波形数据
    time_axis = df.iloc[:, 0].values.astype(np.float64)
    waveform_data = df.iloc[:, 1:].values.astype(np.float64)
    
    num_samples, num_channels = waveform_data.shape
    if num_channels != 8:
        raise ValueError(f"文件 {csv_path} 期望 8 个通道，但实际有 {num_channels} 个")
    
    original_duration = time_axis[-1] - time_axis[0]
    target_duration = TARGET_POINTS * TARGET_DT
    
    # 创建标准化时间轴
    standard_time_axis = np.linspace(0, target_duration, TARGET_POINTS, endpoint=True)
    
    # 重采样
    resampled_data = np.zeros((TARGET_POINTS, num_channels), dtype=np.float64)
    
    for ch in range(num_channels):
        channel_data = waveform_data[:, ch]
        normalized_original_time = time_axis - time_axis[0]
        
        # 使用线性插值
        interp_func = interp1d(normalized_original_time, channel_data, 
                              kind='linear', bounds_error=False, fill_value=0.0)
        
        valid_mask = standard_time_axis <= original_duration
        resampled_data[valid_mask, ch] = interp_func(standard_time_axis[valid_mask])
    
    # 幅值归一化 [-1, +1]
    max_abs_value = np.max(np.abs(resampled_data))
    if max_abs_value > 0:
        normalized_data = resampled_data / max_abs_value
    else:
        normalized_data = resampled_data
    
    # 转置为 (8, 400) 以符合通常的通道在前习惯，或者保持 (400, 8) 视模型输入而定
    # 根据 dataset.py 中的 FieldFractureDataset，数据通常是 (channels, points)
    return normalized_data.T 


def main():
    """主处理流程"""
    if not os.path.exists(INPUT_DIR):
        print(f"错误: 输入目录不存在: {INPUT_DIR}")
        return

    # 获取所有 CSV 文件
    csv_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.csv')]
    if not csv_files:
        print(f"警告: 在 {INPUT_DIR} 中未找到任何 CSV 文件")
        return

    total_files = len(csv_files)
    print(f"发现 {total_files} 个文件，开始处理...")

    # 预分配列表以存储结果
    data_blocks = []
    labels_float = []
    labels_text = []
    
    success_count = 0
    error_count = 0

    for i, filename in enumerate(sorted(csv_files)):
        file_path = os.path.join(INPUT_DIR, filename)
        try:
            # 1. 解析标签
            rock_fluid_type, fracture_index = parse_filename(filename)
            
            # 2. 转换并归一化数据
            data_block = convert_and_normalize(file_path)
            
            # 3. 存储结果
            data_blocks.append(data_block)
            labels_float.append(fracture_index)
            labels_text.append(rock_fluid_type)
            
            success_count += 1
            if (i + 1) % 10 == 0 or (i + 1) == total_files:
                print(f"进度: [{i+1}/{total_files}] 已处理 {success_count} 个文件")
                
        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")
            error_count += 1

    if success_count == 0:
        print("没有成功处理任何文件，退出。")
        return

    # 转换为 numpy 数组
    # data_blocks: (N, 8, 400)
    all_data = np.array(data_blocks, dtype=np.float32)
    all_labels_float = np.array(labels_float, dtype=np.float32)
    # labels_text 是字符串数组，保存为 object 类型
    all_labels_text = np.array(labels_text, dtype=object)

    print(f"\n处理完成:")
    print(f"  成功: {success_count}, 失败: {error_count}")
    print(f"  数据块形状: {all_data.shape}")
    print(f"  浮点标签范围: [{all_labels_float.min()}, {all_labels_float.max()}]")
    print(f"  文本标签种类: {np.unique(all_labels_text)}")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 保存为 .npz
    np.savez(OUTPUT_FILE, 
             data=all_data, 
             labels_float=all_labels_float, 
             labels_text=all_labels_text)
    
    print(f"\n✓ 数据已保存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
