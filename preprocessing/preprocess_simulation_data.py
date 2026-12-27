"""
Simulation data preprocessing script
Processes raw simulation data under data/simulation and converts it into a standard cross-domain calibration dataset.

Features:
1. Read all CSV files and resample them to the standard format (8x400).
2. Extract label information from file names (formation type, fluid type, fracture index).
3. Merge all processed data into a single .npz file.
"""

import os
import sys
import re
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# Make sure the core module can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure paths
INPUT_DIR = os.path.join('data', 'simulation')
OUTPUT_DIR = os.path.join('data', 'processed_cross_domain')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'cross_domain_calibration_data.npz')

# Standard format parameters
TARGET_POINTS = 400
TARGET_DT = 0.00036


def parse_filename(filename):
    """
    Parse label information from the file name.
    Expected format: {formation type}_{fluid type}_{fracture index}.csv
    Example: 煤岩_水_0.5.csv -> ('煤岩_水', 0.5)
    """
    base_name = os.path.splitext(filename)[0]
    parts = base_name.split('_')
    
    if len(parts) < 3:
        raise ValueError(f"无法解析文件名格式: {filename}")
    
    # The fracture index is the last part
    fracture_index_str = parts[-1]
    # Formation and fluid type are the preceding parts
    rock_fluid_type = '_'.join(parts[:-1])
    
    try:
        fracture_index = float(fracture_index_str)
    except ValueError:
        raise ValueError(f"无法将 '{fracture_index_str}' 转换为浮点数 (来自文件: {filename})")
    
    return rock_fluid_type, fracture_index


def convert_and_normalize(csv_path):
    """
    Read a CSV file, resample and normalize it.
    Returns a numpy array of shape (8, 400).
    """
    df = pd.read_csv(csv_path, header=None)
    
    # Extract the time axis and waveform data
    time_axis = df.iloc[:, 0].values.astype(np.float64)
    waveform_data = df.iloc[:, 1:].values.astype(np.float64)
    
    num_samples, num_channels = waveform_data.shape
    if num_channels != 8:
        raise ValueError(f"文件 {csv_path} 期望 8 个通道，但实际有 {num_channels} 个")
    
    original_duration = time_axis[-1] - time_axis[0]
    target_duration = TARGET_POINTS * TARGET_DT
    
    # Create the standard time axis
    standard_time_axis = np.linspace(0, target_duration, TARGET_POINTS, endpoint=True)
    
    # Resample
    resampled_data = np.zeros((TARGET_POINTS, num_channels), dtype=np.float64)
    
    for ch in range(num_channels):
        channel_data = waveform_data[:, ch]
        normalized_original_time = time_axis - time_axis[0]
        
        # Use linear interpolation
        interp_func = interp1d(normalized_original_time, channel_data, 
                              kind='linear', bounds_error=False, fill_value=0.0)
        
        valid_mask = standard_time_axis <= original_duration
        resampled_data[valid_mask, ch] = interp_func(standard_time_axis[valid_mask])
    
    # Amplitude normalization to [-1, +1]
    max_abs_value = np.max(np.abs(resampled_data))
    if max_abs_value > 0:
        normalized_data = resampled_data / max_abs_value
    else:
        normalized_data = resampled_data
    
    # Transpose to (8, 400) to follow the usual channels-first convention; or keep (400, 8) depending on the model input
    # According to FieldFractureDataset in dataset.py, data is usually (channels, points)
    return normalized_data.T 


def main():
    """Main processing pipeline"""
    if not os.path.exists(INPUT_DIR):
        print(f"错误: 输入目录不存在: {INPUT_DIR}")
        return

    # Collect all CSV files
    csv_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.csv')]
    if not csv_files:
        print(f"警告: 在 {INPUT_DIR} 中未找到任何 CSV 文件")
        return

    total_files = len(csv_files)
    print(f"发现 {total_files} 个文件，开始处理...")

    # Preallocate lists to store results
    data_blocks = []
    labels_float = []
    labels_text = []
    
    success_count = 0
    error_count = 0

    for i, filename in enumerate(sorted(csv_files)):
        file_path = os.path.join(INPUT_DIR, filename)
        try:
            # 1. Parse labels
            rock_fluid_type, fracture_index = parse_filename(filename)
            
            # 2. Convert and normalize the data
            data_block = convert_and_normalize(file_path)
            
            # 3. Store the result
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

    # Convert to numpy arrays
    # data_blocks: (N, 8, 400)
    all_data = np.array(data_blocks, dtype=np.float32)
    all_labels_float = np.array(labels_float, dtype=np.float32)
    # labels_text is a string array, saved as object dtype
    all_labels_text = np.array(labels_text, dtype=object)

    print(f"\n处理完成:")
    print(f"  成功: {success_count}, 失败: {error_count}")
    print(f"  数据块形状: {all_data.shape}")
    print(f"  浮点标签范围: [{all_labels_float.min()}, {all_labels_float.max()}]")
    print(f"  文本标签种类: {np.unique(all_labels_text)}")

    # Create the output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save as .npz
    np.savez(OUTPUT_FILE, 
             data=all_data, 
             labels_float=all_labels_float, 
             labels_text=all_labels_text)
    
    print(f"\n✓ 数据已保存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
