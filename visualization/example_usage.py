"""
Dataset visualization example script

Demonstrates how to use DatasetVisualizer for data visualization
"""

import os
import sys

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# Add the project root to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from visualization import DatasetVisualizer


def example_basic_usage():
    """Basic usage example"""
    print("="*80)
    print("示例1: 基本使用 - 可视化所有数据集")
    print("="*80)
    
    visualizer = DatasetVisualizer(save_dir='logs/visualization')
    
    # Simulation data
    sim_path = 'data/processed_cross_domain/cross_domain_calibration_data.npz'
    if os.path.exists(sim_path):
        print("\n[1/4] 可视化仿真数据集...")
        visualizer.visualize_simulation_dataset(sim_path, num_samples=5)
    else:
        print(f"\n跳过: 文件不存在 - {sim_path}")
    
    # Field data
    field_path = 'data/processed_field/field_fracture_data.npz'
    if os.path.exists(field_path):
        print("\n[2/4] 可视化现场成对数据集...")
        visualizer.visualize_field_pairwise_dataset(field_path, num_pairs=5)
    else:
        print(f"\n跳过: 文件不存在 - {field_path}")
    
    # Statistics
    if os.path.exists(sim_path):
        print("\n[3/4] 仿真数据统计信息...")
        visualizer.visualize_statistics(sim_path, dataset_type='simulation')
    
    if os.path.exists(field_path):
        print("\n[4/4] 现场数据统计信息...")
        visualizer.visualize_statistics(field_path, dataset_type='field')
    
    print("\n[OK] 基本示例完成！")


def example_single_sample():
    """Single-sample visualization example"""
    print("\n" + "="*80)
    print("示例2: 单样本波形可视化")
    print("="*80)
    
    import numpy as np
    
    visualizer = DatasetVisualizer(save_dir='logs/visualization')
    
    sim_path = 'data/processed_cross_domain/cross_domain_calibration_data.npz'
    if not os.path.exists(sim_path):
        print(f"跳过: 文件不存在 - {sim_path}")
        return
    
    # Load data
    data = np.load(sim_path, allow_pickle=True)
    
    # Select a few representative samples
    labels = data['labels_float']
    
    # Find samples with low, medium, and high fracture index
    low_idx = np.argmin(labels)
    high_idx = np.argmax(labels)
    mid_idx = np.argmin(np.abs(labels - 0.5))
    
    sample_indices = [low_idx, mid_idx, high_idx]
    titles = ['Low Fracture Index', 'Medium Fracture Index', 'High Fracture Index']
    
    for idx, title in zip(sample_indices, titles):
        waveform = data['data'][idx]
        fi = labels[idx]
        
        print(f"\n可视化样本 {idx} (FI={fi:.3f}) - {title}")
        visualizer.visualize_single_sample(
            data=waveform,
            fracture_index=fi,
            title=title,
            channel_indices=[0, 1, 2, 3],  # Show only the first 4 channels
            save=True,
            filename=f'sample_{title.replace(" ", "_").lower()}.png'
        )
    
    print("\n[OK] 单样本示例完成！")


def example_channel_comparison():
    """Channel comparison example"""
    print("\n" + "="*80)
    print("示例3: 多通道波形对比")
    print("="*80)
    
    import numpy as np
    
    visualizer = DatasetVisualizer(save_dir='logs/visualization')
    
    sim_path = 'data/processed_cross_domain/cross_domain_calibration_data.npz'
    if not os.path.exists(sim_path):
        print(f"跳过: 文件不存在 - {sim_path}")
        return
    
    data = np.load(sim_path, allow_pickle=True)
    
    # Select one sample
    sample_idx = 0
    waveform = data['data'][sample_idx]
    fi = data['labels_float'][sample_idx]
    
    print(f"\n可视化样本 {sample_idx} 的所有8个通道")
    visualizer.visualize_single_sample(
        data=waveform,
        fracture_index=fi,
        title=f'Sample {sample_idx} - All Channels',
        channel_indices=list(range(8)),  # All channels
        save=True,
        filename=f'sample_{sample_idx}_all_channels.png'
    )
    
    print("\n[OK] 通道对比示例完成！")


def main():
    """Run all examples"""
    print("\n" + "="*80)
    print("SCHL 数据集可视化示例")
    print("="*80)
    
    try:
        # Run the examples
        example_basic_usage()
        example_single_sample()
        example_channel_comparison()
        
        print("\n" + "="*80)
        print("所有示例运行完成！")
        print("可视化结果已保存到: logs/visualization/")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"\n[ERROR] 示例运行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
