"""
现场压裂数据提取脚本
用于从 data/field 目录下的原始现场数据中提取并标准化压裂段数据。

功能：
1. 读取指定文件夹下的压前和压后 CSV 文件对。
2. 根据配置的压裂段列表，提取位于压裂段内部或羽化区域的数据样本。
3. 对齐压前和压后数据的深度范围。
4. 将提取的数据重塑为标准格式 (8*400)。
5. 支持大文件自动切分（单文件不超过 4GB）。
"""

import os
import sys
import re
import argparse
import logging
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from scipy.interpolate import interp1d

# 确保可以导入 core 模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 配置日志
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/extract_field_data.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 标准格式参数
TARGET_POINTS = 400
TARGET_DT = 0.00036
NUM_CHANNELS = 8
MAX_FILE_SIZE_GB = 4  # 单个文件最大 4GB


class FieldDataExtractor:
    """现场数据提取器"""
    
    def __init__(self, 
                 input_configs: List[Dict],
                 output_dir: str = 'data/processed_field',
                 step_size: int = 1,
                 dt: float = TARGET_DT,
                 data_cut_num: int = TARGET_POINTS,
                 num_channels: int = NUM_CHANNELS):
        """
        初始化提取器
        
        Args:
            input_configs: 输入配置列表，每个元素包含:
                - folder_path: 文件夹路径
                - fracture_segments: 压裂段列表 [(start_depth, end_depth), ...]
            output_dir: 输出目录
            step_size: 采样步长
            dt: 采样时间间隔
            data_cut_num: 每个周期的采样点数
            num_channels: 通道数
        """
        self.input_configs = input_configs
        self.output_dir = output_dir
        self.step_size = step_size
        self.dt = dt
        self.data_cut_num = data_cut_num
        self.num_channels = num_channels
        
        # 存储所有提取的数据
        self.all_pre_data = []
        self.all_post_data = []
        self.all_depths = []  # 新增：存储每个样本的深度值
        self.all_filenames = []  # 新增：存储每个样本的来源文件名
        
    def _load_csv_data(self, csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载 CSV 文件并重组为地震数据格式
        
        Args:
            csv_path: CSV 文件路径
            
        Returns:
            depths: 深度数组 (N,)
            data_matrix: 数据矩阵 (N, num_channels, data_cut_num)
        """
        logger.info(f"正在加载 CSV 文件: {csv_path}")
        df = pd.read_csv(csv_path, header=None)
        
        # 提取深度列
        depths = df.iloc[:, 0].values.astype(np.float32)
        
        # 提取波形数据
        waveform_data = df.iloc[:, 1:].values.astype(np.float32)
        
        # 重组数据: (N, num_channels * data_cut_num) -> (N, num_channels, data_cut_num)
        num_samples = waveform_data.shape[0]
        expected_cols = self.num_channels * self.data_cut_num
        
        if waveform_data.shape[1] != expected_cols:
            raise ValueError(
                f"文件 {csv_path} 期望 {expected_cols} 列数据，但实际有 {waveform_data.shape[1]} 列"
            )
        
        data_matrix = waveform_data.reshape(num_samples, self.num_channels, self.data_cut_num)
        
        logger.info(f"加载完成: 深度范围 [{depths.min():.3f}, {depths.max():.3f}], "
                   f"样本数 {num_samples}")
        
        return depths, data_matrix
    
    def _compute_common_depth_range(self, 
                                   pre_depths: np.ndarray, 
                                   post_depths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算压前和压后数据的共有深度区间
        
        Args:
            pre_depths: 压前深度数组
            post_depths: 压后深度数组
            
        Returns:
            common_mask_pre: 压前数据的共有深度掩码
            common_mask_post: 压后数据的共有深度掩码
        """
        min_depth = max(pre_depths.min(), post_depths.min())
        max_depth = min(pre_depths.max(), post_depths.max())
        
        if min_depth >= max_depth:
            raise ValueError("压前和压后数据没有共同的深度范围")
        
        common_mask_pre = (pre_depths >= min_depth) & (pre_depths <= max_depth)
        common_mask_post = (post_depths >= min_depth) & (post_depths <= max_depth)
        
        return common_mask_pre, common_mask_post
    
    def _is_in_fracture_segment(self, depth: float, 
                               fracture_segments: List[Tuple[float, float]]) -> bool:
        """
        判断深度是否在压裂段内部
        
        Args:
            depth: 当前深度值
            fracture_segments: 压裂段列表
            
        Returns:
            bool: 是否在压裂段内部
        """
        for seg_start, seg_end in fracture_segments:
            # 确保seg_start < seg_end
            if seg_start > seg_end:
                seg_start, seg_end = seg_end, seg_start
            
            # 判断深度是否在压裂段内
            if depth >= seg_start and depth <= seg_end:
                return True
        
        return False
    
    def _match_csv_pairs(self, folder_path: str) -> List[Tuple[str, str]]:
        """
        匹配压前和压后 CSV 文件对
        
        Args:
            folder_path: 文件夹路径
            
        Returns:
            文件对列表 [(pre_csv_path, post_csv_path), ...]
        """
        files = os.listdir(folder_path)
        pre_files = [f for f in files if f.startswith('压前_') and f.endswith('.csv')]
        post_files = [f for f in files if f.startswith('压后_') and f.endswith('.csv')]
        
        pairs = []
        for pre_file in pre_files:
            # 提取后缀，例如 "压前_SEG001.csv" -> "SEG001"
            match = re.match(r'压前_(.+)\.csv', pre_file)
            if match:
                suffix = match.group(1)
                post_file = f'压后_{suffix}.csv'
                if post_file in post_files:
                    pre_path = os.path.join(folder_path, pre_file)
                    post_path = os.path.join(folder_path, post_file)
                    pairs.append((pre_path, post_path))
                    logger.info(f"匹配到文件对: {pre_file} <-> {post_file}")
        
        if not pairs:
            logger.warning(f"在 {folder_path} 中未找到匹配的压前/压后文件对")
        
        return pairs
    
    def _extract_from_pair(self, 
                          pre_csv_path: str, 
                          post_csv_path: str,
                          fracture_segments: List[Tuple[float, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        从一对文件中提取压裂段数据
        
        Args:
            pre_csv_path: 压前 CSV 文件路径
            post_csv_path: 压后 CSV 文件路径
            fracture_segments: 压裂段列表
            
        Returns:
            pre_data: 压前数据 (N, num_channels, data_cut_num)
            post_data: 压后数据 (N, num_channels, data_cut_num)
            depths: 深度数组 (N,)
            filenames: 来源文件名列表 (N,)
        """
        logger.info(f"\n处理文件对:")
        logger.info(f"  压前: {os.path.basename(pre_csv_path)}")
        logger.info(f"  压后: {os.path.basename(post_csv_path)}")
        
        # 提取文件名（不含路径和扩展名）用于标识来源
        source_filename = os.path.splitext(os.path.basename(pre_csv_path))[0]
        
        # 加载数据
        pre_depths, pre_data = self._load_csv_data(pre_csv_path)
        post_depths, post_data = self._load_csv_data(post_csv_path)
        
        # 计算共有深度范围
        common_mask_pre, common_mask_post = self._compute_common_depth_range(pre_depths, post_depths)
        
        # 提取共有深度的数据
        pre_depths_common = pre_depths[common_mask_pre]
        pre_data_common = pre_data[common_mask_pre]
        post_depths_common = post_depths[common_mask_post]
        post_data_common = post_data[common_mask_post]
        
        logger.info(f"共有深度范围: [{pre_depths_common.min():.3f}, {pre_depths_common.max():.3f}]")
        logger.info(f"共有深度点数: {len(pre_depths_common)}")
        
        # 对齐深度点（取较小长度）
        min_len = min(len(pre_depths_common), len(post_depths_common))
        pre_depths_aligned = pre_depths_common[:min_len]
        pre_data_aligned = pre_data_common[:min_len]
        post_depths_aligned = post_depths_common[:min_len]
        post_data_aligned = post_data_common[:min_len]
        
        # 按步长采样
        if self.step_size > 1:
            pre_depths_aligned = pre_depths_aligned[::self.step_size]
            pre_data_aligned = pre_data_aligned[::self.step_size]
            post_depths_aligned = post_depths_aligned[::self.step_size]
            post_data_aligned = post_data_aligned[::self.step_size]
        
        # 筛选压裂段内部的数据点
        fracture_mask = np.array([
            self._is_in_fracture_segment(depth, fracture_segments)
            for depth in pre_depths_aligned
        ], dtype=bool)
        
        pre_data_extracted = pre_data_aligned[fracture_mask]
        post_data_extracted = post_data_aligned[fracture_mask]
        depths_extracted = pre_depths_aligned[fracture_mask]
        
        # 生成对应的文件名列表
        num_extracted = len(pre_data_extracted)
        filenames_extracted = [source_filename] * num_extracted
        
        logger.info(f"提取的压裂段样本数: {len(pre_data_extracted)} / {len(pre_depths_aligned)}")
        
        return pre_data_extracted, post_data_extracted, depths_extracted, filenames_extracted
    
    def extract_all(self):
        """提取所有配置的数据"""
        logger.info("="*60)
        logger.info("开始提取现场压裂数据")
        logger.info("="*60)
        
        total_samples = 0
        
        for config_idx, config in enumerate(self.input_configs, 1):
            folder_path = config['folder_path']
            fracture_segments = config['fracture_segments']
            
            logger.info(f"\n[{config_idx}/{len(self.input_configs)}] 处理文件夹: {folder_path}")
            logger.info(f"压裂段配置: {fracture_segments}")
            
            if not os.path.exists(folder_path):
                logger.error(f"文件夹不存在: {folder_path}")
                continue
            
            # 匹配文件对
            file_pairs = self._match_csv_pairs(folder_path)
            
            if not file_pairs:
                logger.warning(f"跳过文件夹 {folder_path}，未找到文件对")
                continue
            
            # 处理每个文件对
            for pair_idx, (pre_path, post_path) in enumerate(file_pairs, 1):
                logger.info(f"\n  [{pair_idx}/{len(file_pairs)}] 处理文件对")
                
                try:
                    pre_data, post_data, depths, filenames = self._extract_from_pair(
                        pre_path, post_path, fracture_segments
                    )
                    
                    if len(pre_data) > 0:
                        self.all_pre_data.append(pre_data)
                        self.all_post_data.append(post_data)
                        self.all_depths.append(depths)
                        self.all_filenames.extend(filenames)
                        total_samples += len(pre_data)
                        logger.info(f"  ✓ 成功提取 {len(pre_data)} 个样本")
                    else:
                        logger.warning(f"  ⚠ 未提取到任何样本")
                        
                except Exception as e:
                    logger.error(f"  ✗ 处理文件对时出错: {e}", exc_info=True)
                    continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"提取完成！总样本数: {total_samples}")
        logger.info(f"{'='*60}")
        
        if total_samples == 0:
            logger.warning("未提取到任何数据，退出。")
            return False
        
        return True
    
    def save_to_npz(self, output_base_name: str = 'field_fracture_data'):
        """
        保存数据为 NPZ 格式，支持自动切分
        
        Args:
            output_base_name: 输出文件基础名称
        """
        if not self.all_pre_data:
            logger.error("没有数据可保存")
            return
        
        # 合并所有数据
        logger.info("\n合并所有提取的数据...")
        all_pre_data = np.concatenate(self.all_pre_data, axis=0).astype(np.float32)
        all_post_data = np.concatenate(self.all_post_data, axis=0).astype(np.float32)
        all_depths = np.concatenate(self.all_depths, axis=0).astype(np.float32)
        all_filenames = np.array(self.all_filenames)  # 转换为 numpy 数组以便保存
        
        logger.info(f"合并后数据形状:")
        logger.info(f"  pre_data: {all_pre_data.shape}")
        logger.info(f"  post_data: {all_post_data.shape}")
        logger.info(f"  depths: {all_depths.shape}")
        logger.info(f"  filenames: {len(all_filenames)}")
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 计算单个样本的大小（字节）
        sample_size = (self.num_channels * self.data_cut_num * 4 * 2)  # float32 = 4 bytes, 2个数据集
        max_samples_per_file = int((MAX_FILE_SIZE_GB * 1024**3) / sample_size)
        
        logger.info(f"\n文件大小限制: {MAX_FILE_SIZE_GB} GB")
        logger.info(f"单样本大小: {sample_size / 1024:.2f} KB")
        logger.info(f"每文件最大样本数: {max_samples_per_file}")
        
        total_samples = len(all_pre_data)
        
        if total_samples <= max_samples_per_file:
            # 不需要切分
            output_path = os.path.join(self.output_dir, f'{output_base_name}.npz')
            logger.info(f"\n保存数据到: {output_path}")
            
            np.savez(output_path,
                    pre_data=all_pre_data,
                    post_data=all_post_data,
                    depths=all_depths,
                    filenames=all_filenames)
            
            file_size_mb = os.path.getsize(output_path) / (1024**2)
            logger.info(f"✓ 保存完成！文件大小: {file_size_mb:.2f} MB")
        else:
            # 需要切分
            num_files = (total_samples + max_samples_per_file - 1) // max_samples_per_file
            logger.info(f"\n数据量超过限制，将切分为 {num_files} 个文件")
            
            for i in range(num_files):
                start_idx = i * max_samples_per_file
                end_idx = min((i + 1) * max_samples_per_file, total_samples)
                
                pre_part = all_pre_data[start_idx:end_idx]
                post_part = all_post_data[start_idx:end_idx]
                depths_part = all_depths[start_idx:end_idx]
                filenames_part = all_filenames[start_idx:end_idx]
                
                output_path = os.path.join(self.output_dir, 
                                         f'{output_base_name}_part_{i}.npz')
                logger.info(f"\n保存第 {i+1}/{num_files} 部分: {start_idx}-{end_idx}")
                
                np.savez(output_path,
                        pre_data=pre_part,
                        post_data=post_part,
                        depths=depths_part,
                        filenames=filenames_part)
                
                file_size_mb = os.path.getsize(output_path) / (1024**2)
                logger.info(f"  ✓ 保存完成！文件大小: {file_size_mb:.2f} MB")
        
        logger.info(f"\n{'='*60}")
        logger.info(f"所有数据已保存到: {self.output_dir}")
        logger.info(f"{'='*60}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='从现场数据中提取压裂段数据',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认配置
  python extract_field_fracture_data.py
  
  # 自定义输出路径和羽化长度
  python extract_field_fracture_data.py --output-dir data/my_output --feathering-length 10.0
  
  # 自定义采样步长
  python extract_field_fracture_data.py --step-size 2
        """
    )
    
    parser.add_argument('--output-dir', type=str, default='data/processed_field',
                       help='输出目录 (默认: data/processed_field)')
    parser.add_argument('--output-name', type=str, default='field_fracture_data',
                       help='输出文件基础名称 (默认: field_fracture_data)')
    parser.add_argument('--step-size', type=int, default=1,
                       help='采样步长 (默认: 1)')
    parser.add_argument('--dt', type=float, default=TARGET_DT,
                       help=f'采样时间间隔 (默认: {TARGET_DT})')
    parser.add_argument('--data-cut-num', type=int, default=TARGET_POINTS,
                       help=f'每个周期的采样点数 (默认: {TARGET_POINTS})')
    parser.add_argument('--num-channels', type=int, default=NUM_CHANNELS,
                       help=f'通道数 (默认: {NUM_CHANNELS})')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 定义输入配置
    # 这里可以根据实际情况修改压裂段配置
    input_configs = [
        
    ]
    
    logger.info("配置信息:")
    logger.info(f"  输出目录: {args.output_dir}")
    logger.info(f"  输出文件名: {args.output_name}")
    logger.info(f"  采样步长: {args.step_size}")
    logger.info(f"  输入配置数: {len(input_configs)}")
    
    # 创建提取器
    extractor = FieldDataExtractor(
        input_configs=input_configs,
        output_dir=args.output_dir,
        step_size=args.step_size,
        dt=args.dt,
        data_cut_num=args.data_cut_num,
        num_channels=args.num_channels
    )
    
    # 提取数据
    success = extractor.extract_all()
    
    if success:
        # 保存数据
        extractor.save_to_npz(output_base_name=args.output_name)
        logger.info("\n✓ 全部处理完成！")
    else:
        logger.error("\n✗ 处理失败，未提取到数据")
        sys.exit(1)


if __name__ == '__main__':
    main()
