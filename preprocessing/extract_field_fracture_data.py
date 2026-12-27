"""
Field fracture data extraction script
Extracts and standardizes fracture segment data from raw field data under data/field.

Features:
1. Read pre-fracturing and post-fracturing CSV file pairs in the given folder.
2. Extract samples inside or near the configured fracture segments.
3. Align the depth ranges of pre-fracturing and post-fracturing data.
4. Reshape extracted data into the standard format (8*400).
5. Automatically split large outputs (each file no larger than 4GB).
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

# Make sure the core module can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure logging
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

# Standard format parameters
TARGET_POINTS = 400
TARGET_DT = 0.00036
NUM_CHANNELS = 8
MAX_FILE_SIZE_GB = 4  # Maximum 4GB per file


class FieldDataExtractor:
    """Field data extractor"""
    
    def __init__(self, 
                 input_configs: List[Dict],
                 output_dir: str = 'data/processed_field',
                 step_size: int = 1,
                 dt: float = TARGET_DT,
                 data_cut_num: int = TARGET_POINTS,
                 num_channels: int = NUM_CHANNELS):
        """
        Initialize the extractor
        
        Args:
            input_configs: list of input configs; each element contains:
                - folder_path: folder path
                - fracture_segments: list of fracture segments [(start_depth, end_depth), ...]
            output_dir: output directory
            step_size: sampling step
            dt: sampling time interval
            data_cut_num: number of sampling points per period
            num_channels: number of channels
        """
        self.input_configs = input_configs
        self.output_dir = output_dir
        self.step_size = step_size
        self.dt = dt
        self.data_cut_num = data_cut_num
        self.num_channels = num_channels
        
        # Store all extracted data
        self.all_pre_data = []
        self.all_post_data = []
        self.all_depths = []  # Added: store the depth of each sample
        self.all_filenames = []  # Added: store the source file name of each sample
        
    def _load_csv_data(self, csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a CSV file and reshape it into seismic data format
        
        Args:
            csv_path: path to the CSV file
            
        Returns:
            depths: depth array (N,)
            data_matrix: data matrix (N, num_channels, data_cut_num)
        """
        logger.info(f"正在加载 CSV 文件: {csv_path}")
        df = pd.read_csv(csv_path, header=None)
        
        # Extract the depth column
        depths = df.iloc[:, 0].values.astype(np.float32)
        
        # Extract waveform data
        waveform_data = df.iloc[:, 1:].values.astype(np.float32)
        
        # Reshape data: (N, num_channels * data_cut_num) -> (N, num_channels, data_cut_num)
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
        Compute the common depth range of pre- and post-fracturing data
        
        Args:
            pre_depths: pre-fracturing depth array
            post_depths: post-fracturing depth array
            
        Returns:
            common_mask_pre: common-depth mask for pre-fracturing data
            common_mask_post: common-depth mask for post-fracturing data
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
        Check whether a depth lies inside a fracture segment
        
        Args:
            depth: current depth value
            fracture_segments: list of fracture segments
            
        Returns:
            bool: whether it is inside a fracture segment
        """
        for seg_start, seg_end in fracture_segments:
            # Ensure seg_start < seg_end
            if seg_start > seg_end:
                seg_start, seg_end = seg_end, seg_start
            
            # Check whether the depth is inside the fracture segment
            if depth >= seg_start and depth <= seg_end:
                return True
        
        return False
    
    def _match_csv_pairs(self, folder_path: str) -> List[Tuple[str, str]]:
        """
        Match pre- and post-fracturing CSV file pairs
        
        Args:
            folder_path: folder path
            
        Returns:
            List of file pairs [(pre_csv_path, post_csv_path), ...]
        """
        files = os.listdir(folder_path)
        pre_files = [f for f in files if f.startswith('压前_') and f.endswith('.csv')]
        post_files = [f for f in files if f.startswith('压后_') and f.endswith('.csv')]
        
        pairs = []
        for pre_file in pre_files:
            # Extract the suffix, e.g. "压前_SEG001.csv" -> "SEG001"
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
        Extract fracture segment data from a pair of files
        
        Args:
            pre_csv_path: path to the pre-fracturing CSV file
            post_csv_path: path to the post-fracturing CSV file
            fracture_segments: list of fracture segments
            
        Returns:
            pre_data: pre-fracturing data (N, num_channels, data_cut_num)
            post_data: post-fracturing data (N, num_channels, data_cut_num)
            depths: depth array (N,)
            filenames: list of source file names (N,)
        """
        logger.info(f"\n处理文件对:")
        logger.info(f"  压前: {os.path.basename(pre_csv_path)}")
        logger.info(f"  压后: {os.path.basename(post_csv_path)}")
        
        # Extract the file name (without path and extension) to identify the source
        source_filename = os.path.splitext(os.path.basename(pre_csv_path))[0]
        
        # Load data
        pre_depths, pre_data = self._load_csv_data(pre_csv_path)
        post_depths, post_data = self._load_csv_data(post_csv_path)
        
        # Compute the common depth range
        common_mask_pre, common_mask_post = self._compute_common_depth_range(pre_depths, post_depths)
        
        # Extract data at common depths
        pre_depths_common = pre_depths[common_mask_pre]
        pre_data_common = pre_data[common_mask_pre]
        post_depths_common = post_depths[common_mask_post]
        post_data_common = post_data[common_mask_post]
        
        logger.info(f"共有深度范围: [{pre_depths_common.min():.3f}, {pre_depths_common.max():.3f}]")
        logger.info(f"共有深度点数: {len(pre_depths_common)}")
        
        # Align depth points (use the smaller length)
        min_len = min(len(pre_depths_common), len(post_depths_common))
        pre_depths_aligned = pre_depths_common[:min_len]
        pre_data_aligned = pre_data_common[:min_len]
        post_depths_aligned = post_depths_common[:min_len]
        post_data_aligned = post_data_common[:min_len]
        
        # Sample by step size
        if self.step_size > 1:
            pre_depths_aligned = pre_depths_aligned[::self.step_size]
            pre_data_aligned = pre_data_aligned[::self.step_size]
            post_depths_aligned = post_depths_aligned[::self.step_size]
            post_data_aligned = post_data_aligned[::self.step_size]
        
        # Filter data points inside the fracture segments
        fracture_mask = np.array([
            self._is_in_fracture_segment(depth, fracture_segments)
            for depth in pre_depths_aligned
        ], dtype=bool)
        
        pre_data_extracted = pre_data_aligned[fracture_mask]
        post_data_extracted = post_data_aligned[fracture_mask]
        depths_extracted = pre_depths_aligned[fracture_mask]
        
        # Build the corresponding list of file names
        num_extracted = len(pre_data_extracted)
        filenames_extracted = [source_filename] * num_extracted
        
        logger.info(f"提取的压裂段样本数: {len(pre_data_extracted)} / {len(pre_depths_aligned)}")
        
        return pre_data_extracted, post_data_extracted, depths_extracted, filenames_extracted
    
    def extract_all(self):
        """Extract data for all configurations"""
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
            
            # Match file pairs
            file_pairs = self._match_csv_pairs(folder_path)
            
            if not file_pairs:
                logger.warning(f"跳过文件夹 {folder_path}，未找到文件对")
                continue
            
            # Process each file pair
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
        Save data as NPZ format with automatic splitting
        
        Args:
            output_base_name: base name of the output files
        """
        if not self.all_pre_data:
            logger.error("没有数据可保存")
            return
        
        # Merge all data
        logger.info("\n合并所有提取的数据...")
        all_pre_data = np.concatenate(self.all_pre_data, axis=0).astype(np.float32)
        all_post_data = np.concatenate(self.all_post_data, axis=0).astype(np.float32)
        all_depths = np.concatenate(self.all_depths, axis=0).astype(np.float32)
        all_filenames = np.array(self.all_filenames)  # Convert to a numpy array for saving
        
        logger.info(f"合并后数据形状:")
        logger.info(f"  pre_data: {all_pre_data.shape}")
        logger.info(f"  post_data: {all_post_data.shape}")
        logger.info(f"  depths: {all_depths.shape}")
        logger.info(f"  filenames: {len(all_filenames)}")
        
        # Create the output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Compute the size of a single sample (bytes)
        sample_size = (self.num_channels * self.data_cut_num * 4 * 2)  # float32 = 4 bytes, 2 datasets
        max_samples_per_file = int((MAX_FILE_SIZE_GB * 1024**3) / sample_size)
        
        logger.info(f"\n文件大小限制: {MAX_FILE_SIZE_GB} GB")
        logger.info(f"单样本大小: {sample_size / 1024:.2f} KB")
        logger.info(f"每文件最大样本数: {max_samples_per_file}")
        
        total_samples = len(all_pre_data)
        
        if total_samples <= max_samples_per_file:
            # No splitting needed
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
            # Splitting needed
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
    """Parse command line arguments"""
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
    """Main function"""
    args = parse_args()
    
    # Define input configurations
    # Adjust the fracture segment configuration here as needed
    input_configs = [
        
    ]
    
    logger.info("配置信息:")
    logger.info(f"  输出目录: {args.output_dir}")
    logger.info(f"  输出文件名: {args.output_name}")
    logger.info(f"  采样步长: {args.step_size}")
    logger.info(f"  输入配置数: {len(input_configs)}")
    
    # Create the extractor
    extractor = FieldDataExtractor(
        input_configs=input_configs,
        output_dir=args.output_dir,
        step_size=args.step_size,
        dt=args.dt,
        data_cut_num=args.data_cut_num,
        num_channels=args.num_channels
    )
    
    # Extract data
    success = extractor.extract_all()
    
    if success:
        # Save data
        extractor.save_to_npz(output_base_name=args.output_name)
        logger.info("\n✓ 全部处理完成！")
    else:
        logger.error("\n✗ 处理失败，未提取到数据")
        sys.exit(1)


if __name__ == '__main__':
    main()
