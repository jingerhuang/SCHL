"""
数据集可视化工具

提供对仿真数据和现场数据的可视化功能，包括：
- 波形数据展示（压前/压后同图叠加: 黑=压前, 红=压后; 仅波形, 不绘制包络）
- 压裂指数分布
- 数据统计信息
- 成对数据对比

绘图风格参考 k_f相关性检验/plot_shale_oil_waveform_kf.py:
Times New Roman / 刻度朝内 / 无图题 / 600 dpi TIF + 300 dpi PNG。
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from typing import Optional, List

# 统一全局配色（单一来源：visualization/palette.py，兼容库/直接运行两种方式）
try:
    from palette import qualitative_colors
except ImportError:
    from visualization.palette import qualitative_colors

# 压前/压后统一配色: 黑=压前, 红=压后 (ColorBrewer 纯正红)
PRE_COLOR = '#000000'
POST_COLOR = '#E31A1C'


class DatasetVisualizer:
    """
    数据集可视化工具类

    支持可视化：
    1. 仿真数据（SimulationDataset）
    2. 现场成对数据（FieldPairwiseDataset）
    3. 数据统计分布
    4. 波形特征对比
    """

    def __init__(self, save_dir='logs/visualization'):
        """
        初始化可视化工具

        Args:
            save_dir: 可视化结果保存目录
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # 期刊风格全局绘图配置 (Times New Roman / 刻度朝内 / 无图题)
        # 字号方案与 k_f相关性检验/plot_shale_oil_waveform_kf.py 一致:
        # 基准 9 / 标签 11 / 刻度 9.5
        plt.rcParams.update({
            'font.family': 'serif',
            'font.serif': ['Times New Roman'],
            'mathtext.fontset': 'stix',
            'font.size': 9,
            'axes.labelsize': 11,
            'axes.titlesize': 11,
            'xtick.labelsize': 9.5,
            'ytick.labelsize': 9.5,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.major.size': 4,
            'ytick.major.size': 4,
            'xtick.minor.visible': True,
            'ytick.minor.visible': True,
            'axes.linewidth': 0.8,
            'lines.linewidth': 0.9,
            'figure.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.05,
            'axes.unicode_minus': False,
            'legend.fontsize': 9,
            'legend.frameon': False,
        })

    def _save_figure(self, fig, base_name: str) -> None:
        """保存期刊级 TIF (600 dpi, LZW) 与预览 PNG (300 dpi), 不关闭图形。"""
        tif_path = os.path.join(self.save_dir, base_name + '.tif')
        png_path = os.path.join(self.save_dir, base_name + '.png')
        fig.savefig(tif_path, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
        fig.savefig(png_path, dpi=300)
        print(f"[OK] 已保存: {tif_path} / {png_path}")

    def visualize_simulation_dataset(self,
                                    data_path: str,
                                    num_samples: int = 5,
                                    save: bool = True) -> None:
        """
        可视化仿真数据集

        Args:
            data_path: 仿真数据NPZ文件路径
            num_samples: 展示的样本数量
            save: 是否保存图像
        """
        print(f"正在加载仿真数据: {data_path}")
        data = np.load(data_path, allow_pickle=True)

        waveforms = data['data']  # (N, 8, 400)
        labels_float = data['labels_float']  # (N,)
        labels_text = data['labels_text']  # (N,)

        print(f"数据形状: {waveforms.shape}")
        print(f"压裂指数范围: [{labels_float.min():.3f}, {labels_float.max():.3f}]")
        print(f"地层类型: {np.unique(labels_text)}")

        # 创建可视化 (无图题, 字号与图幅比例匹配)
        fig = plt.figure(figsize=(7.2, 6.8))
        gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 0.9],
                               hspace=0.55, wspace=0.32)

        # 1. 压裂指数分布直方图
        ax1 = fig.add_subplot(gs[0, :])
        ax1.hist(labels_float, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.set_xlabel('Fracture index')
        ax1.set_ylabel('Count')
        ax1.axvline(labels_float.mean(), color=POST_COLOR, linestyle='--',
                   label=f'Mean: {labels_float.mean():.3f}')
        ax1.legend()

        # 2. 各地层类型的样本数量
        ax2 = fig.add_subplot(gs[1, 0])
        unique_types, counts = np.unique(labels_text, return_counts=True)
        colors = qualitative_colors(len(unique_types))
        bars = ax2.bar(range(len(unique_types)), counts, color=colors, edgecolor='black')
        ax2.set_xticks(range(len(unique_types)))
        ax2.set_xticklabels(unique_types, rotation=45, ha='right')
        ax2.set_ylabel('Count')

        # 在柱状图上添加数值标签
        for bar, count in zip(bars, counts):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'{int(count)}', ha='center', va='bottom', fontsize=8)

        # 3. 压裂指数 vs 地层类型箱线图
        ax3 = fig.add_subplot(gs[1, 1])
        data_by_type = [labels_float[labels_text == t] for t in unique_types]
        bp = ax3.boxplot(data_by_type, tick_labels=unique_types, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        ax3.set_xticklabels(unique_types, rotation=45, ha='right')
        ax3.set_ylabel('Fracture index')

        # 4. 示例波形展示（仅波形数据）
        ax4 = fig.add_subplot(gs[2, :])
        sample_indices = np.random.choice(len(waveforms), min(num_samples, len(waveforms)),
                                         replace=False)

        time_axis = np.arange(waveforms.shape[2])
        for idx, sample_idx in enumerate(sample_indices):
            # 展示第一个通道的波形
            waveform = waveforms[sample_idx, 0, :]
            fi = labels_float[sample_idx]
            litho = labels_text[sample_idx]

            offset = idx * 2.5  # 垂直偏移以避免重叠
            ax4.plot(time_axis, waveform + offset, lw=0.9,
                    label=f'Sample {sample_idx} (FI={fi:.2f}, {litho})')

        ax4.set_xlabel('Time step')
        ax4.set_ylabel('Amplitude (offset)')
        ax4.legend(loc='upper right', fontsize=7)

        plt.tight_layout()

        if save:
            self._save_figure(fig, 'simulation_dataset_overview')

        plt.show()
        plt.close()

    def visualize_field_pairwise_dataset(self,
                                        data_path: str,
                                        num_pairs: int = 5,
                                        save: bool = True) -> None:
        """
        可视化现场成对数据集

        Args:
            data_path: 现场数据NPZ文件路径
            num_pairs: 展示的样本对数量
            save: 是否保存图像
        """
        print(f"正在加载现场成对数据: {data_path}")
        data = np.load(data_path, allow_pickle=True)

        pre_data = data['pre_data']  # (N, 8, 400)
        post_data = data['post_data']  # (N, 8, 400)
        depths = data['depths'] if 'depths' in data else None
        filenames = data['filenames'] if 'filenames' in data else None

        print(f"压前数据形状: {pre_data.shape}")
        print(f"压后数据形状: {post_data.shape}")
        print(f"样本对数量: {len(pre_data)}")

        # 计算压前压后的差异统计
        diff_mean = np.mean(post_data - pre_data, axis=(0, 2))  # 每个通道的平均差异
        diff_std = np.std(post_data - pre_data, axis=(0, 2))

        # 创建可视化 (无图题, 宽度随波形面板数量自适应)
        fig = plt.figure(figsize=(max(7.2, 1.9 * num_pairs + 2.5), 8.8))
        gs = gridspec.GridSpec(4, 2, height_ratios=[1, 1, 1, 1.1],
                               hspace=0.55, wspace=0.32)

        # 1. 压前压后整体分布对比 (黑=压前, 红=压后)
        ax1 = fig.add_subplot(gs[0, :])
        pre_flat = pre_data.flatten()
        post_flat = post_data.flatten()

        ax1.hist(pre_flat, bins=100, alpha=0.5, label='Pre-fracturing',
                color=PRE_COLOR, density=True)
        ax1.hist(post_flat, bins=100, alpha=0.5, label='Post-fracturing',
                color=POST_COLOR, density=True)
        ax1.set_xlabel('Amplitude')
        ax1.set_ylabel('Density')
        ax1.legend()

        # 2. 各通道压前压后差异
        ax2 = fig.add_subplot(gs[1, 0])
        channels = range(8)
        x_pos = np.arange(len(channels))

        ax2.bar(x_pos, diff_mean, yerr=diff_std, capsize=3,
               color='coral', edgecolor='black', alpha=0.7)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([f'Ch{i}' for i in channels])
        ax2.set_xlabel('Channel')
        ax2.set_ylabel('Mean difference (post - pre)')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

        # 3. 差异的绝对值统计
        ax3 = fig.add_subplot(gs[1, 1])
        abs_diff = np.abs(post_data - pre_data)
        abs_diff_mean = np.mean(abs_diff, axis=(0, 2))
        abs_diff_std = np.std(abs_diff, axis=(0, 2))

        ax3.bar(x_pos, abs_diff_mean, yerr=abs_diff_std, capsize=3,
               color='lightgreen', edgecolor='black', alpha=0.7)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels([f'Ch{i}' for i in channels])
        ax3.set_xlabel('Channel')
        ax3.set_ylabel('Mean absolute difference')

        # 4. 深度分布（如果有深度数据）
        if depths is not None:
            ax4 = fig.add_subplot(gs[2, :])
            ax4.hist(depths, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
            ax4.set_xlabel('Depth (m)')
            ax4.set_ylabel('Count')
            ax4.axvline(depths.mean(), color=POST_COLOR, linestyle='--',
                       label=f'Mean depth: {depths.mean():.2f} m')
            ax4.legend()
        else:
            # 如果没有深度数据，显示来源文件分布
            if filenames is not None:
                ax4 = fig.add_subplot(gs[2, :])
                unique_files, counts = np.unique(filenames, return_counts=True)
                colors_bar = qualitative_colors(len(unique_files))
                bars = ax4.bar(range(len(unique_files)), counts, color=colors_bar, edgecolor='black')
                ax4.set_xticks(range(len(unique_files)))
                ax4.set_xticklabels(unique_files, rotation=45, ha='right')
                ax4.set_ylabel('Sample count')

                # 在柱状图上添加数值标签
                for bar, count in zip(bars, counts):
                    ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                            f'{int(count)}', ha='center', va='bottom', fontsize=8)
            else:
                # 如果既没有深度也没有文件名，跳过这个子图
                ax4 = fig.add_subplot(gs[2, :])
                ax4.text(0.5, 0.5, 'No metadata available',
                        ha='center', va='center', transform=ax4.transAxes)
                ax4.axis('off')

        # 5. 示例成对波形对比（压前压后绘于同一子图: 黑=压前, 红=压后, 仅波形）
        sample_indices = np.random.choice(len(pre_data), min(num_pairs, len(pre_data)),
                                         replace=False)

        gs_wave = gridspec.GridSpecFromSubplotSpec(1, len(sample_indices),
                                                   subplot_spec=gs[3, :],
                                                   wspace=0.38)
        for idx, sample_idx in enumerate(sample_indices):
            ax5 = fig.add_subplot(gs_wave[0, idx])

            time_axis = np.arange(pre_data.shape[2])

            # 展示第一个通道
            pre_waveform = pre_data[sample_idx, 0, :]
            post_waveform = post_data[sample_idx, 0, :]

            ax5.plot(time_axis, pre_waveform, color=PRE_COLOR, lw=0.8, label='Pre')
            ax5.plot(time_axis, post_waveform, color=POST_COLOR, lw=0.8, label='Post')
            ax5.set_xlabel('Time step')
            if idx == 0:
                ax5.set_ylabel('Amplitude')
            ax5.legend(fontsize=7, loc='upper right')

        plt.tight_layout()

        if save:
            self._save_figure(fig, 'field_pairwise_dataset_overview')

        plt.show()
        plt.close()

    def visualize_single_sample(self,
                               data: np.ndarray,
                               fracture_index: Optional[float] = None,
                               title: str = 'Sample Waveform',
                               channel_indices: Optional[List[int]] = None,
                               save: bool = False,
                               filename: Optional[str] = None) -> None:
        """
        可视化单个样本的多通道波形（仅波形数据, 纯黑色, 无图题）

        Args:
            data: 波形数据 (8, 400)
            fracture_index: 压裂指数（可选, 仅用于默认文件名）
            title: 保留参数（期刊风格不再绘制图题）
            channel_indices: 要展示的通道索引列表，None表示全部
            save: 是否保存
            filename: 保存文件名
        """
        if channel_indices is None:
            channel_indices = list(range(data.shape[0]))

        num_channels = len(channel_indices)
        fig, axes = plt.subplots(num_channels, 1,
                                 figsize=(7.0, 1.3 * num_channels),
                                 sharex=True, squeeze=False)

        time_axis = np.arange(data.shape[1])

        for idx, ch_idx in enumerate(channel_indices):
            waveform = data[ch_idx, :]
            axes[idx, 0].plot(time_axis, waveform, lw=0.9, color='black')
            axes[idx, 0].set_ylabel(f'Ch {ch_idx + 1}')

        # 只在最后一个子图显示x轴标签
        axes[-1, 0].set_xlabel('Time step')

        plt.tight_layout()

        if save:
            if filename is None:
                filename = (f'sample_waveform_{fracture_index:.3f}'
                            if fracture_index is not None else 'sample_waveform')
            self._save_figure(fig, filename)

        plt.show()
        plt.close()

    def visualize_field_type_distribution(self,
                                         data_path: str,
                                         save: bool = True) -> None:
        """
        可视化现场数据的类型分布（按来源文件/井区分）

        Args:
            data_path: 现场数据NPZ文件路径
            save: 是否保存图像
        """
        print(f"正在加载现场数据以分析类型分布: {data_path}")
        data = np.load(data_path, allow_pickle=True)

        pre_data = data['pre_data']
        post_data = data['post_data']
        depths = data['depths'] if 'depths' in data else None
        filenames = data['filenames'] if 'filenames' in data else None

        if filenames is None:
            print("警告: 数据中不包含文件名信息，无法进行类型分布分析")
            return

        # 获取唯一的文件名及其对应的样本索引
        unique_files = np.unique(filenames)
        num_types = len(unique_files)

        print(f"发现 {num_types} 种数据来源:")
        for i, fname in enumerate(unique_files):
            count = np.sum(filenames == fname)
            print(f"  {i+1}. {fname}: {count} 个样本")

        # 创建可视化 (无图题)
        fig = plt.figure(figsize=(7.2, 6.2))
        gs = gridspec.GridSpec(2, 2, hspace=0.55, wspace=0.32)

        # 1. 各类型的样本数量柱状图
        ax1 = fig.add_subplot(gs[0, 0])
        type_counts = [np.sum(filenames == f) for f in unique_files]
        colors = qualitative_colors(num_types)
        bars = ax1.bar(range(num_types), type_counts, color=colors, edgecolor='black')
        ax1.set_xticks(range(num_types))
        ax1.set_xticklabels([f.split('_')[1] if '_' in f else f for f in unique_files],
                           rotation=45, ha='right')
        ax1.set_ylabel('Sample count')

        # 在柱状图上添加数值标签
        for bar, count in zip(bars, type_counts):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'{int(count)}', ha='center', va='bottom', fontsize=8)

        # 2. 各类型的深度分布箱线图
        if depths is not None:
            ax2 = fig.add_subplot(gs[0, 1])
            depth_by_type = [depths[filenames == f] for f in unique_files]
            bp = ax2.boxplot(depth_by_type, tick_labels=[f.split('_')[1] if '_' in f else f
                                                     for f in unique_files],
                            patch_artist=True)
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
            ax2.set_xticklabels([f.split('_')[1] if '_' in f else f for f in unique_files],
                               rotation=45, ha='right')
            ax2.set_ylabel('Depth (m)')
        else:
            ax2 = fig.add_subplot(gs[0, 1])
            ax2.text(0.5, 0.5, 'No depth data available',
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.axis('off')

        # 3. 各类型的压前压后差异对比
        ax3 = fig.add_subplot(gs[1, :])
        diff_by_type = []
        type_labels = []
        for f in unique_files:
            mask = filenames == f
            diff = np.mean(np.abs(post_data[mask] - pre_data[mask]), axis=(1, 2))
            diff_by_type.append(diff)
            # 使用简化的文件名作为标签
            label = f.split('_')[1] if '_' in f else f
            type_labels.append(f'{label} (n={len(diff)})')

        bp3 = ax3.boxplot(diff_by_type, tick_labels=type_labels, patch_artist=True)
        for patch, color in zip(bp3['boxes'], colors):
            patch.set_facecolor(color)
        ax3.set_xticklabels(type_labels, rotation=45, ha='right')
        ax3.set_ylabel('Mean absolute difference')

        plt.tight_layout()

        if save:
            self._save_figure(fig, 'field_type_distribution')

        plt.show()
        plt.close()

    def visualize_random_samples(self,
                                data_path: str,
                                num_samples: int = 6,
                                channel_indices: Optional[List[int]] = None,
                                save: bool = True) -> None:
        """
        随机抽取若干压前-压后数据对进行展示
        （每个子图内压前压后叠加: 黑=压前, 红=压后, 仅波形数据）

        Args:
            data_path: 现场数据NPZ文件路径
            num_samples: 展示的样本对数量
            channel_indices: 要展示的通道索引列表，None表示全部
            save: 是否保存图像
        """
        print(f"正在加载现场数据以展示随机样本: {data_path}")
        data = np.load(data_path, allow_pickle=True)

        pre_data = data['pre_data']
        post_data = data['post_data']

        # 随机选择样本
        num_available = len(pre_data)
        if num_samples > num_available:
            print(f"警告: 请求 {num_samples} 个样本，但只有 {num_available} 个可用")
            num_samples = num_available

        sample_indices = np.random.choice(num_available, num_samples, replace=False)

        if channel_indices is None:
            channel_indices = list(range(pre_data.shape[1]))

        num_channels = len(channel_indices)
        time_axis = np.arange(pre_data.shape[2])

        # 创建可视化：每行一个样本, 每列一个通道, 压前压后同图叠加
        fig, axes = plt.subplots(num_samples, num_channels,
                                figsize=(1.5 * num_channels, 1.3 * num_samples),
                                sharex=True, squeeze=False)

        for row_idx, sample_idx in enumerate(sample_indices):
            for col_idx, ch_idx in enumerate(channel_indices):
                ax = axes[row_idx, col_idx]
                ax.plot(time_axis, pre_data[sample_idx, ch_idx, :],
                        color=PRE_COLOR, lw=0.7)
                ax.plot(time_axis, post_data[sample_idx, ch_idx, :],
                        color=POST_COLOR, lw=0.7)
                if col_idx == 0:
                    ax.set_ylabel(f'Ch {ch_idx + 1}', fontsize=8)
                if row_idx == num_samples - 1:
                    ax.set_xlabel('Time step', fontsize=8)
                ax.tick_params(labelsize=7)

        # 统一图例 (矩形框): 黑=压前, 红=压后
        handles = [Line2D([0], [0], color=PRE_COLOR, lw=1.0, label='Pre'),
                   Line2D([0], [0], color=POST_COLOR, lw=1.0, label='Post')]
        fig.legend(handles=handles, loc='upper right', ncol=2,
                   frameon=True, fancybox=False, edgecolor='black',
                   framealpha=1.0, handlelength=1.6, fontsize=8)

        plt.tight_layout(rect=(0, 0, 1, 0.96))

        if save:
            self._save_figure(fig, 'random_sample_pairs')

        plt.show()
        plt.close()

    def visualize_statistics(self,
                           data_path: str,
                           dataset_type: str = 'simulation',
                           save: bool = True) -> None:
        """
        可视化数据集统计信息

        Args:
            data_path: 数据文件路径
            dataset_type: 数据集类型 ('simulation' 或 'field')
            save: 是否保存
        """
        if dataset_type == 'simulation':
            data = np.load(data_path, allow_pickle=True)
            waveforms = data['data']
            labels = data['labels_float']

            # 统计信息
            stats = {
                'Total Samples': len(waveforms),
                'Waveform Shape': f"{waveforms.shape[1]}x{waveforms.shape[2]}",
                'Fracture Index - Mean': f"{labels.mean():.4f}",
                'Fracture Index - Std': f"{labels.std():.4f}",
                'Fracture Index - Min': f"{labels.min():.4f}",
                'Fracture Index - Max': f"{labels.max():.4f}",
                'Amplitude - Mean': f"{waveforms.mean():.6f}",
                'Amplitude - Std': f"{waveforms.std():.6f}",
            }

        elif dataset_type == 'field':
            data = np.load(data_path)
            pre_data = data['pre_data']
            post_data = data['post_data']

            diff = post_data - pre_data

            stats = {
                'Total Pairs': len(pre_data),
                'Waveform Shape': f"{pre_data.shape[1]}x{pre_data.shape[2]}",
                'Pre Amplitude - Mean': f"{pre_data.mean():.6f}",
                'Post Amplitude - Mean': f"{post_data.mean():.6f}",
                'Difference - Mean': f"{diff.mean():.6f}",
                'Difference - Std': f"{diff.std():.6f}",
                'Abs Difference - Mean': f"{np.abs(diff).mean():.6f}",
            }
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        # 创建统计信息表 (无图题)
        fig, ax = plt.subplots(figsize=(6.0, 1.0 + 0.38 * len(stats)))
        ax.axis('off')

        # 创建表格
        table_data = [[key, value] for key, value in stats.items()]
        table = ax.table(cellText=table_data, cellLoc='left',
                        loc='center', colWidths=[0.5, 0.4])

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2.2)

        # 设置表头样式
        for i in range(len(table_data)):
            table[(i, 0)].set_facecolor('#E8F4F8')
            table[(i, 1)].set_facecolor('#F0F8FF')
            if i == 0:
                table[(i, 0)].set_facecolor('#4A90E2')
                table[(i, 1)].set_facecolor('#4A90E2')
                table[(i, 0)].set_text_props(weight='bold', color='white')
                table[(i, 1)].set_text_props(weight='bold', color='white')

        plt.tight_layout()

        if save:
            self._save_figure(fig, f'{dataset_type}_statistics')

        plt.show()
        plt.close()

        # 打印统计信息到控制台
        print("\n" + "="*60)
        print(f"Dataset Statistics ({dataset_type.upper()})")
        print("="*60)
        for key, value in stats.items():
            print(f"{key:30s}: {value}")
        print("="*60 + "\n")


def main():
    """主函数 - 演示可视化功能"""
    visualizer = DatasetVisualizer(save_dir='logs/visualization')

    # 可视化仿真数据
    sim_data_path = 'data/processed_cross_domain/cross_domain_calibration_data.npz'
    if os.path.exists(sim_data_path):
        print("可视化仿真数据集...")
        visualizer.visualize_simulation_dataset(sim_data_path, num_samples=5)
        visualizer.visualize_statistics(sim_data_path, dataset_type='simulation')
    else:
        print(f"警告: 仿真数据文件不存在: {sim_data_path}")

    # 可视化现场成对数据
    field_data_path = 'data/processed_field/field_fracture_data.npz'
    if os.path.exists(field_data_path):
        print("\n可视化现场成对数据集...")
        visualizer.visualize_field_pairwise_dataset(field_data_path, num_pairs=5)
        visualizer.visualize_statistics(field_data_path, dataset_type='field')

        # 新增：可视化类型分布
        print("\n可视化现场数据类型分布...")
        visualizer.visualize_field_type_distribution(field_data_path)

        # 新增：展示随机样本
        print("\n展示随机压前-压后样本对...")
        visualizer.visualize_random_samples(field_data_path, num_samples=6)
    else:
        print(f"警告: 现场数据文件不存在: {field_data_path}")


if __name__ == "__main__":
    main()
