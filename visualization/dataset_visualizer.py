"""
Dataset visualization utilities

Provides visualization for simulation and field data, including:
- Waveform display (pre/post overlaid in the same plot: black = pre-fracturing, red = post-fracturing; waveforms only, no envelope)
- Fracture index distribution
- Dataset statistics
- Paired data comparison

Plot style follows figures/plot_shale_oil_waveform_kf.py:
Times New Roman / inward ticks / no titles / 600 dpi TIF + 300 dpi PNG.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from typing import Optional, List

# Unified global color palette (single source: visualization/palette.py, compatible with both library import and direct execution)
try:
    from palette import qualitative_colors
except ImportError:
    from visualization.palette import qualitative_colors

# Unified pre/post-fracturing colors: black = pre-fracturing, red = post-fracturing (pure ColorBrewer red)
PRE_COLOR = '#000000'
POST_COLOR = '#E31A1C'


class DatasetVisualizer:
    """
    Dataset visualization utility class

    Supports visualization of:
    1. Simulation data (SimulationDataset)
    2. Field paired data (FieldPairwiseDataset)
    3. Dataset statistical distributions
    4. Waveform feature comparison
    """

    def __init__(self, save_dir='logs/visualization'):
        """
        Initialize the visualization utility

        Args:
            save_dir: Directory to save visualization results
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Journal-style global plot configuration (Times New Roman / inward ticks / no titles)
        # Font sizes match figures/plot_shale_oil_waveform_kf.py:
        # base 9 / labels 11 / ticks 9.5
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
        """Save journal-quality TIF (600 dpi, LZW) and preview PNG (300 dpi) without closing the figure."""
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
        Visualize the simulation dataset

        Args:
            data_path: Path to the simulation NPZ file
            num_samples: Number of samples to display
            save: Whether to save the figure
        """
        print(f"正在加载仿真数据: {data_path}")
        data = np.load(data_path, allow_pickle=True)

        waveforms = data['data']  # (N, 8, 400)
        labels_float = data['labels_float']  # (N,)
        labels_text = data['labels_text']  # (N,)

        print(f"数据形状: {waveforms.shape}")
        print(f"压裂指数范围: [{labels_float.min():.3f}, {labels_float.max():.3f}]")
        print(f"地层类型: {np.unique(labels_text)}")

        # Create visualization (no title; font sizes matched to figure size)
        fig = plt.figure(figsize=(7.2, 6.8))
        gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 0.9],
                               hspace=0.55, wspace=0.32)

        # 1. Histogram of fracture index distribution
        ax1 = fig.add_subplot(gs[0, :])
        ax1.hist(labels_float, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.set_xlabel('Fracture index')
        ax1.set_ylabel('Count')
        ax1.axvline(labels_float.mean(), color=POST_COLOR, linestyle='--',
                   label=f'Mean: {labels_float.mean():.3f}')
        ax1.legend()

        # 2. Number of samples per lithology type
        ax2 = fig.add_subplot(gs[1, 0])
        unique_types, counts = np.unique(labels_text, return_counts=True)
        colors = qualitative_colors(len(unique_types))
        bars = ax2.bar(range(len(unique_types)), counts, color=colors, edgecolor='black')
        ax2.set_xticks(range(len(unique_types)))
        ax2.set_xticklabels(unique_types, rotation=45, ha='right')
        ax2.set_ylabel('Count')

        # Add numeric labels to the bars
        for bar, count in zip(bars, counts):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'{int(count)}', ha='center', va='bottom', fontsize=8)

        # 3. Box plot of fracture index vs. lithology type
        ax3 = fig.add_subplot(gs[1, 1])
        data_by_type = [labels_float[labels_text == t] for t in unique_types]
        bp = ax3.boxplot(data_by_type, tick_labels=unique_types, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        ax3.set_xticklabels(unique_types, rotation=45, ha='right')
        ax3.set_ylabel('Fracture index')

        # 4. Example waveforms (waveform data only)
        ax4 = fig.add_subplot(gs[2, :])
        sample_indices = np.random.choice(len(waveforms), min(num_samples, len(waveforms)),
                                         replace=False)

        time_axis = np.arange(waveforms.shape[2])
        for idx, sample_idx in enumerate(sample_indices):
            # Show the waveform of the first channel
            waveform = waveforms[sample_idx, 0, :]
            fi = labels_float[sample_idx]
            litho = labels_text[sample_idx]

            offset = idx * 2.5  # Vertical offset to avoid overlap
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
        Visualize the field paired dataset

        Args:
            data_path: Path to the field NPZ file
            num_pairs: Number of sample pairs to display
            save: Whether to save the figure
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

        # Compute pre/post difference statistics
        diff_mean = np.mean(post_data - pre_data, axis=(0, 2))  # Mean difference per channel
        diff_std = np.std(post_data - pre_data, axis=(0, 2))

        # Create visualization (no title; width adapts to the number of waveform panels)
        fig = plt.figure(figsize=(max(7.2, 1.9 * num_pairs + 2.5), 8.8))
        gs = gridspec.GridSpec(4, 2, height_ratios=[1, 1, 1, 1.1],
                               hspace=0.55, wspace=0.32)

        # 1. Overall pre/post distribution comparison (black = pre-fracturing, red = post-fracturing)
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

        # 2. Pre/post difference per channel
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

        # 3. Statistics of absolute differences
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

        # 4. Depth distribution (if depth data is available)
        if depths is not None:
            ax4 = fig.add_subplot(gs[2, :])
            ax4.hist(depths, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
            ax4.set_xlabel('Depth (m)')
            ax4.set_ylabel('Count')
            ax4.axvline(depths.mean(), color=POST_COLOR, linestyle='--',
                       label=f'Mean depth: {depths.mean():.2f} m')
            ax4.legend()
        else:
            # If no depth data, show the distribution of source files
            if filenames is not None:
                ax4 = fig.add_subplot(gs[2, :])
                unique_files, counts = np.unique(filenames, return_counts=True)
                colors_bar = qualitative_colors(len(unique_files))
                bars = ax4.bar(range(len(unique_files)), counts, color=colors_bar, edgecolor='black')
                ax4.set_xticks(range(len(unique_files)))
                ax4.set_xticklabels(unique_files, rotation=45, ha='right')
                ax4.set_ylabel('Sample count')

                # Add numeric labels to the bars
                for bar, count in zip(bars, counts):
                    ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                            f'{int(count)}', ha='center', va='bottom', fontsize=8)
            else:
                # If neither depth nor filename is available, skip this subplot
                ax4 = fig.add_subplot(gs[2, :])
                ax4.text(0.5, 0.5, 'No metadata available',
                        ha='center', va='center', transform=ax4.transAxes)
                ax4.axis('off')

        # 5. Example paired waveform comparison (pre/post on the same subplot: black = pre-fracturing, red = post-fracturing, waveforms only)
        sample_indices = np.random.choice(len(pre_data), min(num_pairs, len(pre_data)),
                                         replace=False)

        gs_wave = gridspec.GridSpecFromSubplotSpec(1, len(sample_indices),
                                                   subplot_spec=gs[3, :],
                                                   wspace=0.38)
        for idx, sample_idx in enumerate(sample_indices):
            ax5 = fig.add_subplot(gs_wave[0, idx])

            time_axis = np.arange(pre_data.shape[2])

            # Show the first channel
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
        Visualize multi-channel waveforms of a single sample (waveform data only, solid black, no title)

        Args:
            data: Waveform data (8, 400)
            fracture_index: Fracture index (optional, used only for the default filename)
            title: Retained parameter (journal style no longer draws titles)
            channel_indices: List of channel indices to display; None means all
            save: Whether to save
            filename: Output filename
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

        # Show the x-axis label only on the last subplot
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
        Visualize the type distribution of field data (grouped by source file / well)

        Args:
            data_path: Path to the field NPZ file
            save: Whether to save the figure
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

        # Get unique filenames and their sample indices
        unique_files = np.unique(filenames)
        num_types = len(unique_files)

        print(f"发现 {num_types} 种数据来源:")
        for i, fname in enumerate(unique_files):
            count = np.sum(filenames == fname)
            print(f"  {i+1}. {fname}: {count} 个样本")

        # Create visualization (no title)
        fig = plt.figure(figsize=(7.2, 6.2))
        gs = gridspec.GridSpec(2, 2, hspace=0.55, wspace=0.32)

        # 1. Bar chart of sample count per type
        ax1 = fig.add_subplot(gs[0, 0])
        type_counts = [np.sum(filenames == f) for f in unique_files]
        colors = qualitative_colors(num_types)
        bars = ax1.bar(range(num_types), type_counts, color=colors, edgecolor='black')
        ax1.set_xticks(range(num_types))
        ax1.set_xticklabels([f.split('_')[1] if '_' in f else f for f in unique_files],
                           rotation=45, ha='right')
        ax1.set_ylabel('Sample count')

        # Add numeric labels to the bars
        for bar, count in zip(bars, type_counts):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'{int(count)}', ha='center', va='bottom', fontsize=8)

        # 2. Box plot of depth distribution per type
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

        # 3. Pre/post difference comparison per type
        ax3 = fig.add_subplot(gs[1, :])
        diff_by_type = []
        type_labels = []
        for f in unique_files:
            mask = filenames == f
            diff = np.mean(np.abs(post_data[mask] - pre_data[mask]), axis=(1, 2))
            diff_by_type.append(diff)
            # Use a shortened filename as the label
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
        Display several randomly selected pre/post data pairs
        (pre and post overlaid in each subplot: black = pre-fracturing, red = post-fracturing, waveform data only)

        Args:
            data_path: Path to the field NPZ file
            num_samples: Number of sample pairs to display
            channel_indices: List of channel indices to display; None means all
            save: Whether to save the figure
        """
        print(f"正在加载现场数据以展示随机样本: {data_path}")
        data = np.load(data_path, allow_pickle=True)

        pre_data = data['pre_data']
        post_data = data['post_data']

        # Randomly select samples
        num_available = len(pre_data)
        if num_samples > num_available:
            print(f"警告: 请求 {num_samples} 个样本，但只有 {num_available} 个可用")
            num_samples = num_available

        sample_indices = np.random.choice(num_available, num_samples, replace=False)

        if channel_indices is None:
            channel_indices = list(range(pre_data.shape[1]))

        num_channels = len(channel_indices)
        time_axis = np.arange(pre_data.shape[2])

        # Create visualization: one sample per row, one channel per column, pre and post overlaid in the same plot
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

        # Unified legend (boxed): black = pre-fracturing, red = post-fracturing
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
        Visualize dataset statistics

        Args:
            data_path: Path to the data file
            dataset_type: Dataset type ('simulation' or 'field')
            save: Whether to save
        """
        if dataset_type == 'simulation':
            data = np.load(data_path, allow_pickle=True)
            waveforms = data['data']
            labels = data['labels_float']

            # Summary statistics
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

        # Create statistics table (no title)
        fig, ax = plt.subplots(figsize=(6.0, 1.0 + 0.38 * len(stats)))
        ax.axis('off')

        # Build table
        table_data = [[key, value] for key, value in stats.items()]
        table = ax.table(cellText=table_data, cellLoc='left',
                        loc='center', colWidths=[0.5, 0.4])

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2.2)

        # Set header style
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

        # Print statistics to console
        print("\n" + "="*60)
        print(f"Dataset Statistics ({dataset_type.upper()})")
        print("="*60)
        for key, value in stats.items():
            print(f"{key:30s}: {value}")
        print("="*60 + "\n")


def main():
    """Main function - demonstrates visualization features"""
    visualizer = DatasetVisualizer(save_dir='logs/visualization')

    # Visualize simulation data
    sim_data_path = 'data/processed_cross_domain/cross_domain_calibration_data.npz'
    if os.path.exists(sim_data_path):
        print("可视化仿真数据集...")
        visualizer.visualize_simulation_dataset(sim_data_path, num_samples=5)
        visualizer.visualize_statistics(sim_data_path, dataset_type='simulation')
    else:
        print(f"警告: 仿真数据文件不存在: {sim_data_path}")

    # Visualize field paired data
    field_data_path = 'data/processed_field/field_fracture_data.npz'
    if os.path.exists(field_data_path):
        print("\n可视化现场成对数据集...")
        visualizer.visualize_field_pairwise_dataset(field_data_path, num_pairs=5)
        visualizer.visualize_statistics(field_data_path, dataset_type='field')

        # Added: visualize type distribution
        print("\n可视化现场数据类型分布...")
        visualizer.visualize_field_type_distribution(field_data_path)

        # Added: display random samples
        print("\n展示随机压前-压后样本对...")
        visualizer.visualize_random_samples(field_data_path, num_samples=6)
    else:
        print(f"警告: 现场数据文件不存在: {field_data_path}")


if __name__ == "__main__":
    main()
