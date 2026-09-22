"""
全局 k-f 散点图（期刊投稿图）
============================================
读取 k_f_correlation.py 生成的 correlation_report.csv 全部 32 组
(8 岩性 × 4 流体) 岩石-流体组合, 对每组内的 11 个 k 值对应的 f 值
除以该组自身的 f_max (f_values_raw 最大值), 使该组 f_max → 1,
然后将 32 × 11 = 352 个点叠加绘制在同一坐标系中。

样式: 散点统一同一颜色 (深蓝 + 黑描边), 不绘制拟合线、不绘制图例;
期刊风格与 k_f_scatter_shale_oil.png 一致
(Times New Roman / 刻度朝内 / 600 dpi TIF + 300 dpi PNG)。

输出 (保存至脚本所在目录):
  - k_f_scatter_global.{tif,png}
  - k_f_boxplot_global.{tif,png}

运行: 在项目根目录下执行 `python k_f相关性检验/plot_global_scatter.py`
"""

import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# 项目根目录加入 path, 以便导入 visualization 模块
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from visualization.palette import SERIES_COLORS

# ---------- 全局绘图配置 (期刊风格: Times New Roman / 字号统一 / 刻度朝内 / 600 dpi) ----------
# 字号方案与 plot_pearson_heatmap.py / plot_pearson_per_rock_type.py /
# plot_shale_oil_waveform_kf.py 一致: 基准 9 / 标签 11 / 刻度 9.5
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
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.unicode_minus': False,
    'legend.fontsize': 9,
    'legend.frameon': False,
})

# 散点: 深蓝 #0072B2 (与参考图 k_f_scatter_shale_oil.png 一致)
SCATTER_COLOR = SERIES_COLORS['primary']
# 箱线图中位线: 朱红 #D55E00
MEDIAN_COLOR = SERIES_COLORS['emphasis']

OUTPUT_DIR = Path(__file__).resolve().parent
REPORT_CSV = OUTPUT_DIR / 'correlation_report.csv'

# K 值列表 (与 k_f_correlation.py 一致, CSV 中 f 值按 k 升序排列)
K_VALUES = [round(0.1 * i, 1) for i in range(11)]


# ══════════════════════════════════════════════════════════════════════════════
#  数据加载与缩放
# ══════════════════════════════════════════════════════════════════════════════

def load_all_groups(csv_path):
    """读取全部组的 k 与组内 f_max 缩放后的 f 值。

    对每组 (同一岩石-流体组合) 的 11 个 f 值除以该组自身 f_max,
    使该组 f_max → 1。返回一维数组 (k_all, f_all)。
    """
    k_list, f_list = [], []
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            f_raw = np.array([float(v) for v in
                              row['f_values_raw'].split(',')])
            f_max = f_raw.max()
            f_norm = f_raw / f_max if f_max > 1e-12 else np.zeros_like(f_raw)
            k_list.extend(K_VALUES[:len(f_norm)])
            f_list.extend(f_norm.tolist())
    return np.array(k_list), np.array(f_list)


# ══════════════════════════════════════════════════════════════════════════════
#  绘图
# ══════════════════════════════════════════════════════════════════════════════

def plot_global_scatter(k_all, f_all):
    """全局 k-f 散点图: 所有组叠加, 同色散点, 无拟合线、无图例。"""
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    ax.scatter(k_all, f_all, s=36, marker='o', color=SCATTER_COLOR,
               edgecolors='black', linewidths=0.6, zorder=3)

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel('Heterogeneity parameter $k$')
    ax.set_ylabel('Normalized heterogeneity coefficient $f$')

    fig.tight_layout()
    return fig


def plot_global_boxplot(k_all, f_all):
    """全局 k-f 箱线图: 按 k 值分组, 箱线展示各组缩放后 f 的分布。"""
    data = [f_all[k_all == k] for k in K_VALUES]

    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    bp = ax.boxplot(
        data, positions=K_VALUES, widths=0.06, patch_artist=True,
        showmeans=False, zorder=3,
        flierprops=dict(marker='o', markerfacecolor=SCATTER_COLOR,
                        markeredgecolor='black', markersize=3, alpha=0.6),
    )
    for patch in bp['boxes']:
        patch.set_facecolor(SCATTER_COLOR)
        patch.set_alpha(0.35)
        patch.set_edgecolor('black')
        patch.set_linewidth(0.8)
    for key in ('whiskers', 'caps'):
        plt.setp(bp[key], color='black', linewidth=0.9)
    plt.setp(bp['medians'], color=MEDIAN_COLOR, linewidth=1.2)

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.08)
    x_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f'{v:.1f}' for v in x_ticks])
    ax.set_xlabel('Heterogeneity parameter $k$')
    ax.set_ylabel('Normalized heterogeneity coefficient $f$')

    # 图例: 矩形框 (与参考图图例框风格一致)
    legend_handles = [
        Patch(facecolor=SCATTER_COLOR, alpha=0.35, edgecolor='black',
              linewidth=0.8, label='IQR (Q1\u2013Q3)'),
        Line2D([0], [0], color=MEDIAN_COLOR, linewidth=1.2, label='Median'),
        Line2D([0], [0], color='black', linewidth=0.9,
               label='Whisker (1.5\u00d7IQR)'),
        Line2D([0], [0], linestyle='None', marker='o', markersize=4,
               markerfacecolor=SCATTER_COLOR, markeredgecolor='black',
               label='Outlier'),
    ]
    ax.legend(handles=legend_handles, loc='upper left', frameon=True,
              fancybox=False, edgecolor='black', framealpha=1.0,
              handlelength=1.6)

    fig.tight_layout()
    return fig


def save_figure(fig, out_base):
    """保存期刊级 TIF (600 dpi, LZW) 与预览 PNG (300 dpi)。"""
    tif_path = str(out_base) + '.tif'
    png_path = str(out_base) + '.png'
    fig.savefig(tif_path, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f'已保存: {tif_path}')
    print(f'已保存: {png_path}')


# ══════════════════════════════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════════════════════════════

def main():
    k_all, f_all = load_all_groups(REPORT_CSV)
    n_groups = len(k_all) // len(K_VALUES)
    print(f'数据: {REPORT_CSV.name} | 组数: {n_groups}, '
          f'总散点数: {len(k_all)}')

    fig = plot_global_scatter(k_all, f_all)
    save_figure(fig, OUTPUT_DIR / 'k_f_scatter_global')

    fig = plot_global_boxplot(k_all, f_all)
    save_figure(fig, OUTPUT_DIR / 'k_f_boxplot_global')

    print(f'\n全部完成, 输出目录: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
