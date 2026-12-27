"""
Global k-f scatter plot (journal submission figure)
============================================
Reads all 32 rock-fluid combinations (8 rock types × 4 fluids) from
correlation_report.csv produced by k_f_correlation.py. For each combination,
the 11 f values corresponding to the 11 k values are divided by that
combination's own f_max (the maximum of f_values_raw), so that its f_max → 1;
the 32 × 11 = 352 points are then overlaid in the same coordinate system.

Style: all scatter points share one color (dark blue with black edge); no fit
line and no legend; journal style matches k_f_scatter_shale_oil.png
(Times New Roman / inward ticks / 600 dpi TIF + 300 dpi PNG).

Output (saved to the script's own directory):
  - k_f_scatter_global.{tif,png}
  - k_f_boxplot_global.{tif,png}

Usage: run `python figures/plot_global_scatter.py` from the project root.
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

# Add the project root to sys.path so the visualization module can be imported
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from visualization.palette import SERIES_COLORS

# ---------- Global plotting configuration (journal style: Times New Roman / unified font sizes / inward ticks / 600 dpi) ----------
# Font-size scheme matches plot_pearson_heatmap.py / plot_pearson_per_rock_type.py /
# plot_shale_oil_waveform_kf.py: base 9 / labels 11 / ticks 9.5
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

# scatter: dark blue #0072B2 (matches the reference figure k_f_scatter_shale_oil.png)
SCATTER_COLOR = SERIES_COLORS['primary']
# boxplot median line: vermilion #D55E00
MEDIAN_COLOR = SERIES_COLORS['emphasis']

OUTPUT_DIR = Path(__file__).resolve().parent
REPORT_CSV = OUTPUT_DIR / 'correlation_report.csv'

# List of k values (same as k_f_correlation.py; f values in the CSV are ordered by ascending k)
K_VALUES = [round(0.1 * i, 1) for i in range(11)]


# ══════════════════════════════════════════════════════════════════════════════
#  Data loading and scaling
# ══════════════════════════════════════════════════════════════════════════════

def load_all_groups(csv_path):
    """Read the k values of all groups together with the f values scaled by each group's f_max.

    For each group (one rock-fluid combination), the 11 f values are divided by
    that group's f_max so that the group's f_max → 1. Returns 1-D arrays (k_all, f_all).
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
#  Plotting
# ══════════════════════════════════════════════════════════════════════════════

def plot_global_scatter(k_all, f_all):
    """Global k-f scatter plot: all groups overlaid, same-color points, no fit line and no legend."""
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
    """Global k-f boxplot: grouped by k value, showing the distribution of the scaled f values across groups."""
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

    # Legend: rectangular frame (matches the legend-frame style of the reference figure)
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
    """Save a journal-grade TIF (600 dpi, LZW) and a preview PNG (300 dpi)."""
    tif_path = str(out_base) + '.tif'
    png_path = str(out_base) + '.png'
    fig.savefig(tif_path, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f'已保存: {tif_path}')
    print(f'已保存: {png_path}')


# ══════════════════════════════════════════════════════════════════════════════
#  Main pipeline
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
