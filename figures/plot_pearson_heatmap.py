"""
Pearson correlation heatmap — reads correlation_report.csv produced by
k_f_correlation.py and draws the Pearson r heatmap of k vs. f in the journal
submission style (Times New Roman / inward ticks / 600 dpi TIF + 300 dpi PNG).

Output:
    k_f_heatmap_pearson.tif / k_f_heatmap_pearson.png
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Global journal-style configuration (Times New Roman / unified font sizes / inward ticks)
# Font-size scheme matches plot_shale_oil_waveform_kf.py: base 9 / labels 11 / ticks 9.5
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
    'axes.linewidth': 0.8,
    'lines.linewidth': 0.9,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.unicode_minus': False,
})

# Ensure the project root is on sys.path
_PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJ_ROOT))

# Input/output
OUTPUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUTPUT_DIR / 'correlation_report.csv'

# Heatmap: 0–1 blue scale (all Pearson r values are positive)
HEATMAP_CMAP = 'Blues'

# Group name parsing (format: {rock}_{fluid})
rock_types = ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']
fluid_types = ['水', '石油', '天然气', '地层水']

# English display labels (same as the Spearman heatmap)
rock_labels_en = ['Mudstone', 'Coal', 'Basalt', 'Granite',
                  'Limestone', 'Sandstone', 'Dolomite', 'Shale']
fluid_labels_en = ['Water', 'Oil', 'Natural Gas', 'Brine']


def load_report(csv_path: Path) -> dict:
    """Read the CSV → {group: {'pearson_r': float}}."""
    data = {}
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            data[row['group']] = {
                'pearson_r': float(row['pearson_r']),
            }
    return data


def main():
    report = load_report(CSV_PATH)
    print(f'读取 {len(report)} 组记录: {CSV_PATH.name}')

    # Build the heatmap matrix
    heatmap = np.full((len(rock_types), len(fluid_types)), np.nan)
    annot = [['' for _ in fluid_types] for _ in rock_types]

    for group_name, corr in report.items():
        for rock in rock_types:
            if group_name.startswith(rock):
                ri = rock_types.index(rock)
                fluid_part = group_name[len(rock):].lstrip('_')
                if fluid_part in fluid_types:
                    fi = fluid_types.index(fluid_part)
                    heatmap[ri, fi] = corr['pearson_r']
                    annot[ri][fi] = f'{corr["pearson_r"]:.3f}'
                break

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    im = ax.imshow(heatmap, cmap=HEATMAP_CMAP, vmin=0, vmax=1, aspect='auto')

    # Annotations (font size matches the panel size)
    for i in range(len(rock_types)):
        for j in range(len(fluid_types)):
            if not np.isnan(heatmap[i, j]):
                text_color = 'white' if heatmap[i, j] > 0.6 else 'black'
                ax.text(j, i, annot[i][j], ha='center', va='center',
                        fontsize=8.5, color=text_color, fontweight='bold')

    ax.set_xticks(range(len(fluid_types)))
    ax.set_xticklabels(fluid_labels_en)
    ax.set_yticks(range(len(rock_types)))
    ax.set_yticklabels(rock_labels_en)
    ax.set_xlabel('Pore fluid')
    ax.set_ylabel('Rock type')

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Pearson's $r$", fontsize=9.5)
    cbar.ax.tick_params(labelsize=8.5)


    # Journal-grade TIF (600 dpi, LZW) and preview PNG (300 dpi)
    out_base = OUTPUT_DIR / 'k_f_heatmap_pearson'
    fig.savefig(str(out_base) + '.tif', dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(str(out_base) + '.png', dpi=300)
    plt.close(fig)
    print(f'[Saved] {out_base}.tif')
    print(f'[Saved] {out_base}.png')

    # Summary statistics
    vals = heatmap[~np.isnan(heatmap)]
    print(f'Pearson r 均值: {vals.mean():.4f} ± {vals.std():.4f}')
    print(f'Pearson r 范围: [{vals.min():.4f}, {vals.max():.4f}]')


if __name__ == '__main__':
    main()
