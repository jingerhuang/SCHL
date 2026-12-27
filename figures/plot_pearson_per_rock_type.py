"""
Pearson version of the grouped k–f figure — reads correlation_report.csv produced
by k_f_correlation.py and draws the rock × fluid grouped k–f curves in the same
style as the Spearman version (k_f_per_rock_type.png), with the annotation
changed to Pearson r.
Font: Times New Roman, font-size scheme matching the heatmap/scatter figures
(base 9 / labels 11 / ticks 9.5); subplot titles/ticks are adapted to the panel
size of the large figure.

Output:
    k_f_per_rock_type_pearson.png
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Global journal-style configuration (Times New Roman / unified font sizes / inward ticks)
# Font-size scheme matches plot_pearson_heatmap.py / plot_shale_oil_waveform_kf.py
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

from visualization.palette import SERIES_COLORS

# Input/output
OUTPUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUTPUT_DIR / 'correlation_report.csv'

# Group name parsing (format: {rock}_{fluid})
rock_types = ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']
fluid_types = ['水', '石油', '天然气', '地层水']

# English display labels (same as the heatmap; Times New Roman does not support Chinese)
rock_labels_en = ['Mudstone', 'Coal', 'Basalt', 'Granite',
                  'Limestone', 'Sandstone', 'Dolomite', 'Shale']
fluid_labels_en = ['Water', 'Oil', 'Natural Gas', 'Brine']

# List of k values (same as k_f_correlation.py; f values in the CSV are ordered by ascending k)
K_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def load_report(csv_path: Path) -> dict:
    """Read the CSV → {group: {'pearson_r', 'pearson_p', 'k_vals', 'f_vals'}}."""
    data = {}
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            data[row['group']] = {
                'pearson_r': float(row['pearson_r']),
                'pearson_p': float(row['pearson_p']),
                'k_vals': K_VALUES,
                'f_vals': [float(v) for v in row['f_values_scaled'].split(',')],
            }
    return data


def main():
    report = load_report(CSV_PATH)
    print(f'读取 {len(report)} 组记录: {CSV_PATH.name}')

    fig, axes = plt.subplots(len(rock_types), len(fluid_types),
                             figsize=(20, 22), sharex=True, sharey=True)

    for ri, rock in enumerate(rock_types):
        for fi, fluid in enumerate(fluid_types):
            ax = axes[ri, fi]
            group_name = f'{rock}_{fluid}'
            # English title: matches the font, with a size suited to the panel size (~5×2.75 in)
            group_label = f'{rock_labels_en[ri]}–{fluid_labels_en[fi]}'

            if group_name in report:
                corr = report[group_name]
                pear_r = corr['pearson_r']
                pear_p = corr['pearson_p']
                k_vals = corr['k_vals']
                f_vals = corr['f_vals']

                ax.plot(k_vals, f_vals, 'o-', color=SERIES_COLORS['primary'], linewidth=1.5,
                        markersize=5)
                ax.fill_between(k_vals, 0, f_vals, alpha=0.15, color=SERIES_COLORS['primary'])

                # Trend line
                z = np.polyfit(k_vals, f_vals, 1)
                p = np.poly1d(z)
                k_line = np.linspace(0, 1, 50)
                ax.plot(k_line, p(k_line), '--', color=SERIES_COLORS['emphasis'], linewidth=1,
                        alpha=0.7)

                p_text = f'***' if pear_p < 0.001 else f'**' if pear_p < 0.01 else f'*' if pear_p < 0.05 else ''
                ax.set_title(f'{group_label}\n$r$ = {pear_r:.3f}{p_text}', fontsize=10)
            else:
                ax.set_title(f'{group_label}\n(no data)', fontsize=10, color='gray')
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, fontsize=11, color='lightgray')

            ax.grid(True, alpha=0.3)
            if fi == 0:
                ax.set_ylabel('Scaled $f$')
            if ri == len(rock_types) - 1:
                ax.set_xlabel('$k$')

    plt.tight_layout()

    out_path = OUTPUT_DIR / 'k_f_per_rock_type_pearson.png'
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'[保存] {out_path}')

    # Summary statistics
    rs = np.array([c['pearson_r'] for c in report.values()])
    ps = np.array([c['pearson_p'] for c in report.values()])
    print(f'Pearson r 均值: {rs.mean():.4f} ± {rs.std():.4f}')
    print(f'Pearson r 范围: [{rs.min():.4f}, {rs.max():.4f}]')
    print(f'显著相关 (p<0.05): {(ps < 0.05).sum()}/{len(ps)}')


if __name__ == '__main__':
    main()
