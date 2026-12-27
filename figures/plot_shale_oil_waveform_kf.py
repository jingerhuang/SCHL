"""
Shale-oil waveform and k-f scatter plots (journal submission figures)
============================================
Produces 2 figures:
  1. Combined waveform plot: all 8 channels overlaid, three k values (0.0/0.5/1.0)
     drawn in black/red/blue respectively, boxed legend, no title.
     Data: data/simulation/页岩_石油_{0.0,0.5,1.0}.csv
  2. Shale-oil k-f scatter plot (with a linear fit line, no shading)

Data loading follows seismic/seismic_class.py (seismicData.loadcsv);
plotting style follows visualization/plot_noise_augmentation.py
(Times New Roman / inward ticks / 600 dpi TIF + 300 dpi PNG).
k-f data are taken from correlation_report.csv produced by k_f_correlation.py
(using the min-max normalized f values, consistent with the main figure k_f_curves.png).

Output (saved to the script's own directory):
  - waveform_shale_oil_combined.{tif,png}
  - k_f_scatter_shale_oil.{tif,png}

Usage: run `python figures/plot_shale_oil_waveform_kf.py` from the project root.
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add the project root to sys.path so the seismic / visualization modules can be imported
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from seismic.seismic_class import seismicData
from visualization.palette import SERIES_COLORS

# ---------- Global plotting configuration (journal style: Times New Roman / unified font sizes / inward ticks / 600 dpi) ----------
# Font-size scheme matches plot_pearson_heatmap.py / plot_pearson_per_rock_type.py: base 9 / labels 11 / ticks 9.5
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

# Three colors: black / red / blue correspond to k = 0.0 / 0.5 / 1.0
# Print-safe journal palette: ColorBrewer red + Okabe-Ito blue (colorblind-safe)
K_COLORS = {
    0.0: '#000000',                     # black
    0.5: '#E31A1C',                     # red (pure red, ColorBrewer)
    1.0: '#105ca4',      # blue (Okabe-Ito #0072B2)
}
SCATTER_COLOR = SERIES_COLORS['primary']  # scatter: dark blue #0072B2
FIT_COLOR = SERIES_COLORS['emphasis']     # fit line: vermilion #D55E00

SIM_DIR = ROOT / 'data' / 'simulation'
OUTPUT_DIR = Path(__file__).resolve().parent
REPORT_CSV = OUTPUT_DIR / 'correlation_report.csv'

GROUP_NAME = '页岩_石油'
GROUP_LABEL_EN = 'Shale–oil'

# k values whose waveforms are plotted (merged into one figure)
WAVEFORM_KS = [1.0, 0.5, 0.0]


# ══════════════════════════════════════════════════════════════════════════════
#  Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_waveform(csv_path):
    """Load a simulated waveform with seismicData and return (time_ms, data).

    data: (n_ch, n_pts), normalized by the global maximum absolute value; time_ms: milliseconds.
    """
    sd = seismicData(str(csv_path))
    time = np.asarray(sd.getTime(), dtype=np.float64)
    data = np.stack([np.asarray(sd.getData(i), dtype=np.float64)
                     for i in range(sd.getDataLen())])
    data = data / (np.max(np.abs(data)) + 1e-8)
    return time * 1e3, data


def load_kf_from_report(csv_path, group_name):
    """Read the k-f data and Pearson correlation coefficient of the given combination from correlation_report.csv."""
    k_values = [round(0.1 * i, 1) for i in range(11)]
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['group'] == group_name:
                return {
                    'k_vals': np.array(k_values),
                    'f_vals': np.array([float(v) for v in
                                        row['f_values_scaled'].split(',')]),
                    'pearson_r': float(row['pearson_r']),
                    'pearson_p': float(row['pearson_p']),
                }
    raise KeyError(f'correlation_report.csv 中未找到组合: {group_name}')


# ══════════════════════════════════════════════════════════════════════════════
#  Plotting
# ══════════════════════════════════════════════════════════════════════════════

def plot_waveform_combined(waveforms):
    """Combined waveform plot: 8 channels stacked with vertical offsets, three k values drawn in black/red/blue.

    waveforms: {k: (time_ms, data)}, data already normalized; no title, legend has a rectangular frame.
    """
    n_ch = next(iter(waveforms.values()))[1].shape[0]
    offset = 0.1  # Channel spacing (normalized maximum amplitude is 1, leaving enough separation)

    fig, ax = plt.subplots(figsize=(5.0, 3))
    legend_handles = []
    for k in WAVEFORM_KS:
        time_ms, data = waveforms[k]
        for ch in range(n_ch):
            baseline = offset * (n_ch - 1 - ch)
            line, = ax.plot(time_ms, data[ch] + baseline, color=K_COLORS[k],
                            linewidth=0.9, zorder=2)
        legend_handles.append(line)

    ax.set_yticks([offset * (n_ch - 1 - ch) for ch in range(n_ch)])
    ax.set_yticklabels([f'{ch + 1}' for ch in range(n_ch)])
    ax.set_ylim(-0.05, offset * (n_ch - 1) + 0.15)
    ax.set_xlim(next(iter(waveforms.values()))[0][0],
                next(iter(waveforms.values()))[0][-1])
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Receiver channel')

    # Legend: rectangular frame (frameon=True / square corners)
    ax.legend(legend_handles, [f'$k$ = {k:.1f}' for k in WAVEFORM_KS],
              loc='upper right', frameon=True, fancybox=False,
              edgecolor='black', framealpha=1.0, handlelength=1.6,
              ncol=len(WAVEFORM_KS))
    fig.tight_layout()
    return fig


def plot_kf_scatter(kf):
    """k-f scatter plot + linear fit line (no shading)."""
    k_vals, f_vals = kf['k_vals'], kf['f_vals']

    # Linear fit
    slope, intercept = np.polyfit(k_vals, f_vals, 1)
    k_line = np.linspace(-0.03, 1.03, 100)
    f_fit = slope * k_line + intercept
    f_pred = slope * k_vals + intercept
    ss_res = np.sum((f_vals - f_pred) ** 2)
    ss_tot = np.sum((f_vals - f_vals.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot

    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    ax.scatter(k_vals, f_vals, s=36, marker='o', color=SCATTER_COLOR,
               edgecolors='black', linewidths=0.6, zorder=3,
               label='Model output')
    ax.plot(k_line, f_fit, '--', color=FIT_COLOR, linewidth=1.3, zorder=2,
            label='Linear fit')

    ax.set_xlim(-0.05, 1.05)
    f_margin = 0.08 * (f_vals.max() - f_vals.min() + 1e-12)
    ax.set_ylim(f_vals.min() - f_margin * 2.5, f_vals.max() + f_margin)
    ax.set_xlabel('Heterogeneity parameter $k$')
    ax.set_ylabel('Normalized heterogeneity coefficient $f$')
    ax.set_title(GROUP_LABEL_EN)

    # Statistics and legend are merged into one box with a rectangular frame
    # (the title shows the statistics, the entries are the legend)
    # 4 rows: Pearson r and R^2 one row each, plus two legend entries
    stat_text = (f'Pearson $r$ = {kf["pearson_r"]:.3f}\n'
                 f'$R^2$ = {r_squared:.3f}')
    ax.legend(loc='upper left', title=stat_text, handlelength=1.6,
              frameon=True, fancybox=False, edgecolor='black',
              framealpha=1.0)
    leg = ax.get_legend()
    leg.get_title().set_fontsize(9.5)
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
    # ---- 1. Combined waveform plot (three k values overlaid in black/red/blue) ----
    waveforms = {}
    for k in WAVEFORM_KS:
        csv_path = SIM_DIR / f'{GROUP_NAME}_{k}.csv'
        if not csv_path.exists():
            print(f'[警告] 缺失文件, 跳过: {csv_path}')
            continue
        time_ms, data = load_waveform(csv_path)
        print(f'数据: {csv_path.name} | 通道数: {data.shape[0]}, '
              f'采样点数: {data.shape[1]}, '
              f'时间范围: {time_ms[0]:.3f}-{time_ms[-1]:.3f} ms')
        waveforms[k] = (time_ms, data)

    if waveforms:
        fig = plot_waveform_combined(waveforms)
        save_figure(fig, OUTPUT_DIR / 'waveform_shale_oil_combined')

    # ---- 2. k-f scatter plot (with fit line, no shading) ----
    kf = load_kf_from_report(REPORT_CSV, GROUP_NAME)
    print(f'\nk-f 数据: {REPORT_CSV.name} [{GROUP_NAME}] | '
          f'Pearson r = {kf["pearson_r"]:.4f} (p = {kf["pearson_p"]:.2e})')
    fig = plot_kf_scatter(kf)
    save_figure(fig, OUTPUT_DIR / 'k_f_scatter_shale_oil')

    print(f'\n全部完成, 输出目录: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
