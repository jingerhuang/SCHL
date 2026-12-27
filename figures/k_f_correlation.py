"""
k-f correlation test — verifies the monotonic relationship between the model's
output heterogeneity coefficient f and the simulation parameter k.

Principle:
    The simulation data use the parameter k to control medium heterogeneity:
      σ(x,y) = r · [1−u(x,y)] · |1−u(x,y)|^((1−k)/k)
    - k→0: exponent→∞, strongest heterogeneity
    - k=1: exponent=0, fully homogeneous (no additional perturbation)
    Hence we expect: larger k → smaller f (negative correlation).

Data:
    32 rock-fluid combinations (8 rock types × 4 fluids), each with 11 k values (0.0–1.0).
    Each sample is an (8, 400) 8-channel acoustic waveform .npy file.

Output:
    - k_f_curves.png:  one "well" (rock-fluid combination) per curve, f min-max scaled
    - k_f_heatmap.png: heatmap of the k-f Spearman correlation coefficient per group
    - correlation_report.csv: full statistics table
"""

import os
import sys
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats

# Chinese font support
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# Ensure the project root is on sys.path
_PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJ_ROOT))

from pgsn.single_signal_model import load_single_encoder

# ══════════════════════════════════════════════════════════════════════════════
#  Configuration
# ══════════════════════════════════════════════════════════════════════════════

# Simulation data directory: each subfolder = one rock-fluid combination, holding 11 .npy files (one per k value)
SIM_DATA_DIR = _PROJ_ROOT / 'data' / 'preprocess' / 'simulation'

# Single-signal model path
MODEL_PATH = _PROJ_ROOT / 'pgsn' / 'outputs' / 'single_encoder.pth'

# Output directory (the script's own directory)
OUTPUT_DIR = Path(__file__).resolve().parent

# List of k values
K_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Inference device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Figure palette (shared from visualization/palette.py: Okabe-Ito colorblind-safe palette)
try:
    from visualization.palette import qualitative_colors, COLORMAPS, SERIES_COLORS
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    from visualization.palette import qualitative_colors, COLORMAPS, SERIES_COLORS

COLORS = qualitative_colors(32)
DIVERGING_CMAP = COLORMAPS['diverging']


# ══════════════════════════════════════════════════════════════════════════════
#  Data loading
# ══════════════════════════════════════════════════════════════════════════════

def discover_simulation_groups(data_dir: Path) -> dict:
    """
    Scan the simulation directory and return {group_name: {k_value: file_path}}.

    Each subfolder is one rock-fluid combination (treated as a "well").
    """
    groups = {}
    for subdir in sorted(data_dir.iterdir()):
        if not subdir.is_dir():
            continue
        group_name = subdir.name
        k_files = {}
        for k in K_VALUES:
            # File name format: 泥岩_水_0.3.npy (i.e. {group_name}_{k}.npy)
            pattern = f'{group_name}_{k}.npy'
            file_path = subdir / pattern
            if file_path.exists():
                k_files[k] = file_path
            else:
                print(f'[警告] 缺失文件: {file_path}')
        if k_files:
            groups[group_name] = k_files
    return groups


def load_waveform(file_path: Path) -> np.ndarray:
    """Load a single .npy waveform file → (8, 400) float32."""
    data = np.load(file_path)
    # Ensure the shape is correct
    if data.ndim == 1:
        data = data.reshape(8, -1)
    return data.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  Model inference
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(model, groups: dict) -> dict:
    """
    Run single-signal model inference on all samples.

    Returns:
        {group_name: {k: f_value}}, f = exp(log_f) > 0
    """
    results = {}
    n_total = sum(len(files) for files in groups.values())
    n_done = 0

    for group_name, k_files in groups.items():
        group_results = {}
        for k in sorted(k_files.keys()):
            file_path = k_files[k]
            waveform = load_waveform(file_path)         # (8, 400)
            waveform_t = torch.from_numpy(waveform).unsqueeze(0).to(DEVICE)  # (1, 8, 400)
            f_val = model.get_f(waveform_t).item()       # scalar
            group_results[k] = f_val
            n_done += 1
            if n_done % 32 == 0:
                print(f'  推理进度: {n_done}/{n_total}')
        results[group_name] = group_results

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  Scaling
# ══════════════════════════════════════════════════════════════════════════════

def scale_per_group(results: dict, method: str = 'none') -> dict:
    """
    Scale the f values of each "well" to remove absolute magnitude differences and
    focus on the k-f trend.

    Args:
        results: {group: {k: f}}
        method: 'minmax' → (f - f_min) / (f_max - f_min)
                'zscore' → (f - f_mean) / f_std
                'none'   → f
    Returns:
        {group: {k: f_scaled}}
    """
    scaled = {}
    for group_name, k_f in results.items():
        k_vals = np.array(list(k_f.keys()))
        f_vals = np.array(list(k_f.values()))

        if method == 'minmax':
            f_min, f_max = f_vals.min(), f_vals.max()
            if f_max - f_min < 1e-12:
                f_scaled = np.zeros_like(f_vals)
            else:
                f_scaled = (f_vals - f_min) / (f_max - f_min)
        elif method == 'zscore':
            f_mean, f_std = f_vals.mean(), f_vals.std()
            if f_std < 1e-12:
                f_scaled = np.zeros_like(f_vals)
            else:
                f_scaled = (f_vals - f_mean) / f_std
        elif method == 'none':
            f_scaled = f_vals
        else:
            raise ValueError(f'未知缩放方法: {method}')

        scaled[group_name] = dict(zip(k_vals, f_scaled))
    return scaled


# ══════════════════════════════════════════════════════════════════════════════
#  Correlation computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_correlations(results: dict) -> dict:
    """
    Compute the Spearman and Pearson correlation coefficients between k and f for
    each "well".

    Returns:
        {group_name: {'spearman_r': float, 'spearman_p': float,
                       'pearson_r': float, 'pearson_p': float,
                       'k_vals': list, 'f_vals': list}}
    """
    corr_results = {}
    for group_name, k_f in results.items():
        k_vals = np.array(list(k_f.keys()))
        f_vals = np.array(list(k_f.values()))

        spear_r, spear_p = stats.spearmanr(k_vals, f_vals)
        pear_r, pear_p = stats.pearsonr(k_vals, f_vals)

        corr_results[group_name] = {
            'spearman_r': spear_r,
            'spearman_p': spear_p,
            'pearson_r': pear_r,
            'pearson_p': pear_p,
            'k_vals': k_vals.tolist(),
            'f_vals': f_vals.tolist(),
        }
    return corr_results


# ══════════════════════════════════════════════════════════════════════════════
#  Visualization
# ══════════════════════════════════════════════════════════════════════════════

def plot_k_f_curves(scaled_results: dict, corr_results: dict):
    """
    Main figure: after normalizing to [0,1], show curves grouped by rock type to
    highlight the shape of the correlation.
    Left: 8 subplots (one per rock type), each with 4 fluid curves.
    Right: heatmap summarizing the Spearman rho.
    """
    rock_types = ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']
    fluid_types = ['水', '石油', '天然气', '地层水']
    fluid_linestyles = {'水': '-', '石油': '--', '天然气': '-.', '地层水': ':'}
    rock_colors = [COLORS[i] for i in range(len(rock_types))]

    fig = plt.figure(figsize=(18, 10))

    # ── Left region: 8 subplots (2 columns x 4 rows) ──
    gs_left = fig.add_gridspec(4, 2, left=0.06, right=0.58, top=0.94, bottom=0.06,
                               hspace=0.35, wspace=0.25)

    for ri, rock in enumerate(rock_types):
        row, col = divmod(ri, 2)
        ax = fig.add_subplot(gs_left[row, col])
        color = rock_colors[ri]

        for fluid in fluid_types:
            group_name = f'{rock}_{fluid}'
            if group_name not in scaled_results:
                continue
            k_f = scaled_results[group_name]
            k_vals = sorted(k_f.keys())
            f_vals = np.array([k_f[k] for k in k_vals])
            # Normalize to [0, 1]
            fmin, fmax = f_vals.min(), f_vals.max()
            if fmax - fmin > 1e-12:
                f_norm = (f_vals - fmin) / (fmax - fmin)
            else:
                f_norm = np.full_like(f_vals, 0.5)

            ls = fluid_linestyles[fluid]
            spear_r = corr_results[group_name]['spearman_r']
            ax.plot(k_vals, f_norm, linestyle=ls, color=color, linewidth=2, markersize=4,
                    marker='o', label=f'{fluid} (\u03c1={spear_r:.2f})')

        ax.set_title(rock, fontsize=12, fontweight='bold', color=color)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel('k', fontsize=9)
        ax.set_ylabel('f (norm)', fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.legend(fontsize=7.5, loc='lower right', framealpha=0.8)

    # ── Right region: heatmap summary ──
    gs_right = fig.add_gridspec(1, 1, left=0.64, right=0.96, top=0.55, bottom=0.18)
    ax_heat = fig.add_subplot(gs_right[0])

    heatmap = np.full((len(rock_types), len(fluid_types)), np.nan)
    annot = [['' for _ in fluid_types] for _ in rock_types]
    for group_name, corr in corr_results.items():
        for rock in rock_types:
            if group_name.startswith(rock):
                ri_idx = rock_types.index(rock)
                fluid_part = group_name[len(rock):].lstrip('_')
                if fluid_part in fluid_types:
                    fi_idx = fluid_types.index(fluid_part)
                    heatmap[ri_idx, fi_idx] = corr['spearman_r']
                    p_mark = '***' if corr['spearman_p'] < 0.001 else \
                             '**' if corr['spearman_p'] < 0.01 else \
                             '*' if corr['spearman_p'] < 0.05 else ''
                    annot[ri_idx][fi_idx] = f'{corr["spearman_r"]:.2f}{p_mark}'
                break

    im = ax_heat.imshow(heatmap, cmap=DIVERGING_CMAP, vmin=0, vmax=1, aspect='auto')
    for i in range(len(rock_types)):
        for j in range(len(fluid_types)):
            if not np.isnan(heatmap[i, j]):
                text_color = 'white' if heatmap[i, j] > 0.6 else 'black'
                ax_heat.text(j, i, annot[i][j], ha='center', va='center',
                             fontsize=9, color=text_color, fontweight='bold')
    ax_heat.set_xticks(range(len(fluid_types)))
    ax_heat.set_xticklabels(fluid_types, fontsize=10)
    ax_heat.set_yticks(range(len(rock_types)))
    ax_heat.set_yticklabels(rock_types, fontsize=10)
    ax_heat.set_title('Spearman \u03c1 (k\u2013f)', fontsize=12, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax_heat, shrink=0.8, pad=0.02)
    cbar.ax.tick_params(labelsize=9)

    # ── Bottom of right region: legend ──
    ax_legend = fig.add_axes([0.64, 0.04, 0.30, 0.10])
    ax_legend.axis('off')
    legend_lines = []
    for fluid in fluid_types:
        ls = fluid_linestyles[fluid]
        line = plt.Line2D([0], [0], linestyle=ls, color='gray', linewidth=2,
                          marker='o', markersize=5, label=fluid)
        legend_lines.append(line)
    ax_legend.legend(handles=legend_lines, loc='center', ncol=4,
                     fontsize=10, frameon=False)
    ax_legend.set_title('线型 = 流体类型', fontsize=9, color='gray', pad=8)

    fig.suptitle('k\u2013f \u76f8\u5173\u6027\u5206\u6790 (\u5f52\u4e00\u5316\u66f2\u7ebf\u5f62\u72b6\u5bf9\u6bd4)',
                 fontsize=15, fontweight='bold', y=0.98)

    out_path = OUTPUT_DIR / 'k_f_curves.png'
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'[\u4fdd\u5b58] {out_path}')


def plot_correlation_heatmap(corr_results: dict):
    """
    Heatmap: Spearman ρ arranged by rock type × fluid type (English labels).
    """
    # Chinese names kept for parsing group names (format: {rock}_{fluid})
    rock_types = ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']
    fluid_types = ['水', '石油', '天然气', '地层水']

    # English display labels
    rock_labels_en = ['Mudstone', 'Coal', 'Basalt', 'Granite',
                      'Limestone', 'Sandstone', 'Dolomite', 'Shale']
    fluid_labels_en = ['Water', 'Oil', 'Natural Gas', 'Brine']

    # Build the heatmap matrix
    heatmap = np.full((len(rock_types), len(fluid_types)), np.nan)
    annot = [['' for _ in fluid_types] for _ in rock_types]

    for group_name, corr in corr_results.items():
        # Parse rock and fluid from the group name (format: {rock}_{fluid})
        for rock in rock_types:
            if group_name.startswith(rock):
                ri = rock_types.index(rock)
                # Extract the fluid name exactly: strip the rock prefix and the trailing underscore
                fluid_part = group_name[len(rock):].lstrip('_')
                if fluid_part in fluid_types:
                    fi = fluid_types.index(fluid_part)
                    heatmap[ri, fi] = corr['spearman_r']
                    p_mark = '***' if corr['spearman_p'] < 0.001 else \
                             '**' if corr['spearman_p'] < 0.01 else \
                             '*' if corr['spearman_p'] < 0.05 else ''
                    annot[ri][fi] = f'{corr["spearman_r"]:.3f}{p_mark}'
                break

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(heatmap, cmap=DIVERGING_CMAP, vmin=-1, vmax=1, aspect='auto')

    # Annotations
    for i in range(len(rock_types)):
        for j in range(len(fluid_types)):
            if not np.isnan(heatmap[i, j]):
                text_color = 'white' if abs(heatmap[i, j]) > 0.6 else 'black'
                ax.text(j, i, annot[i][j], ha='center', va='center',
                        fontsize=10, color=text_color, fontweight='bold')

    ax.set_xticks(range(len(fluid_types)))
    ax.set_xticklabels(fluid_labels_en, fontsize=11)
    ax.set_yticks(range(len(rock_types)))
    ax.set_yticklabels(rock_labels_en, fontsize=11)
    ax.set_title('Spearman correlation ρ (k vs. f)',
                 fontsize=13, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Spearman's ρ", fontsize=11)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.text(0.5, 0.01,
             '(-1 = perfect negative, 0 = none, +1 = perfect positive)     '
             'Significance: * p<0.05, ** p<0.01, *** p<0.001',
             ha='center', va='bottom', fontsize=9, color='gray')

    out_path = OUTPUT_DIR / 'k_f_heatmap.png'
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'[Saved] {out_path}')


def plot_per_rock_type(scaled_results: dict, corr_results: dict):
    """
    Subplots grouped by rock type: one rock type per row, 4 columns = 4 fluids.
    """
    rock_types = ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']
    fluid_types = ['水', '石油', '天然气', '地层水']

    fig, axes = plt.subplots(len(rock_types), len(fluid_types),
                              figsize=(20, 22), sharex=True, sharey=True)

    for ri, rock in enumerate(rock_types):
        for fi, fluid in enumerate(fluid_types):
            ax = axes[ri, fi]
            group_name = f'{rock}_{fluid}'

            if group_name in scaled_results:
                k_f = scaled_results[group_name]
                spear_r = corr_results[group_name]['spearman_r']
                spear_p = corr_results[group_name]['spearman_p']
                k_vals = sorted(k_f.keys())
                f_vals = [k_f[k] for k in k_vals]

                ax.plot(k_vals, f_vals, 'o-', color=SERIES_COLORS['primary'], linewidth=1.5,
                        markersize=5)
                ax.fill_between(k_vals, 0, f_vals, alpha=0.15, color=SERIES_COLORS['primary'])

                # Trend line
                z = np.polyfit(k_vals, f_vals, 1)
                p = np.poly1d(z)
                k_line = np.linspace(0, 1, 50)
                ax.plot(k_line, p(k_line), '--', color=SERIES_COLORS['emphasis'], linewidth=1,
                        alpha=0.7)

                p_text = f'***' if spear_p < 0.001 else f'**' if spear_p < 0.01 else f'*' if spear_p < 0.05 else ''
                ax.set_title(f'{group_name}\nρ={spear_r:.3f}{p_text}', fontsize=8)
            else:
                ax.set_title(f'{group_name}\n(无数据)', fontsize=8, color='gray')
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, fontsize=14, color='lightgray')

            ax.grid(True, alpha=0.3)
            if fi == 0:
                ax.set_ylabel('Scaled f', fontsize=9)
            if ri == len(rock_types) - 1:
                ax.set_xlabel('k', fontsize=9)

    fig.suptitle('k–f 相关性: 按岩石类型 × 流体类型分组\n'
                 '虚线 = 线性拟合, ρ = Spearman 相关系数',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_path = OUTPUT_DIR / 'k_f_per_rock_type.png'
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'[保存] {out_path}')


# ══════════════════════════════════════════════════════════════════════════════
#  CSV report
# ══════════════════════════════════════════════════════════════════════════════

def save_report(corr_results: dict, scaled_results: dict, raw_results: dict):
    """Save the full correlation analysis report to CSV."""
    import csv

    out_path = OUTPUT_DIR / 'correlation_report.csv'
    rows = []

    # Sort by rock type
    rock_order = ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']

    def sort_key(name):
        for i, rock in enumerate(rock_order):
            if name.startswith(rock):
                return i
        return 99

    sorted_groups = sorted(corr_results.keys(), key=sort_key)

    for group_name in sorted_groups:
        corr = corr_results[group_name]
        f_raw = [raw_results[group_name][k] for k in sorted(raw_results[group_name].keys())]
        f_scaled = [scaled_results[group_name][k] for k in sorted(scaled_results[group_name].keys())]

        rows.append({
            'group': group_name,
            'spearman_r': f'{corr["spearman_r"]:.6f}',
            'spearman_p': f'{corr["spearman_p"]:.2e}',
            'pearson_r': f'{corr["pearson_r"]:.6f}',
            'pearson_p': f'{corr["pearson_p"]:.2e}',
            'f_min_raw': f'{min(f_raw):.6f}',
            'f_max_raw': f'{max(f_raw):.6f}',
            'f_range': f'{max(f_raw) - min(f_raw):.6f}',
            'f_values_raw': ','.join(f'{v:.6f}' for v in f_raw),
            'f_values_scaled': ','.join(f'{v:.6f}' for v in f_scaled),
        })

    if rows:
        with open(out_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f'[保存] {out_path}')


# ══════════════════════════════════════════════════════════════════════════════
#  Summary statistics
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(corr_results: dict, raw_results: dict):
    """Print summary statistics."""
    spear_rs = [c['spearman_r'] for c in corr_results.values()]
    pear_rs = [c['pearson_r'] for c in corr_results.values()]
    spear_ps = [c['spearman_p'] for c in corr_results.values()]

    n_total = len(spear_rs)
    n_significant = sum(1 for p in spear_ps if p < 0.05)
    n_highly_sig = sum(1 for p in spear_ps if p < 0.001)

    print('\n' + '=' * 60)
    print('  汇总统计')
    print('=' * 60)
    print(f'  总组合数:           {n_total}')
    print(f'  显著相关 (p<0.05):   {n_significant}/{n_total} ({100*n_significant/n_total:.1f}%)')
    print(f'  极显著 (p<0.001):    {n_highly_sig}/{n_total} ({100*n_highly_sig/n_total:.1f}%)')
    print(f'  Spearman ρ 均值:    {np.mean(spear_rs):.4f} ± {np.std(spear_rs):.4f}')
    print(f'  Spearman ρ 中位数:  {np.median(spear_rs):.4f}')
    print(f'  Spearman ρ 范围:    [{np.min(spear_rs):.4f}, {np.max(spear_rs):.4f}]')
    print(f'  Pearson r 均值:     {np.mean(pear_rs):.4f} ± {np.std(pear_rs):.4f}')

    # Per rock type statistics
    print('\n  按岩石类型:')
    rock_map = defaultdict(list)
    for group_name, corr in corr_results.items():
        for rock in ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']:
            if group_name.startswith(rock):
                rock_map[rock].append(corr['spearman_r'])
                break

    for rock in ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']:
        vals = rock_map.get(rock, [])
        if vals:
            print(f'    {rock:6s}: ρ = {np.mean(vals):.4f} ± {np.std(vals):.4f}  (n={len(vals)})')

    # Expected negative correlation: k↑ → f↓ → ρ should be negative
    # Strongest = most negative (best matches expectation); weakest = closest to 0 or positive (does not match expectation)
    most_negative = min(corr_results.items(), key=lambda x: x[1]['spearman_r'])  # most negative
    most_positive = max(corr_results.items(), key=lambda x: x[1]['spearman_r'])  # most positive
    closest_zero = min(corr_results.items(), key=lambda x: abs(x[1]['spearman_r']))  # closest to zero
    print(f'\n  最强负相关(符合预期): {most_negative[0]} (ρ = {most_negative[1]["spearman_r"]:.4f})')
    print(f'  最强正相关(违反预期): {most_positive[0]} (ρ = {most_positive[1]["spearman_r"]:.4f})')
    print(f'  最弱相关(近零):        {closest_zero[0]} (ρ = {closest_zero[1]["spearman_r"]:.4f})')
    print('=' * 60)


# ══════════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('╔══════════════════════════════════════════════════╗')
    print('║        k–f 相关性检验                           ║')
    print('╚══════════════════════════════════════════════════╝')
    print(f'\n设备: {DEVICE}')
    print(f'数据目录: {SIM_DATA_DIR}')
    print(f'模型路径: {MODEL_PATH}')

    # ---- 1. Load the model ----
    print('\n[1/5] 加载单信号模型...')
    model = load_single_encoder(str(MODEL_PATH), device=DEVICE)
    print(f'  编码器维度: {model.encoder_dim}')

    # ---- 2. Discover the data ----
    print('\n[2/5] 扫描模拟数据...')
    groups = discover_simulation_groups(SIM_DATA_DIR)
    print(f'  发现 {len(groups)} 组岩石-流体组合')
    for name in sorted(groups.keys()):
        print(f'    {name}: {len(groups[name])} 个 k 值')

    # ---- 3. Inference ----
    print('\n[3/5] 模型推理...')
    raw_results = run_inference(model, groups)

    # ---- 4. Scaling ----
    print('\n[4/5] 缩放 & 计算相关性...')
    scaled_results = scale_per_group(raw_results, method='none')
    corr_results = compute_correlations(raw_results)

    # ---- 5. Output ----
    print('\n[5/5] 生成图表和报告...')
    plot_k_f_curves(scaled_results, corr_results)
    plot_correlation_heatmap(corr_results)
    plot_per_rock_type(scaled_results, corr_results)
    save_report(corr_results, scaled_results, raw_results)

    # ---- Summary ----
    print_summary(corr_results, raw_results)

    print(f'\n所有输出已保存至: {OUTPUT_DIR}')
    print('完成!')


if __name__ == '__main__':
    main()
