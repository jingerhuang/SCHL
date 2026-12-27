"""
k-f 相关性检验 — 验证模型输出的非均匀性系数 f 与模拟参数 k 之间的单调关系。

原理:
    模拟数据使用 k 参数控制介质非均匀性:
      σ(x,y) = r · [1−u(x,y)] · |1−u(x,y)|^((1−k)/k)
    - k→0: 指数→∞, 非均匀性最强
    - k=1: 指数=0, 完全均匀 (无额外扰动)
    因此预期: k 越大 → f 越小 (负相关)。

数据:
    32 组岩石-流体组合 (8 岩性 × 4 流体), 每组 11 个 k 值 (0.0~1.0)。
    每个样本为 (8, 400) 的 8 通道声波波形 .npy 文件。

输出:
    - k_f_curves.png:  每条曲线一个"井"(岩石-流体组合), f 经 min-max 缩放
    - k_f_heatmap.png: 每组的 k-f Spearman 相关系数热力图
    - correlation_report.csv: 完整统计表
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

# 中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# 确保项目根目录在 path 中
_PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJ_ROOT))

from pgsn.single_signal_model import load_single_encoder

# ══════════════════════════════════════════════════════════════════════════════
#  配置
# ══════════════════════════════════════════════════════════════════════════════

# 模拟数据目录: 每个子文件夹 = 一个岩石-流体组合, 内含 11 个 k 值 .npy 文件
SIM_DATA_DIR = _PROJ_ROOT / 'data' / 'preprocess' / 'simulation'

# 单信号模型路径
MODEL_PATH = _PROJ_ROOT / 'pgsn' / 'outputs' / 'single_encoder.pth'

# 输出目录 (脚本所在目录)
OUTPUT_DIR = Path(__file__).resolve().parent

# K 值列表
K_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# 推理设备
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 图表配色（统一来自 visualization/palette.py：Okabe-Ito 色盲安全色板）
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
#  数据加载
# ══════════════════════════════════════════════════════════════════════════════

def discover_simulation_groups(data_dir: Path) -> dict:
    """
    扫描 simulation 目录, 返回 {group_name: {k_value: file_path}}。

    每个子文件夹为一个岩石-流体组合 (视为一口"井")。
    """
    groups = {}
    for subdir in sorted(data_dir.iterdir()):
        if not subdir.is_dir():
            continue
        group_name = subdir.name
        k_files = {}
        for k in K_VALUES:
            # 文件名格式: 泥岩_水_0.3.npy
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
    """加载单个 .npy 波形文件 → (8, 400) float32。"""
    data = np.load(file_path)
    # 确保形状正确
    if data.ndim == 1:
        data = data.reshape(8, -1)
    return data.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  模型推理
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(model, groups: dict) -> dict:
    """
    对所有样本运行单信号模型推理。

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
#  缩放
# ══════════════════════════════════════════════════════════════════════════════

def scale_per_group(results: dict, method: str = 'none') -> dict:
    """
    对每个"井"的 f 值进行缩放，消除绝对量级差异，聚焦 k-f 趋势。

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
#  相关性计算
# ══════════════════════════════════════════════════════════════════════════════

def compute_correlations(results: dict) -> dict:
    """
    对每个"井"计算 k 与 f 的 Spearman 和 Pearson 相关系数。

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
#  可视化
# ══════════════════════════════════════════════════════════════════════════════

def plot_k_f_curves(scaled_results: dict, corr_results: dict):
    """
    主图: 归一化到 [0,1] 后按岩石类型分组展示，突出相关性形状。
    左图: 8 个子图 (每个岩石类型一个)，每个子图 4 条流体曲线。
    右图: 热力图摘要 Spearman rho。
    """
    rock_types = ['泥岩', '煤岩', '玄武岩', '花岗岩', '石灰岩', '砂岩', '白云岩', '页岩']
    fluid_types = ['水', '石油', '天然气', '地层水']
    fluid_linestyles = {'水': '-', '石油': '--', '天然气': '-.', '地层水': ':'}
    rock_colors = [COLORS[i] for i in range(len(rock_types))]

    fig = plt.figure(figsize=(18, 10))

    # ── 左区: 8 子图 (2 列 x 4 行) ──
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
            # 归一化到 [0, 1]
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

    # ── 右区: 热力图摘要 ──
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

    # ── 右区底部: 图例说明 ──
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

    # 构建热力图矩阵
    heatmap = np.full((len(rock_types), len(fluid_types)), np.nan)
    annot = [['' for _ in fluid_types] for _ in rock_types]

    for group_name, corr in corr_results.items():
        # 从组名中解析岩石和流体 (格式: {rock}_{fluid})
        for rock in rock_types:
            if group_name.startswith(rock):
                ri = rock_types.index(rock)
                # 精确提取流体名: 去掉岩石前缀和后面的下划线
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

    # 标注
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
    按岩石类型分组子图: 每行一种岩石, 4 列 = 4 种流体。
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

                # 趋势线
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
#  CSV 报告
# ══════════════════════════════════════════════════════════════════════════════

def save_report(corr_results: dict, scaled_results: dict, raw_results: dict):
    """保存完整的相关性分析报告到 CSV。"""
    import csv

    out_path = OUTPUT_DIR / 'correlation_report.csv'
    rows = []

    # 按岩石类型排序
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
#  汇总统计
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(corr_results: dict, raw_results: dict):
    """打印汇总统计信息。"""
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

    # 按岩石类型分组统计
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

    # 预期负相关: k↑ → f↓ → ρ应为负
    # 最强 = 最负 (最符合预期); 最弱 = 最接近0 或 正相关 (不符合预期)
    most_negative = min(corr_results.items(), key=lambda x: x[1]['spearman_r'])  # 最负
    most_positive = max(corr_results.items(), key=lambda x: x[1]['spearman_r'])  # 最正
    closest_zero = min(corr_results.items(), key=lambda x: abs(x[1]['spearman_r']))  # 最接近0
    print(f'\n  最强负相关(符合预期): {most_negative[0]} (ρ = {most_negative[1]["spearman_r"]:.4f})')
    print(f'  最强正相关(违反预期): {most_positive[0]} (ρ = {most_positive[1]["spearman_r"]:.4f})')
    print(f'  最弱相关(近零):        {closest_zero[0]} (ρ = {closest_zero[1]["spearman_r"]:.4f})')
    print('=' * 60)


# ══════════════════════════════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('╔══════════════════════════════════════════════════╗')
    print('║        k–f 相关性检验                           ║')
    print('╚══════════════════════════════════════════════════╝')
    print(f'\n设备: {DEVICE}')
    print(f'数据目录: {SIM_DATA_DIR}')
    print(f'模型路径: {MODEL_PATH}')

    # ---- 1. 加载模型 ----
    print('\n[1/5] 加载单信号模型...')
    model = load_single_encoder(str(MODEL_PATH), device=DEVICE)
    print(f'  编码器维度: {model.encoder_dim}')

    # ---- 2. 发现数据 ----
    print('\n[2/5] 扫描模拟数据...')
    groups = discover_simulation_groups(SIM_DATA_DIR)
    print(f'  发现 {len(groups)} 组岩石-流体组合')
    for name in sorted(groups.keys()):
        print(f'    {name}: {len(groups[name])} 个 k 值')

    # ---- 3. 推理 ----
    print('\n[3/5] 模型推理...')
    raw_results = run_inference(model, groups)

    # ---- 4. 缩放 ----
    print('\n[4/5] 缩放 & 计算相关性...')
    scaled_results = scale_per_group(raw_results, method='none')
    corr_results = compute_correlations(raw_results)

    # ---- 5. 输出 ----
    print('\n[5/5] 生成图表和报告...')
    plot_k_f_curves(scaled_results, corr_results)
    plot_correlation_heatmap(corr_results)
    plot_per_rock_type(scaled_results, corr_results)
    save_report(corr_results, scaled_results, raw_results)

    # ---- 汇总 ----
    print_summary(corr_results, raw_results)

    print(f'\n所有输出已保存至: {OUTPUT_DIR}')
    print('完成!')


if __name__ == '__main__':
    main()
