"""
留一井交叉验证结果可视化（统一配色）
=====================================
使用 visualization/palette.py 的 Okabe-Ito 色盲安全统一配色，绘制
cv_auprc_bars（各井 AUPRC 柱 + 随机基线 + Lift 右轴折线），
同一内容保存两种格式：
  - .png 预览图
  - .tif 期刊规格（180 mm 双栏宽、600 dpi、LZW）
井名一律匿名化为 X1..Xn（见 well_alias.py），绝不输出真实井名。

用法:
    python cross_validation/visualize_cv_results.py
    python cross_validation/visualize_cv_results.py --cv_dir <交叉验证输出目录>
"""
import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

# 项目根目录加入 sys.path，以便导入统一配色
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from visualization.palette import SERIES_COLORS  # noqa: E402
from well_alias import (alias as _alias, build_alias,  # noqa: E402
                        short_name as _short_name)

# 期刊要求：Times New Roman 衬线字体，数学符号使用 STIX（与 Times 兼容）
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7.5,               # 全图统一字号（与 180 mm 幅面匹配）
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,             # 嵌入 TrueType，避免期刊系统字体替换
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
    'xtick.direction': 'in', 'ytick.direction': 'in',
})

PRIMARY = SERIES_COLORS['primary']      # '#0072B2'
EMPHASIS = SERIES_COLORS['emphasis']    # '#D55E00' 强调

# 井显示顺序(短井名); 留空则按折结果原顺序
WELL_ORDER = []


def short_well_name(name: str) -> str:
    """去掉井名冗余后缀（如 _主方向_0），便于图内显示。"""
    return _short_name(name)


def well_label(name: str, table: dict = None) -> str:
    """井名 → 匿名编号 X1..Xn（table 由 build_alias 生成）。

    涉密: 表内未登记的现场井返回 'X?', 绝不回退为真实井名。
    """
    return _alias(name, table)


def sort_folds_by_order(fold_results: list) -> list:
    """按 WELL_ORDER 重排折结果；未列出的井保持原顺序。"""
    by_short = {short_well_name(r['holdout_well']): r for r in fold_results}
    ordered = [by_short[n] for n in WELL_ORDER if n in by_short]
    ordered += [r for r in fold_results
                if short_well_name(r['holdout_well']) not in WELL_ORDER]
    return ordered


def load_summary(cv_dir: str):
    with open(os.path.join(cv_dir, 'cv_summary.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def plot_auprc_dual_bars(fold_results, out_stem: str):
    """AUPRC 柱 + 随机基线 + AUPRC_lift 右轴折线。

    同一图形同尺寸保存 out_stem.png 与 out_stem.tif
    （180 mm 双栏宽、600 dpi，TIFF 附加 LZW 压缩）。
    """
    alias_table = build_alias([r['holdout_well'] for r in fold_results])
    wells = [well_label(r['holdout_well'], alias_table) for r in fold_results]
    auprcs = [r['AUPRC'] for r in fold_results]
    norms = [r['AUPRC_norm'] for r in fold_results]
    pos_rates = [r['pos_rate'] for r in fold_results]
    lifts = [a / p if p > 0 else 0.0 for a, p in zip(auprcs, pos_rates)]
    x = np.arange(len(wells))
    bar_w = 0.75

    fig, ax = plt.subplots(figsize=(5, 3))

    # --- 左轴: AUPRC 柱 (PRIMARY blue) ---
    ax.bar(x, auprcs, bar_w, color=PRIMARY, alpha=0.88, edgecolor='white',
           linewidth=0.3, label='AUPRC (bar)\nAUPRC_norm (parenth)', zorder=3)
    # pos_rate 随机基线（柱上浅灰虚线段，图例中以黑色虚线表示）
    tick_half = bar_w / 2
    for xi, p in zip(x, pos_rates):
        ax.plot([xi - tick_half, xi + tick_half], [p, p],
                color='#D0D0D0', linewidth=0.8, linestyle='--', zorder=4)
    ax.plot([], [], color='black', linewidth=0.8, linestyle='--',
            label='Random baseline')

    # 柱顶数值: AUPRC (AUPRC_norm)
    for xi, a, n in zip(x, auprcs, norms):
        ax.text(xi, a + 0.015, f'{a:.3f}\n({n:.3f})', ha='center', va='bottom',
                fontweight='bold', linespacing=0.95, zorder=5)

    # --- 右轴: AUPRC_lift 折线 (EMPHASIS vermillion) ---
    ax2 = ax.twinx()
    ax2.plot(x, lifts, color=EMPHASIS, marker='D', markersize=4,
             linewidth=1.0, zorder=6, label='AUPRC_lift')
    for i, (xi, lf) in enumerate(zip(x, lifts)):
        # 仅局部低谷下移标签，其余上移
        left = lifts[i - 1] if i > 0 else lf + 1
        right = lifts[i + 1] if i < len(lifts) - 1 else lf + 1
        dy = -0.22 if (lf < left and lf < right) else 0.08
        ax2.text(xi + 0.12, lf + dy, f'{lf:.1f}', ha='left', color=EMPHASIS,
                 fontweight='bold', zorder=7,
                 path_effects=[pe.withStroke(linewidth=0.6, foreground='white')])

    # --- 轴装饰（收紧刻度/标签间距） ---
    ax.set_xticks(x)
    ax.set_xticklabels(wells)
    ax.set_ylabel('AUPRC', color=PRIMARY, labelpad=1)
    ax.set_ylim(0, 1.0)                      # 顶部留白容纳右上角图例
    ax2.set_ylabel('AUPRC_lift', color=EMPHASIS, labelpad=1)
    ax2.set_ylim(0, 4.5)
    ax2.spines['right'].set_color(EMPHASIS)
    ax2.spines['top'].set_visible(False)
    ax.tick_params(axis='y', labelcolor=PRIMARY, pad=1)
    ax.tick_params(axis='x', pad=1)
    ax2.tick_params(axis='y', labelcolor=EMPHASIS, pad=1)

    # --- 图例: 纵向三行带矩形边框，置于轴内右上角 ---
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper right', framealpha=0.95,
              edgecolor='0.5', borderpad=0.3, handlelength=1.5,
              handletextpad=0.4, labelspacing=0.25)
    ax.grid(True, axis='y', alpha=0.25, linestyle=':', linewidth=0.4)
    ax.set_axisbelow(True)

    fig.tight_layout(pad=0.1)
    # 两格式内容一致；TIFF 不裁边以保持 180 mm 物理尺寸
    fig.savefig(out_stem + '.png', dpi=600)
    fig.savefig(out_stem + '.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    print(f'[Saved] {out_stem}.png / .tif')


def main():
    parser = argparse.ArgumentParser(description='留一井交叉验证结果可视化（统一配色）')
    parser.add_argument('--cv_dir', type=str, default=None,
                        help='交叉验证输出目录 (默认 cross_validation/outputs/cross_validation)')
    args = parser.parse_args()

    cv_dir = args.cv_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'outputs', 'cross_validation')
    if not os.path.exists(os.path.join(cv_dir, 'cv_summary.json')):
        print(f'[错误] 未找到 cv_summary.json: {cv_dir}')
        sys.exit(1)

    summary = load_summary(cv_dir)
    folds = sort_folds_by_order(summary['folds'])
    overall = summary['overall']
    alias_table = build_alias([r['holdout_well'] for r in folds])

    print(f'结果目录: {cv_dir}')
    print(f'折数: {len(folds)}, 总体 AUPRC={overall["AUPRC"]:.4f}, '
          f'AUPRC_norm={overall["AUPRC_norm"]:.4f}')
    print('井显示顺序: ' + ' → '.join(
        well_label(r['holdout_well'], alias_table) for r in folds))

    plot_auprc_dual_bars(folds, os.path.join(cv_dir, 'cv_auprc_bars'))
    print('可视化完成!')


if __name__ == '__main__':
    main()
