"""
页岩-石油 波形与 k-f 散点图（期刊投稿图）
============================================
输出 2 幅图:
  1. 合并波形图: 8 通道相互重叠, 三个 k 值 (0.0/0.5/1.0) 分别以
     黑/红/蓝三色绘制, 图例带矩形框, 无图题。
     数据: datas/simulation/页岩_石油_{0.0,0.5,1.0}.csv
  2. 页岩-石油 k-f 散点图 (带线性拟合曲线, 无填充色块)

数据加载参考 seismic/seismic_class.py (seismicData.loadcsv);
绘图风格参考 visualization/plot_noise_augmentation.py
(Times New Roman / 刻度朝内 / 600 dpi TIF + 300 dpi PNG)。
k-f 数据取自 k_f_correlation.py 生成的 correlation_report.csv
(使用 min-max 归一化后的 f 值, 与主图 k_f_curves.png 一致)。

输出 (保存至脚本所在目录):
  - waveform_shale_oil_combined.{tif,png}
  - k_f_scatter_shale_oil.{tif,png}

运行: 在项目根目录下执行 `python k_f相关性检验/plot_shale_oil_waveform_kf.py`
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 项目根目录加入 path, 以便导入 seismic / visualization 模块
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from seismic.seismic_class import seismicData
from visualization.palette import SERIES_COLORS

# ---------- 全局绘图配置 (期刊风格: Times New Roman / 字号统一 / 刻度朝内 / 600 dpi) ----------
# 字号方案与 plot_pearson_heatmap.py / plot_pearson_per_rock_type.py 一致: 基准 9 / 标签 11 / 刻度 9.5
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

# 三色配色: 黑 / 红 / 蓝 分别对应 k = 0.0 / 0.5 / 1.0
# 期刊印刷安全配色: ColorBrewer 红 + Okabe-Ito 蓝 (色盲安全)
K_COLORS = {
    0.0: '#000000',                     # 黑
    0.5: '#E31A1C',                     # 红 (纯正红, ColorBrewer)
    1.0: '#105ca4',      # 蓝 (Okabe-Ito #0072B2)
}
SCATTER_COLOR = SERIES_COLORS['primary']  # 散点: 深蓝 #0072B2
FIT_COLOR = SERIES_COLORS['emphasis']     # 拟合线: 朱红 #D55E00

SIM_DIR = ROOT / 'datas' / 'simulation'
OUTPUT_DIR = Path(__file__).resolve().parent
REPORT_CSV = OUTPUT_DIR / 'correlation_report.csv'

GROUP_NAME = '页岩_石油'
GROUP_LABEL_EN = 'Shale–oil'

# 待绘制波形的 k 值 (合并于同一幅图)
WAVEFORM_KS = [1.0, 0.5, 0.0]


# ══════════════════════════════════════════════════════════════════════════════
#  数据加载
# ══════════════════════════════════════════════════════════════════════════════

def load_waveform(csv_path):
    """用 seismicData 加载仿真波形, 返回 (time_ms, data)。

    data: (n_ch, n_pts), 按全局最大绝对值归一化; time_ms: 毫秒。
    """
    sd = seismicData(str(csv_path))
    time = np.asarray(sd.getTime(), dtype=np.float64)
    data = np.stack([np.asarray(sd.getData(i), dtype=np.float64)
                     for i in range(sd.getDataLen())])
    data = data / (np.max(np.abs(data)) + 1e-8)
    return time * 1e3, data


def load_kf_from_report(csv_path, group_name):
    """从 correlation_report.csv 读取指定组合的 k-f 数据与 Pearson 相关系数。"""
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
#  绘图
# ══════════════════════════════════════════════════════════════════════════════

def plot_waveform_combined(waveforms):
    """合并波形图: 8 通道纵向偏移叠加, 三个 k 值以黑/红/蓝绘制。

    waveforms: {k: (time_ms, data)}, data 已归一化; 无图题, 图例带矩形框。
    """
    n_ch = next(iter(waveforms.values()))[1].shape[0]
    offset = 0.1  # 通道间距（归一化后最大幅值为 1, 留足分离度）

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

    # 图例: 矩形框 (frameon=True / 直角框)
    ax.legend(legend_handles, [f'$k$ = {k:.1f}' for k in WAVEFORM_KS],
              loc='upper right', frameon=True, fancybox=False,
              edgecolor='black', framealpha=1.0, handlelength=1.6,
              ncol=len(WAVEFORM_KS))
    fig.tight_layout()
    return fig


def plot_kf_scatter(kf):
    """k-f 散点图 + 线性拟合曲线 (无填充色块)。"""
    k_vals, f_vals = kf['k_vals'], kf['f_vals']

    # 线性拟合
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

    # 统计信息与图例合并为一体, 外部带矩形框 (title 显示统计量, 条目为图例)
    # 4 行排列: Pearson r / R^2 各占一行, 再加两个图例条目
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
    # ---- 1. 合并波形图 (三个 k 值 黑/红/蓝 叠加) ----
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

    # ---- 2. k-f 散点图 (带拟合曲线, 无填充) ----
    kf = load_kf_from_report(REPORT_CSV, GROUP_NAME)
    print(f'\nk-f 数据: {REPORT_CSV.name} [{GROUP_NAME}] | '
          f'Pearson r = {kf["pearson_r"]:.4f} (p = {kf["pearson_p"]:.2e})')
    fig = plot_kf_scatter(kf)
    save_figure(fig, OUTPUT_DIR / 'k_f_scatter_shale_oil')

    print(f'\n全部完成, 输出目录: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
