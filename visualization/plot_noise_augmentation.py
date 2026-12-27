"""
噪声增强波形可视化（单张 2x6 竖排汇总图）
==========================================
使用 `seismic/seismic_class.py` 加载仿真波形数据
(`data/simulation/砂岩_地层水_1.0.csv`)，按 `pgsn/config.py` 的配置调用
`pgsn/noise_augmentation.py` 中的噪声增强模块分别加噪，
仅取第一通道，全部子图汇总到一张 2x6 竖排图中：

  - 第 0 排：左 = 原始波形（第一通道），右 = 图例（黑 = 原始，红 = 加噪后）；
  - 第 1-4 排：左 = 原始波形叠合加噪波形，右 = 主波至相同时窗局部放大；
  - 第 5 排：左 = 波形叠合（频域遮罩后），右 = 遮罩频带局部放大频谱；
  - 1-5 排顺序：幅值依赖、幅度缩放、时序扭曲、时域抖动、频域遮罩；
  - 不再绘制全加噪与通道遮盖加噪；
  - 线条颜色统一：红 = 加噪后，黑 = 原始；
  - 字体 Times New Roman，字号与图幅尺寸匹配。

示意性显示优化（针对训练级增强强度肉眼难辨的问题）：
  - 左列波形子图使用完整 0-8 ms 时窗并顶满首尾边框；
  - USE_DEMO_INTENSITY=True 时放大增强强度仅供示意
    （概率参数仍取自 pgsn/config.py；置 False 恢复模块默认训练强度）。

输出: `visualization/outputs/noise_augmentation/fig_noise_augmentation_panel`
    - .tif : 600 dpi, LZW 压缩（期刊投稿用, Times New Roman 字体）
    - .png : 300 dpi 预览

运行: 在项目根目录下执行 `python visualization/plot_noise_augmentation.py`
"""

import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# 项目根目录加入 path, 以便导入 pgsn / seismic 模块
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from seismic.seismic_class import seismicData
from pgsn.noise_augmentation import AdvancedNoiseAugmentor
from pgsn.config import TrainConfig

# ---------- 全局绘图配置 (期刊风格: Times New Roman / 刻度朝内 / 600 dpi) ----------
# 图幅约 7.2 in 宽，字号按此宽度标定，保证图与文字的尺寸关系
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'axes.linewidth': 0.8,
    'lines.linewidth': 0.9,
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.unicode_minus': False,
    'legend.fontsize': 11,
    'legend.frameon': False,
})

# 线条颜色：黑 = 原始，红 = 加噪后
CLEAN_COLOR = 'black'
NOISY_COLOR = 'red'
CH = 0                      # 全部子图仅使用第一通道
ZOOM_HALF_MS = 0.2        # 时域放大图半时窗 (ms)，各行共用同一时窗

DATA_CSV = os.path.join(ROOT, 'data', 'simulation', '砂岩_地层水_1.0.csv')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'outputs', 'noise_augmentation')

# ---- 示意性显示优化 ----
# 训练级强度参数极弱（幅值噪声 std=0.005、缩放 ±5%、抖动 ±5 点），
# 在论文示意图尺寸下差异几乎不可见，故默认放大强度仅供示意。
USE_DEMO_INTENSITY = True
DEMO_INTENSITY = {
    'amplitude_noise_base_std': 0.05,          # 模块默认 0.005
    'time_warping_factor': 0.07,               # 模块默认 0.05
    'time_jitter_range': 10,                   # 模块默认 5
    'amplitude_scaling_range': (0.7, 1.4),   # 模块默认 (0.95, 1.05)
}
# 频带掩蔽示意不用随机/比例掩带：main 将掩带固定为 3.5±0.5 kHz（见 DemoMaskAugmentor）

# 1-5 排: 方法名 -> (行标签, 面板类型 'time'=时域放大, 'spectrum'=频谱放大)
AUGMENT_CASES = [
    ('amplitude_dependent_noise', 'Amplitude dependent', 'time'),
    ('amplitude_scaling',         'Amplitude scaling',   'time'),
    ('time_warping',              'Time warping',        'time'),
    ('time_jitter',               'Time jitter',         'time'),
    ('frequency_band_masking',    'Frequency masking',   'spectrum'),
]
ROW_LABELS = ['Original'] + [c[1] for c in AUGMENT_CASES]
PANEL_TAG = list('abcdef')


def load_waveform_tensor(csv_path, device):
    """加载仿真波形并归一化为 (1, C, L) tensor（全局最大绝对值归一化）。"""
    sd = seismicData(csv_path)
    time = np.asarray(sd.getTime(), dtype=np.float64)
    data = np.stack([np.asarray(sd.getData(i), dtype=np.float64)
                     for i in range(sd.getDataLen())])
    data = data / (np.max(np.abs(data)) + 1e-8)
    x = torch.from_numpy(data).unsqueeze(0).to(device)
    return time, x


def build_augmentor(cfg, demo=USE_DEMO_INTENSITY):
    """按 pgsn/config.py 的噪声概率参数构造增强器。

    demo=True 时放大强度参数仅供示意（见 DEMO_INTENSITY）；
    demo=False 使用模块默认的训练级强度。
    """
    kwargs = dict(
        amplitude_noise_prob=cfg.amplitude_noise_prob,
        channel_dropout_prob=cfg.channel_dropout_prob,
        time_warping_prob=cfg.time_warping_prob,
        time_jitter_prob=cfg.time_jitter_prob,
        amplitude_scaling_prob=cfg.amplitude_scaling_prob,
        frequency_masking_prob=cfg.frequency_masking_prob,
    )
    if demo:
        kwargs.update(DEMO_INTENSITY)
    return DemoMaskAugmentor(**kwargs)


class DemoMaskAugmentor(AdvancedNoiseAugmentor):
    """示意专用子类：将频带掩蔽固定到信号主带中部，呈现真实带阻缺口。

    父类为随机起点；本数据能量集中于 1-6 kHz，若掩带过宽或起点偏低，
    会把信号剩余高频全部覆盖而退化为“低通”观感。此处固定起点 bin
    （demo_mask_bin，由 main 按目标低频换算），其余与父类完全一致。
    """
    demo_mask_bin = None
    demo_mask_width = None

    def frequency_band_masking(self, x):
        if self.demo_mask_bin is None:
            return super().frequency_band_masking(x)
        B, C, L = x.shape
        xf = torch.fft.rfft(x, dim=-1)
        freq_len = xf.shape[-1]
        if self.demo_mask_width is not None:
            mask_width = self.demo_mask_width
        else:
            mask_width = max(1, int(freq_len * self.frequency_mask_ratio))
        if mask_width >= freq_len - 1:
            return x
        start_idx = torch.full((B,), self.demo_mask_bin, dtype=torch.long,
                               device=x.device)
        freq_range = torch.arange(freq_len, device=x.device).unsqueeze(0)
        in_band = (freq_range >= start_idx.unsqueeze(1)) & \
                  (freq_range < (start_idx + mask_width).unsqueeze(1))
        mask = (~in_band).to(x.dtype).unsqueeze(1)
        return torch.fft.irfft(xf * mask, n=L, dim=-1)


def compute_zoom(time_ms, x, y_list):
    """计算第 1-4 排共用的时域放大时窗与统一纵轴范围。

    时窗取原始波形主峰 ±ZOOM_HALF_MS；纵轴按该窗内全部曲线联合取值，
    保证各排放大图完全同窗同尺度，便于横向对比。
    """
    t_peak = time_ms[int(np.argmax(np.abs(x)))]
    w0, w1 = t_peak - ZOOM_HALF_MS, t_peak + ZOOM_HALF_MS
    # print(f'时域放大时窗: {w0:.2f} - {w1:.2f} ms')
    w0,w1 = int(w0*10)/10,int(w1*10)/10
    m = (time_ms >= w0) & (time_ms <= w1)
    lo = min(float(x[m].min()),
             *[float(y[m].min()) for y in y_list])
    hi = max(float(x[m].max()),
             *[float(y[m].max()) for y in y_list])
    pad = 0.10 * (hi - lo + 1e-12)
    return w0, w1, lo - pad, hi + pad


def style_time_axes(ax):
    """时域子图统一样式：隐藏 y 刻度、统一纵轴范围。"""
    ax.set_yticks([])
    ax.set_ylim(-1.18, 1.18)


def draw_original_row(ax, time_ms, x):
    """第 0 排左：第一通道原始波形（完整 0-8 ms 时窗）。"""
    ax.plot(time_ms, x, color=CLEAN_COLOR, linewidth=1.0)
    ax.set_xlim(time_ms[0], time_ms[-1])
    style_time_axes(ax)


def draw_legend_row(ax):
    """第 0 排右：图例（黑 = 原始，红 = 加噪后）。"""
    handles = [
        Line2D([0], [0], color=CLEAN_COLOR, linewidth=1.6, label='Original'),
        Line2D([0], [0], color=NOISY_COLOR, linewidth=1.0, label='Noisy'),
    ]
    ax.add_line(Line2D([], [], visible=False))  # 占位，保证 autoscale 正常
    ax.legend(handles=handles, loc='center', fontsize=13,
              handlelength=3.0, borderaxespad=0.0,
              frameon=True, edgecolor='black', framealpha=1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_time_row(axl, axr, time_ms, x, y, zoom):
    """第 1-4 排：左 = 波形叠合（完整时窗），右 = 相同时窗局部放大。"""
    axl.plot(time_ms, x, color=CLEAN_COLOR, linewidth=1.3, zorder=2)
    axl.plot(time_ms, y, color=NOISY_COLOR, linewidth=0.7, zorder=3)
    axl.set_xlim(time_ms[0], time_ms[-1])
    style_time_axes(axl)

    w0, w1, lo, hi = zoom
    m = (time_ms >= w0) & (time_ms <= w1)
    axr.plot(time_ms[m], x[m], color=CLEAN_COLOR, linewidth=1.3, zorder=2)
    axr.plot(time_ms[m], y[m], color=NOISY_COLOR, linewidth=0.7, zorder=3)
    axr.set_xlim(w0, w1)
    axr.set_ylim(lo, hi)
    axr.set_yticks([])


def draw_spectrum_row(axl, axr, time_ms, x, y,
                      f_max_khz=8.0, zoom_band=(2, 5)):
    """第 5 排：左 = 波形叠合（完整时窗），右 = 遮罩频带局部放大幅值谱。"""
    axl.plot(time_ms, x, color=CLEAN_COLOR, linewidth=1.3, zorder=2)
    axl.plot(time_ms, y, color=NOISY_COLOR, linewidth=0.7, zorder=3)
    axl.set_xlim(time_ms[0], time_ms[-1])
    style_time_axes(axl)

    dt_s = (time_ms[1] - time_ms[0]) * 1e-3
    freqs = np.fft.rfftfreq(time_ms.size, d=dt_s) / 1e3  # kHz
    spec_c = np.abs(np.fft.rfft(x))
    spec_n = np.abs(np.fft.rfft(y))
    scale = max(float(spec_c.max()), float(spec_n.max())) + 1e-12
    spec_c, spec_n = spec_c / scale, spec_n / scale

    m_full = freqs <= f_max_khz
    axr.plot(freqs[m_full], spec_c[m_full], color=CLEAN_COLOR,
             linewidth=1.3, zorder=2)
    axr.plot(freqs[m_full], spec_n[m_full], color=NOISY_COLOR,
             linewidth=0.8, zorder=3)
    axr.set_xlim(*zoom_band)
    band = (freqs >= zoom_band[0]) & (freqs <= zoom_band[1])
    lo = min(float(spec_c[band].min()), float(spec_n[band].min()))
    hi = max(float(spec_c[band].max()), float(spec_n[band].max()))
    pad = 0.08 * (hi - lo + 1e-12)
    axr.set_ylim(lo - pad, hi + pad)
    axr.set_yticks([])


def save_figure(fig, out_base):
    """保存期刊级 TIF (600 dpi, LZW) 与预览 PNG (300 dpi)。"""
    tif_path = out_base + '.tif'
    png_path = out_base + '.png'
    fig.savefig(tif_path, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f'已保存: {tif_path}')
    print(f'已保存: {png_path}')


def main():
    cfg = TrainConfig()
    torch.manual_seed(42)
    device = torch.device(cfg.device
                          if torch.cuda.is_available() else 'cpu')
    print(f'运行设备: {device}')

    os.makedirs(OUT_DIR, exist_ok=True)

    time, x = load_waveform_tensor(DATA_CSV, device)
    time_ms = time * 1e3
    print(f'数据: {DATA_CSV}\n'
          f'通道数: {x.shape[1]}, 采样点数: {x.shape[2]}, '
          f'时间范围: {time_ms[0]:.3f} - {time_ms[-1]:.3f} ms')

    aug = build_augmentor(cfg)
    if USE_DEMO_INTENSITY:
        print('注意: 使用放大后的示意强度 (USE_DEMO_INTENSITY=True)')
        # 将频带掩蔽固定为 3.5±0.5 kHz（3.0–4.0 kHz），呈现真实带阻缺口
        dt_s = (time_ms[1] - time_ms[0]) * 1e-3
        df_hz = 1.0 / (len(time_ms) * dt_s)
        aug.demo_mask_bin = int(round(3000.0 / df_hz))
        aug.demo_mask_width = int(round(1000.0 / df_hz))

    x_ch = x.squeeze(0).cpu().numpy()[CH]

    # ---- 逐行加噪（不对 y 独立归一化，与 x 保持同一尺度） ----
    noisy = []
    for method_name, _label, _kind in AUGMENT_CASES:
        y = getattr(aug, method_name)(x)
        noisy.append(y.squeeze(0).cpu().numpy()[CH])

    zoom = compute_zoom(time_ms, x_ch, noisy[:4])  # 时域行共用同一时窗/尺度

    # ---- 2x6 竖排汇总图 ----
    fig, axes = plt.subplots(
        6, 2, figsize=(7.4, 10.2), sharex=False,
        gridspec_kw={'width_ratios': [4, 1.0],
                     'wspace': 0.07, 'hspace': 0.3})

    # 第 0 排：左 = 原始波形，右 = 图例
    draw_original_row(axes[0, 0], time_ms, x_ch)
    draw_legend_row(axes[0, 1])

    # 第 1-5 排
    for r, (_method, _label, kind) in enumerate(AUGMENT_CASES, start=1):
        axl, axr = axes[r]
        y_ch = noisy[r - 1]
        if kind == 'time':
            draw_time_row(axl, axr, time_ms, x_ch, y_ch, zoom)
        else:
            draw_spectrum_row(axl, axr, time_ms, x_ch, y_ch)

    # 先定布局，再按最终坐标放置行标签与子图编号
    fig.subplots_adjust(left=0.078, right=0.99, top=0.975, bottom=0.052)

    # 行标签（每排左侧）与子图编号
    for r in range(6):
        pos = axes[r, 0].get_position()
        fig.text(0.030, (pos.y0 + pos.y1) / 2, ROW_LABELS[r],
                 rotation=90, va='center', ha='left', fontsize=11)
        fig.text(0.008, pos.y1 + 0.010,
                 f'({PANEL_TAG[r]})', fontsize=11)

    # 底排坐标轴标签：左列时域，右列第 5 排为频谱
    axes[5, 0].set_xlabel('Time (ms)')
    # axes[5, 0].set_ylabel('Normalized amplitude')
    axes[5, 1].set_xlabel('Frequency (kHz)')
    for r in range(1, 5):
        axes[r, 1].set_xlabel('Time (ms)')
    save_figure(fig, os.path.join(OUT_DIR, 'fig_noise_augmentation_panel'))

    print(f'\n全部完成，输出目录: {OUT_DIR}')


if __name__ == '__main__':
    main()
