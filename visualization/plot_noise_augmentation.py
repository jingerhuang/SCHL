"""
Noise-augmentation waveform visualization (single 2x6 vertical summary panel)
==========================================
Loads simulated waveform data using `seismic/seismic_class.py`
(`data/simulation/砂岩_地层水_1.0.csv`), calls the noise augmentation module in
`pgsn/noise_augmentation.py` with the configuration from `pgsn/config.py` to apply each augmentation separately,
using only the first channel, and assembles all subplots into one 2x6 vertical summary figure:

  - Row 0: left = original waveform (first channel), right = legend (black = original, red = noisy);
  - Rows 1-4: left = original waveform overlaid with noisy waveform, right = zoomed view of the same time window around the main arrival;
  - Row 5: left = overlaid waveforms (after frequency-band masking), right = zoomed spectrum of the masked band;
  - Row order 1-5: amplitude dependent, amplitude scaling, time warping, time jitter, frequency band masking;
  - Full noise augmentation and channel dropout are no longer plotted;
  - Unified line colors: red = noisy, black = original;
  - Font Times New Roman, font sizes matched to figure size.

Illustrative display optimization (because training-level augmentation strength is hard to see by eye):
  - Left-column waveform subplots use the full 0-8 ms time window and fill the frame edge to edge;
  - When USE_DEMO_INTENSITY=True, augmentation strength is amplified for illustration only
    (probability parameters still come from pgsn/config.py; set False to restore the module's default training strength).

Output: `visualization/outputs/noise_augmentation/fig_noise_augmentation_panel`
    - .tif : 600 dpi, LZW compression (for journal submission, Times New Roman font)
    - .png : 300 dpi preview

Run: from the project root, `python visualization/plot_noise_augmentation.py`
"""

import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Add the project root to path so pgsn / seismic modules can be imported
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from seismic.seismic_class import seismicData
from pgsn.noise_augmentation import AdvancedNoiseAugmentor
from pgsn.config import TrainConfig

# ---------- Global plot configuration (journal style: Times New Roman / inward ticks / 600 dpi) ----------
# Figure width ~7.2 in; font sizes calibrated to this width so text scales with the figure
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

# Line colors: black = original, red = noisy
CLEAN_COLOR = 'black'
NOISY_COLOR = 'red'
CH = 0                      # All subplots use only the first channel
ZOOM_HALF_MS = 0.2        # Half-window (ms) of the time-domain zoom; all rows share the same window

DATA_CSV = os.path.join(ROOT, 'data', 'simulation', '砂岩_地层水_1.0.csv')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'outputs', 'noise_augmentation')

# ---- Illustrative display optimization ----
# Training-level strength parameters are very weak (amplitude noise std=0.005, scaling ±5%, jitter ±5 samples),
# so differences are almost invisible at paper-figure size; thus the strength is amplified by default for illustration.
USE_DEMO_INTENSITY = True
DEMO_INTENSITY = {
    'amplitude_noise_base_std': 0.05,          # module default 0.005
    'time_warping_factor': 0.07,               # module default 0.05
    'time_jitter_range': 10,                   # module default 5
    'amplitude_scaling_range': (0.7, 1.4),   # module default (0.95, 1.05)
}
# For the band-masking illustration, no random/proportional band is used: main fixes the band at 3.5±0.5 kHz (see DemoMaskAugmentor)

# Rows 1-5: method name -> (row label, panel type 'time'=time-domain zoom, 'spectrum'=spectrum zoom)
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
    """Load simulated waveforms and normalize to a (1, C, L) tensor (global max-abs normalization)."""
    sd = seismicData(csv_path)
    time = np.asarray(sd.getTime(), dtype=np.float64)
    data = np.stack([np.asarray(sd.getData(i), dtype=np.float64)
                     for i in range(sd.getDataLen())])
    data = data / (np.max(np.abs(data)) + 1e-8)
    x = torch.from_numpy(data).unsqueeze(0).to(device)
    return time, x


def build_augmentor(cfg, demo=USE_DEMO_INTENSITY):
    """Build the augmentor with the noise probability parameters from pgsn/config.py.

    When demo=True, strength parameters are amplified for illustration only (see DEMO_INTENSITY);
    demo=False uses the module's default training-level strength.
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
    """Illustration-only subclass: fixes frequency-band masking to the middle of the signal's main band to show a real band-stop notch.

    The parent class uses a random start; for this data the energy is concentrated at 1-6 kHz, so if the mask band is too wide or starts too low,
    it covers all remaining high frequencies and degrades into a "low-pass" look. Here the start bin is fixed
    (demo_mask_bin, converted by main from the target low frequency), with everything else identical to the parent class.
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
    """Compute the time-domain zoom window and unified vertical range shared by rows 1-4.

    The window is the original waveform main peak ±ZOOM_HALF_MS; the vertical range is the joint range of all curves in that window,
    ensuring all rows' zoom panels share the same window and scale for horizontal comparison.
    """
    t_peak = time_ms[int(np.argmax(np.abs(x)))]
    w0, w1 = t_peak - ZOOM_HALF_MS, t_peak + ZOOM_HALF_MS
    # print(f'Time-domain zoom window: {w0:.2f} - {w1:.2f} ms')
    w0,w1 = int(w0*10)/10,int(w1*10)/10
    m = (time_ms >= w0) & (time_ms <= w1)
    lo = min(float(x[m].min()),
             *[float(y[m].min()) for y in y_list])
    hi = max(float(x[m].max()),
             *[float(y[m].max()) for y in y_list])
    pad = 0.10 * (hi - lo + 1e-12)
    return w0, w1, lo - pad, hi + pad


def style_time_axes(ax):
    """Unified style for time-domain subplots: hide y ticks, unify vertical range."""
    ax.set_yticks([])
    ax.set_ylim(-1.18, 1.18)


def draw_original_row(ax, time_ms, x):
    """Row 0 left: first-channel original waveform (full 0-8 ms time window)."""
    ax.plot(time_ms, x, color=CLEAN_COLOR, linewidth=1.0)
    ax.set_xlim(time_ms[0], time_ms[-1])
    style_time_axes(ax)


def draw_legend_row(ax):
    """Row 0 right: legend (black = original, red = noisy)."""
    handles = [
        Line2D([0], [0], color=CLEAN_COLOR, linewidth=1.6, label='Original'),
        Line2D([0], [0], color=NOISY_COLOR, linewidth=1.0, label='Noisy'),
    ]
    ax.add_line(Line2D([], [], visible=False))  # Placeholder to keep autoscale working
    ax.legend(handles=handles, loc='center', fontsize=13,
              handlelength=3.0, borderaxespad=0.0,
              frameon=True, edgecolor='black', framealpha=1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_time_row(axl, axr, time_ms, x, y, zoom):
    """Rows 1-4: left = overlaid waveforms (full time window), right = zoomed view of the same time window."""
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
    """Row 5: left = overlaid waveforms (full time window), right = zoomed magnitude spectrum of the masked band."""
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
    """Save journal-quality TIF (600 dpi, LZW) and preview PNG (300 dpi)."""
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
        # Fix frequency-band masking at 3.5±0.5 kHz (3.0-4.0 kHz) to show a real band-stop notch
        dt_s = (time_ms[1] - time_ms[0]) * 1e-3
        df_hz = 1.0 / (len(time_ms) * dt_s)
        aug.demo_mask_bin = int(round(3000.0 / df_hz))
        aug.demo_mask_width = int(round(1000.0 / df_hz))

    x_ch = x.squeeze(0).cpu().numpy()[CH]

    # ---- Apply augmentation row by row (y is not normalized separately, keeping the same scale as x) ----
    noisy = []
    for method_name, _label, _kind in AUGMENT_CASES:
        y = getattr(aug, method_name)(x)
        noisy.append(y.squeeze(0).cpu().numpy()[CH])

    zoom = compute_zoom(time_ms, x_ch, noisy[:4])  # Time-domain rows share the same window/scale

    # ---- 2x6 vertical summary figure ----
    fig, axes = plt.subplots(
        6, 2, figsize=(7.4, 10.2), sharex=False,
        gridspec_kw={'width_ratios': [4, 1.0],
                     'wspace': 0.07, 'hspace': 0.3})

    # Row 0: left = original waveform, right = legend
    draw_original_row(axes[0, 0], time_ms, x_ch)
    draw_legend_row(axes[0, 1])

    # Rows 1-5
    for r, (_method, _label, kind) in enumerate(AUGMENT_CASES, start=1):
        axl, axr = axes[r]
        y_ch = noisy[r - 1]
        if kind == 'time':
            draw_time_row(axl, axr, time_ms, x_ch, y_ch, zoom)
        else:
            draw_spectrum_row(axl, axr, time_ms, x_ch, y_ch)

    # Set the layout first, then place row labels and panel tags using the final coordinates
    fig.subplots_adjust(left=0.078, right=0.99, top=0.975, bottom=0.052)

    # Row labels (left of each row) and panel tags
    for r in range(6):
        pos = axes[r, 0].get_position()
        fig.text(0.030, (pos.y0 + pos.y1) / 2, ROW_LABELS[r],
                 rotation=90, va='center', ha='left', fontsize=11)
        fig.text(0.008, pos.y1 + 0.010,
                 f'({PANEL_TAG[r]})', fontsize=11)

    # Bottom-row axis labels: left column is time domain, right column row 5 is spectrum
    axes[5, 0].set_xlabel('Time (ms)')
    # axes[5, 0].set_ylabel('Normalized amplitude')
    axes[5, 1].set_xlabel('Frequency (kHz)')
    for r in range(1, 5):
        axes[r, 1].set_xlabel('Time (ms)')
    save_figure(fig, os.path.join(OUT_DIR, 'fig_noise_augmentation_panel'))

    print(f'\n全部完成，输出目录: {OUT_DIR}')


if __name__ == '__main__':
    main()
