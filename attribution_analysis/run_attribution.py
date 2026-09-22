"""
输入信号信息权重热点图分析 — 基于 v1 训练好的权重
====================================================

目的: 解析 PhysicsGuidedSiameseNet 的非均匀性评价值
      R = f_post / f_pre  (log_R = log_f_post − log_f_pre)
      究竟由输入信号的哪部分信息驱动。

归因方法:
  1. Integrated Gradients (IG) — 以零信号为基线, 在归一化后的 16ch×400
     输入上积分梯度, 满足完备性公理 (归因总和 = 输出变化量)。
  2. Gradient × Input 显著图   — 单步快速归因, 作为 IG 的交叉验证。
  3. 物理特征通道归因           — 对提取器输出的 56ch 物理特征求梯度,
     按 7 类物理信息聚合: 原始波形 / 滑动RMS / Hilbert包络 / 包络斜率 /
     瞬时频率 / 对数包络 / 包络平方。
  4. 滑窗遮挡 (Occlusion)       — 逐时间窗置零, 以输出变化量衡量时间重要性,
     不依赖梯度的行为级验证。

注: 模型内部对 pre/post 各做 abs-max 归一化 (尺度不变), 直接对原始输入求
    梯度会因欧拉齐次定理导致 Grad×Input≈0。故所有归因均在"归一化后信号"
    上计算 —— 即网络真正"看到"的波形, 物理可解释性不变。

输出: attribution_analysis/outputs/ 下的热点图 (TIFF, 300 dpi, LZW 压缩)
      与控制台统计摘要。图片用于期刊出版: Times New Roman 字体,
      字号/线宽与图幅尺寸匹配, 不含图题。

用法 (conda 环境 FDEM312):
    conda run -n FDEM312 python attribution_analysis/run_attribution.py
    conda run -n FDEM312 python attribution_analysis/run_attribution.py --n_samples 1024
"""
import os
import sys
import argparse
import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 项目根目录加入 path, 以便导入 v1 模块
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from v1.model import PhysicsGuidedSiameseNet

# ---------- 全局绘图配置 (Petroleum Science 期刊风格) ----------
# 字号/线宽全局统一: 所有绘图函数不再单独覆盖, 一律继承以下配置,
# 并与 7.0in 宽的期刊单栏/双栏图尺寸相适应。
plt.rcParams.update({
    # 字体: 全局 Times New Roman (数学符号用 STIX, 与 TNR 风格一致)
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    # 字号统一: 正文9 / 轴标签10 / 刻度8.5 / 面板标号11
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5,
    'legend.frameon': True,
    'legend.edgecolor': 'black',
    'legend.framealpha': 1.0,
    # 刻度样式统一
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.minor.width': 0.8,
    'ytick.minor.width': 0.8,
    # 线宽统一: 轴线/曲线/图例线均为 0.8 pt
    'axes.linewidth': 0.8,
    'lines.linewidth': 0.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.unicode_minus': False,
})

# 面板标号 (a)(b)(c) 的统一样式
PANEL_LABEL_KW = dict(fontsize=11, fontweight='bold')

# 期刊 TIFF 保存参数: 300 dpi + LZW 无损压缩 (文件小, 期刊普遍接受)
TIFF_SAVE_KW = dict(dpi=300, pil_kwargs={'compression': 'tiff_lzw'})

# 物理特征提取器输出 56ch 的分组 (每组 8ch, 对应 8 个接收器)
FEATURE_TYPES = [
    '原始波形', '滑动RMS', 'Hilbert包络', '包络斜率',
    '瞬时频率', '对数包络', '包络平方',
]


# ═══════════════════════════════════════════════════════════════════
#  模型与数据加载
# ═══════════════════════════════════════════════════════════════════

def load_model(ckpt_path: str, device: torch.device):
    """直接从训练好的 checkpoint 构建模型并加载权重。"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt['config']
    num_domains = cfg.num_domains if cfg.use_domain_adversarial else 0

    model = PhysicsGuidedSiameseNet(
        encoder_dim=cfg.encoder_dim,
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        dt=cfg.dt,
        channel_reduction=cfg.channel_reduction,
        scalar_intermediate=cfg.scalar_intermediate,
        num_domains=num_domains,
        domain_classifier_hidden=cfg.domain_classifier_hidden,
        use_domain_adversarial=cfg.use_domain_adversarial,
        num_encoder_blocks=cfg.num_encoder_blocks,
    ).to(device)

    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    epoch = ckpt.get('epoch', -1)
    score = ckpt.get('auprc_norm', float('nan'))
    print(f'[Model] 已加载权重: {os.path.basename(ckpt_path)} '
          f'(epoch={epoch}, AUPRC_norm={score:.4f})')
    return model, cfg


def _load_npy(path: str):
    """加载单个 .npy → (pre(N,8,400), post(N,8,400), labels(N,) or None)。"""
    data = np.load(path, allow_pickle=True)
    if data.dtype == object:
        pre = np.stack([np.asarray(it[0], np.float32) for it in data])
        post = np.stack([np.asarray(it[1], np.float32) for it in data])
        labels = (np.array([float(it[2]) for it in data], np.float32)
                  if len(data[0]) >= 3 else None)
    else:  # dense (N, 2, 8, 400)
        pre = data[:, 0].astype(np.float32)
        post = data[:, 1].astype(np.float32)
        labels = None
    return pre, post, labels


def load_samples(data_dir: str, n_samples: int, seed: int = 42):
    """
    从目录(递归)加载样本, 有标签时按正负样本分层采样 (各占一半), 否则随机采样。

    Returns:
        x: (N, 16, 400) float32 numpy, concat[pre, post]
        labels: (N,) or None
        sources: list[str] 每样本来源文件名
    """
    import glob
    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(os.path.join(data_dir, '**', '*.npy'), recursive=True))
    if not files:
        raise FileNotFoundError(f'{data_dir} 下无 .npy 文件')

    pre_all, post_all, lab_all, src_all = [], [], [], []
    for fpath in files:
        pre, post, labels = _load_npy(fpath)
        pre_all.append(pre)
        post_all.append(post)
        lab_all.append(labels if labels is not None
                       else np.full(len(pre), np.nan, np.float32))
        src_all.extend([os.path.splitext(os.path.basename(fpath))[0]] * len(pre))

    pre = np.concatenate(pre_all, 0)
    post = np.concatenate(post_all, 0)
    labels = np.concatenate(lab_all, 0)
    has_label = not np.isnan(labels).all()

    n_total = len(pre)
    if n_samples >= n_total:
        idx = np.arange(n_total)
    elif has_label:
        pos_idx = np.where(labels >= 0.5)[0]
        neg_idx = np.where(labels < 0.5)[0]
        n_pos = min(len(pos_idx), n_samples // 2)
        n_neg = min(len(neg_idx), n_samples - n_pos)
        idx = np.concatenate([
            rng.choice(pos_idx, n_pos, replace=False),
            rng.choice(neg_idx, n_neg, replace=False),
        ])
        rng.shuffle(idx)
    else:
        idx = rng.choice(n_total, n_samples, replace=False)

    x = np.concatenate([pre[idx], post[idx]], axis=1)  # (N, 16, 400)
    out_labels = labels[idx] if has_label else None
    sources = [src_all[i] for i in idx]
    print(f'[Data] {data_dir}: 共 {n_total} 样本, 采样 {len(idx)} 个'
          + (f' (正样本 {int((out_labels >= 0.5).sum())} / '
             f'负样本 {int((out_labels < 0.5).sum())})' if has_label else ''))
    return x, out_labels, sources


# ═══════════════════════════════════════════════════════════════════
#  前向封装 — 在"归一化后信号"上计算 log_R
# ═══════════════════════════════════════════════════════════════════

def normalize_like_model(x: torch.Tensor) -> torch.Tensor:
    """复现模型内部的 pre/post abs-max 归一化。x: (B, 16, 400)。"""
    pre, post = x[:, :8], x[:, 8:]
    pre = pre / (pre.abs().amax(dim=1, keepdim=True) + 1e-8)
    post = post / (post.abs().amax(dim=1, keepdim=True) + 1e-8)
    return torch.cat([pre, post], dim=1)


def forward_log_R(model, x_norm: torch.Tensor) -> torch.Tensor:
    """x_norm: (B,16,400) 已归一化 → log_R (B,)。"""
    log_f_post = model.sharedEncoder(x_norm[:, 8:])    # (B, 1)
    log_f_pre = model.sharedEncoder(x_norm[:, :8])     # (B, 1)
    return (log_f_post - log_f_pre).squeeze(-1)        # (B,)


# ═══════════════════════════════════════════════════════════════════
#  归因算法
# ═══════════════════════════════════════════════════════════════════

def integrated_gradients(model, x_norm: torch.Tensor, steps: int = 50,
                         chunk: int = 64) -> np.ndarray:
    """
    Integrated Gradients (零基线, 中点积分)。

    Returns: signed attribution (N, 16, 400) numpy
    """
    model.eval()
    N = x_norm.shape[0]
    attr = torch.zeros_like(x_norm)

    for s in range(0, N, chunk):
        xb = x_norm[s:s + chunk].detach().clone()
        grad_acc = torch.zeros_like(xb)
        for k in range(steps):
            alpha = (k + 0.5) / steps
            xi = (alpha * xb).requires_grad_(True)
            out = forward_log_R(model, xi)
            out.sum().backward()
            grad_acc = grad_acc + xi.grad.detach()
        attr[s:s + chunk] = (grad_acc / steps) * xb
        print(f'  IG 进度: {min(s + chunk, N)}/{N}', end='\r')
    print()
    return attr.cpu().numpy()


def gradient_x_input(model, x_norm: torch.Tensor, chunk: int = 128) -> np.ndarray:
    """单步 Gradient×Input 显著图 (signed), (N, 16, 400)。"""
    model.eval()
    N = x_norm.shape[0]
    attr = torch.zeros_like(x_norm)
    for s in range(0, N, chunk):
        xb = x_norm[s:s + chunk].detach().requires_grad_(True)
        out = forward_log_R(model, xb)
        out.sum().backward()
        attr[s:s + chunk] = xb.grad.detach() * xb.detach()
    return attr.cpu().numpy()


def feature_type_attribution(model, x_norm: torch.Tensor, chunk: int = 128):
    """
    对提取器输出 56ch 物理特征求 Gradient×Feature 归因, 按 7 类聚合。

    Returns:
        type_time: (7, 400)  每类物理特征的平均 |归因| (按样本平均)
        type_total: (7,)     每类物理特征的总重要性
    """
    model.eval()
    captured = {}

    def hook(module, inp, out):
        captured['feat'] = out

    handle = model.sharedEncoder.extractor.register_forward_hook(hook)
    N = x_norm.shape[0]
    acc = np.zeros((7, 400))
    total_n = 0
    try:
        for s in range(0, N, chunk):
            xb = x_norm[s:s + chunk].detach().requires_grad_(True)
            out = forward_log_R(model, xb)
            feat = captured['feat']          # (B, 56, 400)
            feat.retain_grad()
            out.sum().backward()
            g = feat.grad.detach()           # (B, 56, 400)
            attr56 = (g * feat.detach()).abs()        # |grad × feat|
            B = attr56.shape[0]
            # 按 7 类聚合: 每类 8ch 求和 → (B, 7, 400)
            grouped = attr56.view(B, 7, 8, 400).sum(dim=2)
            batch_mean = grouped.mean(dim=0).cpu().numpy()  # (7, 400)
            acc += batch_mean * B
            total_n += B
        acc = acc / total_n
    finally:
        handle.remove()
    type_total = acc.sum(axis=1)
    return acc, type_total


def occlusion_importance(model, x_norm: torch.Tensor, window: int = 20,
                         stride: int = 10, chunk: int = 256):
    """
    滑窗遮挡: 将某时间窗内的信号置零, 以 |Δlog_R| 衡量该窗的重要性。
    分别对 pre / post 做遮挡。

    Returns:
        centers: (W,) 窗中心时间索引
        imp_pre, imp_post: (W,) 平均重要性
    """
    model.eval()
    L = x_norm.shape[-1]
    starts = list(range(0, L - window + 1, stride))
    centers = np.array([s + window / 2 for s in starts])

    with torch.no_grad():
        base = forward_log_R(model, x_norm).cpu().numpy()  # (N,)
        imp_pre = np.zeros(len(starts))
        imp_post = np.zeros(len(starts))
        for wi, s in enumerate(starts):
            xm = x_norm.clone()
            xm[:, :8, s:s + window] = 0.0
            imp_pre[wi] = np.abs(forward_log_R(model, xm).cpu().numpy() - base).mean()
            xm = x_norm.clone()
            xm[:, 8:, s:s + window] = 0.0
            imp_post[wi] = np.abs(forward_log_R(model, xm).cpu().numpy() - base).mean()
    return centers, imp_pre, imp_post


# ═══════════════════════════════════════════════════════════════════
#  可视化 — Petroleum Science 期刊风格 (三面板合并图)
# ═══════════════════════════════════════════════════════════════════

def _time_axis(cfg):
    return np.arange(400) * cfg.dt * 1000.0  # ms


def _detect_first_arrival(wave_mean, threshold_ratio=0.05, min_skip_ms=0.5, dt=None):
    """Detect first-arrival time index from mean waveform envelope.

    Uses Hilbert envelope; first sample where envelope > threshold_ratio * max,
    searching only after min_skip_ms to avoid DC/noise triggers at t=0.
    Returns index (int) or 0 if not detected.
    """
    from scipy.signal import hilbert
    # wave_mean: (8, 400)
    env = np.abs(hilbert(wave_mean, axis=-1))  # (8, 400)
    env_sum = env.sum(axis=0)  # (400,) stack all channels
    thr = threshold_ratio * env_sum.max()
    # skip first min_skip_ms worth of samples
    if dt is not None:
        skip = int(min_skip_ms / (dt * 1000.0))
    else:
        skip = 10  # default ~0.36 ms at dt=36us
    search_region = env_sum[skip:]
    local_idx = np.argmax(search_region > thr)
    # if no threshold crossing found in search region, return skip
    if search_region[local_idx] <= thr:
        return skip
    return int(local_idx + skip)


def _normalize_contrast(data, p_lo=2.0, p_hi=95.0, gamma=0.5):
    """Percentile-clip + gamma correction for better visual contrast.

    Parameters
    ----------
    data : ndarray
    p_lo, p_hi : percentile range for clipping
    gamma : power exponent (< 1 boosts low values, > 1 suppresses them)

    Returns
    -------
    normalized : ndarray in [0, 1]
    """
    vlo, vhi = np.percentile(data, [p_lo, p_hi])
    clipped = np.clip(data, vlo, vhi)
    normed = (clipped - vlo) / (vhi - vlo + 1e-12)
    return np.power(normed, gamma)


def plot_combined_figure(attr_abs_mean, cfg, save_path, wave_pre_mean=None,
                         smooth_sigma=(0.5, 2.5)):
    """Generate a 3-panel publication figure.

    (a) Attribution heatmap: 8ch × 400, plasma colormap, normalized [0,1]
    (b) Waveform + attribution overlay: statistical avg waveform + heatmap
    (c) Quantitative summary: channel importance bar + temporal curve

    Parameters
    ----------
    attr_abs_mean : (16, 400) — pre(8) + post(8)
    cfg : config object with .dt
    save_path : str
    wave_pre_mean : (8, 400) or None — statistical average pre waveform
    smooth_sigma : tuple (ch_sigma, time_sigma)
    """
    from scipy.ndimage import gaussian_filter
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    import matplotlib.gridspec as gridspec

    t = _time_axis(cfg)

    # --- Merge pre+post ---
    merged = (attr_abs_mean[:8] + attr_abs_mean[8:]) / 2.0  # (8, 400)
    smoothed = gaussian_filter(merged, sigma=smooth_sigma)
    # Normalize with contrast enhancement
    attr_norm = _normalize_contrast(smoothed, p_lo=2.0, p_hi=95.0, gamma=0.5)

    # --- First arrival detection ---
    if wave_pre_mean is not None:
        fa_idx = _detect_first_arrival(wave_pre_mean, dt=cfg.dt)
        fa_time = t[fa_idx]
    else:
        fa_idx, fa_time = None, None

    # --- Layout: 3 rows ---
    fig = plt.figure(figsize=(7.0, 9.0))
    gs = gridspec.GridSpec(3, 1, height_ratios=[3, 5, 2.2], hspace=0.35)

    # ============ Panel (a): Heatmap ============
    ax_a = fig.add_subplot(gs[0])
    im_a = ax_a.imshow(attr_norm, aspect='auto', cmap='plasma',
                       extent=[t[0], t[-1], 7.5, -0.5], interpolation='bilinear',
                       vmin=0, vmax=1)
    if fa_time is not None:
        ax_a.axvline(fa_time, color='white', ls='--', alpha=0.8)
    ax_a.set_yticks(np.arange(8))
    ax_a.set_yticklabels([f'{i+1}' for i in range(8)])
    ax_a.set_ylabel('Receiver channel')
    ax_a.set_xticklabels([])
    # colorbar
    div_a = make_axes_locatable(ax_a)
    cax_a = div_a.append_axes('right', size='3%', pad=0.06)
    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_label('Normalized attribution')
    cb_a.ax.tick_params(direction='in')
    ax_a.text(0.01, 0.95, '(a)', transform=ax_a.transAxes,
              va='top', **PANEL_LABEL_KW)

    # ============ Panel (b): Waveform + overlay ============
    if wave_pre_mean is not None:
        gs_b = gridspec.GridSpecFromSubplotSpec(8, 1, subplot_spec=gs[1],
                                                hspace=0.06)
        wave_max = np.abs(wave_pre_mean).max()
        for ch in range(8):
            ax = fig.add_subplot(gs_b[ch])
            # Attribution background (low alpha)
            ax.imshow(attr_norm[ch:ch+1], aspect='auto', cmap='plasma',
                      extent=[t[0], t[-1], 1.3, -1.3], interpolation='bilinear',
                      alpha=0.25, zorder=1, vmin=0, vmax=1)
            # Wiggle: black line + positive fill
            w = wave_pre_mean[ch] / (wave_max + 1e-12)
            ax.plot(t, w, 'k-', zorder=3)
            ax.fill_between(t, w, 0, where=(w >= 0), color='k',
                            alpha=0.5, zorder=2, linewidth=0)
            # First arrival line
            if fa_time is not None:
                ax.axvline(fa_time, color='red', ls='--', alpha=0.7)
            ax.set_ylim(-1.3, 1.3)
            ax.set_yticks([])
            ax.set_ylabel(f'{ch+1}', rotation=0, labelpad=20, va='center')
            ax.tick_params(axis='x', direction='in', length=2.5)
            if ch < 7:
                ax.set_xticklabels([])
            # Panel label on first row
            if ch == 0:
                ax.text(0.01, 1.1, '(b)', transform=ax.transAxes,
                        va='bottom', **PANEL_LABEL_KW)
        ax.set_xlabel('Time (ms)')
    else:
        # No waveform data: show placeholder
        ax_b = fig.add_subplot(gs[1])
        ax_b.text(0.5, 0.5, 'No waveform data', ha='center', va='center',
                  transform=ax_b.transAxes)
        ax_b.set_visible(False)

    # ============ Panel (c): Quantitative summary ============
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], wspace=0.35)

    # (c-left) Channel importance bar chart
    ax_c1 = fig.add_subplot(gs_c[0])
    ch_imp = attr_norm.mean(axis=1)  # (8,)
    ch_imp_norm = ch_imp / (ch_imp.max() + 1e-12)
    bars = ax_c1.barh(np.arange(8), ch_imp_norm, color='steelblue',
                      edgecolor='k', linewidth=0.4, height=0.7)
    ax_c1.set_yticks(np.arange(8))
    ax_c1.set_yticklabels([f'{i+1}' for i in range(8)])
    ax_c1.set_xlabel('Relative importance')
    ax_c1.set_xlim(0, 1.05)
    ax_c1.invert_yaxis()
    ax_c1.tick_params(direction='in')
    ax_c1.text(0.02, 0.95, '(c)', transform=ax_c1.transAxes,
               va='top', **PANEL_LABEL_KW)

    # (c-right) Temporal importance curve
    ax_c2 = fig.add_subplot(gs_c[1])
    temp_imp = attr_norm.mean(axis=0)  # (400,)
    ax_c2.fill_between(t, temp_imp, alpha=0.3, color='steelblue')
    ax_c2.plot(t, temp_imp, 'steelblue')
    if fa_time is not None:
        ax_c2.axvline(fa_time, color='red', ls='--', alpha=0.7,
                      label=f'First arrival ({fa_time:.1f} ms)')
        ax_c2.legend(loc='upper right')
    ax_c2.set_xlabel('Time (ms)')
    ax_c2.set_ylabel('Mean attribution')
    ax_c2.tick_params(direction='in')

    fig.savefig(save_path, **TIFF_SAVE_KW)
    plt.close(fig)
    print(f'  [Saved] {save_path}')


def plot_occlusion_figure(centers, imp_pre, imp_post, cfg, save_path):
    """Generate occlusion importance figure (gradient-free cross-validation).

    Since pre/post share the same encoder, importance is averaged into a
    single curve to avoid implying two separate networks. 单面板图:
    不绘制参考波形/首波参考线, x 轴严格贴合曲线数据范围, 两端不留空白。

    Parameters
    ----------
    centers : (W,) window center time indices (sample-level)
    imp_pre, imp_post : (W,) mean |Δlog_R| for pre / post occlusion
    cfg : config object with .dt
    save_path : str
    """
    t_centers = centers * cfg.dt * 1000.0  # convert sample index → ms

    # Combine pre & post into single importance (shared encoder)
    imp_combined = (imp_pre + imp_post) / 2.0
    imp_norm = imp_combined / (imp_combined.max() + 1e-12)

    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    ax.fill_between(t_centers, imp_norm, alpha=0.3, color='steelblue')
    ax.plot(t_centers, imp_norm, color='steelblue',
            label='Occlusion importance')
    # x 轴顶满数据范围, 两端不留空白 (关闭自动留边)
    ax.set_xlim(t_centers[0], t_centers[-1])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Normalized importance')
    ax.legend(loc='upper right')

    fig.savefig(save_path, **TIFF_SAVE_KW)
    plt.close(fig)
    print(f'  [Saved] {save_path}')


def plot_waveform_only(attr_abs_mean, cfg, save_path, wave_pre_mean=None,
                       smooth_sigma=(0.5, 2.5)):
    """Standalone waveform wiggle plot with per-channel attribution overlay.

    The attribution heatmap is derived from the same samples that produce
    the statistical-average waveform, ensuring consistency.
    """
    from scipy.ndimage import gaussian_filter

    t = _time_axis(cfg)
    merged = (attr_abs_mean[:8] + attr_abs_mean[8:]) / 2.0
    smoothed = gaussian_filter(merged, sigma=smooth_sigma)
    attr_norm = _normalize_contrast(smoothed, p_lo=2.0, p_hi=95.0, gamma=0.5)

    # Waveform normalization
    wave_max = np.abs(wave_pre_mean).max() if wave_pre_mean is not None else 1.0

    fig, axes = plt.subplots(8, 1, figsize=(7.0, 5.5), sharex=True,
                             constrained_layout=True)

    for ch in range(8):
        ax = axes[ch]
        # Attribution background
        ax.imshow(attr_norm[ch:ch+1], aspect='auto', cmap='plasma',
                  extent=[t[0], t[-1], 1.3, -1.3], interpolation='bilinear',
                  alpha=0.30, zorder=1, vmin=0, vmax=1)
        # Wiggle
        w = wave_pre_mean[ch] / (wave_max + 1e-12)
        ax.plot(t, w, 'k-', zorder=3)
        ax.fill_between(t, w, 0, where=(w >= 0), color='k',
                        alpha=0.5, zorder=2, linewidth=0)
        ax.set_ylim(-1.3, 1.3)
        ax.set_yticks([])
        ax.set_ylabel(f'{ch+1}', rotation=0, labelpad=22, va='center')
        ax.tick_params(axis='x', direction='in', length=2.5)
        if ch < 7:
            plt.setp(ax.get_xticklabels(), visible=False)

    axes[-1].set_xlabel('Time (ms)')
    fig.savefig(save_path, **TIFF_SAVE_KW)
    plt.close(fig)
    print(f'  [Saved] {save_path}')


def plot_waveform_array(wave_pre, wave_post, cfg, save_path,
                        have_amp=True):
    """绘制波形阵列图 (参考 seismic/seismic_class.py 中的 show 方法).

    以时间为横轴, 各道竖向偏移排列, 可选 Hilbert 包络 ± 叠加.
    左右两栏分别展示压裂前/后波形, 以面板标号 (a)/(b) 区分, 不设图题.
    图幅 7.0 in 宽 (期刊双栏), 字号/线宽继承全局配置与之匹配.

    Parameters
    ----------
    wave_pre : ndarray (N_ch, N_t) — 压裂前波形
    wave_post : ndarray (N_ch, N_t) — 压裂后波形
    cfg : config object with .dt
    save_path : str
    have_amp : bool — 是否绘制 Hilbert 振幅包络 (±)
    """
    from scipy.signal import hilbert

    t = _time_axis(cfg)
    n_ch = wave_pre.shape[0]

    # 计算竖向偏移间距 (参考 seismic_class.show: max_len * 2.5)
    max_val = max(np.abs(wave_pre).max(), np.abs(wave_post).max())
    spacing = max_val * 2.5

    fig, (ax_pre, ax_post) = plt.subplots(
        1, 2, figsize=(7.0, 0.45 * n_ch + 1.1), sharey=True)

    for i in range(n_ch):
        offset = -spacing * i

        # ---- Pre-fracture ----
        trace = wave_pre[i]
        ax_pre.plot(t, trace + offset, 'k-')
        if have_amp:
            amp_env = np.abs(hilbert(trace))
            ax_pre.plot(t, amp_env + offset, '-', color='gray', alpha=0.5)
            ax_pre.plot(t, -amp_env + offset, '-', color='gray', alpha=0.5)

        # ---- Post-fracture ----
        trace = wave_post[i]
        ax_post.plot(t, trace + offset, 'k-')
        if have_amp:
            amp_env = np.abs(hilbert(trace))
            ax_post.plot(t, amp_env + offset, '-', color='gray', alpha=0.5)
            ax_post.plot(t, -amp_env + offset, '-', color='gray', alpha=0.5)

    # 标注 (字号/线宽均继承全局 rcParams); 不设图题, 用 (a)/(b) 面板标号
    ax_pre.text(0.02, 1.03, '(a)', transform=ax_pre.transAxes,
                va='bottom', **PANEL_LABEL_KW)
    ax_post.text(0.02, 1.03, '(b)', transform=ax_post.transAxes,
                 va='bottom', **PANEL_LABEL_KW)
    ax_pre.set_xlabel('Time (ms)')
    ax_post.set_xlabel('Time (ms)')
    ax_pre.set_ylabel('Receiver channel')
    ax_pre.set_yticks(np.arange(n_ch) * (-spacing))
    ax_pre.set_yticklabels([f'{i+1}' for i in range(n_ch)])

    for ax in (ax_pre, ax_post):
        ax.tick_params(direction='in')

    fig.savefig(save_path, **TIFF_SAVE_KW)
    plt.close(fig)
    print(f'  [Saved] {save_path}')


# ═══════════════════════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='输入信号信息权重热点图分析')
    parser.add_argument('--ckpt', default=os.path.join(ROOT, 'v1', 'outputs',
                        'best_model.pth'), help='模型权重路径')
    parser.add_argument('--data_dir', default=os.path.join(ROOT, 'v1', 'Data'),
                        help='分析数据目录 (递归搜索)')
    parser.add_argument('--output_dir', default=os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), 'outputs'))
    parser.add_argument('--n_samples', type=int, default=500)
    parser.add_argument('--ig_steps', type=int, default=50)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sim_wave', default=os.path.join(
                        ROOT, 'v1', 'Data', 'validateDatas',
                        'X4_主方向_0.npy'),
                        help='波形文件路径 (用于叠加图, 同时作为IG数据源)')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f'[Env] device = {device}')

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 1. 加载模型 ----
    model, cfg = load_model(args.ckpt, device)

    # ---- 1b. 加载数据: 优先使用 sim_wave 文件, 否则从 data_dir 采样 ----
    if args.sim_wave and os.path.isfile(args.sim_wave):
        print(f'[Data] 使用指定文件: {os.path.basename(args.sim_wave)}')
        pre, post, labels = _load_npy(args.sim_wave)
        # 分层采样 n_samples 条
        rng = np.random.default_rng(args.seed)
        n_total = len(pre)
        if args.n_samples >= n_total:
            idx = np.arange(n_total)
        elif labels is not None and not np.isnan(labels).all():
            pos_idx = np.where(labels >= 0.5)[0]
            neg_idx = np.where(labels < 0.5)[0]
            n_pos = min(len(pos_idx), args.n_samples // 2)
            n_neg = min(len(neg_idx), args.n_samples - n_pos)
            idx = np.concatenate([
                rng.choice(pos_idx, n_pos, replace=False),
                rng.choice(neg_idx, n_neg, replace=False),
            ])
            rng.shuffle(idx)
        else:
            idx = rng.choice(n_total, args.n_samples, replace=False)
        x_np = np.concatenate([pre[idx], post[idx]], axis=1)  # (N, 16, 400)
        print(f'  共 {n_total} 样本, 采样 {len(idx)} 个')
    else:
        x_np, labels, sources = load_samples(args.data_dir, args.n_samples, args.seed)

    # ---- 2. 归一化 (复现模型内部预处理) ----
    x_raw = torch.from_numpy(x_np).float().to(device)
    x_norm = normalize_like_model(x_raw)

    # ---- 3. Integrated Gradients 归因 ----
    print('\n[Step] 计算 Integrated Gradients 归因 ...')
    ig = integrated_gradients(model, x_norm, steps=args.ig_steps)
    ig_abs_mean = np.abs(ig).mean(axis=0)  # (16, 400)

    # ---- 4. 绘图 ----
    print('\n[Step] 生成热点图 ...')
    od = args.output_dir

    # 随机抽取一条样本用于波形叠加图 (与IG对应)
    rng2 = np.random.default_rng(args.seed + 1)
    single_idx = rng2.integers(0, len(x_np))
    wave_single = x_np[single_idx, :8, :]  # (8, 400) 单条 pre 波形
    ig_single = np.abs(ig[single_idx])     # (16, 400) 该样本的 IG
    print(f'  波形叠加图使用样本 idx={single_idx}')

    # 波形+归因叠加图: 单条波形 + 该条对应的 IG
    plot_waveform_only(ig_single, cfg,
                       os.path.join(od, 'fig_attribution_combined.tif'),
                       wave_pre_mean=wave_single)

    # 同时保留单张热点图 (便于单独引用)
    # 单独热点图 (统计平均 IG)
    from scipy.ndimage import gaussian_filter
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    t = _time_axis(cfg)
    wave_stat_mean = x_np[:, :8, :].mean(axis=0)  # 统计平均波形 (用于首波检测)
    merged = (ig_abs_mean[:8] + ig_abs_mean[8:]) / 2.0
    smoothed = gaussian_filter(merged, sigma=(0.5, 2.5))
    attr_norm = _normalize_contrast(smoothed, p_lo=2.0, p_hi=95.0, gamma=0.5)
    fig_h, ax_h = plt.subplots(figsize=(7.0, 2.8))
    im_h = ax_h.imshow(attr_norm, aspect='auto', cmap='plasma',
                       extent=[t[0], t[-1], 7.5, -0.5], interpolation='bilinear',
                       vmin=0, vmax=1)
    ax_h.set_yticks(np.arange(8))
    ax_h.set_yticklabels([f'{i+1}' for i in range(8)])
    ax_h.set_xlabel('Time (ms)')
    ax_h.set_ylabel('Receiver channel')
    div_h = make_axes_locatable(ax_h)
    cax_h = div_h.append_axes('right', size='3%', pad=0.06)
    cb_h = fig_h.colorbar(im_h, cax=cax_h)
    cb_h.set_label('Normalized attribution')
    cb_h.ax.tick_params(direction='in')
    plt.tight_layout()
    fig_h.savefig(os.path.join(od, 'fig_input_heatmap.tif'), **TIFF_SAVE_KW)
    plt.close(fig_h)
    print(f'  [Saved] {os.path.join(od, "fig_input_heatmap.tif")}')

    # ---- 4b. Occlusion 遮罩分析 (梯度无关交叉验证) ----
    print('\n[Step] 计算 Occlusion 遮罩重要性 ...')
    occ_centers, occ_imp_pre, occ_imp_post = occlusion_importance(
        model, x_norm, window=20, stride=10)

    plot_occlusion_figure(occ_centers, occ_imp_pre, occ_imp_post, cfg,
                          os.path.join(od, 'fig_occlusion_importance.tif'))

    # ---- 4c. 波形阵列图 (参考 seismic_class.show 竖向偏移排列) ----
    wave_stat_mean_post = x_np[:, 8:, :].mean(axis=0)  # (8, 400) 统计平均 post
    plot_waveform_array(wave_stat_mean, wave_stat_mean_post, cfg,
                        os.path.join(od, 'fig_waveform_array.tif'),
                        have_amp=True)

    # ---- 5. 保存数值结果 ----
    np.savez(os.path.join(od, 'attribution_data.npz'),
             ig_abs_mean=ig_abs_mean,
             occ_centers=occ_centers,
             occ_imp_pre=occ_imp_pre,
             occ_imp_post=occ_imp_post)

    # ---- 6. 简要统计 ----
    pre_tot = ig_abs_mean[:8].sum()
    post_tot = ig_abs_mean[8:].sum()
    tot = pre_tot + post_tot
    print(f'\n[Summary] pre贡献: {pre_tot/tot*100:.1f}%, '
          f'post贡献: {post_tot/tot*100:.1f}%')
    print(f'[Done] 结果已保存至: {od}')


if __name__ == '__main__':
    main()
