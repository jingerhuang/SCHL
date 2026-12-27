"""
Layer-by-layer output visualization of the model — input is labeled (field) data with label=1
====================================================

Purpose: display the layer-by-layer forward outputs of the single-tower encoder of
      PhysicsGuidedSiameseNet on one positive sample (label=1, fractured interval),
      observing how features evolve from raw waveform
      → physical priors → Stem → Hybrid encoder blocks → pooling/gating → scalar output,
      and the degree of representation separation between the pre/post branches at each layer.

Captured layer outputs (one set per pre/post branch):
  L0  normalized input waveform            (8, 400)
  L1  physical feature extractor           (56, 400) = 7 physical feature types × 8 channels
  L2  Stem dimension reduction             (dim, 400)
  L3  HybridEncoderBlock × N               (400, dim)
  L4  adaptive fusion pooling              (dim,)
  L5  channel gate weights + gated features (dim,)
  L6  scalar head output log_f → log_R / R / confidence

Output: 5 figures + npz values under visualization/outputs/layer_visualization/.

Usage:
    python visualization/layer_output_visualizer.py
    python visualization/layer_output_visualizer.py --sample_idx 72
    python visualization/layer_output_visualizer.py --npy <path> --ckpt <path>
"""
import os
import sys
import glob
import argparse
import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pgsn.model import PhysicsGuidedSiameseNet
from pgsn.compat import load_checkpoint

# ---------- Global plot configuration (Petroleum Science journal style) ----------
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'axes.linewidth': 0.8,
    'lines.linewidth': 0.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.unicode_minus': False,
    'legend.fontsize': 8,
    'legend.frameon': False,
})

# Grouping of the 56-ch physical feature extractor output (8 ch per group, corresponding to 8 receivers)
FEATURE_TYPES = [
    'Raw waveform', 'Sliding RMS', 'Hilbert envelope', 'Envelope slope',
    'Instantaneous freq.', 'Log envelope', 'Envelope$^2$',
]

# One color per physical feature type (ColorBrewer Dark2, 7-color qualitative palette, still distinguishable in B&W print);
# the same feature keeps the same color across all subplots for easy cross-channel comparison.
FEATURE_COLORS = [
    '#1b9e77',  # Raw waveform        — dark teal
    '#d95f02',  # Sliding RMS         — orange-red
    '#7570b3',  # Hilbert envelope    — blue-purple
    '#e7298a',  # Envelope slope      — magenta
    '#66a61e',  # Instantaneous freq. — yellow-green
    '#e6ab02',  # Log envelope        — golden yellow
    '#a6761d',  # Envelope$^2$        — earthy brown
]
FEATURE_LINEWIDTH = 0.7  # Journal multi-curve overlay: thin lines separate curves while remaining legible after shrinking


# ═══════════════════════════════════════════════════════════════════
#  Model and data loading
# ═══════════════════════════════════════════════════════════════════

def load_model(ckpt_path: str, device: torch.device):
    """Build the model from a trained checkpoint and load the weights."""
    ckpt = load_checkpoint(ckpt_path, device=device)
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


def resolve_npy_path(path: str) -> str:
    """Resolve the data path: may be a single .npy file or a directory (automatically scans for the first labeled file)."""
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        for fpath in sorted(glob.glob(os.path.join(path, '*.npy'))):
            try:
                d = np.load(fpath, allow_pickle=True)
                if d.dtype == object and len(d[0]) >= 3:
                    print(f'[Data] 自动选中有标签文件: {os.path.basename(fpath)}')
                    return fpath
            except Exception:
                continue
        raise FileNotFoundError(f'{path} 下未找到有标签的 .npy 文件')
    raise FileNotFoundError(f'路径不存在: {path}')


def load_positive_sample(npy_path: str, sample_idx=None, seed: int = 42):
    """Load one label=1 sample from labeled field data (randomly selected by default).

    Args:
        sample_idx: Specific index; if None, randomly pick one from all positive samples
        seed: Random seed (for reproducibility)

    Returns:
        pre:  (8, 400) float32
        post: (8, 400) float32
        meta: dict(idx, label, n_total, n_pos, source)
    """
    data = np.load(npy_path, allow_pickle=True)
    if data.dtype != object or len(data[0]) < 3:
        raise ValueError(f'{npy_path} 不是有标签数据 (pre, post, label) 格式')

    labels = np.array([float(it[2]) for it in data], dtype=np.float32)
    pos_idx = np.where(labels >= 0.5)[0]
    if len(pos_idx) == 0:
        raise ValueError(f'{npy_path} 中没有 label=1 的样本')

    if sample_idx is None:
        # Randomly pick one from all positive samples
        rng = np.random.default_rng(seed)
        sample_idx = int(rng.choice(pos_idx))
        print(f'  [Random] 从 {len(pos_idx)} 个正样本中随机抽取 (seed={seed})')
    elif labels[sample_idx] < 0.5:
        print(f'  [警告] 指定样本 idx={sample_idx} 标签为 '
              f'{labels[sample_idx]}, 非正样本, 改为随机抽取')
        rng = np.random.default_rng(seed)
        sample_idx = int(rng.choice(pos_idx))

    item = data[sample_idx]
    pre = np.asarray(item[0], dtype=np.float32)
    post = np.asarray(item[1], dtype=np.float32)
    meta = {
        'idx': sample_idx,
        'label': float(labels[sample_idx]),
        'n_total': len(data),
        'n_pos': len(pos_idx),
        'source': os.path.splitext(os.path.basename(npy_path))[0],
    }
    print(f'[Data] {meta["source"]}: 共 {meta["n_total"]} 样本 '
          f'(正样本 {meta["n_pos"]}), 选用 idx={sample_idx} '
          f'(label={meta["label"]:.0f})')
    return pre, post, meta


# ═══════════════════════════════════════════════════════════════════
#  Layer-by-layer output capture
# ═══════════════════════════════════════════════════════════════════

def normalize_like_model(pre: torch.Tensor, post: torch.Tensor):
    """Reproduce the model's internal pre/post abs-max normalization. Shape (B, 8, 400) each."""
    pre = pre / (pre.abs().amax(dim=2, keepdim=True) + 1e-8)
    post = post / (post.abs().amax(dim=2, keepdim=True) + 1e-8)
    return pre, post


def capture_layer_outputs(model, pre_norm: torch.Tensor, post_norm: torch.Tensor):
    """Register forward hooks on the shared encoder layer by layer and capture outputs from separate pre/post forward passes.

    Returns:
        feats: dict[branch][layer_name] -> numpy
            branch: 'pre' / 'post'
            layer_name: 'physics'(56,400), 'stem'(dim,400),
                        'block_0'..'block_N-1'(400,dim), 'pool'(dim,)
        gate_w: dict[branch] -> (dim,) channel gate weights
    """
    enc = model.sharedEncoder
    captured = {}
    handles = []

    def make_hook(name):
        def hook(module, inp, out):
            captured[name] = out.detach()
        return hook

    handles.append(enc.extractor.register_forward_hook(make_hook('physics')))
    handles.append(enc.stem.register_forward_hook(make_hook('stem')))
    for i, blk in enumerate(enc.encoder_blocks):
        handles.append(blk.register_forward_hook(make_hook(f'block_{i}')))
    handles.append(enc.pool.register_forward_hook(make_hook('pool')))

    feats, gate_w = {}, {}
    try:
        with torch.no_grad():
            for branch, x in (('pre', pre_norm), ('post', post_norm)):
                captured.clear()
                log_f, pooled = enc(x, return_features=True)
                feats[branch] = {
                    k: v.squeeze(0).cpu().numpy() for k, v in captured.items()
                }
                feats[branch]['log_f'] = float(log_f.squeeze().cpu())
                feats[branch]['pooled_gated'] = pooled.squeeze(0).cpu().numpy()
                # Channel gate weights (SE-like sigmoid output)
                gw = torch.sigmoid(
                    enc.channel_gate.gate[2](
                        torch.relu(enc.channel_gate.gate[0](pooled))
                    )
                ).squeeze(0).cpu().numpy()
                gate_w[branch] = gw
    finally:
        for h in handles:
            h.remove()
    return feats, gate_w


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def layer_similarity(feats, pre_in, post_in):
    """Cosine similarity of pre/post representations at each layer (sequence layers are averaged over time first)."""
    names, sims = ['Input'], [cosine(pre_in, post_in)]
    for key in ['physics', 'stem'] + \
               sorted(k for k in feats['pre'] if k.startswith('block_')) + \
               ['pool', 'pooled_gated']:
        a, b = feats['pre'][key], feats['post'][key]
        if a.ndim == 2:
            a = a.mean(axis=0 if a.shape[0] < a.shape[1] else 1)
            b = b.mean(axis=0 if b.shape[0] < b.shape[1] else 1)
        names.append(key)
        sims.append(cosine(a, b))
    return names, sims


# ═══════════════════════════════════════════════════════════════════
#  Plotting helpers
# ═══════════════════════════════════════════════════════════════════

def _time_axis(cfg):
    return np.arange(400) * cfg.dt * 1000.0  # ms


# Unified pre/post-fracturing colors: black = pre-fracturing, red = post-fracturing (pure ColorBrewer red)
PRE_COLOR = '#000000'
POST_COLOR = '#E31A1C'


def _pct_clip(data, p=2.0):
    """Percentile clipping + normalization to [0,1]."""
    vlo, vhi = np.percentile(data, [p, 100 - p])
    return np.clip(data, vlo, vhi), vlo, vhi


def _style_axes(ax, xlabel=None, ylabel=None):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.tick_params(direction='in', labelsize=7)


def plot_input_waveform(pre_in, post_in, cfg, save_path):
    """L0 — normalized input waveform array (pre/post overlaid in the same plot: black = pre-fracturing, red = post-fracturing).

    Waveform data only, no envelope, no title.
    save_path is a base name without extension; both .png and .tif are written.
    """
    from matplotlib.lines import Line2D
    t = _time_axis(cfg)
    max_val = max(np.abs(pre_in).max(), np.abs(post_in).max())
    spacing = max_val * 2.3

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i in range(8):
        offset = -spacing * i
        ax.plot(t, pre_in[i] + offset, color=PRE_COLOR, lw=0.6, zorder=2)
    for i in range(8):
        offset = -spacing * i
        ax.plot(t, post_in[i] + offset, color=POST_COLOR, lw=0.6, zorder=3)
    ax.set_ylim(-spacing * 7 - max_val * 1.3, max_val * 1.3 + 1.3)
    ax.set_xlim(t[0], t[-1])
    ax.set_yticks(-spacing * np.arange(8))
    ax.set_yticklabels([f'{i + 1}' for i in range(8)])
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Receiver channel')

    # Legend: boxed (black = pre-fracturing, red = post-fracturing)
    handles = [Line2D([0], [0], color=PRE_COLOR, lw=1.0, label='Pre-fracture'),
               Line2D([0], [0], color=POST_COLOR, lw=1.0, label='Post-fracture')]
    ax.legend(handles=handles, loc='upper right', frameon=True, fancybox=False,
              edgecolor='black', framealpha=1.0, handlelength=1.6,ncol=2)
    fig.tight_layout()
    fig.savefig(save_path + '.png', dpi=300)
    fig.savefig(save_path + '.tif', dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    print(f'  [Saved] {save_path}.png / {save_path}.tif')


def plot_input_waveform_single(branch_in, cfg, save_path, legend_label):
    """L0 split figure — normalized input waveform array (pre-fracturing or post-fracturing only, all black).

    The rest of the layout/axes/legend style matches plot_input_waveform;
    save_path is a base name without extension; both .png and .tif are written.
    """
    from matplotlib.lines import Line2D
    t = _time_axis(cfg)
    max_val = np.abs(branch_in).max()
    spacing = max_val * 2.3

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i in range(8):
        offset = -spacing * i
        ax.plot(t, branch_in[i] + offset, color=PRE_COLOR, lw=0.6, zorder=2)
    ax.set_ylim(-spacing * 7 - max_val * 1.3, max_val * 1.3 + 1.3)
    ax.set_xlim(t[0], t[-1])
    ax.set_yticks(-spacing * np.arange(8))
    ax.set_yticklabels([f'{i + 1}' for i in range(8)])
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Receiver channel')

    # Legend: single entry (black waveform)
    handles = [Line2D([0], [0], color=PRE_COLOR, lw=1.0, label=legend_label)]
    ax.legend(handles=handles, loc='upper right', frameon=True, fancybox=False,
              edgecolor='black', framealpha=1.0, handlelength=1.6)
    fig.tight_layout()
    fig.savefig(save_path + '.png', dpi=300)
    fig.savefig(save_path + '.tif', dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    print(f'  [Saved] {save_path}.png / {save_path}.tif')


def plot_physics_features(feats, cfg, save_path):
    """L1 — one subplot per receiver channel (8 total), overlaying that channel's 7 feature waveforms.

    Plot only the pre-fracture signal, without overlaying the post branch;
    each feature type is amplitude-normalized and vertically offset, with its own color (same feature keeps the same color across the figure),
    no title. save_path is a base name without extension; both .png and .tif are written.
    """
    t = _time_axis(cfg)
    fig, axes = plt.subplots(4, 2, figsize=(11.0, 9.0), sharex=True)
    step = 2.2
    for ch in range(8):
        ax = axes[ch // 2, ch % 2]
        # Pre-fracturing signal only; each feature type amplitude-normalized separately and colored by feature category (consistent across subplots)
        amps = [float(np.abs(feats['pre']['physics'][g * 8 + ch]).max()) + 1e-12
                for g in range(7)]
        for g in range(7):
            off = -step * g
            ax.plot(t, feats['pre']['physics'][g * 8 + ch] / amps[g] + off,
                    '-', color=FEATURE_COLORS[g], lw=FEATURE_LINEWIDTH)
        ax.set_ylim(-step * 6 - 1.3, 1.3)
        ax.set_xlim(t[0], t[-1])
        ax.set_yticks(-step * np.arange(7))
        ax.set_yticklabels(FEATURE_TYPES, fontsize=7.5)
        ax.set_title(f'CH{ch + 1}', fontsize=9)
        _style_axes(ax)
        if ch // 2 < 3:
            ax.set_xticklabels([])
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    fig.tight_layout()
    fig.savefig(save_path + '.png', dpi=300)
    fig.savefig(save_path + '.tif', dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    print(f'  [Saved] {save_path}.png / {save_path}.tif')


def plot_encoder_maps(feats, cfg, save_path):
    """L2/L3 — heatmaps of Stem + each HybridEncoderBlock output (dim×400, pre/post comparison)."""
    t = _time_axis(cfg)
    layer_keys = ['stem'] + sorted(k for k in feats['pre'] if k.startswith('block_'))
    layer_labels = ['Stem (Conv1d→BN→GELU)'] + \
                   [f'HybridEncoderBlock {i+1}' for i in range(len(layer_keys) - 1)]
    n = len(layer_keys)

    fig, axes = plt.subplots(n, 2, figsize=(10.0, 1.55 * n + 0.8), sharex=True)
    for r, (key, lab) in enumerate(zip(layer_keys, layer_labels)):
        m_pre = feats['pre'][key]    # stem:(dim,400); block:(400,dim)
        m_post = feats['post'][key]
        # block output (400, dim) → transpose to (dim, 400)
        if key.startswith('block_'):
            m_pre = m_pre.T
            m_post = m_post.T
        # Each layer shares a symmetric color scale for pre/post (percentile clipping)
        joined = np.concatenate([m_pre.ravel(), m_post.ravel()])
        vlo, vhi = np.percentile(joined, [2, 98])
        lim = max(abs(vlo), abs(vhi))
        for c, m in enumerate((m_pre, m_post)):
            ax = axes[r, c] if n > 1 else axes[c]
            im = ax.imshow(m, aspect='auto', cmap='RdBu_r',
                           extent=[t[0], t[-1], m.shape[0] - 0.5, -0.5],
                           vmin=-lim, vmax=lim, interpolation='bilinear')
            if c == 0:
                ax.set_ylabel(lab, fontsize=8)
                ax.set_yticks([])
            else:
                ax.set_yticks([])
            if r == 0:
                ax.set_title('Pre-fracture' if c == 0 else 'Post-fracture',
                             fontsize=10)
            _style_axes(ax)
            if r < n - 1:
                ax.set_xticklabels([])
        # Colorbar on the right of each layer
        div = make_axes_locatable(axes[r, 1] if n > 1 else axes[1])
        cax = div.append_axes('right', size='2.5%', pad=0.05)
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(direction='in', labelsize=6)
    axes[-1, 0].set_xlabel('Time (ms)')
    axes[-1, 1].set_xlabel('Time (ms)')
    fig.savefig(save_path)
    plt.close(fig)
    print(f'  [Saved] {save_path}')


def plot_pool_gate_similarity(feats, gate_w, sim_names, sim_vals, save_path):
    """L4/L5 — pooled vectors, channel gate weights, and layer-wise pre/post cosine similarity."""
    fig = plt.figure(figsize=(8.6, 5.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.28)

    dim = feats['pre']['pool'].shape[0]
    xs = np.arange(dim)

    # (a) Pooled feature vectors pre vs post (black = pre-fracturing, red = post-fracturing)
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.plot(xs, feats['pre']['pool'], '-', color=PRE_COLOR, lw=0.9,
              label='Pre-fracture')
    ax_a.plot(xs, feats['post']['pool'], '-', color=POST_COLOR, lw=0.9,
              label='Post-fracture')
    ax_a.axhline(0, color='gray', lw=0.5, ls=':')
    ax_a.set_xlabel('Feature dimension')
    ax_a.set_ylabel('Pooled feature value')
    ax_a.set_title('(a) Layer 4 — Adaptive fusion pooling output', fontsize=9.5)
    ax_a.legend(loc='upper right', fontsize=8)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.tick_params(direction='in', labelsize=7)

    # (b) Channel gate weights
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.plot(xs, gate_w['pre'], '-', color=PRE_COLOR, lw=1.0, label='Pre')
    ax_b.plot(xs, gate_w['post'], '-', color=POST_COLOR, lw=1.0, label='Post')
    ax_b.set_xlabel('Feature dimension')
    ax_b.set_ylabel('Gate weight')
    ax_b.set_title('(b) Layer 5 — Channel gate weights', fontsize=9.5)
    ax_b.legend(loc='upper right', fontsize=8)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.tick_params(direction='in', labelsize=7)

    # (c) Layer-wise pre/post cosine similarity → representation separation process
    ax_c = fig.add_subplot(gs[1, 1])
    display = ['Input', 'Physics', 'Stem', 'Blk 1', 'Blk 2', 'Blk 3', 'Blk 4',
               'Pool', 'Gated']
    disp = display[:len(sim_vals)] if len(sim_vals) <= len(display) else sim_names
    xs2 = np.arange(len(sim_vals))
    ax_c.plot(xs2, sim_vals, 'o-', color='seagreen', lw=1.2, ms=4)
    ax_c.set_xticks(xs2)
    ax_c.set_xticklabels(disp, rotation=35, ha='right', fontsize=7.5)
    ax_c.set_ylabel('Cosine similarity (pre vs post)')
    ax_c.set_title('(c) Representation separation by layer', fontsize=9.5)
    ax_c.set_ylim(min(-0.05, min(sim_vals) - 0.05), 1.05)
    ax_c.axhline(0, color='gray', lw=0.5, ls=':')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.tick_params(direction='in', labelsize=7)

    fig.savefig(save_path)
    plt.close(fig)
    print(f'  [Saved] {save_path}')


def plot_output_summary(feats, outputs, save_path):
    """L6 — final output summary: log_f / log_R / R / confidence (no title)."""
    log_f_pre, log_f_post, log_R, R, conf = outputs

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.7),
                             gridspec_kw={'width_ratios': [1.2, 1, 1]})

    # (a) log_f pre/post and log_R (black = pre-fracturing, red = post-fracturing)
    ax = axes[0]
    xs = np.arange(3)
    vals = [log_f_pre, log_f_post, log_R]
    cols = [PRE_COLOR, POST_COLOR, '#7f7f7f']
    bars = ax.bar(xs, vals, color=cols, edgecolor='k', linewidth=0.5, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:+.3f}',
                ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(['$\\log f_{pre}$', '$\\log f_{post}$',
                        '$\\log R$'], fontsize=9)
    ax.set_title('(a) Log-space outputs', fontsize=9.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in', labelsize=7)

    # (b) R = f_post / f_pre
    ax = axes[1]
    ax.bar([0], [R], color='#ff7f0e', edgecolor='k', linewidth=0.5, width=0.5)
    ax.axhline(1.0, color='k', lw=0.7, ls='--')
    ax.text(0.97, 0.55, 'R = 1 (no change)', fontsize=7.5,
            transform=ax.transAxes, ha='right')
    ax.text(0, R, f'{R:.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks([0])
    ax.set_xticklabels(['$R = f_{post}/f_{pre}$'], fontsize=9)
    ax.set_ylim(0, max(R * 1.25, 1.5))
    ax.set_title('(b) Heterogeneity ratio', fontsize=9.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in', labelsize=7)

    # (c) Confidence gauge-style bar
    ax = axes[2]
    ax.barh([0], [conf], color='seagreen' if conf > 0 else 'firebrick',
            edgecolor='k', linewidth=0.5, height=0.5)
    ax.axvline(0, color='k', lw=0.7)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.5, 0.8)
    ax.set_yticks([0])
    ax.set_yticklabels(['Confidence'], fontsize=9)
    ax.text(conf, 0.5, f'{conf:+.3f}', ha='center', fontsize=8)
    ax.set_title('(c) Prediction confidence', fontsize=9.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in', labelsize=7)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f'  [Saved] {save_path}')


# ═══════════════════════════════════════════════════════════════════
#  Main flow
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='模型各层输出可视化 (label=1 真实数据)')
    parser.add_argument('--ckpt', default=os.path.join(ROOT, 'pgsn', 'outputs',
                        'best_model.pth'), help='模型权重路径')
    parser.add_argument('--npy', default=os.path.join(ROOT, 'data', 'preprocess',
                        'field'),
                        help='有标签现场数据 .npy 文件或目录 '
                             '(目录时自动选首个有标签文件)')
    parser.add_argument('--sample_idx', type=int, default=None,
                        help='样本索引 (默认从 label=1 样本中随机抽取一个)')
    parser.add_argument('--seed', type=int, default=2024720707,
                        help='随机抽取样本的种子')
    parser.add_argument('--output_dir', default=os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        'outputs', 'layer_visualization'))
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f'[Env] device = {device}')
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 1. Load model and sample ----
    model, cfg = load_model(args.ckpt, device)
    pre, post, meta = load_positive_sample(
        resolve_npy_path(args.npy), args.sample_idx, args.seed)

    pre_t = torch.from_numpy(pre).float().unsqueeze(0).to(device)    # (1,8,400)
    post_t = torch.from_numpy(post).float().unsqueeze(0).to(device)

    # ---- 2. Full model forward pass (verify final output) ----
    x = torch.cat([pre_t, post_t], dim=1)                            # (1,16,400)
    with torch.no_grad():
        log_f_post, log_f_pre, log_R, R_value, confidence, _ = model(x)
    outputs = (float(log_f_pre), float(log_f_post), float(log_R),
               float(R_value), float(confidence))
    print(f'[Forward] log_f_pre={outputs[0]:+.4f}, log_f_post={outputs[1]:+.4f}, '
          f'log_R={outputs[2]:+.4f}, R={outputs[3]:.4f}, '
          f'confidence={outputs[4]:+.4f}')

    # ---- 3. Normalization + layer-by-layer capture ----
    pre_norm, post_norm = normalize_like_model(pre_t, post_t)
    # pre_norm, post_norm = normalize_per_channel(pre_t), normalize_per_channel(post_t)
    feats, gate_w = capture_layer_outputs(model, pre_norm, post_norm)

    sim_names, sim_vals = layer_similarity(
        feats, pre_norm.squeeze(0).cpu().numpy(),
        post_norm.squeeze(0).cpu().numpy())
    print('[Similarity] 各层 pre/post 余弦相似度:')
    for n, s in zip(sim_names, sim_vals):
        print(f'    {n:12s} {s:+.4f}')

    # ---- 4. Plot ----
    print('\n[Step] 生成各层可视化 ...')
    od = args.output_dir
    plot_input_waveform(pre_norm.squeeze(0).cpu().numpy(),
                        post_norm.squeeze(0).cpu().numpy(),
                        cfg, os.path.join(od, 'fig_layer0_input'))
    # Split figures: separate figure for pre and post, both using black waveform (everything else same as original)
    plot_input_waveform_single(pre_norm.squeeze(0).cpu().numpy(),
                               cfg, os.path.join(od, 'fig_layer0_input_pre'),
                               'Pre-fracture')
    plot_input_waveform_single(post_norm.squeeze(0).cpu().numpy(),
                               cfg, os.path.join(od, 'fig_layer0_input_post'),
                               'Post-fracture')
    plot_physics_features(feats, cfg,
                          os.path.join(od, 'fig_layer1_physics'))
    plot_encoder_maps(feats, cfg,
                      os.path.join(od, 'fig_layer2_3_encoder.png'))
    plot_pool_gate_similarity(feats, gate_w, sim_names, sim_vals,
                              os.path.join(od, 'fig_layer4_5_pool_gate.png'))
    plot_output_summary(feats, outputs,
                        os.path.join(od, 'fig_layer6_outputs.png'))

    # ---- 5. Save values ----
    np.savez(os.path.join(od, 'layer_outputs.npz'),
             input_pre=pre_norm.squeeze(0).cpu().numpy(),
             input_post=post_norm.squeeze(0).cpu().numpy(),
             **{f'{b}_{k}': v for b in feats for k, v in feats[b].items()},
             gate_pre=gate_w['pre'], gate_post=gate_w['post'],
             sim_names=np.array(sim_names), sim_vals=np.array(sim_vals),
             outputs=np.array(outputs))
    print(f'[Done] 结果已保存至: {od}')


if __name__ == '__main__':
    main()
