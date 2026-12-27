"""
Schematic explaining the meaning of AUPRC (based on real model evaluation data)
=========================================
Reproduces the real evaluation procedure of `pgsn/evaluate.py`: loads the best trained model
(`pgsn/outputs/best_model.pth`), runs forward inference on real field well-interval samples
(labeled .npy data in `data/validateDatas/`),
obtains model prediction scores and true labels, computes a real Precision-Recall curve
and AUPRC, and draws a schematic explaining what AUPRC means:

  - Real PR curve (from real evaluation, not a randomly simulated curve);
  - Random-classifier baseline (horizontal dashed line, height = positive rate π);
  - AUPRC fill (the whole area under the PR curve), split into two parts by the random baseline:
    below the baseline is the default base color band, above the baseline is the gain color band;
    where the curve falls below the baseline, that segment is entirely the default base band;
  - Formula annotation (AUPRC integral); the specific explanatory caption is given in the main text caption,
    not written inside the figure.

No numeric values are annotated in the figure except axis ticks.
Plot style is consistent with `visualization/plot_noise_augmentation.py`
(Times New Roman / inward ticks / 600 dpi LZW TIF journal submission format).
A control schematic is also drawn with the same structure: scores independent of labels are randomly generated,
whose PR curve fluctuates around the random baseline (AUPRC ≈ π), for comparison.

Output: `visualization/outputs/auprc_illustration/`
    - fig_auprc_illustration.tif        : real evaluation, 600 dpi, LZW compression (for journal submission)
    - fig_auprc_illustration.png        : 300 dpi preview
    - fig_auprc_illustration_random.tif : ≈ random-baseline control, 600 dpi, LZW compression
    - fig_auprc_illustration_random.png : 300 dpi preview
    - fig_score_scatter.tif            : new positive/negative sample score scatter comparison, 600 dpi, LZW
    - fig_score_scatter.png            : 300 dpi preview

Run: from the project root, `python visualization/AUPRC_show.py`
(inference scores and labels are cached as .npz; reruns do not re-run inference.)
"""

import os
import sys
import glob

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, average_precision_score

# Add the project root to path so pgsn can be imported
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pgsn.model import PhysicsGuidedSiameseNet
from pgsn.compat import load_checkpoint
from pgsn.config import TrainConfig

# ---------- Global plot configuration (journal style: Times New Roman / inward ticks / 600 dpi) ----------
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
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
})

# Okabe-Ito colorblind-safe palette (consistent with the project's unified palette visualization/palette.py)
CURVE_COLOR = '#0072B2'    # Real PR curve / positive-sample scatter: dark blue; default base band below the baseline
BASELINE_COLOR = '#D55E00'  # Random baseline: vermillion
GAIN_COLOR = '#E69F00'      # Gain color band above the baseline: orange (Okabe-Ito)
NEG_COLOR = '#999999'       # Negative-sample scatter: medium gray

CKPT_PATH = os.path.join(ROOT, 'pgsn', 'outputs', 'best_model.pth')
VAL_DIR = os.path.join(ROOT, 'data', 'validateDatas')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'outputs', 'auprc_illustration')
CACHE_PATH = os.path.join(OUT_DIR, 'auprc_eval_cache.npz')


def load_model(device):
    """Load the best model saved by pgsn training (with its configuration)."""
    ckpt = load_checkpoint(CKPT_PATH, device=device)
    cfg = ckpt.get('config') or TrainConfig.load(
        os.path.join(ROOT, 'pgsn', 'outputs', 'final_config.json'))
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
    return model


def load_well_data(file_path):
    """Load a well-interval .npy (object array: [pre(8,400), post(8,400), label])."""
    data = np.load(file_path, allow_pickle=True)
    pre = np.stack([item[0] for item in data]).astype(np.float32)
    post = np.stack([item[1] for item in data]).astype(np.float32)
    labels = np.array([item[2] for item in data], dtype=np.float32)
    return pre, post, labels


def select_evaluation_file():
    """Select the validation well with the lowest positive rate (a more typical imbalanced real evaluation scenario)."""
    best_path, best_rate, best_data = None, np.inf, None
    for path in sorted(glob.glob(os.path.join(VAL_DIR, '*.npy'))):
        pre, post, labels = load_well_data(path)
        rate = float(labels.mean())
        print(f'候选数据: {os.path.basename(path)} | '
              f'样本数={len(labels)} | 正样本比例={rate:.4f}')
        if rate < best_rate:
            best_path, best_rate, best_data = path, rate, (pre, post, labels)
    return best_path, best_data


def run_inference(model, pre, post, labels, device, batch_size=128):
    """Inference consistent with pgsn/evaluate.py: score = (confidence + 1) / 2."""
    scores = []
    n = len(pre)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            pre_b = torch.from_numpy(pre[i:i + batch_size]).to(device)
            post_b = torch.from_numpy(post[i:i + batch_size]).to(device)
            x = torch.cat([pre_b, post_b], dim=1)  # (B, 16, 400)
            conf = model(x)[4]                     # (B, 1), ∈ (−1, 1)
            scores.append(((conf.squeeze(-1) + 1.0) / 2.0).cpu().numpy())
    return np.concatenate(scores), labels


def plot_auprc_schematic(recall, precision, auprc, pos_rate, out_base,
                         curve_label='PR curve',
                         note_xytext=(0.02, 0.015)):
    """Draw a single AUPRC-meaning schematic and save it as journal-quality TIF + preview PNG."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))

    # 1. AUPRC fill: split into two parts by the random baseline —
    #    below the baseline (including segments where the curve is below the baseline) is the default base band,
    #    above the baseline is the gain band; together they form the whole area under the curve.
    ax.fill_between(recall, 0, np.minimum(precision, pos_rate),
                    color=CURVE_COLOR, alpha=0.16, zorder=1)
    ax.fill_between(recall, pos_rate, precision,
                    where=precision > pos_rate,
                    color=GAIN_COLOR, alpha=0.30, zorder=1,
                    interpolate=True)

    # 3. PR curve
    ax.plot(recall, precision, color=CURVE_COLOR, linewidth=1.5, zorder=3,
            label=curve_label)

    # 4. Random-classifier baseline: Precision always equals the positive rate π
    ax.axhline(pos_rate, color=BASELINE_COLOR, linestyle='--', linewidth=1.2,
               zorder=3, label='Random baseline')

    # ---- Annotation: formula and meaning of AUPRC (placed in the upper-right blank area, not covering the curve) ----
    # formula = (r'$\mathrm{AUPRC} = \int_{0}^{1} P(r)\,\mathrm{d}r$')
            #    '\narea under the PR curve;\nlarger shaded area $\\Rightarrow$ '
            #    'stronger\ndiscrimination over random ($\\pi$)')
    # ax.text(0.98, 0.98, formula, fontsize=8.5, color='#333333',
    #         ha='right', va='top', linespacing=1.5,
    #         bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
    #                   edgecolor='0.5', alpha=0.9, linewidth=0.6))

    # ---- Annotation: meaning of the random baseline (single line in the blank band, arrow points to the baseline, position given by note_xytext) ----
    ax.annotate('Random classifier: Precision $\\equiv \\pi$ (positive rate)',
                xy=(0.30, pos_rate), xytext=note_xytext,
                fontsize=8.5, color=BASELINE_COLOR, ha='left', va='bottom',
                arrowprops=dict(arrowstyle='->', color=BASELINE_COLOR,
                                lw=0.9, connectionstyle='arc3,rad=-0.2'))

    # ---- Axes ----
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.minorticks_on()

    # ---- Legend: placed in the upper-right blank area, rounded-rectangle frame ----
    auprc_patch = mpatches.Patch(facecolor=CURVE_COLOR, alpha=0.16,
                                 label='Base')
    gain_patch = mpatches.Patch(facecolor=GAIN_COLOR, alpha=0.30,
                                label='Gain over baseline')
    ax.legend(handles=ax.get_lines() + [auprc_patch, gain_patch],
              loc='upper right', bbox_to_anchor=(0.99, 0.99),
              handlelength=1.6, labelspacing=0.35,
              frameon=True, framealpha=0.9, edgecolor='0.5',
              fancybox=True, borderpad=0.4)

    fig.tight_layout()
    save_figure(fig, out_base)
    print(f'AUPRC = {auprc:.4f} | 正样本比例 π = {pos_rate:.4f} '
          f'(数值仅打印于控制台, 未写入图中)')


def save_figure(fig, out_base):
    """Save journal-quality TIF (600 dpi, LZW) and preview PNG (300 dpi)."""
    tif_path = out_base + '.tif'
    png_path = out_base + '.png'
    fig.savefig(tif_path, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f'已保存: {tif_path}')
    print(f'已保存: {png_path}')


def plot_score_scatter(cases, out_base):
    """Standalone new figure: positive/negative sample prediction score scatter comparison (two panels).

    The horizontal axis is the prediction score; positive and negative samples are arranged on two rows with vertical jitter;
    the separation between the two groups intuitively explains the level of the PR curve and AUPRC.
    cases: [(scores, labels, panel_tag), ...]
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    rng = np.random.default_rng(7)
    for ax, (scores, labels, tag) in zip(axes, cases):
        for val, color in [(1, CURVE_COLOR), (0, NEG_COLOR)]:
            mask = labels == val
            y = val + rng.uniform(-0.35, 0.35, size=int(mask.sum()))
            ax.scatter(scores[mask], y, s=4, alpha=0.35, color=color,
                       edgecolors='none', zorder=2,
                       label='Positive samples' if val == 1
                       else 'Negative samples')
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 1.6)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Negative', 'Positive'])
        ax.set_xlabel('Score')
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.minorticks_on()
        ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontsize=10,
                fontweight='bold', va='bottom', ha='right')

    # Legend: in the blank band between the two rows of scatter points in panel (a), rounded-rectangle frame
    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='', color='w',
               markerfacecolor=CURVE_COLOR, markersize=6,
               label='Positive samples'),
        Line2D([0], [0], marker='o', linestyle='', color='w',
               markerfacecolor=NEG_COLOR, markersize=6,
               label='Negative samples'),
    ]
    axes[0].legend(handles=legend_handles, loc='center',
                   bbox_to_anchor=(0.5, 0.5), handlelength=1.0,
                   labelspacing=0.35, frameon=True, framealpha=0.9,
                   edgecolor='0.5', fancybox=True, borderpad=0.4)

    fig.tight_layout()
    save_figure(fig, out_base)


def make_random_baseline_example(pos_rate, n=1958, seed=42):
    """Randomly generate a set of scores independent of labels: the PR curve fluctuates around the random baseline.

    Scores are completely independent of labels (uniform random); when samples are taken in descending score order,
    the positive rate always stays approximately π, so the PR curve ≈ baseline and AUPRC ≈ π.
    """
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < pos_rate).astype(np.float64)
    scores = rng.uniform(0.0, 1.0, size=n)
    return scores, labels


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Obtain real-evaluation prediction scores and labels (with cache) ----
    if os.path.exists(CACHE_PATH):
        cache = np.load(CACHE_PATH)
        scores, labels = cache['scores'], cache['labels']
        print(f'使用缓存的评估结果: {CACHE_PATH}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'运行设备: {device}')
        model = load_model(device)
        data_path, (pre, post, labels) = select_evaluation_file()
        print(f'评估数据: {data_path}')
        scores, labels = run_inference(model, pre, post, labels, device)
        np.savez_compressed(CACHE_PATH, scores=scores, labels=labels)
        print(f'评估结果已缓存: {CACHE_PATH}')

    # ---- Compute the real PR curve and AUPRC ----
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = float(average_precision_score(labels, scores))
    pos_rate = float(labels.mean())
    print(f'样本数: {len(labels)} | 正样本: {int(labels.sum())} | '
          f'负样本: {int((1 - labels).sum())}')

    plot_auprc_schematic(recall, precision, auprc, pos_rate,
                         os.path.join(OUT_DIR, 'fig_auprc_illustration'))

    # ---- Control: schematic ≈ random baseline (randomly generated scores independent of labels) ----
    scores_b, labels_b = make_random_baseline_example(pos_rate)
    precision_b, recall_b, _ = precision_recall_curve(labels_b, scores_b)
    auprc_b = float(average_precision_score(labels_b, scores_b))
    pos_rate_b = float(labels_b.mean())
    plot_auprc_schematic(recall_b, precision_b, auprc_b, pos_rate_b,
                         os.path.join(OUT_DIR, 'fig_auprc_illustration_random'),
                         curve_label='PR curve (random)',
                         note_xytext=(0.02, 0.22))

    # ---- New figure: positive/negative sample score scatter comparison (intuitively shows data separability) ----
    plot_score_scatter([(scores, labels, '(a)'),
                        (scores_b, labels_b, '(b)')],
                       os.path.join(OUT_DIR, 'fig_score_scatter'))

    print(f'\n完成，输出目录: {OUT_DIR}')


if __name__ == '__main__':
    main()
