"""
Plot Training Curves from Run Logs
====================================
Parse epoch-level metrics (loss / AUPRC / AUPRC_norm) from the training logs
(run_20260801_143253.log: 3 seeds; run_20260801_210324.log: 2 seeds;
run_20260803_150242.log: baselines incl. SE-ResNet, 2 seeds) and draw
training curves per method. (method, seed) pairs appearing in multiple logs
are deduplicated (first occurrence wins).

Outputs (into experiments/results/):
  1. training_curves_<method>.png  per-method 3-panel figure:
        (a) Loss (log10), (b) AUPRC, (c) AUPRC_norm
        thin lines = individual seeds, thick line = mean, shade = mean±std
  2. training_curves_overview.png  all methods compared (mean curves):
        (a) Loss (log10), (b) AUPRC, (c) AUPRC_norm (0-baseline dashed)

Usage: python experiments/plot_training_curves.py
"""
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Unified global palette (single source: visualization/palette.py)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visualization.palette import METHOD_COLORS as COLORS

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
LOG_FILES = [
    os.path.join(RESULTS_DIR, 'run_20260801_143253.log'),
    os.path.join(RESULTS_DIR, 'run_20260801_210324.log'),
    os.path.join(RESULTS_DIR, 'run_20260803_150242.log'),
]

# Journal-style font (Times New Roman), consistent with visualization/ scripts
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

METHODS = ['Full_PGSN', 'No_Physics', 'No_Domain', 'No_Semi', 'No_Augment',
           'ResNet-1D', 'SE-ResNet', 'Transformer']
LABELS = {
    'Full_PGSN': 'Full (PGSN)',
    'No_Physics': 'w/o Physics',
    'No_Domain': 'w/o Domain',
    'No_Semi': 'w/o Semi-sup',
    'No_Augment': 'w/o Augment',
    'ResNet-1D': 'ResNet-1D',
    'SE-ResNet': 'SE-ResNet',
    'Transformer': 'Transformer',
}

EPOCH_RE = re.compile(
    r'\[Epoch\s+(\d+)/\d+\]\s+loss=([\d.eE+-]+)\s+AUPRC=([\d.eE+-]+)\s+'
    r'AUPRC_norm=([\d.eE+-]+)\s+LR=')
SEED_RE = re.compile(r'Seed\s+(\d+)\.\.\.')
HEADER_RE = re.compile(r'^\s*(?:ABLATION|BASELINE):\s*([\w-]+)')


def parse_logs(log_files):
    """Return {method: {seed: {epoch: {'loss':, 'auprc':, 'auprc_norm':}}}}.
    (method, seed) pairs seen in an earlier log are skipped (dedupe)."""
    data = {m: {} for m in METHODS}
    seen = set()  # (method, seed) already collected from a previous log
    for path in log_files:
        if not os.path.exists(path):
            print(f'warning: log not found, skipped: {path}')
            continue
        method = None
        seed = None
        active = False  # whether current (method, seed) passes dedupe
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                mh = HEADER_RE.match(line)
                if mh:
                    method = mh.group(1)
                    if method not in data:
                        data[method] = {}
                    seed = None
                    continue
                sm = SEED_RE.search(line)
                if sm and method is not None:
                    seed = sm.group(1)
                    if (method, seed) in seen:
                        print(f'  dedupe: skip {method} seed {seed} in {os.path.basename(path)}')
                        active = False
                    else:
                        seen.add((method, seed))
                        data[method].setdefault(seed, {})
                        active = True
                    continue
                em = EPOCH_RE.search(line)
                if em and method is not None and seed is not None and active:
                    epoch = int(em.group(1))
                    data[method][seed][epoch] = {
                        'loss': float(em.group(2)),
                        'auprc': float(em.group(3)),
                        'auprc_norm': float(em.group(4)),
                    }
    return data


def build_matrix(seed_records, key):
    """seed_records: {seed: {epoch: val}} -> (epochs, matrix[n_seed, n_epoch])."""
    epochs = sorted({e for rec in seed_records.values() for e in rec})
    seeds = list(seed_records.keys())
    mat = np.full((len(seeds), len(epochs)), np.nan)
    for i, s in enumerate(seeds):
        for e, v in seed_records[s].items():
            mat[i, epochs.index(e)] = v[key]
    return np.asarray(epochs), mat


def log10_loss(loss):
    """loss -> log10(loss) (loss clipped below at 1e-8 to stay finite)."""
    return np.log10(np.clip(loss, 1e-8, None))


def _mean_std(mat, transform=None):
    """Column-wise mean/std ignoring NaN (optionally after transform)."""
    x = mat
    if transform is not None:
        x = transform(mat)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
    return mean, std


def _finalize_ax(ax, xlabel, ylabel, title, legend=False, yzero=False):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if yzero:
        ax.axhline(0, color='gray', linestyle='--', linewidth=1.0, alpha=0.8)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(fontsize=8, loc='best', ncol=2)


def plot_method(method, seed_records, out_path):
    """3-panel per-method figure: loss / AUPRC / AUPRC_norm."""
    epochs, loss = build_matrix(seed_records, 'loss')
    _, auprc = build_matrix(seed_records, 'auprc')
    _, norm = build_matrix(seed_records, 'auprc_norm')
    seeds = list(seed_records.keys())
    color = COLORS[method]

    panels = [
        (loss, log10_loss, 'Loss (log$_{10}$)', '(a) Loss'),
        (auprc, None, 'AUPRC', '(b) AUPRC'),
        (norm, None, 'AUPRC$_{norm}$', '(c) AUPRC$_{norm}$'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (mat, tf, ylab, title) in zip(axes, panels):
        for i, s in enumerate(seeds):
            x = epochs if tf is None else epochs
            y = tf(mat[i]) if tf is not None else mat[i]
            ax.plot(x, y, color=color, alpha=0.25, lw=1.0, label=f'seed {s}')
        mean, std = _mean_std(mat, tf)
        ax.plot(epochs, mean, color=color, lw=2.4, label='mean')
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15,
                        label='mean±std')
        if tf is not None:
            valid = mean[np.isfinite(mean)]
            if valid.size:
                lo = np.percentile(valid, 2)
                hi = np.percentile(valid, 98)
                ax.set_ylim(max(lo - 0.2, -1.0), hi + 0.2)
        _finalize_ax(ax, 'Epoch', ylab, title, legend=(axes[-1] is ax))
    fig.suptitle(f'Training curves — {LABELS[method]} ({len(seeds)} seeds)',
                 fontsize=13, y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'saved: {out_path}')


def plot_overview(data, out_path):
    """All methods compared with mean curves (loss / AUPRC / AUPRC_norm)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    panels = [
        ('loss', log10_loss, 'Loss (log$_{10}$)', '(a) Loss'),
        ('auprc', None, 'AUPRC', '(b) AUPRC'),
        ('auprc_norm', None, 'AUPRC$_{norm}$', '(c) AUPRC$_{norm}$'),
    ]
    for ax, (key, tf, ylab, title) in zip(axes, panels):
        for method in METHODS:
            if method not in data or not data[method]:
                continue
            epochs, mat = build_matrix(data[method], key)
            mean, _ = _mean_std(mat, tf)
            ax.plot(epochs, mean, color=COLORS[method], lw=2.0,
                    label=LABELS[method])
        _finalize_ax(ax, 'Epoch', ylab, title, legend=(axes[-1] is ax),
                     yzero=(key == 'auprc_norm'))
    fig.suptitle('Mean training curves (per-method seed counts may differ)',
                 fontsize=14, y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'saved: {out_path}')


def main():
    data = parse_logs(LOG_FILES)
    for method in METHODS:
        if method in data and data[method]:
            plot_method(method, data[method],
                        os.path.join(RESULTS_DIR, f'training_curves_{method}.png'))
    plot_overview(data, os.path.join(RESULTS_DIR, 'training_curves_overview.png'))
    print('\nAll training-curve figures generated!')


if __name__ == '__main__':
    main()
