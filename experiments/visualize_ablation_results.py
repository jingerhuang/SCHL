"""
Ablation + Baseline Results Visualization
==========================================
Merge all *_ablation_baseline_results.json under experiments/results/
(2 seeds + 3 seeds -> 5 seeds total) and report mean±std across seeds for
two metrics (one figure set per metric):
  - AUPRC_norm  (original metric, kept as-is)
  - AUPRC       (recovered from pos_rate: AUPRC = AUPRC_norm*(1-pos_rate)+pos_rate)
AUPRC figures include the random baseline (AUPRC = positive rate).

Outputs (each panel is a single figure):
  1. ablation_grouped_bars_auprc.tif / _norm.tif   Test-set bar chart (macro style, labeled)
  2. ablation_macro_auprc.tif / _norm.tif          Macro bar chart (per metric)
  3. ablation_macro_table_auprc.tif / _norm.tif    Val/Test result table (per metric)
  4. ablation_val_time_epochs.tif                  combined: best_val / time / epochs
  5. ablation_combined_six_panel.tif               journal-spec TIFF: 180 mm double-column
                                                   width, 600 dpi, LZW compression
  6. ablation_combined_six_panel_draft.tif         draft preview of the six-panel figure

Usage: python experiments/visualize_ablation_results.py
"""
import os
import json
import glob
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke

# Unified global palette (single source: visualization/palette.py)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visualization.palette import METHOD_COLORS as COLORS
from visualization.palette import RANDOM_BASELINE_COLOR

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

# Journal-style font: Times New Roman everywhere (no fallback fonts)
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

# ── Unified font sizes & line widths (scaled per figure to match its size) ──
F_BASE = 12      # font size for a ~6-inch-wide single-panel figure
F_COMPACT = 8    # journal compact font size (180 mm double-column)
W_BAR_EDGE = 0.4     # bar edge linewidth (draft)
W_BAR_EDGE_CMP = 0.3 # bar edge linewidth (compact)
W_ERR = 0.8          # error-bar linewidth (draft)
W_ERR_CMP = 0.5      # error-bar linewidth (compact)
W_BASELINE = 1.5     # random-baseline dashed linewidth (draft)
W_BASELINE_CMP = 0.9 # random-baseline dashed linewidth (compact)
W_ZERO = 1.0         # zero-line dashed linewidth (draft)
W_ZERO_CMP = 0.6     # zero-line dashed linewidth (compact)


def _scale_factor(width_in, n_panels=1):
    """Scale fonts/lines with the per-panel width so all figures share one
    consistent visual weight regardless of final size / panel count."""
    return (width_in / n_panels) / 6.0


def _fs(width_in, base=F_BASE, n_panels=1):
    """Font size matched to the figure's per-panel width."""
    return base * _scale_factor(width_in, n_panels)

# Display order & colors
ABLATION_ORDER = ['Full_PGSN', 'No_Physics', 'No_Domain', 'No_Semi', 'No_Augment',
                  'ResNet1D', 'SEResNet1D', 'Transformer', 'Traditional']
ABLATION_LABELS = {
    'Full_PGSN': 'Full (PGSN)',
    'No_Physics': 'w/o Physics',
    'No_Domain': 'w/o Domain',
    'No_Semi': 'w/o Semi-sup',
    'No_Augment': 'w/o Augment',
    'ResNet1D': 'ResNet-1D',
    'SEResNet1D': 'SE-ResNet',
    'Transformer': 'Transformer',
    'Traditional': 'Traditional',
}
WELL_LABELS = {'VAL': 'Val', 'TEST': 'Test', '_macro': 'Macro'}
METRIC_TITLES = {'auprc': 'AUPRC', 'norm': 'AUPRC$_{norm}$'}
RANDOM_BASELINE_LABEL = 'Random baseline (pos. rate)'
RANDOM_BASELINE_STROKE = withStroke(linewidth=2.6, foreground='black')  # black outline so it stays visible over red bars

# ─────────────────────────────────────────────
# 1. Load & merge all seeds (dual metrics + pos_rate)
# ─────────────────────────────────────────────
def _recover_auprc(wd):
    """Recover AUPRC from pos_rate: AUPRC = AUPRC_norm * (1 - pos_rate) + pos_rate."""
    norm = wd.get('AUPRC_norm')
    pr = wd.get('pos_rate')
    if norm is None or pr is None:
        return np.nan
    return norm * (1.0 - pr) + pr


def _discover_wells(data):
    """Discover well names dynamically from meta.eval_wells (fallback: from data)."""
    wells = list(data.get('meta', {}).get('eval_wells', []) or [])
    if not wells:
        for exp in ABLATION_ORDER:
            entry = data.get(exp)
            if isinstance(entry, list) and entry:
                wells = [w for w in entry[0].get('wells', {}) if w != '_macro']
                break
    return wells


def _collect_wells(per_exp, exp, wells, test_wells):
    """Collect per-run well metrics (AUPRC + AUPRC_norm + pos_rate) and aggregate by Val/Test.
    Convention: last well -> Test, remaining wells -> Val; average within group first."""
    test_wells = set(test_wells)
    members = {w: wd for w, wd in wells.items() if w != '_macro'}
    for well, wd in members.items():
        per_exp[exp]['wells'].setdefault(well, []).append(_recover_auprc(wd))
        per_exp[exp]['wells_norm'].setdefault(well, []).append(wd.get('AUPRC_norm', np.nan))
        per_exp[exp]['pos_rate'].setdefault(well, []).append(wd.get('pos_rate', np.nan))
    for group, is_test in [('VAL', False), ('TEST', True)]:
        vals_auprc, vals_norm, vals_pr = [], [], []
        for well, wd in members.items():
            a = _recover_auprc(wd)
            if (well in test_wells) == is_test and not np.isnan(a):
                vals_auprc.append(a)
                vals_norm.append(wd.get('AUPRC_norm', np.nan))
                vals_pr.append(wd.get('pos_rate', np.nan))
        per_exp[exp]['wells'].setdefault(group, []).append(np.mean(vals_auprc) if vals_auprc else np.nan)
        per_exp[exp]['wells_norm'].setdefault(group, []).append(np.mean(vals_norm) if vals_norm else np.nan)
        per_exp[exp]['pos_rate'].setdefault(group, []).append(np.mean(vals_pr) if vals_pr else np.nan)
    if '_macro' in wells:
        per_exp[exp]['wells'].setdefault('_macro', []).append(_recover_auprc(wells['_macro']))
        per_exp[exp]['wells_norm'].setdefault('_macro', []).append(wells['_macro'].get('AUPRC_norm', np.nan))
        per_exp[exp]['pos_rate'].setdefault('_macro', []).append(wells['_macro'].get('pos_rate', np.nan))


def load_all_seeds(results_dir):
    """Merge all seed runs from JSONs -> {exp: {'wells', 'wells_norm', 'pos_rate', ...}}
    Runs are deduplicated by (exp, seed) so that overlapping seed lists across
    files (e.g. ResNet1D 2002/42 in both 1_ and 2_) are not double-counted;
    the first occurrence wins. Traditional (no seeds) is kept once."""
    files = sorted(glob.glob(os.path.join(results_dir, '*_ablation_baseline_results.json')))
    if not files:
        raise FileNotFoundError(f'No *_ablation_baseline_results.json found in {results_dir}')

    seeds_meta = []
    per_exp = {name: {'wells': {}, 'wells_norm': {}, 'pos_rate': {}, 'best_val': [],
                      'epochs': [], 'elapsed': [], 'params': []}
               for name in ABLATION_ORDER}
    seen_seeds = {name: set() for name in ABLATION_ORDER}  # dedupe (exp, seed)
    traditional_loaded = False

    for fpath in files:
        with open(fpath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        seeds_meta.append(data.get('meta', {}).get('seeds', []))
        wells_list = _discover_wells(data)
        test_wells = wells_list[-1:] if wells_list else []  # last well -> Test set
        for exp in ABLATION_ORDER:
            entry = data.get(exp)
            if entry is None:
                continue
            if isinstance(entry, list):  # deep models with seeds
                for run in entry:
                    seed = run.get('seed')
                    if seed in seen_seeds[exp]:
                        print(f'  dedupe: skip {exp} seed {seed} in {os.path.basename(fpath)} (already loaded)')
                        continue
                    seen_seeds[exp].add(seed)
                    _collect_wells(per_exp, exp, run.get('wells', {}), test_wells)
                    per_exp[exp]['best_val'].append(run.get('best_val_AUPRC_norm', np.nan))
                    per_exp[exp]['epochs'].append(run.get('epochs_trained', np.nan))
                    per_exp[exp]['elapsed'].append(run.get('elapsed_sec', np.nan))
                    per_exp[exp]['params'].append(run.get('params', np.nan))
            else:  # Traditional (no seeds) -> keep only once
                if traditional_loaded:
                    print(f'  dedupe: skip Traditional in {os.path.basename(fpath)} (already loaded)')
                    continue
                traditional_loaded = True
                _collect_wells(per_exp, exp, entry, test_wells)
                per_exp[exp]['best_val'].append(np.nan)
                per_exp[exp]['epochs'].append(np.nan)
                per_exp[exp]['elapsed'].append(np.nan)
                per_exp[exp]['params'].append(np.nan)

    print(f'Merged files: {[os.path.basename(f) for f in files]}')
    print(f'File seed lists: {seeds_meta}')
    print(f'Runs per method after dedupe: '
          + ', '.join(f'{ABLATION_LABELS[e]}={len(per_exp[e]["best_val"])}' for e in ABLATION_ORDER))
    return per_exp


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return np.nan, np.nan
    return arr.mean(), arr.std(ddof=1 if arr.size > 1 else 0)


def _get_series(per_exp, exp, well, metric):
    store = per_exp[exp]['wells'] if metric == 'auprc' else per_exp[exp].get('wells_norm', {})
    return store.get(well, [np.nan])


def _get_pos_rate(per_exp, exp, well):
    """Group positive rate (same across experiments; average over available ones)."""
    prs = []
    for e in ABLATION_ORDER:
        m, _ = mean_std(per_exp[e]['pos_rate'].get(well, [np.nan]))
        if not np.isnan(m):
            prs.append(m)
    return np.mean(prs) if prs else np.nan


# ─────────────────────────────────────────────
# 2. Fig: Val/Test grouped bars (one figure per metric)
# ─────────────────────────────────────────────
def plot_test_bars(per_exp, metric, out_path):
    """Test-set bar chart (single figure, macro style: labels on bars, no table)."""
    fw, fh = 7.0, 3.6
    fig, ax = plt.subplots(figsize=(fw, fh))
    fs = _fs(fw)
    means, stds, labels, colors = [], [], [], []
    for exp in ABLATION_ORDER:
        m, s = mean_std(_get_series(per_exp, exp, 'TEST', metric))
        means.append(m)
        stds.append(s)
        labels.append(ABLATION_LABELS[exp])
        colors.append(COLORS[exp])
    ypos = np.arange(len(labels))[::-1]
    bars = ax.barh(ypos, means, xerr=stds, capsize=3, color=colors,
                   edgecolor='black', linewidth=W_BAR_EDGE, height=0.68,
                   error_kw=dict(ecolor='black', elinewidth=W_ERR))
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel(METRIC_TITLES[metric], fontsize=fs)
    ax.tick_params(axis='x', labelsize=fs * 0.9)
    if metric == 'auprc':
        pr = _get_pos_rate(per_exp, ABLATION_ORDER[0], 'TEST')
        if not np.isnan(pr):
            ax.axvline(pr, color=RANDOM_BASELINE_COLOR, linestyle='--', linewidth=W_BASELINE,
                       label=RANDOM_BASELINE_LABEL,
                       path_effects=[RANDOM_BASELINE_STROKE])
    else:
        ax.axvline(0, color='gray', linestyle='--', linewidth=W_ZERO,
                   label=RANDOM_BASELINE_LABEL)
    ax.grid(axis='x', alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    valid = [m for m in means if not np.isnan(m)]
    if valid:
        ax.set_xlim(left=min(valid) - 0.25)
    texts = []
    for bar, m, s in zip(bars, means, stds):
        if not np.isnan(m):
            s_ = s if not np.isnan(s) else 0.0
            # text sits at the right end of the bar (right end = 0 for negative bars)
            text_x = max(bar.get_width(), 0.0) + s_ + 0.02
            texts.append(ax.text(text_x, bar.get_y() + bar.get_height() / 2,
                                 f'{m:.3f}±{s:.3f}', va='center', fontsize=fs * 0.9))
    if valid and texts:
        # measure rendered text width and extend the right limit so labels stay inside
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        right = max(t.get_window_extent(renderer=renderer).x1 for t in texts)
        right_data = ax.transData.inverted().transform((right, 0))[0] + 0.02
        ax.set_xlim(left=min(valid) - 0.25, right=right_data)
    ax.legend(fontsize=fs * 0.9, loc='lower right')
    plt.tight_layout(pad=0.4)
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f'saved: {out_path}')


# ─────────────────────────────────────────────
# 3. Fig: Macro bar / Val-Test table (each panel is a single figure)
# ─────────────────────────────────────────────
def plot_macro_bar(per_exp, metric, out_path):
    """Macro bar chart (single figure)."""
    fw, fh = 7.0, 3.6
    fig, ax = plt.subplots(figsize=(fw, fh))
    fs = _fs(fw)
    means, stds, labels, colors = [], [], [], []
    for exp in ABLATION_ORDER:
        m, s = mean_std(_get_series(per_exp, exp, '_macro', metric))
        means.append(m)
        stds.append(s)
        labels.append(ABLATION_LABELS[exp])
        colors.append(COLORS[exp])
    ypos = np.arange(len(labels))[::-1]
    bars = ax.barh(ypos, means, xerr=stds, capsize=3, color=colors,
                   edgecolor='black', linewidth=W_BAR_EDGE, height=0.68,
                   error_kw=dict(ecolor='black', elinewidth=W_ERR))
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel(METRIC_TITLES[metric], fontsize=fs)
    ax.tick_params(axis='x', labelsize=fs * 0.9)
    if metric == 'auprc':
        pr = _get_pos_rate(per_exp, ABLATION_ORDER[0], '_macro')
        if not np.isnan(pr):
            ax.axvline(pr, color=RANDOM_BASELINE_COLOR, linestyle='--', linewidth=W_BASELINE,
                       label=RANDOM_BASELINE_LABEL,
                       path_effects=[RANDOM_BASELINE_STROKE])
    else:
        ax.axvline(0, color='gray', linestyle='--', linewidth=W_ZERO,
                   label=RANDOM_BASELINE_LABEL)
    ax.grid(axis='x', alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    valid = [m for m in means if not np.isnan(m)]
    if valid:
        ax.set_xlim(left=min(valid) - 0.25)
    texts = []
    for bar, m, s in zip(bars, means, stds):
        if not np.isnan(m):
            s_ = s if not np.isnan(s) else 0.0
            # text sits at the right end of the bar (right end = 0 for negative bars)
            text_x = max(bar.get_width(), 0.0) + s_ + 0.02
            texts.append(ax.text(text_x, bar.get_y() + bar.get_height() / 2,
                                 f'{m:.3f}±{s:.3f}', va='center', fontsize=fs * 0.9))
    if valid:
        # measure rendered text width and extend the right limit so labels stay inside
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        right = max(t.get_window_extent(renderer=renderer).x1 for t in texts)
        right_data = ax.transData.inverted().transform((right, 0))[0] + 0.02
        ax.set_xlim(left=min(valid) - 0.25, right=right_data)
    ax.legend(fontsize=fs * 0.9, loc='lower right')
    plt.tight_layout(pad=0.4)
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f'saved: {out_path}')


def plot_macro_table(per_exp, metric, out_path):
    """Val/Test result table (single figure, sized to its content)."""
    fw, fh = 5.5, 2.8
    fig, ax = plt.subplots(figsize=(fw, fh))
    fs = _fs(fw)
    wells = ['VAL', 'TEST', '_macro']
    table_data = []
    for exp in ABLATION_ORDER:
        row = []
        for w in wells:
            m, _ = mean_std(_get_series(per_exp, exp, w, metric))
            row.append(f'{m:.3f}' if not np.isnan(m) else '—')
        table_data.append(row)
    ax.axis('off')
    tbl = ax.table(cellText=table_data,
                   rowLabels=[ABLATION_LABELS[e] for e in ABLATION_ORDER],
                   colLabels=[WELL_LABELS[w] for w in wells],
                   loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fs)
    tbl.scale(1, 1.15)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#dbe9f6')
            cell.set_text_props(fontweight='bold')
        elif c == -1:
            cell.set_facecolor('#f2f2f2')
        if r > 0 and c == 0:
            cell.set_facecolor('#fbf3d9')
            cell.set_text_props(fontweight='bold')
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f'saved: {out_path}')


# ─────────────────────────────────────────────
# 4. Fig: best_val / training time / epochs (combined 3-panel figure)
# ─────────────────────────────────────────────
def _horiz_bar(ax, exps, means, stds, xlabel, compact=False, fs=None):
    """Shared horizontal bar rendering with seed-std error bars.
    fs sets the font size matched to the figure size; compact=True uses the
    journal-compact line weights."""
    labels = [ABLATION_LABELS[e] for e in exps]
    colors = [COLORS[e] for e in exps]
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, means, xerr=stds, capsize=2 if compact else 3, color=colors,
            edgecolor='black', linewidth=W_BAR_EDGE_CMP if compact else W_BAR_EDGE,
            height=0.68,
            error_kw=dict(ecolor='black', elinewidth=W_ERR_CMP if compact else W_ERR))
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.tick_params(axis='x', labelsize=fs * 0.9 if fs else None)
    ax.grid(axis='x', alpha=0.3, linewidth=0.4 if compact else 0.6)
    ax.set_axisbelow(True)


def plot_best_val_norm(per_exp, out_path):
    """Standalone best_val AUPRC_norm figure with mean±std annotated at error-bar ends.
    The x-axis range is measured from rendered text extents so that annotations
    and error bars always stay inside the plotting area."""
    fw, fh = 7.0, 3.6
    fig, ax = plt.subplots(figsize=(fw, fh))
    fs = _fs(fw)
    means, stds = [], []
    for exp in ABLATION_ORDER:
        m, s = mean_std(per_exp[exp]['best_val'])
        means.append(m)
        stds.append(0.0 if np.isnan(s) else s)
    labels = [ABLATION_LABELS[e] for e in ABLATION_ORDER]
    colors = [COLORS[e] for e in ABLATION_ORDER]
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, means, xerr=stds, capsize=3, color=colors,
            edgecolor='black', linewidth=W_BAR_EDGE, height=0.68,
            error_kw=dict(ecolor='black', elinewidth=W_ERR))
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel('Best validation AUPRC$_{norm}$', fontsize=fs)
    ax.tick_params(axis='x', labelsize=fs * 0.9)
    ax.axvline(0, color='gray', linestyle='--', linewidth=W_ZERO,
               label=RANDOM_BASELINE_LABEL)
    ax.grid(axis='x', alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    valid = [(m, s) for m, s in zip(means, stds) if not np.isnan(m)]
    texts = []
    for y, m, s in zip(ypos, means, stds):
        if not np.isnan(m):
            # annotation sits just right of the error-bar end (mean + std)
            texts.append(ax.text(m + s + 0.005, y, f'{m:.3f}±{s:.3f}',
                                 va='center', fontsize=fs * 0.9))
    left = min(min(m - s for m, s in valid), 0.0) - 0.03
    right = max(m + s for m, s in valid) + 0.05
    # iterate: set limits -> draw -> measure rendered text -> widen if needed
    _fit_xlim(ax, fig, texts, left, right)
    ax.set_xlim(left, right)
    ax.legend(fontsize=fs * 0.9, loc='lower right')
    plt.tight_layout(pad=0.4)
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f'saved: {out_path}')


def _fit_xlim(ax, fig, texts, left, right):
    """Widen [left, right] until all annotations fit inside the axes.
    Repeats set-limit -> draw -> measure-rendered-text so annotations never
    overflow into the figure margin or overlap a neighbouring panel."""
    if not texts:
        ax.set_xlim(left, right)
        return left, right
    span = max(right - left, 1e-9)
    for _ in range(3):
        ax.set_xlim(left, right)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        right_px = max(t.get_window_extent(renderer=renderer).x1 for t in texts)
        right_data = ax.transData.inverted().transform((right_px, 0))[0] + 0.04 * span
        if right_data <= right:
            break
        right = right_data
    ax.set_xlim(left, right)
    return left, right


# per-panel decimal digits for mean±std annotations
_VAL_TIME_ND = {'best_val': 3, 'elapsed': 1, 'epochs': 0}


def _annotate_horiz_bars(ax, fig, ypos, means, stds, nd, left=None, fs=F_BASE):
    """Attach mean±std text just right of each error-bar end, keeping the
    annotations inside the plotting area (no clipping / panel overlap)."""
    texts = []
    for y, m, s in zip(ypos, means, stds):
        if np.isnan(m):
            continue
        s = 0.0 if np.isnan(s) else s
        # negative bars extend leftwards from 0 -> anchor text at the right of
        # zero (or the error-bar end) so it never sits on top of the bar
        anchor = m + s if m >= 0 else max(m + s, 0.0)
        texts.append((y, anchor, f'{m:.{nd}f}±{s:.{nd}f}'))
    if not texts:
        return
    lo, hi = ax.get_xlim()
    gap = 0.02 * (hi - lo)
    left = lo if left is None else left  # annotations extend rightwards only
    right = hi
    objs = [ax.text(v + gap, y, txt, va='center', fontsize=fs * 0.9)
            for y, v, txt in texts]
    left, right = _fit_xlim(ax, fig, objs, left, right)
    gap = 0.02 * (right - left)
    for t, (_, v, _) in zip(objs, texts):
        t.set_position((v + gap, t.get_position()[1]))
    _fit_xlim(ax, fig, objs, left, right)


def _bars_on_ax(ax, fig, exps, means, stds, xlabel, show_labels=True,
                random_baseline=None, zero_line=False, nd=3, left_pad=0.05,
                compact=False, baseline_stroke=None, fs=F_BASE, xlim_max=None):
    """Render one horizontal mean±std bar panel (bars + baseline + end
    annotations) on a pre-existing Axes, for use in combined figures.
    xlim_max caps the right axis limit (e.g. 1.0 for rate metrics)."""
    _horiz_bar(ax, exps, means, stds, xlabel, compact=compact, fs=fs)
    if not show_labels:
        ax.set_yticklabels([])
    if random_baseline is not None:
        ax.axvline(random_baseline, color=RANDOM_BASELINE_COLOR, linestyle='--',
                   linewidth=W_BASELINE_CMP if compact else W_BASELINE,
                   label=RANDOM_BASELINE_LABEL,
                   path_effects=baseline_stroke or [RANDOM_BASELINE_STROKE])
    elif zero_line:
        ax.axvline(0, color='gray', linestyle='--',
                   linewidth=W_ZERO_CMP if compact else W_ZERO,
                   label=RANDOM_BASELINE_LABEL)
    if random_baseline is not None or zero_line:
        base = random_baseline if random_baseline is not None else 0.0
        left = min(min(m - s for m, s in zip(means, stds)), base) - left_pad
        ax.legend(fontsize=fs * 0.9, loc='lower right')
    else:
        left = None  # keep the default (0-based) left edge for time/epochs
    _annotate_horiz_bars(ax, fig, np.arange(len(means))[::-1], means, stds, nd,
                         left=left, fs=fs)
    if xlim_max is not None:
        lo, hi = ax.get_xlim()
        if hi > xlim_max:
            ax.set_xlim(lo, xlim_max)


def plot_val_time_epochs(per_exp, out_path):
    """Combined figure: best_val AUPRC_norm / training time / epochs."""
    panels = [
        ('best_val', 'best_val AUPRC$_{norm}$'),
        ('elapsed', 'Training time (min)'),
        ('epochs', 'Epochs'),
    ]
    # drop methods without any of the three metrics (e.g. Traditional has no
    # training log) so no label-only empty row is drawn
    exps = [e for e in ABLATION_ORDER
            if any(not np.isnan(mean_std(per_exp[e][k])[0])
                   for k in ('best_val', 'elapsed', 'epochs'))]
    # height matched to the number of bars so panels stay compact (no blank rows)
    fw = 15.0
    fh = 0.42 * len(exps) + 1.1
    fs = _fs(fw, n_panels=3)
    fig, axes = plt.subplots(1, 3, figsize=(fw, fh))
    for idx, (ax, (key, xlabel)) in enumerate(zip(axes, panels)):
        means, stds = [], []
        for exp in exps:
            m, s = mean_std(per_exp[exp][key])
            if key == 'elapsed':
                m, s = m / 60, s / 60
            means.append(m)
            stds.append(s)
        _horiz_bar(ax, exps, means, stds, xlabel, fs=fs)
        _annotate_horiz_bars(ax, fig, np.arange(len(exps))[::-1], means, stds,
                             _VAL_TIME_ND[key], fs=fs)
        if idx > 0:  # method labels only on the leftmost panel
            ax.set_yticklabels([])
    plt.tight_layout(w_pad=1.6, h_pad=0.5)  # extra gap so annotations never touch the next panel
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f'saved: {out_path}')


def plot_combined_six_panel(per_exp, out_path, compact=False):
    """Single 3x2 (2 per row, stacked vertically) figure, panels ordered
    validation / test / time / epochs:
      Val AUPRC            Val AUPRC_norm
      Test AUPRC           Test AUPRC_norm
      training time (min)  epochs
    Method labels are only drawn on the left column.
    compact=True renders at journal final size: 180 mm double-column width,
    6-8 pt fonts, saved as 600 dpi LZW-compressed TIFF."""
    rc = ({'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
           'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
           'xtick.major.size': 2.0, 'ytick.major.size': 2.0}
          if compact else {})
    figsize = (180 / 25.4, 190 / 25.4) if compact else (13.0, 10.6)
    fw = figsize[0]
    # compact: fixed 7 pt journal fonts; draft: fonts scaled to per-panel width
    fs = F_COMPACT if compact else _fs(fw, base=F_BASE, n_panels=2)
    stroke = [withStroke(linewidth=1.6, foreground='black')] if compact else [RANDOM_BASELINE_STROKE]
    with plt.rc_context(rc):
        fig, axes = plt.subplots(3, 2, figsize=figsize)

        def _series(well, metric):
            exps = [e for e in ABLATION_ORDER
                    if not np.isnan(mean_std(_get_series(per_exp, e, well, metric))[0])]
            means, stds = [], []
            for exp in exps:
                m, s = mean_std(_get_series(per_exp, exp, well, metric))
                means.append(m)
                stds.append(0.0 if np.isnan(s) else s)
            return exps, means, stds

        # Validation AUPRC (random baseline = positive rate)
        exps, means, stds = _series('VAL', 'auprc')
        pr = _get_pos_rate(per_exp, ABLATION_ORDER[0], 'VAL')
        _bars_on_ax(axes[0, 0], fig, exps, means, stds, 'AUPRC',
                    random_baseline=pr if not np.isnan(pr) else None, compact=compact,
                    baseline_stroke=stroke, fs=fs, xlim_max=1.0)
        # Validation AUPRC_norm (same VAL series, incl. Traditional)
        exps, means, stds = _series('VAL', 'norm')
        _bars_on_ax(axes[0, 1], fig, exps, means, stds, 'AUPRC$_{norm}$',
                    show_labels=False,
                    zero_line=True, left_pad=0.03, compact=compact, fs=fs,
                    xlim_max=1.0)
        # Test AUPRC
        exps, means, stds = _series('TEST', 'auprc')
        pr = _get_pos_rate(per_exp, ABLATION_ORDER[0], 'TEST')
        _bars_on_ax(axes[1, 0], fig, exps, means, stds, 'AUPRC',
                    random_baseline=pr if not np.isnan(pr) else None, compact=compact,
                    baseline_stroke=stroke, fs=fs, xlim_max=1.05)
        # Test AUPRC_norm
        exps, means, stds = _series('TEST', 'norm')
        _bars_on_ax(axes[1, 1], fig, exps, means, stds, 'AUPRC$_{norm}$',
                    show_labels=False,
                    zero_line=True, left_pad=0.03, compact=compact, fs=fs,
                    xlim_max=1.07)
        # training time / epochs (Traditional has no training log -> dropped)
        exps = [e for e in ABLATION_ORDER
                if any(not np.isnan(mean_std(per_exp[e][k])[0])
                       for k in ('best_val', 'elapsed', 'epochs'))]
        for col, (key, xlabel, nd) in enumerate([
                ('elapsed', 'Training time (min)', 1),
                ('epochs', 'Epochs', 0)]):
            means, stds = [], []
            for exp in exps:
                m, s = mean_std(per_exp[exp][key])
                if key == 'elapsed':
                    m, s = m / 60, s / 60
                means.append(m)
                stds.append(s)
            _bars_on_ax(axes[2, col], fig, exps, means, stds, xlabel,
                        show_labels=(col == 0), nd=nd, compact=compact, fs=fs)
        if compact:
            plt.tight_layout(h_pad=0.35, w_pad=0.3)
            plt.savefig(out_path, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
        else:
            plt.tight_layout(h_pad=1.0, w_pad=1.2)
            plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        plt.close()
    print(f'saved: {out_path}')


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def _print_summary(per_exp, metric):
    title = 'AUPRC' if metric == 'auprc' else 'AUPRC_norm (original)'
    print(f'\n===== Summary: {title} (mean±std) =====')
    print(f'{"Method":<16} {"Val":>14} {"Test":>14} {"Macro":>14}')
    for exp in ABLATION_ORDER:
        parts = []
        for key in ['VAL', 'TEST', '_macro']:
            m, s = mean_std(_get_series(per_exp, exp, key, metric))
            parts.append(f'{m:.3f}±{s:.3f}' if not np.isnan(m) else '—')
        print(f'{ABLATION_LABELS[exp]:<16} {"  ".join(f"{p:>12}" for p in parts)}')


def main():
    per_exp = load_all_seeds(RESULTS_DIR)

    _print_summary(per_exp, 'auprc')
    _print_summary(per_exp, 'norm')
    print(f'\nbest_val AUPRC_norm: '
          + ', '.join(f'{ABLATION_LABELS[e]}={mean_std(per_exp[e]["best_val"])[0]:.3f}'
                      for e in ABLATION_ORDER
                      if not np.isnan(mean_std(per_exp[e]['best_val'])[0])))

    plot_test_bars(per_exp, 'auprc', os.path.join(RESULTS_DIR, 'ablation_grouped_bars_auprc.tif'))
    plot_test_bars(per_exp, 'norm', os.path.join(RESULTS_DIR, 'ablation_grouped_bars_norm.tif'))
    plot_macro_bar(per_exp, 'auprc', os.path.join(RESULTS_DIR, 'ablation_macro_auprc.tif'))
    plot_macro_table(per_exp, 'auprc', os.path.join(RESULTS_DIR, 'ablation_macro_table_auprc.tif'))
    plot_macro_bar(per_exp, 'norm', os.path.join(RESULTS_DIR, 'ablation_macro_norm.tif'))
    plot_macro_table(per_exp, 'norm', os.path.join(RESULTS_DIR, 'ablation_macro_table_norm.tif'))
    plot_val_time_epochs(per_exp, os.path.join(RESULTS_DIR, 'ablation_val_time_epochs.tif'))
    plot_best_val_norm(per_exp, os.path.join(RESULTS_DIR, 'ablation_best_val_auprc_norm.tif'))
    plot_combined_six_panel(per_exp, os.path.join(RESULTS_DIR, 'ablation_combined_six_panel_draft.tif'))
    # journal-spec TIFF: 180 mm double-column width, 600 dpi, LZW compression
    plot_combined_six_panel(per_exp, os.path.join(RESULTS_DIR, 'ablation_combined_six_panel.tif'),
                            compact=True)
    print('\nAll figures generated!')


if __name__ == '__main__':
    main()
