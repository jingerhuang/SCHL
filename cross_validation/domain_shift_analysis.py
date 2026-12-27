"""
Domain Shift Analysis
=====================================================================

Core idea:
  1. Load the best model from the held-out-well fold (default fold_03, i.e. the X6 held-out fold).
     That model never saw the held-out well during training, so feature extraction is fairest.
  2. Use SharedEncoder pooled_feat (encoder_dim=96, one for pre and one for post) as features.
  3. MMD (Maximum Mean Discrepancy, RBF kernel + median-heuristic bandwidth):
     - Distribution distance: held-out well vs the rest of the training data
     - Compare MMD of other field wells and simulation data vs the rest of the training data
     -> If the held-out well's MMD is markedly higher than every reference, it is an outlier in feature space (domain shift)
  4. Domain-classifier identification confidence (top1 probability / entropy):
     - Domain-adversarial training forces the encoder to learn domain-invariant features
     - If held-out-well features are still identified as a domain with high confidence -> large domain shift
  5. t-SNE visualization: directly show whether the held-out well lies outside the training-data cluster

Usage (run in the conda FDEM312 environment):
    python cross_validation/domain_shift_analysis.py
    python cross_validation/domain_shift_analysis.py --cv_dir <cross-validation output directory> --cpu
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Windows console GBK compatibility: never crash when printed characters cannot be encoded
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from pgsn.config import TrainConfig
from pgsn.model import PhysicsGuidedSiameseNet
from pgsn.compat import load_checkpoint
from cross_validation.cross_validate import load_all_files

from visualization.palette import OKABE_ITO, SERIES_COLORS
from well_alias import (alias as _alias, build_alias,  # noqa: E402
                        short_name as _short_alias_name)

NEUTRAL = SERIES_COLORS['neutral']
EMPHASIS = SERIES_COLORS['emphasis']

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_CV_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'cross_validation')
OUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'domain_shift')

# Confidential: well-name anonymization always goes through well_alias (X1..Xn); WELL_ABBR is only for extra manual mapping
WELL_ABBR = {}
_ALIAS_TABLE = {}


def set_alias_table(names):
    """Register anonymous IDs for this batch of data (call after discovering all data sources)."""
    global _ALIAS_TABLE
    _ALIAS_TABLE = build_alias(names)

FIELD_SAMPLES_PER_WELL = 800   # sampling cap per field well in t-SNE
SIM_SAMPLES = 1500             # sampling cap for simulation data in t-SNE
MMD_REF_SAMPLES = 4000         # sampling cap for the MMD reference set
FEAT_BATCH = 512               # feature-extraction batch size
KNN_K = 5                      # k for the k-nearest-neighbor distance
KNN_REF_SAMPLES = 8000         # sampling cap for the kNN reference set (speedup)
TSNE_TRAIN_SAMPLES = 2500      # sampling cap on the training side of binary t-SNE


def well_abbr(name: str) -> str:
    """Well name → anonymous ID X1..Xn.

    Confidential: never falls back to the real well name (returns 'X?' when unregistered).
    """
    short = _short_alias_name(name)
    if short in WELL_ABBR:
        return WELL_ABBR[short]
    return _alias(name, _ALIAS_TABLE)


# ---------------------------------------------------------------------------
# Model and feature extraction
# ---------------------------------------------------------------------------
def build_model(cfg: TrainConfig, num_domains: int, device: torch.device):
    """Rebuild the model from the checkpoint config (num_domains comes from the training-time domain count)."""
    return PhysicsGuidedSiameseNet(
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


@torch.no_grad()
def extract_features(model, x: torch.Tensor, batch_size: int = FEAT_BATCH):
    """
    Extract features for (B,16,400) samples.
    Return (feat_concat, feat_diff, domain_probs):
      - feat_concat: (N, 2*encoder_dim)  pre/post concatenation
      - feat_diff:   (N, encoder_dim)    post - pre (fracturing-response direction)
      - domain_probs: (N, num_domains)   domain-classifier softmax probabilities (None when disabled)
    """
    model.eval()
    concat_parts, diff_parts, prob_parts = [], [], []
    for s in range(0, x.shape[0], batch_size):
        xb = x[s:s + batch_size]
        pre_raw = xb[:, :8]
        post_raw = xb[:, 8:]
        # Same normalization as model.forward
        pre_raw = pre_raw / (pre_raw.abs().max(dim=1, keepdim=True)[0] + 1e-8)
        post_raw = post_raw / (post_raw.abs().max(dim=1, keepdim=True)[0] + 1e-8)

        _, feat_pre = model.sharedEncoder(pre_raw, return_features=True)
        _, feat_post = model.sharedEncoder(post_raw, return_features=True)

        concat_parts.append(torch.cat([feat_pre, feat_post], dim=-1))
        diff_parts.append(feat_post - feat_pre)

        if model.domain_classifier is not None:
            logits = model.domain_classifier(
                (feat_pre + feat_post) / 2.0, grl_lambda=0.0)
            prob_parts.append(torch.softmax(logits, dim=-1))

    feat_concat = torch.cat(concat_parts).float().cpu().numpy()
    feat_diff = torch.cat(diff_parts).float().cpu().numpy()
    domain_probs = (torch.cat(prob_parts).float().cpu().numpy()
                    if prob_parts else None)
    return feat_concat, feat_diff, domain_probs


# ---------------------------------------------------------------------------
# MMD (RBF kernel, maximum mean discrepancy)
# ---------------------------------------------------------------------------
def _pairwise_sq_norm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute the ||a-b||^2 matrix in blocks (A: n1xd, B: n2xd) → (n1, n2)."""
    A2 = np.einsum('ij,ij->i', A, A)
    B2 = np.einsum('ij,ij->i', B, B)
    n1, n2 = A.shape[0], B.shape[0]
    out = np.empty((n1, n2), dtype=np.float64)
    for i in range(0, n1, 512):
        a = A[i:i + 512]
        out[i:i + 512] = A2[i:i + 512, None] + B2[None, :] - 2.0 * a @ B.T
    return np.maximum(out, 0.0)


def median_bandwidth(S: np.ndarray, R: np.ndarray, n_samples: int = 500,
                     seed: int = 0) -> float:
    """Median-heuristic bandwidth: median pairwise distance of sampled points."""
    rng = np.random.RandomState(seed)
    si = rng.choice(len(S), min(n_samples, len(S)), replace=False)
    ri = rng.choice(len(R), min(n_samples, len(R)), replace=False)
    P = np.vstack([S[si], R[ri]])
    d2 = _pairwise_sq_norm(P[:512], P)
    # Sample only part of the upper triangle to avoid the full matrix (P can be 1000x1000)
    flat = np.sqrt(d2[np.triu_indices(min(512, len(P)), k=1)])
    return float(np.median(flat))


def _gram_mean(A: np.ndarray, B: np.ndarray, sigma: float) -> float:
    """Mean of exp(-||a-b||^2 / (2σ^2)), computed in blocks."""
    d2 = _pairwise_sq_norm(A, B)
    return float(np.exp(-d2 / (2.0 * sigma ** 2)).mean())


def rbf_mmd2(S: np.ndarray, R: np.ndarray, sigma: float) -> float:
    """MMD^2 = E[k(S,S)] + E[k(R,R)] - 2E[k(S,R)]."""
    k_ss = _gram_mean(S, S, sigma)
    k_rr = _gram_mean(R, R, sigma)
    k_sr = _gram_mean(S, R, sigma)
    return k_ss + k_rr - 2.0 * k_sr


def mmd_profile(S: np.ndarray, R: np.ndarray, seed: int = 0) -> dict:
    """Multi-bandwidth MMD^2: median bandwidth σ × {0.5, 1.0, 2.0}."""
    sigma = median_bandwidth(S, R, seed=seed)
    return {
        'sigma': sigma,
        'mmd2_0.5x': rbf_mmd2(S, R, sigma * 0.5),
        'mmd2_1.0x': rbf_mmd2(S, R, sigma * 1.0),
        'mmd2_2.0x': rbf_mmd2(S, R, sigma * 2.0),
    }


def subsample(data: np.ndarray, limit: int, seed: int = 0) -> np.ndarray:
    """Uniformly subsample to `limit` rows (all rows if fewer)."""
    if len(data) <= limit:
        return data
    rng = np.random.RandomState(seed)
    return data[rng.choice(len(data), limit, replace=False)]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='域偏移分析 (MMD + t-SNE)')
    parser.add_argument('--well', type=str, default='X6_主方向_0',
                        help='分析目标井 (默认 X6_主方向_0)')
    parser.add_argument('--fold', type=int, default=3,
                        help='目标井对应的折号 (默认 3 = X6)')
    parser.add_argument('--cv_dir', type=str, default=None,
                        help='交叉验证输出目录')
    parser.add_argument('--cpu', action='store_true', help='强制使用 CPU')
    parser.add_argument('--no_cache', action='store_true',
                        help='忽略特征缓存, 重新提取特征')
    args = parser.parse_args()

    cv_dir = args.cv_dir or DEFAULT_CV_DIR
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Device ----
    device = torch.device('cpu' if args.cpu else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'设备: {device}')

    # ---- 1. Load checkpoint ----
    fold_dir = os.path.join(cv_dir, f'fold_{args.fold:02d}_{args.well}')
    ckpt_path = os.path.join(fold_dir, 'best_model.pth')
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f'未找到 checkpoint: {ckpt_path}')
    ckpt = load_checkpoint(ckpt_path, device=device)
    cfg = ckpt['config']
    print(f'加载 {well_abbr(args.well)} 折模型: epoch={ckpt.get("epoch")}, '
          f'AUPRC_norm={ckpt.get("auprc_norm", float("nan")):.4f}')

    # ---- 2. Load data (organized by well) ----
    print('加载全部数据文件 (按井组织)...')
    labeled_files, unlabeled_files, domain_map = load_all_files(TrainConfig(), device)
    num_domains = len(domain_map)
    print(f'有标签文件: {len(labeled_files)}, 无标签: {len(unlabeled_files)}, '
          f'总域数: {num_domains}')

    model = build_model(cfg, num_domains, device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print('模型重建完成。')

    # ---- 3. Extract features per source (cached; replotting needs no GPU rerun) ----
    field_names = sorted(n for n, f in labeled_files.items() if not f['is_sim'])
    set_alias_table(field_names)   # Confidential: figures/logs from now on use only X IDs
    sim_names = sorted(n for n, f in labeled_files.items() if f['is_sim'])
    if args.well not in field_names:
        raise ValueError('目标井不在现场井列表中: '
                         f'{[well_abbr(n) for n in field_names]}')

    cache_path = os.path.join(OUT_DIR, f'domain_features_fold{args.fold:02d}.npz')
    groups = None
    if os.path.isfile(cache_path) and not args.no_cache:
        print(f'从缓存加载特征: {cache_path}')
        try:
            data = np.load(cache_path, allow_pickle=True)
            names = list(data['names'])
            groups = {}
            for nm in names:
                dp = data[f'dp_{nm}']
                groups[nm] = {
                    'feat_concat': data[f'fc_{nm}'],
                    'feat_diff': data[f'fd_{nm}'],
                    'domain_probs': (None if dp.size == 0 else dp),
                }
            print(f'  缓存命中, {len(groups)} 组。')
        except Exception as e:
            print(f'  缓存读取失败 ({e}), 重新提取。')
            groups = None

    if groups is None:
        groups = {}
        for name in field_names:
            print(f'  提取特征: {well_abbr(name)} '
                  f'({labeled_files[name]["x"].shape[0]} 样本) ...')
            fc, fd, dp = extract_features(model, labeled_files[name]['x'])
            groups[name] = {'feat_concat': fc, 'feat_diff': fd, 'domain_probs': dp}

        sim_parts_c, sim_parts_d = [], []
        for name in sim_names:
            fc, fd, _ = extract_features(model, labeled_files[name]['x'])
            sim_parts_c.append(fc)
            sim_parts_d.append(fd)
        groups['__simulation__'] = {
            'feat_concat': np.concatenate(sim_parts_c),
            'feat_diff': np.concatenate(sim_parts_d),
            'domain_probs': None,
        }
        print(f'  提取特征: 仿真数据 '
              f'({len(groups["__simulation__"]["feat_concat"])} 样本, '
              f'{len(sim_names)} 文件)')
        # Save cache
        save_kw = {'names': np.array(list(groups.keys()), dtype=object)}
        for nm, g in groups.items():
            save_kw[f'fc_{nm}'] = g['feat_concat']
            save_kw[f'fd_{nm}'] = g['feat_diff']
            save_kw[f'dp_{nm}'] = (g['domain_probs'] if g['domain_probs'] is not None
                                   else np.empty(0))
        np.savez(cache_path, **save_kw)
        print(f'  特征缓存已保存: {cache_path}')

    # ---- 4. MMD analysis (each source vs all the rest) ----
    print('\n计算 MMD (每个源 vs 其余训练数据)...')
    report = {
        'target_well': args.well,
        'fold': args.fold,
        'checkpoint': ckpt_path,
        'num_domains': num_domains,
        'groups': {},
    }

    all_concat = np.concatenate([g['feat_concat'] for g in groups.values()])
    all_diff = np.concatenate([g['feat_diff'] for g in groups.values()])
    print(f'  总特征样本: concat {all_concat.shape}, diff {all_diff.shape}')

    group_order = field_names + ['__simulation__']
    for name in group_order:
        g = groups[name]
        is_target = (name == args.well)
        tag = 'TARGET' if is_target else ('SIM' if name == '__simulation__' else 'FIELD')

        # Rest of the data = everything except this group
        mask = np.ones(len(group_order), dtype=bool)
        mask[group_order.index(name)] = False
        rest_c = np.concatenate([groups[nn]['feat_concat']
                                 for nn in np.array(group_order)[mask]])
        rest_d = np.concatenate([groups[nn]['feat_diff']
                                 for nn in np.array(group_order)[mask]])

        # Fixed subsampling for the reference set (same seed, comparable)
        rest_c = subsample(rest_c, MMD_REF_SAMPLES, seed=0)
        rest_d = subsample(rest_d, MMD_REF_SAMPLES, seed=0)

        prof_c = mmd_profile(g['feat_concat'], rest_c, seed=0)
        prof_d = mmd_profile(g['feat_diff'], rest_d, seed=0)

        # Domain-classifier confidence
        d_top1, d_ent = None, None
        if g['domain_probs'] is not None:
            p = g['domain_probs']
            d_top1 = float(p.max(axis=1).mean())
            eps = 1e-12
            d_ent = float(-(p * np.log(p + eps)).sum(axis=1).mean())

        entry = {
            'n': len(g['feat_concat']),
            'type': tag,
            'mmd_concat': prof_c,
            'mmd_diff': prof_d,
            'domain_top1_prob': d_top1,
            'domain_entropy': d_ent,
        }
        report['groups'][name if name != '__simulation__' else '__simulation__'] = entry

        disp = well_abbr(name) if name != '__simulation__' else 'Sim'
        msg = (f'  [{disp:>4}] {tag:4s} n={entry["n"]:>6}  '
               f'MMD2(1.0x,concat)={prof_c["mmd2_1.0x"]:.5f}  '
               f'MMD2(1.0x,diff)={prof_d["mmd2_1.0x"]:.5f}')
        if d_top1 is not None:
            msg += f'  domain_top1={d_top1:.3f}  entropy={d_ent:.3f}'
        print(msg)

    # Conclusion: is the target well's MMD markedly higher than the other field wells
    others_mmd = [v['mmd_concat']['mmd2_1.0x']
                  for k, v in report['groups'].items()
                  if k != args.well and v['type'] == 'FIELD']
    target_mmd = report['groups'][args.well]['mmd_concat']['mmd2_1.0x']
    ratio = target_mmd / (np.mean(others_mmd) + 1e-12)
    report['conclusion'] = {
        'target_mmd2_1.0x': target_mmd,
        'other_field_wells_mean_mmd2_1.0x': float(np.mean(others_mmd)),
        'ratio_vs_other_wells': float(ratio),
        'interpretation': (
            '目标井 MMD 显著高于其余现场井 → 域偏移明显' if ratio >= 3.0
            else '目标井 MMD 与其余现场井相当 → 域偏移不明显' if ratio < 2.0
            else '目标井 MMD 偏高, 域偏移中等'
        ),
    }
    print(f'\n结论: 目标井 MMD2 = {target_mmd:.5f} vs 其余现场井均值 '
          f'{np.mean(others_mmd):.5f} (比值 {ratio:.2f}x)')
    print(f'  {report["conclusion"]["interpretation"]}')

    # ---- 5. MMD bar chart ----
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [well_abbr(k) if k != '__simulation__' else 'Sim'
              for k in report['groups']]
    vals = [v['mmd_concat']['mmd2_1.0x'] for v in report['groups'].values()]
    colors = []
    for k in report['groups']:
        if k == args.well:
            colors.append(SERIES_COLORS['emphasis'])
        elif k == '__simulation__':
            colors.append(NEUTRAL)
        else:
            colors.append(OKABE_ITO[0])
    bars = ax.bar(labels, vals, color=colors, alpha=0.9, edgecolor='white')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f'{v:.4f}',
                ha='center', fontsize=8)
    ax.set_ylabel('MMD^2 (RBF, sigma=median, concat features)')
    ax.set_title(f'Domain Shift — {well_abbr(args.well)} vs Other Sources '
                 f'(ratio {ratio:.1f}x)', fontsize=12)
    ax.grid(True, axis='y', alpha=0.3, linestyle=':')
    ax.set_axisbelow(True)
    fig.tight_layout()
    mmd_path = os.path.join(OUT_DIR, 'domain_shift_mmd.png')
    fig.savefig(mmd_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'[已保存] {mmd_path}')

    # ---- 6. k-nearest-neighbor distance violin plot (most robust domain-shift measure) ----
    # Distribution of each source's mean k-NN distance to "all other sources".
    # If the target well shifts right overall → its features are "far from everyone" = feature-space outlier.
    print('\n计算 k 近邻距离分布 (leave-group-out)...')
    try:
        from sklearn.neighbors import NearestNeighbors
        knn_ok = True
    except ImportError:
        knn_ok = False
        print('警告: sklearn 不可用, 跳过 kNN 图。')

    if knn_ok:
        knn_dists = {}
        for name in group_order:
            mask = np.ones(len(group_order), dtype=bool)
            mask[group_order.index(name)] = False
            ref = np.concatenate([groups[nn]['feat_concat']
                                  for nn in np.array(group_order)[mask]])
            ref = subsample(ref, KNN_REF_SAMPLES, seed=1).astype(np.float32)
            knn = NearestNeighbors(n_neighbors=KNN_K, metric='euclidean',
                                   algorithm='auto').fit(ref)
            d = knn.kneighbors(groups[name]['feat_concat'].astype(np.float32),
                               return_distance=True)[0].mean(axis=1)
            knn_dists[name] = d

        report['knn_distance'] = {
            k: {'median': float(np.median(v)), 'mean': float(np.mean(v)),
                'q25': float(np.percentile(v, 25)),
                'q75': float(np.percentile(v, 75))}
            for k, v in knn_dists.items()
        }
        others_knn = [np.median(v) for k, v in knn_dists.items()
                      if k != args.well and report['groups'][k]['type'] == 'FIELD']
        tgt_knn = float(np.median(knn_dists[args.well]))
        knn_ratio = float(tgt_knn / (np.mean(others_knn) + 1e-12))
        report['conclusion']['knn_median_ratio'] = knn_ratio

        fig, ax = plt.subplots(figsize=(9, 5.5))
        positions = np.arange(len(group_order))
        data_list = [knn_dists[n] for n in group_order]
        colors_v = [SERIES_COLORS['emphasis'] if n == args.well
                    else (NEUTRAL if n == '__simulation__' else OKABE_ITO[0])
                    for n in group_order]
        vp = ax.violinplot(data_list, positions=positions, showmeans=False,
                           showmedians=False, showextrema=False)
        for body, c in zip(vp['bodies'], colors_v):
            body.set_facecolor(c)
            body.set_edgecolor('white')
            body.set_alpha(0.85 if c == SERIES_COLORS['emphasis'] else 0.5)
        # Truncate the y-axis at the 99th percentile so a few outliers don't blow up the axis (so the violin shape stays visible)
        all_d = np.concatenate(list(knn_dists.values()))
        ymax = float(np.percentile(all_d, 99))
        ymin = 0.0
        span = max(ymax - ymin, 1e-6)
        for i, n in enumerate(group_order):
            v = knn_dists[n]
            med = np.median(v)
            q1, q3 = np.percentile(v, [25, 75])
            ax.vlines(i, q1, q3, color='black', lw=1.5)
            ax.plot(i, med, 'D', color='black', markersize=5, zorder=5)
            ax.text(i, q3 + 0.03 * span, f'{med:.2f}', ha='center', fontsize=8)
        ax.set_xticks(positions)
        ax.set_xticklabels([well_abbr(n) if n != '__simulation__' else 'Sim'
                            for n in group_order], fontsize=10)
        ax.set_ylabel(f'Mean {KNN_K}-NN distance to other sources '
                      f'(y capped at 99th pct)')
        ax.set_title(f'Feature-Space Isolation — {well_abbr(args.well)} vs Others '
                     f'(kNN median ratio {knn_ratio:.1f}x)', fontsize=11)
        ax.grid(True, axis='y', alpha=0.3, linestyle=':')
        ax.set_axisbelow(True)
        ax.set_ylim(ymin, ymax * 1.12)
        fig.tight_layout()
        knn_path = os.path.join(OUT_DIR, 'domain_shift_knn.png')
        fig.savefig(knn_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'[已保存] {knn_path}')
        print(f'  kNN 中位数: 目标井={tgt_knn:.3f} vs 其余现场井均值='
              f'{np.mean(others_knn):.3f} (比值 {knn_ratio:.2f}x)')

    # ---- 7. Binary t-SNE + density contours (only target well vs pooled training) ----
    # Plot only two classes and use contours to show density overlap, avoiding clutter from many classes.
    print('\n计算二分 t-SNE (目标井 vs 训练合并)...')
    try:
        from sklearn.manifold import TSNE
        from sklearn.neighbors import KernelDensity
        tsne_ok = True
    except ImportError:
        tsne_ok = False
        print('警告: sklearn 不可用, 跳过 t-SNE。')

    if tsne_ok:
        tgt_feat = groups[args.well]['feat_concat']
        train_mask = np.ones(len(group_order), dtype=bool)
        train_mask[group_order.index(args.well)] = False
        train_feat = np.concatenate([groups[nn]['feat_concat']
                                     for nn in np.array(group_order)[train_mask]])
        train_feat = subsample(train_feat, TSNE_TRAIN_SAMPLES, seed=2)
        tgt_sub = subsample(tgt_feat, min(len(tgt_feat), TSNE_TRAIN_SAMPLES), seed=3)

        labels = np.concatenate([np.zeros(len(tgt_sub)),
                                 np.ones(len(train_feat))])
        pts = np.concatenate([tgt_sub, train_feat]).astype(np.float32)
        print(f'  二分 t-SNE 输入: {pts.shape[0]} 点 '
              f'(目标 {len(tgt_sub)} / 训练 {len(train_feat)})')

        emb = TSNE(n_components=2, perplexity=40, init='pca',
                   random_state=0, learning_rate='auto',
                   method='barnes_hut').fit_transform(pts)
        emb_tgt = emb[labels == 0]
        emb_trn = emb[labels == 1]

        fig, ax = plt.subplots(figsize=(9, 7))
        ax.scatter(emb_trn[:, 0], emb_trn[:, 1], s=5, alpha=0.22,
                   color=NEUTRAL, label='Training (other wells + sim)',
                   linewidths=0, zorder=1)
        ax.scatter(emb_tgt[:, 0], emb_tgt[:, 1], s=14, marker='*',
                   color=SERIES_COLORS['emphasis'], edgecolor='black',
                   linewidths=0.3, label=f'{well_abbr(args.well)} (holdout)',
                   zorder=4)
        # Density contours: solid = training, dashed = target well
        for X, color, ls in [(emb_trn, OKABE_ITO[0], '-'),
                             (emb_tgt, SERIES_COLORS['emphasis'], '--')]:
            try:
                kde = KernelDensity(bandwidth=1.5, kernel='gaussian').fit(X)
                xs = np.linspace(emb[:, 0].min(), emb[:, 0].max(), 200)
                ys = np.linspace(emb[:, 1].min(), emb[:, 1].max(), 200)
                XX, YY = np.meshgrid(xs, ys)
                Z = np.exp(kde.score_samples(np.c_[XX.ravel(), YY.ravel()])
                           ).reshape(XX.shape)
                ax.contour(XX, YY, Z, levels=5, colors=color,
                           linestyles=ls, linewidths=1.2, alpha=0.85)
            except Exception as e:
                print(f'  KDE 等高线绘制失败: {e}')
        ax.set_title(f'Binary t-SNE + Density Contours — '
                     f'{well_abbr(args.well)} vs Training', fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
        fig.tight_layout()
        tsne_path = os.path.join(OUT_DIR, 'domain_shift_tsne_binary.png')
        fig.savefig(tsne_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'[已保存] {tsne_path}')

    # ---- 7. Save report ----
    report_path = os.path.join(OUT_DIR, 'domain_shift_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f'[已保存] {report_path}')
    print('\n域偏移分析完成。')


if __name__ == '__main__':
    main()
