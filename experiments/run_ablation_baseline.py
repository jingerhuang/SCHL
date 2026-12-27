"""
Ablation experiments + baseline comparison experiments (hpo — reusing the original training infrastructure)
========================================================
Ablation: Full / No-Physics / No-Domain / No-Semi / No-Augment (×3 seeds)
Baseline: ResNet-1D / SE-ResNet / Transformer / Traditional (×3 seeds)

Key fixes (vs pgsn):
- Directly reuse build_combined_loader + train_one_epoch from pgsn/train.py
- simulation_ratio=0.5 domain-balanced sampling
- File logging (experiments/results/run_YYYYMMDD_HHMMSS.log)
- epochs=300, patience=15 (consistent with the original)

Evaluation: validation set + test set (测试集) 
Output: experiments/results/ablation_baseline_results.json

Usage: python experiments/run_ablation_baseline.py [--quick]
      python experiments/run_ablation_baseline.py --baseline SEResNet1D --seeds 2024720707 42 10489 2026 2002
"""
import os, sys, json, time, copy, random, argparse, logging
from datetime import datetime

# Fix: remove Hermes venv from sys.path to avoid numpy version conflict
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pgsn.model import PhysicsGuidedSiameseNet
from pgsn.config import TrainConfig
from pgsn.dataset import preload_all_data_to_gpu
from pgsn.loss import CombinedLoss, generate_pseudo_labels
from pgsn.metrics import compute_auprc_norm
from pgsn.lr_scheduler import create_scheduler
from pgsn.noise_augmentation import AdvancedNoiseAugmentor
from pgsn.evaluate import _load_well_data
from pgsn.train import (build_combined_loader, train_one_epoch,
                      validate_epoch, GPUTensorDataset)


# ═══════════════════════════════════════════════════════════
#  Logging Setup
# ═══════════════════════════════════════════════════════════

def setup_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, f'run_{datetime.now():%Y%m%d_%H%M%S}.log')
    logger = logging.getLogger('ablation')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    # File handler
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s | %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(fh)
    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)
    return logger, log_file


# ═══════════════════════════════════════════════════════════
#  Baseline Models
# ═══════════════════════════════════════════════════════════

class BasicBlock1D(nn.Module):
    expansion = 1
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet1D(nn.Module):
    """1D ResNet baseline (~540K params). Input: (B,16,400) → confidence."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(16, 48, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(48), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(48, 48, 2, stride=1)
        self.layer2 = self._make_layer(48, 96, 2, stride=2)
        self.layer3 = self._make_layer(96, 192, 2, stride=2)
        self.fc = nn.Linear(192, 1)
        self._init_weights()

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = [BasicBlock1D(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock1D(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, grl_lambda=1.0):
        pre = x[:, :8, :]
        post = x[:, 8:, :]
        pre = pre / (pre.abs().max(dim=1, keepdim=True)[0] + 1e-8)
        post = post / (post.abs().max(dim=1, keepdim=True)[0] + 1e-8)
        x_in = torch.cat([pre, post], dim=1)
        out = self.stem(x_in)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool1d(out, 1).squeeze(-1)
        log_R = self.fc(out)
        R_value = torch.exp(log_R)
        t = R_value - 1.0
        confidence = t / torch.sqrt(t**2 + 1.0 + 1e-8)
        return log_R * 0.5, -log_R * 0.5, log_R, R_value, confidence, None


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel gating (Hu et al., 2018)."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        w = F.adaptive_avg_pool1d(x, 1).squeeze(-1)   # (B, C)
        w = self.fc(w).unsqueeze(-1)                   # (B, C, 1)
        return x * w


class SEBasicBlock1D(nn.Module):
    expansion = 1
    def __init__(self, in_ch, out_ch, stride=1, reduction=8):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, reduction)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        return F.relu(out)


class SEResNet1D(nn.Module):
    """SE-ResNet-1D baseline (~568K params). ResNet-1D + channel gating (SE block).
    Input: (B,16,400) → confidence."""
    def __init__(self, reduction=8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(16, 48, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(48), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(48, 48, 2, stride=1, reduction=reduction)
        self.layer2 = self._make_layer(48, 96, 2, stride=2, reduction=reduction)
        self.layer3 = self._make_layer(96, 192, 2, stride=2, reduction=reduction)
        self.fc = nn.Linear(192, 1)
        self._init_weights()

    def _make_layer(self, in_ch, out_ch, num_blocks, stride, reduction):
        layers = [SEBasicBlock1D(in_ch, out_ch, stride, reduction)]
        for _ in range(1, num_blocks):
            layers.append(SEBasicBlock1D(out_ch, out_ch, 1, reduction))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, grl_lambda=1.0):
        pre = x[:, :8, :]
        post = x[:, 8:, :]
        pre = pre / (pre.abs().max(dim=1, keepdim=True)[0] + 1e-8)
        post = post / (post.abs().max(dim=1, keepdim=True)[0] + 1e-8)
        x_in = torch.cat([pre, post], dim=1)
        out = self.stem(x_in)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool1d(out, 1).squeeze(-1)
        log_R = self.fc(out)
        R_value = torch.exp(log_R)
        t = R_value - 1.0
        confidence = t / torch.sqrt(t**2 + 1.0 + 1e-8)
        return log_R * 0.5, -log_R * 0.5, log_R, R_value, confidence, None


class TransformerBaseline(nn.Module):
    """Transformer baseline (~390K params). Input: (B,16,400) → confidence."""
    def __init__(self, d_model=96, nhead=4, num_layers=4, dim_feedforward=256, dropout=0.17):
        super().__init__()
        self.proj = nn.Linear(16, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 400, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, grl_lambda=1.0):
        pre = x[:, :8, :]
        post = x[:, 8:, :]
        pre = pre / (pre.abs().max(dim=1, keepdim=True)[0] + 1e-8)
        post = post / (post.abs().max(dim=1, keepdim=True)[0] + 1e-8)
        x_in = torch.cat([pre, post], dim=1).transpose(1, 2)
        x_in = self.proj(x_in) + self.pos_embed
        out = self.encoder(x_in)
        out = out.mean(dim=1)
        log_R = self.fc(out)
        R_value = torch.exp(log_R)
        t = R_value - 1.0
        confidence = t / torch.sqrt(t**2 + 1.0 + 1e-8)
        return log_R * 0.5, -log_R * 0.5, log_R, R_value, confidence, None


# ═══════════════════════════════════════════════════════════
#  Training (reuse the original build_combined_loader + train_one_epoch)
# ═══════════════════════════════════════════════════════════

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def train_model(model, gpu_data, config, device, use_semi=True, use_augment=True,
                use_domain=True, max_epochs=300, patience=15, seed=42, logger=None):
    """Training loop — directly reuses build_combined_loader + train_one_epoch from pgsn/train.py.

    Note: the seed must be set before calling this function (before model creation), consistent with pgsn/train.py:
    set_seed → model creation (consumes RNG) → training (continues the same RNG stream).
    Resetting the seed here would break bitwise reproducibility with pgsn.
    """
    n_labeled = gpu_data['x_train'].shape[0]
    n_unlabeled = gpu_data['x_unlabeled'].shape[0] if use_semi else 0
    n_total = n_labeled + n_unlabeled

    # Build global GPU tensors
    all_data_gpu = torch.zeros(n_total, 16, 400, device=device)
    all_labels_gpu = torch.zeros(n_total, device=device)
    all_is_sim = list(gpu_data['i_train'].cpu().numpy())
    all_source_names = list(gpu_data['s_train'])
    all_domain_ids = list(gpu_data['d_train'].cpu().numpy().astype(int))

    all_data_gpu[:n_labeled] = gpu_data['x_train']
    all_labels_gpu[:n_labeled] = gpu_data['y_train']

    unlabeled_by_well = {}
    if use_semi and n_unlabeled > 0:
        all_data_gpu[n_labeled:] = gpu_data['x_unlabeled']
        all_labels_gpu[n_labeled:] = -1.0
        all_is_sim.extend(gpu_data['i_unlabeled'].cpu().numpy().tolist())
        all_source_names.extend(gpu_data['s_unlabeled'])
        all_domain_ids.extend(gpu_data['d_unlabeled'].cpu().numpy().astype(int).tolist())
        groups = {}
        for i in range(n_unlabeled):
            src = gpu_data['s_unlabeled'][i]
            groups.setdefault(src, []).append(i)
        for wn, idxs in groups.items():
            unlabeled_by_well[wn] = {'data': all_data_gpu[n_labeled:][idxs], 'indices': idxs}

    # Optimizer + scheduler
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate,
                            weight_decay=config.weight_decay)
    sched_cfg = {
        'learning_rate': config.learning_rate, 'epochs': max_epochs,
        'warmup_epochs': config.warmup_epochs, 'T_0': config.T_0,
        'T_mult': config.T_mult, 'eta_min': config.eta_min,
        'scheduler_type': config.scheduler_type,
    }
    scheduler, warmup_epochs = create_scheduler(optimizer, sched_cfg)

    # Noise augmentation
    augmentor = None
    if use_augment:
        augmentor = AdvancedNoiseAugmentor(
            amplitude_noise_prob=config.amplitude_noise_prob,
            channel_dropout_prob=config.channel_dropout_prob,
            time_warping_prob=config.time_warping_prob,
            time_jitter_prob=config.time_jitter_prob,
            amplitude_scaling_prob=config.amplitude_scaling_prob,
            frequency_masking_prob=config.frequency_masking_prob,
        )

    # Loss function
    criterion = CombinedLoss(
        lambda_smoothness_pre=config.lambda_smoothness_pre,
        lambda_smoothness_post=config.lambda_smoothness_post,
        lambda_contrastive=config.lambda_contrastive,
        lambda_push=config.lambda_push,
        lambda_r_reg=config.lambda_r_reg,
        lambda_domain=config.lambda_domain if use_domain else 0.0,
        push_pos_scale=config.push_pos_scale,
        contrastive_margin=config.contrastive_margin,
        r_soft_cap=config.r_soft_cap,
    )

    # Training loop
    best_auprc_norm = -float('inf')
    best_state = None
    pat_counter = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        ramp_weight = min(1.0, (epoch - 1) / max(1, config.ramp_epochs)) * config.max_unsup_weight

        # MC Dropout pseudo-labels
        pseudo_labels = None
        if use_semi and unlabeled_by_well:
            pseudo_labels, _ = generate_pseudo_labels(
                model, unlabeled_by_well, device,
                top_pct=config.mc_top_pct, bottom_pct=config.mc_bottom_pct,
                n_forward=config.mc_n_forward)

        # Original build_combined_loader (domain-balanced + simulation_ratio)
        train_loader = build_combined_loader(
            all_data_gpu, all_labels_gpu, all_is_sim, all_source_names,
            all_domain_ids, n_labeled, pseudo_labels, ramp_weight,
            config.simulation_ratio, config.batch_size_labeled, logger=logger)

        # Original train_one_epoch
        loss_dict = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            config.grad_clip_norm, augmentor=augmentor,
            source_names=all_source_names, is_simulation=all_is_sim,
            grl_lambda=config.grl_lambda if use_domain else 0.0,
            logger=logger)

        scheduler.step()

        # Validation (original validate_epoch)
        val_metrics = validate_epoch(model, gpu_data, config, logger)
        auprc = val_metrics['AUPRC']
        auprc_norm = val_metrics['AUPRC_norm']

        elapsed = time.time() - t0
        history.append({'epoch': epoch, 'loss': loss_dict.get('total', 0),
                       'AUPRC': auprc, 'AUPRC_norm': auprc_norm, 'lr': current_lr})

        if logger:
            logger.info(
                f'[Epoch {epoch:3d}/{max_epochs}] '
                f'loss={loss_dict.get("total", 0):.4f} '
                f'AUPRC={auprc:.4f} AUPRC_norm={auprc_norm:.4f} '
                f'LR={current_lr:.2e} ramp_w={ramp_weight:.3f} {elapsed:.1f}s')

        if auprc_norm > best_auprc_norm:
            best_auprc_norm = auprc_norm
            best_state = copy.deepcopy(model.state_dict())
            pat_counter = 0
            if logger:
                logger.info(f'  >>> 新最优 (AUPRC_norm={auprc_norm:.4f})')
        else:
            pat_counter += 1
            if pat_counter >= patience:
                if logger:
                    logger.info(f'  早停! best_epoch={epoch - pat_counter}, '
                               f'AUPRC_norm={best_auprc_norm:.4f}')
                break

    if best_state:
        model.load_state_dict(best_state)

    return model, best_auprc_norm, history


# ═══════════════════════════════════════════════════════════
#  Evaluation
# ═══════════════════════════════════════════════════════════

def evaluate_on_wells(model, data_root, device, wells, batch_size=128):
    model.eval()
    results = {}
    all_probs, all_labels, all_domains = [], [], []

    for well_name in wells:
        fpath = None
        for subdir in ['testDatas', 'trainDatas', 'validateDatas']:
            candidate = os.path.join(data_root, subdir, f'{well_name}.npy')
            if os.path.exists(candidate):
                fpath = candidate
                break
        if fpath is None:
            continue

        pre_all, post_all, labels = _load_well_data(fpath)
        if labels is None:
            continue
        N = len(pre_all)
        confs = []
        with torch.no_grad():
            for i in range(0, N, batch_size):
                end = min(i + batch_size, N)
                pre = torch.from_numpy(pre_all[i:end]).to(device)
                post = torch.from_numpy(post_all[i:end]).to(device)
                x = torch.cat([pre, post], dim=1)
                outputs = model(x)
                conf = outputs[4].squeeze(-1)
                score = (conf + 1.0) / 2.0
                confs.append(score.cpu().numpy())

        probs = np.concatenate(confs)
        results[well_name] = {'n_samples': N, 'pos_rate': float(labels.mean())}
        if labels.sum() > 0 and labels.sum() < N:
            from sklearn.metrics import average_precision_score
            ap = average_precision_score(labels, probs)
            results[well_name]['AUPRC'] = float(ap)
            results[well_name]['AUPRC_norm'] = float((ap - labels.mean()) / (1 - labels.mean()))

        all_probs.append(probs)
        all_labels.append(labels)
        all_domains.append(np.full(N, len(all_domains)))

    if all_probs:
        all_p = np.concatenate(all_probs)
        all_l = np.concatenate(all_labels)
        all_d = np.concatenate(all_domains)
        results['_macro'] = compute_auprc_norm(all_p, all_l, all_d)
    return results


def traditional_evaluate(data_root, wells):
    """Energy-difference method: confidence = (E_post - E_pre) / (E_post + E_pre)."""
    results = {}
    all_probs, all_labels, all_domains = [], [], []
    for well_name in wells:
        fpath = None
        for subdir in ['testDatas', 'trainDatas', 'validateDatas']:
            candidate = os.path.join(data_root, subdir, f'{well_name}.npy')
            if os.path.exists(candidate):
                fpath = candidate
                break
        if fpath is None:
            continue
        pre_all, post_all, labels = _load_well_data(fpath)
        if labels is None:
            continue
        e_pre = (pre_all ** 2).sum(axis=(1, 2))
        e_post = (post_all ** 2).sum(axis=(1, 2))
        conf = (e_post - e_pre) / (e_post + e_pre + 1e-8)
        probs = (conf + 1) / 2
        results[well_name] = {'n_samples': len(labels), 'pos_rate': float(labels.mean())}
        if labels.sum() > 0 and labels.sum() < len(labels):
            from sklearn.metrics import average_precision_score
            ap = average_precision_score(labels, probs)
            results[well_name]['AUPRC'] = float(ap)
            results[well_name]['AUPRC_norm'] = float((ap - labels.mean()) / (1 - labels.mean()))
        all_probs.append(probs)
        all_labels.append(labels)
        all_domains.append(np.full(len(labels), len(all_domains)))
    if all_probs:
        results['_macro'] = compute_auprc_norm(
            np.concatenate(all_probs), np.concatenate(all_labels), np.concatenate(all_domains))
    return results


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='1 seed, 60 epochs')
    parser.add_argument('--baseline', default='SEResNet1D',
                        choices=['all', 'ablation', 'ResNet1D', 'SEResNet1D',
                                 'Transformer', 'traditional'],
                        help='只运行指定部分 (默认 all)')
    parser.add_argument('--seeds', nargs='+', type=int, default=None,
                        help='覆盖默认 seed 列表, 如: --seeds 2024720707 42 10489')
    args = parser.parse_args()

    SEEDS = args.seeds if args.seeds else ([2002, 42,2024720707,10489,2026] if not args.quick else [42])
    MAX_EPOCHS = 300 if not args.quick else 60
    PATIENCE = 15
    RUN_ALL = args.baseline == 'all'

    VAL_WELLS = []
    TEST_WELLS = []
    EVAL_WELLS = VAL_WELLS + TEST_WELLS

    data_root = os.path.join(PROJECT_ROOT, 'data')
    output_dir = os.path.join(PROJECT_ROOT, 'experiments', 'results')
    logger, log_file = setup_logger(output_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')
    if torch.cuda.is_available():
        logger.info(f'GPU: {torch.cuda.get_device_name(0)}')
    logger.info(f'Seeds: {SEEDS} | Max epochs: {MAX_EPOCHS} | Patience: {PATIENCE}')
    logger.info(f'Eval wells: {EVAL_WELLS} | Excluded: X6')
    logger.info(f'Log file: {log_file}')

    # Load data
    logger.info('Loading data...')
    config = TrainConfig()
    config.data_root = data_root
    gpu_data, data_mb = preload_all_data_to_gpu(config)
    logger.info(f'Data: {data_mb:.0f} MB | Labeled: {gpu_data["x_train"].shape[0]} | '
                f'Unlabeled: {gpu_data["x_unlabeled"].shape[0]} | Val: {gpu_data["x_val"].shape[0]}')

    all_results = {'meta': {
        'seeds': SEEDS, 'max_epochs': MAX_EPOCHS, 'patience': PATIENCE,
        'eval_wells': EVAL_WELLS, 'excluded': ['X6_主方向_0'],
        'timestamp': datetime.now().isoformat(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'simulation_ratio': config.simulation_ratio,
        'log_file': log_file,
    }}

    # ─── Ablation ───
    ablation_configs = {
        'Full_PGSN': {'use_physics': True, 'use_domain': True, 'use_semi': True, 'use_augment': True},
        'No_Physics': {'use_physics': False, 'use_domain': True, 'use_semi': True, 'use_augment': True},
        'No_Domain': {'use_physics': True, 'use_domain': False, 'use_semi': True, 'use_augment': True},
        'No_Semi': {'use_physics': True, 'use_domain': True, 'use_semi': False, 'use_augment': True},
        'No_Augment': {'use_physics': True, 'use_domain': True, 'use_semi': True, 'use_augment': False},
    }
    if args.baseline != 'ablation':
        ablation_configs = {}

    for exp_name, ab_cfg in ablation_configs.items():
        logger.info(f'\n{"="*60}\nABLATION: {exp_name}\n{"="*60}')
        exp_results = []

        for seed in SEEDS:
            logger.info(f'  Seed {seed}...')
            t0 = time.time()

            # Key fix: the seed must be fixed before model creation (consistent with pgsn/train.py),
            # otherwise the initial model weights are not controlled by the seed and the same seed cannot reproduce pgsn results
            set_seed(seed)

            num_domains = len(gpu_data['domain_map']) if ab_cfg['use_domain'] else 0
            model = PhysicsGuidedSiameseNet(
                encoder_dim=config.encoder_dim, num_heads=config.num_heads,
                dropout_rate=config.dropout_rate, dt=config.dt,
                channel_reduction=config.channel_reduction,
                scalar_intermediate=config.scalar_intermediate,
                num_domains=num_domains,
                domain_classifier_hidden=config.domain_classifier_hidden,
                use_domain_adversarial=ab_cfg['use_domain'],
                num_encoder_blocks=config.num_encoder_blocks,
            ).to(device)

            if not ab_cfg['use_physics']:
                model.sharedEncoder.extractor = nn.Identity()
                model.sharedEncoder.stem = nn.Sequential(
                    nn.Conv1d(8, config.encoder_dim, kernel_size=1),
                    nn.BatchNorm1d(config.encoder_dim),
                    nn.GELU(),
                ).to(device)

            n_params = sum(p.numel() for p in model.parameters())
            logger.info(f'    Params: {n_params:,}')

            trained_model, best_val, history = train_model(
                model, gpu_data, config, device,
                use_semi=ab_cfg['use_semi'], use_augment=ab_cfg['use_augment'],
                use_domain=ab_cfg['use_domain'],
                max_epochs=MAX_EPOCHS, patience=PATIENCE, seed=seed, logger=logger)

            well_results = evaluate_on_wells(trained_model, data_root, device, EVAL_WELLS)
            elapsed = time.time() - t0

            seed_result = {
                'seed': seed, 'params': n_params,
                'best_val_AUPRC_norm': best_val,
                'epochs_trained': len(history),
                'elapsed_sec': elapsed,
                'wells': well_results,
            }
            exp_results.append(seed_result)
            cs = well_results.get(' ', {}).get('AUPRC_norm', 'N/A')
            logger.info(f'    DONE: Val={best_val:.4f} |  ={cs} | {elapsed:.0f}s')

        all_results[exp_name] = exp_results

    # ─── Baseline: ResNet-1D ───
    if RUN_ALL or args.baseline == 'ResNet1D':
        logger.info(f'\n{"="*60}\nBASELINE: ResNet-1D\n{"="*60}')
        resnet_results = []
        for seed in SEEDS:
            logger.info(f'  Seed {seed}...')
            t0 = time.time()
            set_seed(seed)  # fix seed before model creation
            model = ResNet1D().to(device)
            n_params = sum(p.numel() for p in model.parameters())
            logger.info(f'    Params: {n_params:,}')
            trained_model, best_val, history = train_model(
                model, gpu_data, config, device,
                use_semi=False, use_augment=True, use_domain=False,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, seed=seed, logger=logger)
            well_results = evaluate_on_wells(trained_model, data_root, device, EVAL_WELLS)
            elapsed = time.time() - t0
            resnet_results.append({
                'seed': seed, 'params': n_params, 'best_val_AUPRC_norm': best_val,
                'epochs_trained': len(history), 'elapsed_sec': elapsed, 'wells': well_results})
            cs = well_results.get('测试集', {}).get('AUPRC_norm', 'N/A')
            logger.info(f'    DONE: Val={best_val:.4f} | 测试集={cs} | {elapsed:.0f}s')
        all_results['ResNet1D'] = resnet_results

    # ─── Baseline: SE-ResNet ───
    if RUN_ALL or args.baseline == 'SEResNet1D':
        logger.info(f'\n{"="*60}\nBASELINE: SE-ResNet\n{"="*60}')
        se_resnet_results = []
        for seed in SEEDS:
            logger.info(f'  Seed {seed}...')
            t0 = time.time()
            set_seed(seed)  # fix seed before model creation
            model = SEResNet1D().to(device)
            n_params = sum(p.numel() for p in model.parameters())
            logger.info(f'    Params: {n_params:,}')
            trained_model, best_val, history = train_model(
                model, gpu_data, config, device,
                use_semi=False, use_augment=True, use_domain=False,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, seed=seed, logger=logger)
            well_results = evaluate_on_wells(trained_model, data_root, device, EVAL_WELLS)
            elapsed = time.time() - t0
            se_resnet_results.append({
                'seed': seed, 'params': n_params, 'best_val_AUPRC_norm': best_val,
                'epochs_trained': len(history), 'elapsed_sec': elapsed, 'wells': well_results})
            cs = well_results.get('测试集', {}).get('AUPRC_norm', 'N/A')
            logger.info(f'    DONE: Val={best_val:.4f} | 测试集={cs} | {elapsed:.0f}s')
        all_results['SEResNet1D'] = se_resnet_results

    # ─── Baseline: Transformer ───
    if RUN_ALL or args.baseline == 'Transformer':
        logger.info(f'\n{"="*60}\nBASELINE: Transformer\n{"="*60}')
        tf_results = []
        for seed in SEEDS:
            logger.info(f'  Seed {seed}...')
            t0 = time.time()
            set_seed(seed)  # fix seed before model creation
            model = TransformerBaseline().to(device)
            n_params = sum(p.numel() for p in model.parameters())
            logger.info(f'    Params: {n_params:,}')
            trained_model, best_val, history = train_model(
                model, gpu_data, config, device,
                use_semi=False, use_augment=True, use_domain=False,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, seed=seed, logger=logger)
            well_results = evaluate_on_wells(trained_model, data_root, device, EVAL_WELLS)
            elapsed = time.time() - t0
            tf_results.append({
                'seed': seed, 'params': n_params, 'best_val_AUPRC_norm': best_val,
                'epochs_trained': len(history), 'elapsed_sec': elapsed, 'wells': well_results})
            cs = well_results.get('测试集', {}).get('AUPRC_norm', 'N/A')
            logger.info(f'    DONE: Val={best_val:.4f} | 测试集={cs} | {elapsed:.0f}s')
        all_results['Transformer'] = tf_results

    # ─── Traditional ───
    if RUN_ALL or args.baseline == 'traditional':
        logger.info(f'\n{"="*60}\nBASELINE: Traditional (energy difference)\n{"="*60}')
        trad_results = traditional_evaluate(data_root, EVAL_WELLS)
        all_results['Traditional'] = trad_results
        logger.info(f'  {json.dumps(trad_results, indent=2, ensure_ascii=False, default=str)}')

    # ─── Save ───
    # Subset runs are saved to a separate file (matching *_ablation_baseline_results.json so the visualization script can merge),
    # to avoid overwriting an existing full results file
    if RUN_ALL:
        out_path = os.path.join(output_dir, 'ablation_baseline_results.json')
    else:
        out_path = os.path.join(output_dir,
                                f'{args.baseline.lower()}_ablation_baseline_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # Summary
    logger.info(f'\n{"="*60}\nALL DONE. Results: {out_path}\n{"="*60}')
    logger.info(f'\n{"Method":<20} {"Params":>10} {"Val AUPRC_n":>12} {"测试集 AUPRC_n":>13}')
    logger.info('-' * 60)
    for name in ['Full_PGSN', 'No_Physics', 'No_Domain', 'No_Semi', 'No_Augment',
                 'ResNet1D', 'SEResNet1D', 'Transformer']:
        if name in all_results and isinstance(all_results[name], list):
            vals = [r['best_val_AUPRC_norm'] for r in all_results[name]]
            cs = [r['wells'].get('测试集', {}).get('AUPRC_norm', 0) for r in all_results[name]]
            params = all_results[name][0]['params']
            logger.info(f'{name:<20} {params:>10,} {np.mean(vals):.4f}±{np.std(vals):.4f} '
                       f'{np.mean(cs):.4f}±{np.std(cs):.4f}')
    if 'Traditional' in all_results:
        trad = all_results['Traditional']
        cs_t = trad.get('测试集', {}).get('AUPRC_norm', 0)
        macro_t = trad.get('_macro', {}).get('AUPRC_norm', 0)
        logger.info(f'{"Traditional":<20} {"—":>10} {macro_t:>12.4f} {cs_t:>13.4f}')


if __name__ == '__main__':
    main()
