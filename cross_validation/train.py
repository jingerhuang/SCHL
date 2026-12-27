"""
Semi-supervised training entry point — PhysicsGuidedSiameseNet hydraulic-fracturing-stage evaluation model (V3 single-timestep mode).

Training strategy: MC Dropout semi-supervised
  - Labeled data: supervised losses (smoothness + contrastive + push + r_reg + domain)
  - Unlabeled data: MC Dropout generates pseudo-labels → mixed training with labeled data
  - Each epoch: MC Dropout updates pseudo-labels → rebuild sampling weights → joint training

Evaluation metric: AUPRC_norm (well-wise macro average; normalization removes class imbalance)
Early stopping: validation AUPRC_norm fails to improve for `patience` consecutive epochs

Usage:
    python pgsn/train.py                          # default configuration
    python pgsn/train.py --epochs 200 --lr 5e-5   # command-line overrides
"""
import os
import sys
import time
import random
import logging
import argparse
import copy
import json
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pgsn.model import PhysicsGuidedSiameseNet
from pgsn.config import TrainConfig, default_config
from pgsn.dataset import (
    preload_all_data_to_gpu,
    _gpu_labeled_batch, _gpu_unlabeled_batch,
)
from pgsn.loss import CombinedLoss, generate_pseudo_labels
from pgsn.metrics import compute_auprc_norm
from pgsn.evaluate import batch_evaluate_and_plot
from pgsn.lr_scheduler import create_scheduler
from pgsn.noise_augmentation import AdvancedNoiseAugmentor


# ═══════════════════════════════════════════════════════════════════
#  Fixed random seed
# ═══════════════════════════════════════════════════════════════════

def set_seed(seed: int = 2024720707):
    """Fix the global random seed to ensure reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


# ═══════════════════════════════════════════════════════════════════
#  Logging setup
# ═══════════════════════════════════════════════════════════════════

def setup_logging(output_dir: str, log_file: str = 'train.log',
                  level: str = 'INFO') -> logging.Logger:
    """Configure dual logging output: console + disk file."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base, ext = os.path.splitext(log_file)
    timestamped_file = f'{base}_{timestamp}{ext}'
    log_path = os.path.join(output_dir, timestamped_file)

    logger = logging.getLogger('SCHL_Train')
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter(
        '[%(asctime)s] %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ═══════════════════════════════════════════════════════════════════
#  GPU-resident dataset (for training, supports indexing)
# ═══════════════════════════════════════════════════════════════════

class GPUTensorDataset(torch.utils.data.Dataset):
    """Dataset that slices GPU tensors with zero copy."""
    def __init__(self, data: torch.Tensor, labels: torch.Tensor = None,
                 source_names: list = None, is_simulation: list = None,
                 domain_ids: list = None):
        self.data = data
        self.labels = labels
        self._source_names = source_names or []
        self._is_simulation = is_simulation or []
        self._domain_ids = domain_ids or []

    def __len__(self):
        return len(self.data)

    @property
    def source_names(self) -> list:
        return self._source_names

    def __getitem__(self, idx):
        data = self.data[idx]
        label = self.labels[idx] if self.labels is not None else torch.tensor(-1.0, device=data.device)
        domain_id = self._domain_ids[idx] if self._domain_ids else -1
        return data, label, domain_id, idx

    @staticmethod
    def collate_fn(batch):
        data = torch.stack([b[0] for b in batch])
        labels = torch.stack([b[1] for b in batch])
        domain_ids = torch.tensor([b[2] for b in batch], dtype=torch.long)
        indices = torch.tensor([b[3] for b in batch], dtype=torch.long)
        return data, labels, domain_ids, indices


# ═══════════════════════════════════════════════════════════════════
#  Data balancing: sampling-weight construction (V3 sqrt well-level soft balancing strategy)
# ═══════════════════════════════════════════════════════════════════

def build_combined_weights(all_labels_gpu: torch.Tensor, all_is_sim: list,
                           all_source_names: list, n_labeled: int,
                           ramp_weight: float, simulation_ratio: float,
                           logger: logging.Logger = None) -> torch.Tensor:
    """
    Build combined sampling weights (labeled + unlabeled pseudo-labels).

    Strategy:
      - Field data: within positive/negative classes, allocate budget per well by sqrt(n_well_samples)
      - Simulation data: even split across the four classes
      - Unlabeled: share the ramp_weight budget evenly across active samples

    Returns:
        weights: (N_total,) float64 tensor on CPU
    """
    n_total = len(all_labels_gpu)
    device = all_labels_gpu.device

    labels_np = all_labels_gpu.cpu().numpy()
    is_sim_arr = np.array(all_is_sim, dtype=bool)
    labeled_mask = np.arange(n_total) < n_labeled

    # Four class masks: field_pos, field_neg, sim_pos, sim_neg
    field_pos = labeled_mask & ~is_sim_arr & (labels_np >= 0.5)
    field_neg = labeled_mask & ~is_sim_arr & (labels_np < 0.5)
    sim_pos  = labeled_mask &  is_sim_arr & (labels_np >= 0.5)
    sim_neg  = labeled_mask &  is_sim_arr & (labels_np < 0.5)

    weights_np = np.zeros(n_total, dtype=np.float64)
    field_total_w = 1.0 - simulation_ratio
    n_fp, n_fn = int(field_pos.sum()), int(field_neg.sum())
    n_sp, n_sn = int(sim_pos.sum()), int(sim_neg.sum())

    # ---- P1 sqrt soft balancing: well-level weighting for field data ----
    field_active_cats = int(n_fp > 0) + int(n_fn > 0)
    if field_active_cats > 0:
        cat_w = field_total_w / field_active_cats
        field_labeled_idx = np.where(labeled_mask & ~is_sim_arr)[0]

        for cat_mask in [field_pos, field_neg]:
            if cat_mask.sum() == 0:
                continue
            well_to_idx: dict = {}
            for i in field_labeled_idx:
                if cat_mask[i]:
                    well_to_idx.setdefault(all_source_names[i], []).append(i)

            well_names = list(well_to_idx.keys())
            sqrt_counts = np.array([np.sqrt(len(well_to_idx[w])) for w in well_names])
            total_sqrt = sqrt_counts.sum()
            if total_sqrt > 0:
                well_budgets = sqrt_counts / total_sqrt
                for w_name, budget in zip(well_names, well_budgets):
                    indices = well_to_idx[w_name]
                    weights_np[indices] = cat_w * budget / len(indices)

    # ---- Simulation data: even split within class ----
    sim_active_cats = int(n_sp > 0) + int(n_sn > 0)
    if sim_active_cats > 0:
        if n_sp > 0:
            weights_np[sim_pos] = simulation_ratio / (sim_active_cats * n_sp)
        if n_sn > 0:
            weights_np[sim_neg] = simulation_ratio / (sim_active_cats * n_sn)

    # Unlabeled weights (only active samples have weight > 0)
    unlabeled_active = ~labeled_mask & (labels_np >= 0)
    n_active = unlabeled_active.sum()
    if n_active > 0 and ramp_weight > 0:
        weights_np[unlabeled_active] = ramp_weight / n_active

    # Warning for missing classes
    if (field_active_cats == 1 or sim_active_cats == 1) and logger is not None:
        logger.warning(
            f"[Weight] 有标签类别不完整: "
            f"field_pos={n_fp}, field_neg={n_fn}, "
            f"sim_pos={n_sp}, sim_neg={n_sn}")

    return torch.from_numpy(weights_np)


def build_combined_loader(all_data_gpu, all_labels_gpu, all_is_sim, all_source_names,
                          all_domain_ids, n_labeled, pseudo_labels, ramp_weight,
                          simulation_ratio, batch_size, logger=None):
    """
    Build GPU-resident combined DataLoader (labeled + pseudo-labeled unlabeled).

    Called each epoch: update unlabeled pseudo-labels (in-place on all_labels_gpu), rebuild sampling weights.
    """
    n_total = len(all_data_gpu)
    device = all_data_gpu.device

    # 1. Update pseudo-labels for the unlabeled part (in-place, zero copy)
    if pseudo_labels is not None and n_total > n_labeled:
        all_labels_gpu[n_labeled:] = pseudo_labels.to(device)

    # 2. Build sampling weights
    weights = build_combined_weights(
        all_labels_gpu, all_is_sim, all_source_names,
        n_labeled, ramp_weight, simulation_ratio, logger)

    # 3. Create Dataset
    ds = GPUTensorDataset(
        all_data_gpu, all_labels_gpu,
        source_names=all_source_names,
        is_simulation=all_is_sim,
        domain_ids=all_domain_ids,
    )

    sampler = WeightedRandomSampler(
        weights=weights, num_samples=n_total, replacement=True)

    loader = DataLoader(
        ds, batch_size=batch_size, sampler=sampler,
        num_workers=0, pin_memory=False,
        collate_fn=GPUTensorDataset.collate_fn,
        drop_last=True,
    )
    return loader


# ═══════════════════════════════════════════════════════════════════
#  One training epoch (V3 style: labeled + unlabeled mix, MC Dropout pseudo-labels)
# ═══════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: CombinedLoss,
    optimizer: optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    augmentor: AdvancedNoiseAugmentor = None,
    source_names: list = None,
    is_simulation: list = None,
    grl_lambda: float = 1.0,
    logger: logging.Logger = None,
) -> dict:
    """
    Run one training epoch (labeled + pseudo-labeled unlabeled mix).

    Args:
        augmentor: AdvancedNoiseAugmentor, batch-level GPU vectorized noise augmentation
        source_names: list[str], well names for all samples
        is_simulation: list[bool], whether each sample is simulation data
        grl_lambda: GRL gradient-reversal strength
    """
    model.train()
    total_loss = {}
    n_batches = 0

    for batch_data in loader:
        data, labels, domain_ids, batch_indices = batch_data
        data = data.to(device)
        labels = labels.to(device)
        domain_ids = domain_ids.to(device)
        batch_indices = batch_indices.to(device)

        # Batch-level GPU noise augmentation
        if augmentor is not None:
            data = augmentor.augment(data, training=True)

        # Skip batches whose labels are all -1 (samples excluded from purely unlabeled data)
        valid_mask = labels >= 0
        if valid_mask.sum() < 2:
            continue

        # Forward pass
        outputs = model(data, grl_lambda=grl_lambda)
        log_f_post, log_f_pre, log_R, R_value, confidence = outputs[:5]
        domain_logits = outputs[5] if len(outputs) > 5 else None

        loss, loss_dict = criterion(
            log_f_post, log_f_pre, log_R, R_value, confidence, labels,
            batch_indices=batch_indices,
            source_names=source_names,
            is_simulation=is_simulation,
            domain_logits=domain_logits,
            domain_labels=domain_ids,
        )

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        for k, v in loss_dict.items():
            total_loss[k] = total_loss.get(k, 0.0) + v
        n_batches += 1

    if n_batches == 0:
        return {'total': 0.0}
    return {k: v / n_batches for k, v in total_loss.items()}


# ═══════════════════════════════════════════════════════════════════
#  Validation (using confidence as ranking score)
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    gpu_data: dict,
    config: TrainConfig,
    logger: logging.Logger,
) -> dict:
    """Evaluate the validation set and return AUPRC_norm and other metrics — GPU preloaded mode."""
    model.eval()
    x_val = gpu_data['x_val']
    y_val = gpu_data['y_val']
    d_val = gpu_data['d_val']
    n_val = x_val.shape[0]
    batch_size = config.batch_size_labeled

    all_conf = []
    all_labels = []
    all_well_ids = []

    for start in range(0, n_val, batch_size):
        end = min(start + batch_size, n_val)
        x = x_val[start:end]
        labels = y_val[start:end]
        domains = d_val[start:end]

        outputs = model(x)
        confidence = outputs[4]  # (B, 1)
        # Map confidence ∈ (−1,1) to [0,1] for AUPRC computation
        score = (confidence.squeeze(-1) + 1.0) / 2.0

        all_conf.append(score.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_well_ids.append(domains.cpu().numpy())

    probs = np.concatenate(all_conf)
    labels = np.concatenate(all_labels)
    well_ids = np.concatenate(all_well_ids)

    metrics = compute_auprc_norm(probs, labels, well_ids)

    logger.info(
        f'验证 | AUPRC={metrics["AUPRC"]:.4f} | '
        f'pos_rate={metrics["pos_rate"]:.4f} | '
        f'AUPRC_norm={metrics["AUPRC_norm"]:.4f}'
    )
    return metrics


# ═══════════════════════════════════════════════════════════════════
#  Main training loop
# ═══════════════════════════════════════════════════════════════════

def train_fold(config: TrainConfig, gpu_data: dict, logger: logging.Logger,
               device: torch.device, save_dir: str = None):
    """
    Run the full training pipeline on the given GPU-preloaded data (model init → training → early stopping → best model).

    Difference from main(): the data split is supplied externally (gpu_data), which suits cross-validation:
    repeated training on different splits within one process without reloading data from disk.

    Args:
        gpu_data: dict with the same structure as returned by preload_all_data_to_gpu
        save_dir: directory for saving model/training history; defaults to config.output_dir

    Returns:
        (model, best_auprc_norm, best_epoch)
    """
    if save_dir is None:
        save_dir = config.output_dir
    os.makedirs(save_dir, exist_ok=True)

    # ---- 5.5 Merge labeled + unlabeled into global tensors (V3 style) ----
    n_labeled = gpu_data['x_train'].shape[0]
    n_unlabeled = gpu_data['x_unlabeled'].shape[0]
    n_total = n_labeled + n_unlabeled

    # Allocate global GPU tensors
    all_data_gpu = torch.zeros(n_total, 16, 400, device=device)
    all_labels_gpu = torch.zeros(n_total, device=device)
    all_is_sim = list(gpu_data['i_train'].cpu().numpy())   # bool list
    all_source_names = list(gpu_data['s_train'])
    all_domain_ids = list(gpu_data['d_train'].cpu().numpy().astype(int))

    # Fill in labeled data
    all_data_gpu[:n_labeled] = gpu_data['x_train']
    all_labels_gpu[:n_labeled] = gpu_data['y_train']

    # Fill in unlabeled data + build per-well groups
    unlabeled_by_well = {}
    if n_unlabeled > 0:
        all_data_gpu[n_labeled:] = gpu_data['x_unlabeled']
        all_labels_gpu[n_labeled:] = -1.0  # initially marked invalid

        all_is_sim.extend(gpu_data['i_unlabeled'].cpu().numpy().tolist())
        all_source_names.extend(gpu_data['s_unlabeled'])
        all_domain_ids.extend(gpu_data['d_unlabeled'].cpu().numpy().astype(int).tolist())

        # Group by well (for MC Dropout pseudo-label generation)
        groups = {}
        for i in range(n_unlabeled):
            src = gpu_data['s_unlabeled'][i]
            groups.setdefault(src, []).append(i)
        for well_name, idxs in groups.items():
            unlabeled_by_well[well_name] = {
                'data': all_data_gpu[n_labeled:][idxs],
                'indices': idxs,
            }

    gpu_gb = n_total * 16 * 400 * 4 / (1024 ** 3)
    logger.info(f'[Data] 全局 GPU 张量: ({n_total}, 16, 400) ≈ {gpu_gb:.2f} GB')
    logger.info(f'[Data] 训练: 有标签={n_labeled}, 无标签={n_unlabeled}')

    # ---- 6. Model initialization ----
    num_domains = config.num_domains if config.use_domain_adversarial else 0
    logger.info(f'初始化模型 (domains={num_domains})...')

    model = PhysicsGuidedSiameseNet(
        encoder_dim=config.encoder_dim,
        num_heads=config.num_heads,
        dropout_rate=config.dropout_rate,
        dt=config.dt,
        channel_reduction=config.channel_reduction,
        scalar_intermediate=config.scalar_intermediate,
        num_domains=num_domains,
        domain_classifier_hidden=config.domain_classifier_hidden,
        use_domain_adversarial=config.use_domain_adversarial,
        num_encoder_blocks=config.num_encoder_blocks,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'模型参数: {total_params:,} (可训练: {trainable_params:,})')

    # ---- 7. Optimizer and scheduler ----
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler_config = {
        'learning_rate': config.learning_rate,
        'epochs': config.epochs,
        'warmup_epochs': config.warmup_epochs,
        'T_0': config.T_0,
        'T_mult': config.T_mult,
        'eta_min': config.eta_min,
        'scheduler_type': config.scheduler_type,
    }
    scheduler, warmup_epochs = create_scheduler(optimizer, scheduler_config)
    logger.info(f'优化器: AdamW (lr={config.learning_rate}, wd={config.weight_decay})')
    logger.info(f'调度器: {config.scheduler_type} (warmup={warmup_epochs}, T_0={config.T_0})')

    # ---- 8. Noise augmentor ----
    # Read noise-augmentation probability parameters from config (fall back to defaults if unset)
    augmentor = AdvancedNoiseAugmentor(
        amplitude_noise_prob=getattr(config, 'amplitude_noise_prob', 0.3),
        channel_dropout_prob=getattr(config, 'channel_dropout_prob', 0.2),
        time_warping_prob=getattr(config, 'time_warping_prob', 0.2),
        time_jitter_prob=getattr(config, 'time_jitter_prob', 0.3),
        amplitude_scaling_prob=getattr(config, 'amplitude_scaling_prob', 0.4),
        frequency_masking_prob=getattr(config, 'frequency_masking_prob', 0.2),
    )

    # ---- 9. Loss function ----
    criterion = CombinedLoss(
        lambda_smoothness_pre=config.lambda_smoothness_pre,
        lambda_smoothness_post=config.lambda_smoothness_post,
        lambda_contrastive=config.lambda_contrastive,
        lambda_push=config.lambda_push,
        lambda_r_reg=config.lambda_r_reg,
        lambda_domain=config.lambda_domain,
        push_pos_scale=config.push_pos_scale,
        contrastive_margin=config.contrastive_margin,
        r_soft_cap=config.r_soft_cap,
    )

    # ---- 10. Training loop ----
    best_auprc_norm = -float('inf')
    best_epoch = 0
    patience_counter = 0
    best_state = None
    best_model_path = os.path.join(save_dir, config.best_model_name)
    history = {'train_loss': [], 'val_auprc': [], 'val_auprc_norm': [], 'lr': []}

    logger.info(f'\n{"="*60}')
    logger.info(f'开始训练 (epochs={config.epochs}, patience={config.patience})')
    logger.info(f'{"="*60}\n')

    # Build epoch iterator (supports progress bar)
    epoch_iter = range(1, config.epochs + 1)
    pbar = None
    if config.progress_bar:
        from tqdm import tqdm
        pbar = tqdm(total=config.epochs, desc='Trial', unit='epoch',
                     dynamic_ncols=True, leave=False)

    for epoch in epoch_iter:
        t0 = time.time()

        # Current LR
        current_lr = optimizer.param_groups[0]['lr']

        # ---- Ramp-up weight ----
        ramp_weight = min(1.0, (epoch - 1) / max(1, config.ramp_epochs)) \
            * config.max_unsup_weight

        # ---- MC Dropout pseudo-label update ----
        pseudo_labels = None
        if unlabeled_by_well:
            pseudo_labels, _ = generate_pseudo_labels(
                model, unlabeled_by_well, device,
                top_pct=config.mc_top_pct,
                bottom_pct=config.mc_bottom_pct,
                n_forward=config.mc_n_forward,
            )

        # ---- Build combined DataLoader ----
        train_loader = build_combined_loader(
            all_data_gpu, all_labels_gpu, all_is_sim, all_source_names,
            all_domain_ids, n_labeled, pseudo_labels,
            ramp_weight, config.simulation_ratio,
            config.batch_size_labeled, logger=logger,
        )

        # ---- Training ----
        loss_dict = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            config.grad_clip_norm, augmentor=augmentor,
            source_names=all_source_names,
            is_simulation=all_is_sim,
            grl_lambda=config.grl_lambda,
            logger=logger,
        )

        # ---- Scheduler ----
        scheduler.step()

        # ---- Validation ----
        val_metrics = validate_epoch(model, gpu_data, config, logger)
        auprc = val_metrics['AUPRC']
        auprc_norm = val_metrics['AUPRC_norm']

        # Record
        history['train_loss'].append(loss_dict.get('total', 0.0))
        history['val_auprc'].append(auprc)
        history['val_auprc_norm'].append(auprc_norm)
        history['lr'].append(current_lr)

        elapsed = time.time() - t0

        # Logging
        log_parts = [
            f'[Epoch {epoch:3d}/{config.epochs}]',
            f'loss={loss_dict.get("total", 0):.4f}',
            f'(sm={loss_dict.get("smoothness", 0):.4f}'
            f' ct={loss_dict.get("contrastive", 0):.4f}'
            f' ps={loss_dict.get("push", 0):.4f}'
            f' rg={loss_dict.get("r_reg", 0):.4f}'
            f' dm={loss_dict.get("domain", 0):.4f})',
            f'AUPRC={auprc:.4f}',
            f'AUPRC_norm={auprc_norm:.4f}',
            f'LR={current_lr:.2e}',
            f'ramp_w={ramp_weight:.3f}',
        ]
        if 'f_post_mean' in loss_dict:
            log_parts.append(
                f'f_p={loss_dict["f_post_mean"]:.2f}'
                f' f_r={loss_dict["f_pre_mean"]:.2f}'
                f' R={loss_dict["R_mean"]:.2f}'
                f' Rp={loss_dict.get("R_pos_mean", 0):.2f}'
                f' Rn={loss_dict.get("R_neg_mean", 0):.2f}'
            )
        log_parts.append(f'{elapsed:.1f}s')
        logger.info(' | '.join(log_parts))

        # Update progress bar
        if pbar is not None:
            pbar.set_postfix({
                'loss': f"{loss_dict.get('total', 0):.3f}",
                'AUPRC_n': f'{auprc_norm:.4f}',
                'best': f'{best_auprc_norm:.4f}',
                'pat': f'{patience_counter}/{config.patience}',
            })
            pbar.update(1)

        # ---- Early stopping and model saving ----
        if auprc_norm > best_auprc_norm:
            best_auprc_norm = auprc_norm
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())

            if config.save_best:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'auprc_norm': auprc_norm,
                    'config': config,
                }, best_model_path)
                logger.info(f'>>> 最优模型已保存 (AUPRC_norm={auprc_norm:.4f})')
        else:
            patience_counter += 1
            logger.info(
                f'AUPRC_norm 未提升 ({auprc_norm:.4f} < {best_auprc_norm:.4f}) | '
                f'patience: {patience_counter}/{config.patience}'
            )

        if patience_counter >= config.patience:
            logger.info(f'\n早停触发! 最优 epoch={best_epoch}, AUPRC_norm={best_auprc_norm:.4f}')
            break

    # Close progress bar
    if pbar is not None:
        pbar.close()

    # ---- 11. Training complete ----
    logger.info(f'\n{"="*60}')
    logger.info(f'训练完成! 最优模型: epoch={best_epoch}, AUPRC_norm={best_auprc_norm:.4f}')
    logger.info(f'{"="*60}\n')

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # Save history
    history_path = os.path.join(save_dir, 'train_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    logger.info(f'训练历史已保存至: {history_path}')

    model.eval()
    return model, best_auprc_norm, best_epoch


def main(config: TrainConfig = None):
    """Training main entry point."""

    # ---- 1. Configuration ----
    if config is None:
        config = default_config()
    os.makedirs(config.output_dir, exist_ok=True)

    # ---- 2. Fix seed ----
    set_seed(config.seed)

    # ---- 3. Logging ----
    logger = setup_logging(config.output_dir, config.log_file, config.log_level)
    logger.info('=' * 60)
    logger.info(f'训练启动时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    logger.info(f'配置:\n{config}')
    logger.info('=' * 60)

    # ---- 4. Device ----
    if config.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f'使用 GPU: {torch.cuda.get_device_name(0)}')
    else:
        device = torch.device('cpu')
        logger.info('使用 CPU')

    # ---- 5. Preload data to GPU ----
    logger.info('预加载数据到 GPU 显存...')
    gpu_data, data_mb = preload_all_data_to_gpu(config)
    logger.info(f'数据预加载完成! GPU 显存占用: {data_mb:.1f} MB')
    logger.info(
        f'有标签样本: {gpu_data["x_train"].shape[0]} | '
        f'无标签样本: {gpu_data["x_unlabeled"].shape[0]}')
    logger.info(
        f'验证样本: {gpu_data["x_val"].shape[0]} | '
        f'域数: {len(gpu_data["domain_map"])}')

    # ---- 6. Full training pipeline (model init → training loop → early stopping → best model) ----
    model, best_auprc_norm, best_epoch = train_fold(
        config, gpu_data, logger, device, save_dir=config.output_dir)

    # ---- 12. Batch evaluation and plotting ----
    logger.info('开始批量评估现场井段并生成曲线图...')
    plot_dir = os.path.join(config.output_dir, 'plots')
    evaluate_dirs = [
        os.path.join(config.data_root, config.train_dir),
        os.path.join(config.data_root, config.val_dir),
        os.path.join(config.data_root, config.test_dir),
        os.path.join(config.data_root, config.no_label_dir),
    ]
    evaluate_dirs = [d for d in evaluate_dirs if os.path.isdir(d)]

    batch_evaluate_and_plot(
        model, evaluate_dirs, plot_dir, device,
        logger=logger,
    )

    # ---- 13. Save configuration ----
    config_path = os.path.join(config.output_dir, 'final_config.json')
    config.save(config_path)
    logger.info(f'配置已保存至: {config_path}')
    logger.info(f'图表已保存至: {plot_dir}')

    return model, best_auprc_norm


# ═══════════════════════════════════════════════════════════════════
#  CLI entry point
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SCHL 半监督训练 (MC Dropout)')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--batch_labeled', type=int, default=None,
                        dest='batch_size_labeled')
    parser.add_argument('--batch_unlabeled', type=int, default=None,
                        dest='batch_size_unlabeled')
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--output', type=str, default=None, dest='output_dir')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--cpu', action='store_true', help='强制使用 CPU')
    parser.add_argument('--config_file', type=str, default=None,
                        help='从 JSON 文件加载配置')

    args = parser.parse_args()

    if args.config_file:
        config = TrainConfig.load(args.config_file)
    else:
        config = TrainConfig()

    overrides = {}
    if args.epochs is not None:
        overrides['epochs'] = args.epochs
    if args.lr is not None:
        overrides['learning_rate'] = args.lr
    if args.batch_size_labeled is not None:
        overrides['batch_size_labeled'] = args.batch_size_labeled
    if args.batch_size_unlabeled is not None:
        overrides['batch_size_unlabeled'] = args.batch_size_unlabeled
    if args.patience is not None:
        overrides['patience'] = args.patience
    if args.output_dir is not None:
        overrides['output_dir'] = args.output_dir
    if args.seed is not None:
        overrides['seed'] = args.seed
    if args.cpu:
        overrides['device'] = 'cpu'

    config.update(**overrides)
    main(config)
