"""
Learning-rate scheduler — Warmup + CosineAnnealingWarmRestarts
  - Warmup: linear warm-up, stabilizes the model's initial convergence direction
  - WarmRestarts: LR resets to the peak every T_0 epochs; periodic "kicks" help escape local optima

Advantages over flat CosineAnnealing:
  - Standard Cosine(T_max=300): LR decreases monotonically from 1e-4 to ~9e-5; once trapped in a local optimum the model cannot escape
  - WarmRestarts(T_0=30): LR jumps back to 1e-4 every 30 epochs, giving the model multiple chances to leave local basins

Usage:
  scheduler, warmup_epochs = create_scheduler(optimizer, config)
  for epoch in range(epochs):
      train(...)
      scheduler.step()

Self-test: python lr_scheduler.py
"""

import math
import numpy as np

import torch
from torch.optim.lr_scheduler import LambdaLR


def _warmup_restarts_lambda(epoch, warmup_epochs, T_0, T_mult, eta_min_ratio):
    """
    LR multiplier function combining warmup + cosine restarts.

    Epoch interpretation:
      0 .. warmup_epochs-1 : linear warmup  (0 → 1)
      warmup_epochs ..      : cosine restarts (returns to 1 after a restart)
    """
    if epoch < warmup_epochs:
        return (epoch + 1) / max(1, warmup_epochs)

    # Subtract warmup and compute within the restart cycles
    e = epoch - warmup_epochs

    # Locate the current cycle: accumulate T_0, T_0*T_mult, T_0*T_mult^2 ...
    current_T = T_0
    accumulated = 0
    while e >= accumulated + current_T:
        accumulated += current_T
        current_T *= T_mult

    # Progress within the current cycle [0, 1)
    progress = (e - accumulated) / max(1, current_T)

    # cosine: 1 → eta_min_ratio
    return eta_min_ratio + 0.5 * (1 - eta_min_ratio) * (1 + math.cos(math.pi * progress))


def create_scheduler(optimizer, config):
    """
    Create a learning-rate scheduler from the configuration.

    Args:
        optimizer: PyTorch optimizer (AdamW)
        config: dict containing the following keys:
            - learning_rate: float, peak LR
            - epochs: int, total number of training epochs
            - warmup_epochs: int, number of linear warmup epochs (default 10)
            - T_0: int, length of the first restart cycle (default 30)
            - T_mult: int, restart cycle growth factor (default 1, equal-length cycles)
            - eta_min: float, minimum LR (default 1e-6)
            - scheduler_type: str, 'cosine_restarts' (default) or 'cosine'

    Returns:
        scheduler, warmup_epochs: (LambdaLR, int)
    """
    scheduler_type = config.get('scheduler_type', 'cosine_restarts')
    warmup_epochs = config.get('warmup_epochs', 10)
    eta_min = config.get('eta_min', 1e-6)
    eta_min_ratio = eta_min / config['learning_rate']

    if scheduler_type == 'cosine_restarts':
        T_0 = config.get('T_0', 30)
        T_mult = config.get('T_mult', 1)

        def lr_lambda(epoch):
            return _warmup_restarts_lambda(epoch, warmup_epochs, T_0, T_mult, eta_min_ratio)

        scheduler = LambdaLR(optimizer, lr_lambda)
        return scheduler, warmup_epochs

    elif scheduler_type == 'cosine':
        # Fallback: standard Warmup + CosineAnnealing (for comparison only)
        remaining = config['epochs'] - warmup_epochs

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / max(1, warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, remaining)
            return eta_min_ratio + 0.5 * (1 - eta_min_ratio) * (1 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda)
        return scheduler, warmup_epochs

    else:
        raise ValueError(f"未知调度器类型: {scheduler_type}, 支持 'cosine_restarts' / 'cosine'")


def get_lr_curve(config):
    """
    For self-testing: return the full LR curve array (independent of optimizer).

    Returns:
        lrs: np.ndarray, shape (epochs,)
    """
    lr = config['learning_rate']
    warmup_epochs = config.get('warmup_epochs', 10)
    scheduler_type = config.get('scheduler_type', 'cosine_restarts')
    eta_min_ratio = config.get('eta_min', 1e-6) / lr

    lrs = []
    for epoch in range(config['epochs']):
        if scheduler_type == 'cosine_restarts':
            T_0 = config.get('T_0', 30)
            T_mult = config.get('T_mult', 1)
            factor = _warmup_restarts_lambda(epoch, warmup_epochs, T_0, T_mult, eta_min_ratio)
        else:
            remaining = config['epochs'] - warmup_epochs
            if epoch < warmup_epochs:
                factor = (epoch + 1) / max(1, warmup_epochs)
            else:
                progress = (epoch - warmup_epochs) / max(1, remaining)
                factor = eta_min_ratio + 0.5 * (1 - eta_min_ratio) * (1 + math.cos(math.pi * progress))
        lrs.append(lr * factor)

    return np.array(lrs)
