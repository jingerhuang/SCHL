"""
学习率调度器 — Warmup + CosineAnnealingWarmRestarts
  - Warmup: 线性升温, 稳定模型初始收敛方向
  - WarmRestarts: 每 T_0 轮 LR 重置回峰值, 周期性"冲击"帮助逃离局部最优

相比平坦 CosineAnnealing 的优势:
  - 标准 Cosine(T_max=300): LR 从 1e-4 单调降到 ~9e-5, 模型陷入局部最优后无法逃逸
  - WarmRestarts(T_0=30): 每 30 轮 LR 跳回 1e-4, 模型有多次机会跳出局部盆地

使用方式:
  scheduler, warmup_epochs = create_scheduler(optimizer, config)
  for epoch in range(epochs):
      train(...)
      scheduler.step()

自测: python lr_scheduler.py
"""

import math
import numpy as np

import torch
from torch.optim.lr_scheduler import LambdaLR


def _warmup_restarts_lambda(epoch, warmup_epochs, T_0, T_mult, eta_min_ratio):
    """
    组合 warmup + cosine restarts 的 LR 乘数函数。

    epoch 解释:
      0 .. warmup_epochs-1 : 线性 warmup  (0 → 1)
      warmup_epochs ..      : cosine restarts (restart 后回到 1)
    """
    if epoch < warmup_epochs:
        return (epoch + 1) / max(1, warmup_epochs)

    # 减去 warmup, 在 restarts 周期内计算
    e = epoch - warmup_epochs

    # 定位当前周期: 累加 T_0, T_0*T_mult, T_0*T_mult^2 ...
    current_T = T_0
    accumulated = 0
    while e >= accumulated + current_T:
        accumulated += current_T
        current_T *= T_mult

    # 当前周期内的进度 [0, 1)
    progress = (e - accumulated) / max(1, current_T)

    # cosine: 1 → eta_min_ratio
    return eta_min_ratio + 0.5 * (1 - eta_min_ratio) * (1 + math.cos(math.pi * progress))


def create_scheduler(optimizer, config):
    """
    根据配置创建学习率调度器。

    Args:
        optimizer: PyTorch 优化器 (AdamW)
        config: dict, 包含以下键:
            - learning_rate: float, 峰值 LR
            - epochs: int, 总训练轮数
            - warmup_epochs: int, 线性 warmup 轮数 (默认 10)
            - T_0: int, 第一次 restart 周期长度 (默认 30)
            - T_mult: int, restart 周期倍增因子 (默认 1, 等周期)
            - eta_min: float, 最低 LR (默认 1e-6)
            - scheduler_type: str, 'cosine_restarts' (默认) 或 'cosine'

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
        # 回退: 标准 Warmup + CosineAnnealing (仅用于对比)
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
    用于自测: 返回完整的 LR 曲线数组 (不依赖 optimizer)。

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


