"""
评估指标 — 按井宏平均 AUPRC 和归一化指标 AUPRC_norm。

AUPRC_norm = (AUPRC − pos_rate) / (1 − pos_rate)
  消除正负样本不平衡带来的 AUPRC 虚高，归一化到 [0, 1]。
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, accuracy_score, precision_score, recall_score
from typing import List, Dict, Tuple, Optional


def well_wise_auprc(
    probs: np.ndarray,
    labels: np.ndarray,
    well_ids: np.ndarray,
) -> float:
    """
    按井宏平均计算 AUPRC。

    Args:
        probs:    (N,) 预测概率 [0, 1]
        labels:   (N,) 二值标签 {0, 1}
        well_ids: (N,) 井 ID

    Returns:
        AUPRC (宏平均)
    """
    unique_wells = np.unique(well_ids)
    auprc_list = []

    for w in unique_wells:
        mask = well_ids == w
        y_true = labels[mask]
        y_prob = probs[mask]

        # 单类别时无法计算 AUPRC，跳过
        if len(np.unique(y_true)) < 2:
            continue

        try:
            auprc = average_precision_score(y_true, y_prob)
            auprc_list.append(auprc)
        except ValueError:
            continue

    if not auprc_list:
        return 0.0
    return float(np.mean(auprc_list))


def compute_pos_rate(
    labels: np.ndarray,
    well_ids: np.ndarray,
) -> float:
    """
    按井宏平均计算正样本率。

    Args:
        labels:   (N,) 二值标签
        well_ids: (N,) 井 ID

    Returns:
        宏平均正样本率
    """
    unique_wells = np.unique(well_ids)
    rates = []

    for w in unique_wells:
        mask = well_ids == w
        y_true = labels[mask]
        if len(y_true) > 0:
            rates.append(float(y_true.mean()))

    if not rates:
        return 0.0
    return float(np.mean(rates))


def compute_auprc_norm(
    probs: np.ndarray,
    labels: np.ndarray,
    well_ids: np.ndarray,
) -> Dict[str, float]:
    """
    计算归一化 AUPRC 及相关指标。

    AUPRC_norm = (AUPRC − pos_rate) / (1 − pos_rate)

    含义:
      - AUPRC_norm = 0: 随机水平 (AUPRC = pos_rate)
      - AUPRC_norm = 1: 完美分类 (AUPRC = 1)
      - 负值: 比随机还差

    Returns:
        {'AUPRC': ..., 'pos_rate': ..., 'AUPRC_norm': ...}
    """
    auprc = well_wise_auprc(probs, labels, well_ids)
    pos_rate = compute_pos_rate(labels, well_ids)

    # 防止除零
    denom = max(1.0 - pos_rate, 1e-8)
    auprc_norm = (auprc - pos_rate) / denom

    return {
        'AUPRC': auprc,
        'pos_rate': pos_rate,
        'AUPRC_norm': auprc_norm,
    }


def batch_metrics(
    probs: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    单 batch 的分类指标。

    Args:
        probs:  (B,) 预测概率
        labels: (B,) 二值标签
        threshold: 二值化阈值

    Returns:
        {'accuracy': ..., 'precision': ..., 'recall': ...}
    """
    probs_np = probs.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    preds_np = (probs_np >= threshold).astype(int)

    acc = accuracy_score(labels_np, preds_np)

    # 处理全正/全负情况
    try:
        prec = precision_score(labels_np, preds_np, zero_division=0)
    except ValueError:
        prec = 0.0

    try:
        rec = recall_score(labels_np, preds_np, zero_division=0)
    except ValueError:
        rec = 0.0

    return {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
    }


def validate_and_compute_metrics(
    model,
    val_loader,
    device: torch.device,
) -> Dict[str, float]:
    """
    在验证集上完整评估，返回 AUPRC_norm 及相关指标。

    Args:
        model:      DualStreamSiameseNet
        val_loader: 验证集 DataLoader
        device:     torch device

    Returns:
        {'AUPRC': ..., 'pos_rate': ..., 'AUPRC_norm': ...}
    """
    model.eval()
    all_probs = []
    all_labels = []
    all_well_ids = []

    with torch.no_grad():
        for batch in val_loader:
            x, labels, domains = batch
            x = x.to(device)

            outputs = model(x)
            confidence = outputs[4]  # (B, 1) confidence ∈ (−1, 1)
            # 将 confidence 映射到 [0,1] 用于 AUPRC 计算
            score = (confidence.squeeze(-1) + 1.0) / 2.0

            all_probs.append(score.cpu().numpy().flatten())
            all_labels.append(labels.cpu().numpy())
            all_well_ids.append(domains.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    well_ids = np.concatenate(all_well_ids)

    return compute_auprc_norm(probs, labels, well_ids)
