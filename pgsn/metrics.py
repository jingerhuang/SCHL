"""
Evaluation metrics — per-well macro-averaged AUPRC and the normalized metric AUPRC_norm.

AUPRC_norm = (AUPRC − pos_rate) / (1 − pos_rate)
  Removes the inflation of AUPRC caused by positive/negative class imbalance, normalized to [0, 1].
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
    Compute AUPRC using per-well macro-averaging.

    Args:
        probs:    (N,) predicted probabilities in [0, 1]
        labels:   (N,) binary labels {0, 1}
        well_ids: (N,) well IDs

    Returns:
        AUPRC (macro-averaged)
    """
    unique_wells = np.unique(well_ids)
    auprc_list = []

    for w in unique_wells:
        mask = well_ids == w
        y_true = labels[mask]
        y_prob = probs[mask]

        # AUPRC cannot be computed for a single class; skip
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
    Compute the positive sample rate using per-well macro-averaging.

    Args:
        labels:   (N,) binary labels
        well_ids: (N,) well IDs

    Returns:
        Macro-averaged positive sample rate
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
    Compute normalized AUPRC and related metrics.

    AUPRC_norm = (AUPRC − pos_rate) / (1 − pos_rate)

    Meaning:
      - AUPRC_norm = 0: random level (AUPRC = pos_rate)
      - AUPRC_norm = 1: perfect classification (AUPRC = 1)
      - Negative value: worse than random

    Returns:
        {'AUPRC': ..., 'pos_rate': ..., 'AUPRC_norm': ...}
    """
    auprc = well_wise_auprc(probs, labels, well_ids)
    pos_rate = compute_pos_rate(labels, well_ids)

    # Prevent division by zero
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
    Classification metrics for a single batch.

    Args:
        probs:  (B,) predicted probabilities
        labels: (B,) binary labels
        threshold: binarization threshold

    Returns:
        {'accuracy': ..., 'precision': ..., 'recall': ...}
    """
    probs_np = probs.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    preds_np = (probs_np >= threshold).astype(int)

    acc = accuracy_score(labels_np, preds_np)

    # Handle all-positive/all-negative cases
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
    Run a full evaluation on the validation set and return AUPRC_norm and related metrics.

    Args:
        model:      DualStreamSiameseNet
        val_loader: validation set DataLoader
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
            # Map confidence to [0,1] for AUPRC computation
            score = (confidence.squeeze(-1) + 1.0) / 2.0

            all_probs.append(score.cpu().numpy().flatten())
            all_labels.append(labels.cpu().numpy())
            all_well_ids.append(domains.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    well_ids = np.concatenate(all_well_ids)

    return compute_auprc_norm(probs, labels, well_ids)
