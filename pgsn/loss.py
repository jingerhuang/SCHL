"""
Loss functions and semi-supervised modules — CombinedLoss + MC Dropout pseudo-labels

CombinedLoss consists of four parts (Log-Space modeling paradigm, R soft cap disabled):
    1. Smoothness Loss   — first-order difference L2 along depth for real wells (squared difference), constrains f_pre/f_post separately
    2. Contrastive Loss   — positive/negative pairs (R-1)² margin ranking (squared difference), separates the two and suppresses R<1
    3. Push Loss           — positive samples pushed up one-sidedly (softplus(−log_R)), negative samples SmoothL1(log_R, β=0.5) anchored at log_R=0
    4. Domain Loss        — domain-adversarial cross-entropy (optional), forces the encoder to learn domain-invariant features

Push Loss is computed in log_R space: positives pushed up, negatives anchored at 0, gradients are symmetric and not affected by the exponential amplification of R.

MC Dropout pseudo-labels:
    Keep dropout enabled and run multiple forward passes; partition each well independently:
    top mc_top_pct% as positive samples, bottom mc_bottom_pct% as negative samples, the middle is marked -1.

Usage:
    from loss import CombinedLoss, generate_pseudo_labels
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List


# ======================================================================
#  CombinedLoss — five-component composite loss (V3 style)
# ======================================================================

class CombinedLoss(nn.Module):
    """
    Five-component composite loss (Log-Space paradigm), output layer gives linear R values.

    Loss components (R soft cap disabled):
        L_smooth   : λ₁ · Σ_wells Σ_i ||Δf_i||²  (real wells only, squared differences of f_pre/f_post)
        L_contrast : λ₂ · max(0, m + d_neg − d_pos), d=(R-1)²  (positive/negative pair margin ranking)
        L_push     : λ₃ · [pos→scale·softplus(−log_R) + neg→SmoothL1(log_R,β=0.5)]
        L_domain   : λ₄ · CrossEntropy(domain_logits, domain_labels)  (domain adversarial, optional)

    Push Loss is computed in log_R space with symmetric gradients:
        Positive samples: softplus(−log_R),  ∂L/∂log_R = −scale/(1+R)  (pushes R↑ one-sidedly, asymptotic convergence)
        Negative samples: SmoothL1(log_R, β=0.5),  anchored at log_R=0 (i.e. R=1)
          Constrained directly in log_R space, avoiding the asymmetric gradient amplification caused by the chain-rule factor ∂R/∂log_R=R.

    Semi-supervised compatibility:
        - Push/Contrast act only on samples with labels ≥ 0
        - Smoothness acts on all real-well samples (including pseudo-labels)
        - R_reg disabled
        - Domain acts on all samples (unsupervised auxiliary task)

    Inputs (provided by PhysicsGuidedSiameseNet):
        log_f_post : (B, 1)  log post-fracture heterogeneity coefficient
        log_f_pre  : (B, 1)  log pre-fracture heterogeneity coefficient
        log_R      : (B, 1)  log_R = log_f_post − log_f_pre
        R_value    : (B, 1)  R = exp(log_R)
        confidence : (B, 1)  g(R-1) ∈ (−1, 1)  (for monitoring only, not used directly by the loss)
        labels     : (B,)    0 / 1 / −1 (−1 = pseudo-label inactive)
        domain_logits: (B, num_domains) or None
        domain_labels: (B,) long tensor, domain ID (≥0) or −1 (invalid)

    Metadata:
        batch_indices : (B,) long tensor, index of each sample in the global dataset
        source_names  : list[str] of length N_total, well name of each sample in the global dataset
        is_simulation : list[bool] of length N_total, whether each sample in the global dataset is simulated
    """

    def __init__(self,
                 lambda_smoothness_pre: float = 0.10,
                 lambda_smoothness_post: float = 0.05,
                 lambda_contrastive: float = 0.3,
                 lambda_push: float = 0.12,
                 lambda_r_reg: float = 0.05,
                 lambda_domain: float = 0.1,
                 push_pos_scale: float = 5.0,
                 contrastive_margin: float = 0.15,
                 r_soft_cap: float = 5.0):
        super().__init__()
        self.lambda_smoothness_pre = lambda_smoothness_pre
        self.lambda_smoothness_post = lambda_smoothness_post
        self.lambda_contrastive = lambda_contrastive
        self.lambda_push = lambda_push
        self.lambda_r_reg = lambda_r_reg
        self.lambda_domain = lambda_domain
        self.push_pos_scale = push_pos_scale
        self.contrastive_margin = contrastive_margin
        self.r_soft_cap = r_soft_cap
        self.domain_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

    # ------------------------------------------------------------------
    #  1. Smoothness loss — real wells only, first-order difference L2 along depth for f_pre/f_post (squared difference)
    # ------------------------------------------------------------------
    def _smoothness_loss(self, log_f_post, log_f_pre, batch_indices,
                         source_names, is_simulation):
        """
        For each real well (is_simulation=False), sort by depth and compute
        the squared first-order differences of adjacent f_pre and f_post samples, accumulate separately and return independently.

        Returns:
            (smooth_post_loss, smooth_pre_loss): two scalar tensors
        """
        if source_names is None or batch_indices is None:
            return (torch.tensor(0.0, device=log_f_post.device),
                    torch.tensor(0.0, device=log_f_post.device))

        idx_list = batch_indices.tolist() if isinstance(batch_indices, torch.Tensor) else batch_indices

        # Select real-well samples (non-simulation)
        sample_meta = []
        for i, gidx in enumerate(idx_list):
            if gidx < len(is_simulation) and not is_simulation[gidx]:
                well = source_names[gidx] if gidx < len(source_names) else None
                if well is not None:
                    sample_meta.append((i, gidx, well))

        if len(sample_meta) < 2:
            return (torch.tensor(0.0, device=log_f_post.device),
                    torch.tensor(0.0, device=log_f_post.device))

        # Group by well
        well_groups = {}
        for local_i, gidx, well in sample_meta:
            well_groups.setdefault(well, []).append((local_i, gidx))

        f_post = torch.exp(log_f_post)
        f_pre = torch.exp(log_f_pre)

        total_smooth_post = torch.tensor(0.0, device=log_f_post.device)
        total_smooth_pre = torch.tensor(0.0, device=log_f_post.device)
        n_pairs = 0

        for well, items in well_groups.items():
            if len(items) < 2:
                continue
            # Sort by global index (reflects the original depth order)
            items_sorted = sorted(items, key=lambda x: x[1])
            local_indices = [it[0] for it in items_sorted]

            # First-order differences between adjacent depths — squared difference
            for k in range(len(local_indices) - 1):
                i_curr = local_indices[k]
                i_next = local_indices[k + 1]
                diff_post = f_post[i_curr] - f_post[i_next]
                diff_pre = f_pre[i_curr] - f_pre[i_next]
                total_smooth_post = total_smooth_post + (diff_post ** 2).sum()
                total_smooth_pre = total_smooth_pre + (diff_pre ** 2).sum()
                n_pairs += 1

        if n_pairs == 0:
            return (torch.tensor(0.0, device=log_f_post.device),
                    torch.tensor(0.0, device=log_f_post.device))

        return total_smooth_post / n_pairs, total_smooth_pre / n_pairs

    # ------------------------------------------------------------------
    #  2. Contrastive loss — (R-1)² margin ranking (squared difference), positive/negative pairs
    # ------------------------------------------------------------------
    def _contrastive_loss(self, R_value, labels):
        """
        Using d = (R-1)² as the ranking metric:
          positive d_pos should be significantly larger than negative d_neg.
          If d_pos ≤ d_neg + margin, apply a penalty.

        Random pair sampling keeps the computation O(min(n_pos, n_neg)).
        """
        active = labels >= 0
        pos_mask = active & (labels > 0.5)
        neg_mask = active & (labels < 0.5)

        n_pos = pos_mask.sum().item()
        n_neg = neg_mask.sum().item()

        if n_pos == 0 or n_neg == 0:
            return torch.tensor(0.0, device=R_value.device)

        d_all = ((R_value.squeeze(-1) - 1.0) ** 2)  # squared difference
        d_pos = d_all[pos_mask]
        d_neg = d_all[neg_mask]

        # Random pairing: min(n_pos, n_neg) pairs
        n_pairs = min(n_pos, n_neg)
        pos_perm = torch.randperm(n_pos, device=R_value.device)[:n_pairs]
        neg_perm = torch.randperm(n_neg, device=R_value.device)[:n_pairs]

        d_pos_sample = d_pos[pos_perm]
        d_neg_sample = d_neg[neg_perm]

        # margin ranking: d_pos should be > d_neg + margin
        margin = self.contrastive_margin
        loss = F.relu(margin + d_neg_sample - d_pos_sample)
        return loss.mean()

    # ------------------------------------------------------------------
    #  3. Push loss — positive → one-sided push up (log_R space), negative → anchored at log_R=0
    # ------------------------------------------------------------------
    def _push_loss(self, log_R, labels):
        """
        Compute Push Loss in log_R space; gradients are symmetric for positive and negative samples.

        Positive samples: one-sided push up, L = push_pos_scale · softplus(−log_R)
          softplus(−log_R) = log(1 + exp(−log_R)) = log(1 + 1/R)
          gradient: ∂L/∂log_R = −push_pos_scale / (1+R)
            − R=1 → |grad| = push_pos_scale/2  (strong push up)
            − R→∞ → |grad| → 0               (natural convergence, no anchor)

        Negative samples: SmoothL1(log_R, β=0.5) anchored at log_R=0 (i.e. R=1)
          Constrained directly in log_R space; the gradient is no longer exponentially amplified by R:
            − |log_R| < 0.5  → L2 smooth behavior
            − |log_R| ≥ 0.5  → L1 constant gradient (|∂L/∂log_R| ≤ 1)
          Compared with the old R space: ∂SmoothL1(R-1)/∂log_R = ∂SmoothL1/∂R · R
          Eliminating the R factor in the chain rule brings negative-sample gradients to the same order of magnitude as positive-sample gradients.
        """
        active = labels >= 0
        pos_mask = active & (labels > 0.5)
        neg_mask = active & (labels < 0.5)

        push_pos = torch.tensor(0.0, device=log_R.device)
        push_neg = torch.tensor(0.0, device=log_R.device)

        if pos_mask.sum() > 0:
            log_R_pos = log_R[pos_mask]
            push_pos = (self.push_pos_scale * F.softplus(-log_R_pos)).mean()

        if neg_mask.sum() > 0:
            log_R_neg = log_R[neg_mask]
            zeros = torch.zeros_like(log_R_neg)
            push_neg = F.smooth_l1_loss(log_R_neg, zeros, beta=0.5)

        return push_pos + push_neg

    # ------------------------------------------------------------------
    #  4. R regularization — softplus soft cap, prevents R from growing too large
    # ------------------------------------------------------------------
    def _r_regularization(self, R_value):
        """
        L_reg = softplus(R − r_soft_cap) = log(1 + exp(R − cap))
        When R ≪ cap the gradient approaches 0; after R > cap the gradient grows quickly.
        """
        exceed = R_value - self.r_soft_cap
        loss = F.softplus(exceed)
        return loss.mean()

    # ------------------------------------------------------------------
    #  5. Domain-adversarial loss — cross-entropy, forces the encoder to learn domain-invariant features
    # ------------------------------------------------------------------
    def _domain_loss(self, domain_logits, domain_labels):
        """
        Domain-classification cross-entropy loss. GRL already reverses gradients in the model; only standard CE is computed here.
        """
        if domain_logits is None or domain_labels is None:
            return torch.tensor(0.0, device=(
                domain_logits.device if domain_logits is not None
                else domain_labels.device if domain_labels is not None
                else torch.device('cpu')
            ))
        if self.lambda_domain <= 0:
            return torch.tensor(0.0, device=domain_logits.device)
        return self.domain_loss_fn(domain_logits, domain_labels)

    # ------------------------------------------------------------------
    #  Main forward
    # ------------------------------------------------------------------
    def forward(self, log_f_post, log_f_pre, log_R, R_value, confidence, labels,
                batch_indices=None, source_names=None, is_simulation=None,
                domain_logits=None, domain_labels=None):
        """
        Returns:
            total_loss: scalar
            loss_dict: dict with scalar values for each loss term and monitoring statistics
        """
        device = log_f_post.device

        # ---- 1. Smoothness loss (real wells only, weighted separately for post/pre, squared difference) ----
        smooth_post_loss, smooth_pre_loss = self._smoothness_loss(
            log_f_post, log_f_pre, batch_indices, source_names, is_simulation)

        # ---- 2. Contrastive loss ((R-1)² squared-difference margin ranking) ----
        contr_loss = self._contrastive_loss(R_value, labels)

        # ---- 3. Push loss (positive → push up, negative → log_R=0) ----
        push_loss = self._push_loss(log_R, labels)

        # ---- 4. R regularization (soft cap) — disabled ----
        r_reg_loss = torch.tensor(0.0, device=device)

        # ---- 5. Domain-adversarial loss ----
        dom_loss = self._domain_loss(domain_logits, domain_labels)

        # ---------- Weighted sum ----------
        total = (self.lambda_smoothness_post * smooth_post_loss
                 + self.lambda_smoothness_pre * smooth_pre_loss
                 + self.lambda_contrastive * contr_loss
                 + self.lambda_push * push_loss
                 + self.lambda_domain * dom_loss)

        # ---------- Training monitoring statistics ----------
        f_post = torch.exp(log_f_post)
        f_pre = torch.exp(log_f_pre)
        f_post_mean = f_post.detach().mean().item()
        f_pre_mean = f_pre.detach().mean().item()
        R_mean = R_value.detach().mean().item()

        active = labels >= 0
        pos_mask = active & (labels > 0.5)
        neg_mask = active & (labels < 0.5)
        R_pos_mean = R_value[pos_mask].detach().mean().item() if pos_mask.sum() > 0 else 0.0
        R_neg_mean = R_value[neg_mask].detach().mean().item() if neg_mask.sum() > 0 else 0.0

        return total, {
            'smoothness': (smooth_post_loss + smooth_pre_loss).item(),
            'contrastive': contr_loss.item(),
            'push': push_loss.item(),
            'r_reg': r_reg_loss.item(),
            'domain': dom_loss.item(),
            'total': total.item(),
            'f_post_mean': f_post_mean,
            'f_pre_mean': f_pre_mean,
            'R_mean': R_mean,
            'R_pos_mean': R_pos_mean,
            'R_neg_mean': R_neg_mean,
        }


# ======================================================================
#  MC Dropout pseudo-label generation
# ======================================================================

@torch.no_grad()
def generate_pseudo_labels(model, unlabeled_data_by_well: dict,
                           device: torch.device,
                           top_pct: float = 0.02,
                           bottom_pct: float = 0.25,
                           n_forward: int = 2,
                           batch_size: int = 256):
    """
    MC Dropout-based pseudo-label generation for unlabeled data.

    Procedure:
        1. Keep dropout enabled (model.train()); BatchNorm uses running statistics
        2. Run multiple forward passes and average the R values
        3. Per well independently:
           - top_pct%    → label = 1
           - bottom_pct% → label = 0
           - middle      → label = -1 (not used for training)

    Args:
        model: PhysicsGuidedSiameseNet instance
        unlabeled_data_by_well: {
            well_name: {
                'data': (N, 16, 400) tensor,
                'indices': list[int]  # indices in the original unlabeled dataset
            }
        }
        device: computation device
        top_pct: positive-sample percentile (default 2%)
        bottom_pct: negative-sample percentile (default 25%)
        n_forward: number of MC forward passes (default 2)
        batch_size: inference batch size

    Returns:
        pseudo_labels: (N_total,) tensor, values 0/1/-1
        avg_R_values:  (N_total,) tensor, average R values
    """
    was_training = model.training
    model.train()  # dropout ON for MC sampling

    total_n = sum(v['data'].shape[0] for v in unlabeled_data_by_well.values())
    all_R = torch.zeros(total_n, device=device)
    all_labels = torch.full((total_n,), -1, dtype=torch.float32, device=device)

    offset = 0
    for well_name, well_info in unlabeled_data_by_well.items():
        data = well_info['data'].to(device)
        N = data.shape[0]

        # --- Average R over multiple forward passes ---
        R_sum = torch.zeros(N, device=device)
        for _ in range(n_forward):
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch = data[start:end]
                outputs = model(batch)
                R_val = outputs[3]  # R_value at index 3
                R_sum[start:end] += R_val.squeeze(-1)
        R_avg = R_sum / n_forward

        # --- Partition each well independently ---
        if N >= 2:
            top_threshold = torch.quantile(R_avg, 1.0 - top_pct)
            bottom_threshold = torch.quantile(R_avg, bottom_pct)

            labels = torch.full((N,), -1, dtype=torch.float32, device=device)
            labels[R_avg >= top_threshold] = 1.0
            labels[R_avg <= bottom_threshold] = 0.0
        else:
            labels = torch.full((N,), -1, dtype=torch.float32, device=device)

        all_R[offset:offset + N] = R_avg
        all_labels[offset:offset + N] = labels
        offset += N

    # Restore the model's original state
    if not was_training:
        model.eval()

    return all_labels, all_R
