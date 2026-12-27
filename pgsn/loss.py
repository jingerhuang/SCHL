"""
损失函数与半监督模块 — CombinedLoss + MC Dropout 伪标签

CombinedLoss 由四部分组成 (Log-Space 建模范式, R 软上限已关停):
    1. Smoothness Loss   — 真实井深度方向一阶差分 L2 (差值平方), 分别约束 f_pre/f_post
    2. Contrastive Loss   — 正负样本对 (R-1)² margin ranking (差值平方), 拉开差距并抑制 R<1
    3. Push Loss           — 正样本单向上推 (softplus(−log_R)), 负样本 SmoothL1(log_R, β=0.5) 锚定于 log_R=0
    4. Domain Loss        — 域对抗交叉熵 (可选), 迫使编码器学习域不变特征

Push Loss 在 log_R 空间计算: 正样本上推、负样本锚定于 0, 梯度对称且不受 R 的指数放大影响。

MC Dropout 伪标签:
    保持 dropout 开启进行多次前向传播, 每口井独立划分
    top mc_top_pct% 为正样本, bottom mc_bottom_pct% 为负样本, 中间标记为 -1。

使用方式:
    from loss import CombinedLoss, generate_pseudo_labels
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List


# ======================================================================
#  CombinedLoss — 五组件组合损失 (V3 风格)
# ======================================================================

class CombinedLoss(nn.Module):
    """
    五组件组合损失 (Log-Space 范式), 输出层线性 R 值。

    损失组成 (R 软上限已关停):
        L_smooth   : λ₁ · Σ_wells Σ_i ||Δf_i||²  (仅真实井, f_pre/f_post 差分平方)
        L_contrast : λ₂ · max(0, m + d_neg − d_pos), d=(R-1)²  (正负对 margin ranking)
        L_push     : λ₃ · [pos→scale·softplus(−log_R) + neg→SmoothL1(log_R,β=0.5)]
        L_domain   : λ₄ · CrossEntropy(domain_logits, domain_labels)  (域对抗, 可选)

    Push Loss 在 log_R 空间计算，梯度对称:
        正样本: softplus(−log_R),  ∂L/∂log_R = −scale/(1+R)  (单向推 R↑, 渐近收敛)
        负样本: SmoothL1(log_R, β=0.5),  锚定于 log_R=0 (即 R=1)
          在 log_R 空间直接约束, 避免链式法则 ∂R/∂log_R=R 导致的梯度不对称放大。

    半监督兼容:
        - Push/Contrast 仅作用于 labels ≥ 0 的样本
        - Smoothness 作用于所有真实井样本 (含伪标签)
        - R_reg 已关停
        - Domain 作用于所有样本 (无监督辅助任务)

    输入 (由 PhysicsGuidedSiameseNet 提供):
        log_f_post : (B, 1)  对数压后非均匀性系数
        log_f_pre  : (B, 1)  对数压前非均匀性系数
        log_R      : (B, 1)  log_R = log_f_post − log_f_pre
        R_value    : (B, 1)  R = exp(log_R)
        confidence : (B, 1)  g(R-1) ∈ (−1, 1)  (监控用, 损失不直接使用)
        labels     : (B,)    0 / 1 / −1 (−1=伪标签未激活)
        domain_logits: (B, num_domains) 或 None
        domain_labels: (B,) long tensor, 域 ID (≥0) 或 −1 (无效)

    元数据:
        batch_indices : (B,) long tensor, 样本在全局数据集中的索引
        source_names  : list[str] 长度 N_total, 全局数据集每个样本的井名
        is_simulation : list[bool] 长度 N_total, 全局数据集每个样本是否仿真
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
    #  1. 平滑损失 — 仅真实井, f_pre/f_post 深度方向一阶差分 L2 (差值平方)
    # ------------------------------------------------------------------
    def _smoothness_loss(self, log_f_post, log_f_pre, batch_indices,
                         source_names, is_simulation):
        """
        对每口真实井 (is_simulation=False), 按深度排序后计算
        f_pre 和 f_post 相邻样本的一阶差分平方, 分别累加后独立返回。

        Returns:
            (smooth_post_loss, smooth_pre_loss): 两个标量 tensor
        """
        if source_names is None or batch_indices is None:
            return (torch.tensor(0.0, device=log_f_post.device),
                    torch.tensor(0.0, device=log_f_post.device))

        idx_list = batch_indices.tolist() if isinstance(batch_indices, torch.Tensor) else batch_indices

        # 筛选真实井样本 (非仿真)
        sample_meta = []
        for i, gidx in enumerate(idx_list):
            if gidx < len(is_simulation) and not is_simulation[gidx]:
                well = source_names[gidx] if gidx < len(source_names) else None
                if well is not None:
                    sample_meta.append((i, gidx, well))

        if len(sample_meta) < 2:
            return (torch.tensor(0.0, device=log_f_post.device),
                    torch.tensor(0.0, device=log_f_post.device))

        # 按井分组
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
            # 按全局索引排序 (反映原始深度顺序)
            items_sorted = sorted(items, key=lambda x: x[1])
            local_indices = [it[0] for it in items_sorted]

            # 相邻深度一阶差分 — 差值平方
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
    #  2. 对比损失 — (R-1)² margin ranking (差值平方), 正负样本对
    # ------------------------------------------------------------------
    def _contrastive_loss(self, R_value, labels):
        """
        以 d = (R-1)² 为排序度量:
          正样本 d_pos 应显著大于负样本 d_neg。
          若 d_pos ≤ d_neg + margin, 施加惩罚。

        使用随机配对采样以保证 O(min(n_pos, n_neg)) 计算量。
        """
        active = labels >= 0
        pos_mask = active & (labels > 0.5)
        neg_mask = active & (labels < 0.5)

        n_pos = pos_mask.sum().item()
        n_neg = neg_mask.sum().item()

        if n_pos == 0 or n_neg == 0:
            return torch.tensor(0.0, device=R_value.device)

        d_all = ((R_value.squeeze(-1) - 1.0) ** 2)  # 差值平方
        d_pos = d_all[pos_mask]
        d_neg = d_all[neg_mask]

        # 随机配对: min(n_pos, n_neg) 对
        n_pairs = min(n_pos, n_neg)
        pos_perm = torch.randperm(n_pos, device=R_value.device)[:n_pairs]
        neg_perm = torch.randperm(n_neg, device=R_value.device)[:n_pairs]

        d_pos_sample = d_pos[pos_perm]
        d_neg_sample = d_neg[neg_perm]

        # margin ranking: d_pos 应 > d_neg + margin
        margin = self.contrastive_margin
        loss = F.relu(margin + d_neg_sample - d_pos_sample)
        return loss.mean()

    # ------------------------------------------------------------------
    #  3. 推动损失 — 正→单向上推 (log_R 空间), 负→锚定 log_R=0
    # ------------------------------------------------------------------
    def _push_loss(self, log_R, labels):
        """
        在 log_R 空间计算 Push Loss，正负样本梯度对称。

        正样本: 单向上推, L = push_pos_scale · softplus(−log_R)
          softplus(−log_R) = log(1 + exp(−log_R)) = log(1 + 1/R)
          梯度: ∂L/∂log_R = −push_pos_scale / (1+R)
            − R=1 → |grad| = push_pos_scale/2  (强力上推)
            − R→∞ → |grad| → 0               (自然收敛, 不设锚点)

        负样本: SmoothL1(log_R, β=0.5) 锚定于 log_R=0 (即 R=1)
          在 log_R 空间直接约束, 梯度不再被 R 指数放大:
            − |log_R| < 0.5  → L2 平滑行为
            − |log_R| ≥ 0.5  → L1 恒定梯度 (|∂L/∂log_R| ≤ 1)
          对比旧 R 空间: ∂SmoothL1(R-1)/∂log_R = ∂SmoothL1/∂R · R
          链式法则中 R 因子的消除使负样本梯度与正样本梯度处于同一量级。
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
    #  4. R 正则化 — softplus 软上限, 防止 R 过大
    # ------------------------------------------------------------------
    def _r_regularization(self, R_value):
        """
        L_reg = softplus(R − r_soft_cap) = log(1 + exp(R − cap))
        当 R ≪ cap 时梯度趋近于 0; R > cap 后梯度快速增长。
        """
        exceed = R_value - self.r_soft_cap
        loss = F.softplus(exceed)
        return loss.mean()

    # ------------------------------------------------------------------
    #  5. 域对抗损失 — 交叉熵, 迫使编码器学习域不变特征
    # ------------------------------------------------------------------
    def _domain_loss(self, domain_logits, domain_labels):
        """
        域分类交叉熵损失。GRL 已在 model 中完成梯度反转, 此处仅计算标准 CE。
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
    #  主 forward
    # ------------------------------------------------------------------
    def forward(self, log_f_post, log_f_pre, log_R, R_value, confidence, labels,
                batch_indices=None, source_names=None, is_simulation=None,
                domain_logits=None, domain_labels=None):
        """
        Returns:
            total_loss: scalar
            loss_dict: dict, 包含各项损失的标量值及监控统计量
        """
        device = log_f_post.device

        # ---- 1. 平滑损失 (仅真实井, 压后/压前分别加权, 差值平方) ----
        smooth_post_loss, smooth_pre_loss = self._smoothness_loss(
            log_f_post, log_f_pre, batch_indices, source_names, is_simulation)

        # ---- 2. 对比损失 ((R-1)² 差值平方 margin ranking) ----
        contr_loss = self._contrastive_loss(R_value, labels)

        # ---- 3. 推动损失 (正→上推, 负→log_R=0) ----
        push_loss = self._push_loss(log_R, labels)

        # ---- 4. R 正则化 (软上限) — 已关停 ----
        r_reg_loss = torch.tensor(0.0, device=device)

        # ---- 5. 域对抗损失 ----
        dom_loss = self._domain_loss(domain_logits, domain_labels)

        # ---------- 加权求和 ----------
        total = (self.lambda_smoothness_post * smooth_post_loss
                 + self.lambda_smoothness_pre * smooth_pre_loss
                 + self.lambda_contrastive * contr_loss
                 + self.lambda_push * push_loss
                 + self.lambda_domain * dom_loss)

        # ---------- 训练监控统计量 ----------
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
#  MC Dropout 伪标签生成
# ======================================================================

@torch.no_grad()
def generate_pseudo_labels(model, unlabeled_data_by_well: dict,
                           device: torch.device,
                           top_pct: float = 0.02,
                           bottom_pct: float = 0.25,
                           n_forward: int = 2,
                           batch_size: int = 256):
    """
    基于 MC Dropout 的无标签数据伪标签生成。

    流程:
        1. 保持 dropout 开启 (model.train()), BatchNorm 使用运行统计量
        2. 多次前向传播取平均 R 值
        3. 每口井独立:
           - top_pct%    → label = 1
           - bottom_pct% → label = 0
           - 中间        → label = -1 (不参与训练)

    Args:
        model: PhysicsGuidedSiameseNet 实例
        unlabeled_data_by_well: {
            well_name: {
                'data': (N, 16, 400) tensor,
                'indices': list[int]  # 在原始无标签数据集中的索引
            }
        }
        device: 计算设备
        top_pct: 正样本百分位 (默认 2%)
        bottom_pct: 负样本百分位 (默认 25%)
        n_forward: MC 前向次数 (默认 2)
        batch_size: 推理批大小

    Returns:
        pseudo_labels: (N_total,) tensor, 值为 0/1/-1
        avg_R_values:  (N_total,) tensor, 平均 R 值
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

        # --- 多次前向传播取平均 R ---
        R_sum = torch.zeros(N, device=device)
        for _ in range(n_forward):
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch = data[start:end]
                outputs = model(batch)
                R_val = outputs[3]  # R_value at index 3
                R_sum[start:end] += R_val.squeeze(-1)
        R_avg = R_sum / n_forward

        # --- 每口井独立划分 ---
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

    # 恢复模型原始状态
    if not was_training:
        model.eval()

    return all_labels, all_R
