import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GradientReversalFunction(torch.autograd.Function):
    """梯度反转层: 前向恒等, 反向乘 −λ。用于域对抗训练。"""
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 反向传播: 梯度取反并乘以 λ
        return grad_output.neg() * ctx.lambda_, None


def grad_reverse(x, lambda_=1.0):
    """便捷函数: 对输入 x 应用梯度反转。"""
    return GradientReversalFunction.apply(x, lambda_)

class DomainClassifier(nn.Module):
    """轻量域分类器: 两层MLP+GRL, 判断样本来自哪个数据源。"""
    def __init__(self, input_dim, num_domains, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, x, grl_lambda=1.0):
        """x: (B, input_dim) → (B, num_domains)。"""
        x = grad_reverse(x, grl_lambda)
        return self.net(x)

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() / rms * self.weight).type_as(x)


class HybridEncoderBlock(nn.Module):
    """混合编码块: 空洞Conv + MHA + SwiGLU FFN, 含LayerScale。输入/输出: (B, L, dim)。"""
    def __init__(self, dim, num_heads=4, drop_path=0.1, mlp_ratio=4.0):
        super().__init__()

        # ---- CNN 分支 (Depthwise Dilated Conv) ----
        self.local_cnn = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=7, padding=6, dilation=2, groups=dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

        # ---- Attention 分支 ----
        self.norm1 = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True,
        )
        self.ls_cnn = nn.Parameter(torch.ones(dim) * 0.1)
        self.ls_attn = nn.Parameter(torch.ones(dim) * 0.1)

        # ---- SwiGLU FFN 分支 ----
        self.norm2 = RMSNorm(dim)
        mlp_hidden = int(mlp_ratio * dim * 2.0 / 3.0)
        self.w1 = nn.Linear(dim, mlp_hidden, bias=False)
        self.w2 = nn.Linear(mlp_hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, mlp_hidden, bias=False)
        self.ls_ffn = nn.Parameter(torch.ones(dim) * 0.1)

        # ---- DropPath ----
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        # 1) CNN 分支
        cnn_out = x.transpose(1, 2)
        cnn_out = self.local_cnn(cnn_out).transpose(1, 2)
        x = x + self.drop_path(cnn_out * self.ls_cnn)

        # 2) Attention 分支
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.drop_path(attn_out * self.ls_attn)

        # 3) SwiGLU FFN 分支
        x_norm2 = self.norm2(x)
        ffn_out = self.w2(F.silu(self.w1(x_norm2)) * self.w3(x_norm2))
        x = x + self.drop_path(ffn_out * self.ls_ffn)

        return x


class AdaptiveFusionPool(nn.Module):
    """自适应融合池化：Avg+Max 拼接投影，序列 (B, L, dim) -> (B, dim)。"""
    def __init__(self, dim):
        super().__init__()
        self.pool_proj = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x):
        x_t = x.transpose(1, 2)
        x_avg = F.adaptive_avg_pool1d(x_t, 1).squeeze(-1)
        x_max = F.adaptive_max_pool1d(x_t, 1).squeeze(-1)
        return self.pool_proj(torch.cat([x_avg, x_max], dim=-1))


class ChannelGate(nn.Module):
    """
    通道级自适应门控(SE-like)：dim → dim//reduction → dim → Sigmoid，
    自动学习压裂敏感通道并重标定特征 (B, dim)。
    """
    def __init__(self, dim, reduction=4):
        super().__init__()
        hidden = max(4, dim // reduction)
        self.gate = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, dim)
        return x * self.gate(x)


class LightweightPhysicsExtractor(nn.Module):
    """8ch原始波形→56ch物理特征(raw/RMS/Hilbert包络/瞬时频率等)。"""
    def __init__(self, dt=0.000036, signal_length=400):
        super().__init__()
        self.dt = dt
        self.size = 56
        self.signal_length = signal_length
        # RMS 平滑卷积核 (21点滑动窗口)
        rms_kernel = torch.ones(1, 1, 21) / 21
        self.register_buffer('rms_kernel', rms_kernel)
        # 预计算 Hilbert 滤波器 (避免每轮 forward 重建)
        h = torch.zeros(signal_length)
        h[0] = 1.0
        if signal_length % 2 == 0:
            h[1:signal_length // 2] = 2.0
            h[signal_length // 2] = 1.0
        else:
            h[1:(signal_length + 1) // 2] = 2.0
        self.register_buffer('hilbert_filter', h)

    def _compute_hilbert_features(self, x):
        """Hilbert 变换 + 瞬时属性提取 — 一次 FFT 共享"""
        N = x.shape[-1]

        Xf = torch.fft.fft(x, dim=-1)
        # 优先使用预计算 buffer，若输入长度变化则动态构建
        if N == self.signal_length:
            h = self.hilbert_filter
        else:
            h = torch.zeros(N, device=x.device)
            h[0] = 1.0
            if N % 2 == 0:
                h[1:N // 2] = 2.0
                h[N // 2] = 1.0
            else:
                h[1:(N + 1) // 2] = 2.0
        h = h.view(*([1] * (x.dim() - 1)), N).to(Xf.dtype)
        analytic = torch.fft.ifft(Xf * h, dim=-1)

        envelope = torch.abs(analytic)

        log_env = torch.log(envelope + 1e-8)
        env_slope = torch.gradient(log_env, dim=-1)[0] / self.dt

        real, imag = analytic.real, analytic.imag
        d_real = torch.gradient(real, dim=-1)[0]
        d_imag = torch.gradient(imag, dim=-1)[0]
        mag_sq = real ** 2 + imag ** 2 + 1e-8
        inst_freq = (real * d_imag - imag * d_real) / (mag_sq * 2.0 * torch.pi * self.dt)

        return envelope, env_slope, inst_freq, log_env

    def forward(self, x):
        """
        Args:
            x: (B, 8, 400) 原始 8 通道声波测井数据
        Returns:
            phys_features: (B, 56, 400)
        """
        B, C, L = x.shape

        # 1. 原始信号 (8ch)
        features = [x]

        # 2. 滑动RMS (8ch)
        rms = torch.sqrt(F.conv1d(
            x ** 2,
            self.rms_kernel.expand(C, -1, -1),
            padding=10, groups=C,
        ) + 1e-8)
        features.append(rms)

        # 3-5. Hilbert 特征 (24ch)
        envelope, env_slope, inst_freq, log_env = self._compute_hilbert_features(x)
        features.append(envelope)
        features.append(env_slope)
        features.append(inst_freq)

        # 6-7. 包络非线性变换 (16ch) — 复用 log_env，避免重复 torch.log
        features.append(log_env)
        features.append(envelope.square())

        return torch.cat(features, dim=1)

class SharedEncoder(nn.Module):
    """单塔共享编码器: 全局 Stem → N×HybridEncoderBlock → Pool → Gate → ScalarHead。
    输入 (B,8,400), 输出 (B,1) log_f。"""
    def __init__(self, encoder_dim=48, num_heads=4,
                 dropout_rate=0.1, dt=0.000036, channel_reduction=4, scalar_intermediate=32,
                 num_blocks=4, signal_length=400):
        super().__init__()
        # 物理特征提取
        self.extractor = LightweightPhysicsExtractor(dt=dt)
        in_channels = self.extractor.size
        # Stem 降维
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, encoder_dim, kernel_size=1),
            nn.BatchNorm1d(encoder_dim),
            nn.GELU(),
        )

        # 可学习位置编码 — 每个时间步独立的位置向量
        self.position_embedding = nn.Parameter(
            torch.randn(1, encoder_dim, signal_length) * 0.02,
        )

        # Hybrid 编码器堆叠 (多层加深，层次化特征学习)
        # drop_path 按层深递增: 浅层保留更多信息, 深层施加更强随机深度正则
        self.encoder_blocks = nn.ModuleList([
            HybridEncoderBlock(
                encoder_dim, num_heads=num_heads,
                drop_path=0.1 * (i / max(1, num_blocks - 1)) if num_blocks > 1 else 0.1,
            )
            for i in range(num_blocks)
        ])

        # 自适应池化
        self.pool = AdaptiveFusionPool(dim=encoder_dim)

        # 通道门控
        self.channel_gate = ChannelGate(encoder_dim, reduction=channel_reduction)

        # 压裂系数预测头 — log-space 输出, 无激活函数
        #   输出 log_f ∈ (−∞, +∞), 通过 f = exp(log_f) 保证 f > 0
        self.scalar_head = nn.Sequential(
            nn.Linear(encoder_dim, scalar_intermediate),
            nn.BatchNorm1d(scalar_intermediate),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(scalar_intermediate, 1),
        )

    def forward(self, x, return_features=False):
        """x: (B,8,400) → (B,1) log_f。return_features=True 时额外返回 pooled_feat。"""
        x = self.extractor(x)
        x = self.stem(x)                              # (B, encoder_dim, 400)
        x = x + self.position_embedding               # (B, encoder_dim, 400)
        x = x.transpose(1, 2)                         # (B, 400, encoder_dim)
        for block in self.encoder_blocks:             # N×HybridEncoderBlock
            x = block(x)
        x = self.pool(x)                              # (B, encoder_dim)
        pooled_feat = self.channel_gate(x)             # (B, encoder_dim)
        scalar = self.scalar_head(pooled_feat)         # (B, 1)
        if return_features:
            return scalar, pooled_feat
        return scalar


class PhysicsGuidedSiameseNet(nn.Module):
    """
    物理引导单塔孪生网络 — 单井段特征提取 (Log-Space 范式)。

    核心设计:
      - 实时物理特征提取: 从原始 8ch 实时计算 56ch 物理特征
        → 将压裂引起的衰减/频散/波速变化显式化为特征通道
      - 单塔共享编码器: 同一 SharedEncoder 分别编码 pre/post
        → 保证特征空间一致性，直接可比的跨条件表征
      - Log-Space 输出: log_f ∈ (−∞, +∞), 无激活函数限制
        → 梯度对称: ∂log_R/∂log_f_post = +1, ∂log_R/∂log_f_pre = −1
        → f = exp(log_f) 天然保证 f > 0, 无饱和风险
      - Confidence 映射: g(R-1) = (R-1)/√((R-1)²+b²), R = exp(log_R)
        → R=1 (无变化) → 0,  R>>1 (显著变化) → +1
      - 通道门控: 编码器输出后自动学习压裂敏感通道
      - 域对抗训练 (可选): GRL + 域分类器, 迫使编码器学习域不变特征

    Args:
        dropout_rate:       分类头 Dropout 比率 (默认 0.55)
        encoder_dim:        编码器输出维度 (默认 48)
        num_heads:          注意力头数 (默认 4, 必须整除 encoder_dim)
        channel_reduction:  通道门控降维比 (默认 4)
        dt:                 采样间隔 (默认 36μs)
        scalar_intermediate: 标量头中间维度 (默认 32)
        num_domains:        域数量 (0 或 ≤1 时禁用域对抗训练)
        domain_classifier_hidden: 域分类器隐藏层维度 (默认 64)
        use_domain_adversarial:   是否启用域对抗训练
    """
    def __init__(self, encoder_dim=48, num_heads=4,
                 dropout_rate=0.55, dt=0.000036, channel_reduction=4,
                 scalar_intermediate=32,
                 num_domains=0, domain_classifier_hidden=64,
                 use_domain_adversarial=True, num_encoder_blocks=4):
        super().__init__()

        # ---- 物理特征提取器 (pre/post 共用) ----
        self.sharedEncoder = SharedEncoder(encoder_dim=encoder_dim, num_heads=num_heads,
                                          dropout_rate=dropout_rate, dt=dt,
                                          channel_reduction=channel_reduction,
                                          scalar_intermediate=scalar_intermediate,
                                          num_blocks=num_encoder_blocks)

        # ---- 域对抗训练模块 ----
        # 共享单一域分类器：pre/post 特征通过同一分类器实例。
        # 语义：给定一个特征向量，判断其来自哪个数据域（不区分 pre/post）。
        # pre 和 post 的域标签相同（同一口井），优化自然会抑制分类器
        # 对 pre↔post 差异的依赖，避免 GRL 污染主任务的压裂信号。
        self.use_domain_adversarial = use_domain_adversarial and num_domains > 1
        if self.use_domain_adversarial:
            self.domain_classifier = DomainClassifier(
                input_dim=encoder_dim,
                num_domains=num_domains,
                hidden_dim=domain_classifier_hidden,
            )
        else:
            self.domain_classifier = None

    def forward(self, x, grl_lambda=1.0):
        """
        Log-space 建模范式 — 梯度对称, 无饱和风险。

        Args:
            x: (B, 16, 400) — concat[pre(8ch raw), post(8ch raw)]
            grl_lambda: GRL 梯度反转强度 (仅域对抗训练时使用)

        Returns:
            log_f_post:  (B, 1) 压后对数非均匀性系数, log_f ∈ (−∞, +∞)
            log_f_pre:   (B, 1) 压前对数非均匀性系数, log_f ∈ (−∞, +∞)
            log_R:       (B, 1) log_R = log_f_post − log_f_pre
                                物理量纲: 压裂引入的额外散射体密度差
                                ∂log_R/∂log_f_post = +1, ∂log_R/∂log_f_pre = −1 (梯度对称)
            R_value:     (B, 1) R = exp(log_R), f_post/f_pre ∈ (0, +∞)
            confidence:  (B, 1) g(R-1) ∈ (−1,1), g(t)=t/√(t²+b²)
                        R=1 → 0 (无变化基线)
                        R>>1 → +1 (显著压裂信号)
                        R<1 → −1 (噪声误判为反向特征, 需损失函数约束)
            domain_logits: (B, num_domains) 或 None (域分类 logits, 未启用时为 None)
        """
        # 拆分 pre/post 原始数据
        pre_raw = x[:, :8, :]                            # (B, 8, 400)
        post_raw = x[:, 8:, :]                           # (B, 8, 400)

        pre_raw_abs_max = torch.abs(pre_raw).max(dim=1, keepdim=True)[0]
        post_raw_abs_max = torch.abs(post_raw).max(dim=1, keepdim=True)[0]

        pre_raw = pre_raw / (pre_raw_abs_max + 1e-8)
        post_raw = post_raw / (post_raw_abs_max + 1e-8)

        # ---- 编码器前向 (提取池化特征供域分类器使用) ----
        if self.use_domain_adversarial:
            log_f_post, feat_post = self.sharedEncoder(post_raw, return_features=True)
            log_f_pre, feat_pre = self.sharedEncoder(pre_raw, return_features=True)
            # 共享域分类器：pre 和 post 通过同一实例，各自独立前向
            # 域标签相同 → 分类器学会忽略 pre↔post 差异，只关注域特征
            domain_logits_pre = self.domain_classifier(feat_pre, grl_lambda=grl_lambda)
            domain_logits_post = self.domain_classifier(feat_post, grl_lambda=grl_lambda)
            domain_logits = (domain_logits_pre + domain_logits_post) / 2.0
        else:
            log_f_post = self.sharedEncoder(post_raw)               # (B, 1) ∈ (−∞, +∞)
            log_f_pre  = self.sharedEncoder(pre_raw)                # (B, 1) ∈ (−∞, +∞)
            domain_logits = None

        log_R = log_f_post - log_f_pre                    # (B, 1) 梯度对称: ±1
        R_value = torch.exp(log_R)                        # (B, 1) R = f_post / f_pre
        confidence = self._calculate_confidence(R_value)

        return log_f_post, log_f_pre, log_R, R_value, confidence, domain_logits

    def _calculate_confidence(self, R_value):
        """g(t) = t / √(t² + b²), t = R-1, 值域(-1,1)。
        R=1→0 (无变化基线), R>>1→+1 (显著压裂), R<1→−1 (噪声)。"""
        eps = 1e-8
        b = 1.0
        t = R_value - 1.0
        denom = torch.sqrt(t ** 2 + b ** 2 + eps)
        return t / denom


if __name__ == "__main__":
    model = PhysicsGuidedSiameseNet(use_domain_adversarial=False)
    input_tensor = torch.randn(2, 16, 400)
    output = model(input_tensor)
    print(f"log_f_post shape: {output[0].shape}")
    print(f"log_f_pre shape: {output[1].shape}")
    print(f"log_R shape: {output[2].shape}")
    print(f"R_value shape: {output[3].shape}")
    print(f"confidence shape: {output[4].shape}")
    print(f"domain_logits: {output[5]}")