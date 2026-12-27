import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GradientReversalFunction(torch.autograd.Function):
    """Gradient reversal layer: identity in the forward pass, multiplied by −λ in the backward pass. Used for domain-adversarial training."""
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Backward pass: negate the gradient and multiply by λ
        return grad_output.neg() * ctx.lambda_, None


def grad_reverse(x, lambda_=1.0):
    """Convenience function: apply gradient reversal to input x."""
    return GradientReversalFunction.apply(x, lambda_)

class DomainClassifier(nn.Module):
    """Lightweight domain classifier: two-layer MLP + GRL, predicts which data source a sample comes from."""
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
        """x: (B, input_dim) → (B, num_domains)."""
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
    """Hybrid encoder block: dilated Conv + MHA + SwiGLU FFN, with LayerScale. Input/output: (B, L, dim)."""
    def __init__(self, dim, num_heads=4, drop_path=0.1, mlp_ratio=4.0):
        super().__init__()

        # ---- CNN branch (Depthwise Dilated Conv) ----
        self.local_cnn = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=7, padding=6, dilation=2, groups=dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

        # ---- Attention branch ----
        self.norm1 = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True,
        )
        self.ls_cnn = nn.Parameter(torch.ones(dim) * 0.1)
        self.ls_attn = nn.Parameter(torch.ones(dim) * 0.1)

        # ---- SwiGLU FFN branch ----
        self.norm2 = RMSNorm(dim)
        mlp_hidden = int(mlp_ratio * dim * 2.0 / 3.0)
        self.w1 = nn.Linear(dim, mlp_hidden, bias=False)
        self.w2 = nn.Linear(mlp_hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, mlp_hidden, bias=False)
        self.ls_ffn = nn.Parameter(torch.ones(dim) * 0.1)

        # ---- DropPath ----
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        # 1) CNN branch
        cnn_out = x.transpose(1, 2)
        cnn_out = self.local_cnn(cnn_out).transpose(1, 2)
        x = x + self.drop_path(cnn_out * self.ls_cnn)

        # 2) Attention branch
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.drop_path(attn_out * self.ls_attn)

        # 3) SwiGLU FFN branch
        x_norm2 = self.norm2(x)
        ffn_out = self.w2(F.silu(self.w1(x_norm2)) * self.w3(x_norm2))
        x = x + self.drop_path(ffn_out * self.ls_ffn)

        return x


class AdaptiveFusionPool(nn.Module):
    """Adaptive fusion pooling: concatenate Avg+Max and project; sequence (B, L, dim) -> (B, dim)."""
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
    Channel-wise adaptive gating (SE-like): dim → dim//reduction → dim → Sigmoid,
    automatically learns fracture-sensitive channels and recalibrates features (B, dim).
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
    """8ch raw waveform → 56ch physical features (raw/RMS/Hilbert envelope/instantaneous frequency, etc.)."""
    def __init__(self, dt=0.000036, signal_length=400):
        super().__init__()
        self.dt = dt
        self.size = 56
        self.signal_length = signal_length
        # RMS smoothing convolution kernel (21-point sliding window)
        rms_kernel = torch.ones(1, 1, 21) / 21
        self.register_buffer('rms_kernel', rms_kernel)
        # Precompute Hilbert filter (avoid rebuilding on every forward pass)
        h = torch.zeros(signal_length)
        h[0] = 1.0
        if signal_length % 2 == 0:
            h[1:signal_length // 2] = 2.0
            h[signal_length // 2] = 1.0
        else:
            h[1:(signal_length + 1) // 2] = 2.0
        self.register_buffer('hilbert_filter', h)

    def _compute_hilbert_features(self, x):
        """Hilbert transform + instantaneous attribute extraction — share a single FFT"""
        N = x.shape[-1]

        Xf = torch.fft.fft(x, dim=-1)
        # Prefer the precomputed buffer; build dynamically if the input length changes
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
            x: (B, 8, 400) raw 8-channel sonic logging data
        Returns:
            phys_features: (B, 56, 400)
        """
        B, C, L = x.shape

        # 1. Raw signal (8ch)
        features = [x]

        # 2. Sliding RMS (8ch)
        rms = torch.sqrt(F.conv1d(
            x ** 2,
            self.rms_kernel.expand(C, -1, -1),
            padding=10, groups=C,
        ) + 1e-8)
        features.append(rms)

        # 3-5. Hilbert features (24ch)
        envelope, env_slope, inst_freq, log_env = self._compute_hilbert_features(x)
        features.append(envelope)
        features.append(env_slope)
        features.append(inst_freq)

        # 6-7. Envelope nonlinear transforms (16ch) — reuse log_env to avoid repeated torch.log
        features.append(log_env)
        features.append(envelope.square())

        return torch.cat(features, dim=1)

class SharedEncoder(nn.Module):
    """Single-tower shared encoder: global Stem → N×HybridEncoderBlock → Pool → Gate → ScalarHead.
    Input (B,8,400), output (B,1) log_f."""
    def __init__(self, encoder_dim=48, num_heads=4,
                 dropout_rate=0.1, dt=0.000036, channel_reduction=4, scalar_intermediate=32,
                 num_blocks=4, signal_length=400):
        super().__init__()
        # Physical feature extraction
        self.extractor = LightweightPhysicsExtractor(dt=dt)
        in_channels = self.extractor.size
        # Stem dimensionality reduction
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, encoder_dim, kernel_size=1),
            nn.BatchNorm1d(encoder_dim),
            nn.GELU(),
        )

        # Learnable positional encoding — an independent position vector per time step
        self.position_embedding = nn.Parameter(
            torch.randn(1, encoder_dim, signal_length) * 0.02,
        )

        # Hybrid encoder stack (deeper layers for hierarchical feature learning)
        # drop_path increases with depth: shallow layers retain more information, deep layers apply stronger stochastic-depth regularization
        self.encoder_blocks = nn.ModuleList([
            HybridEncoderBlock(
                encoder_dim, num_heads=num_heads,
                drop_path=0.1 * (i / max(1, num_blocks - 1)) if num_blocks > 1 else 0.1,
            )
            for i in range(num_blocks)
        ])

        # Adaptive pooling
        self.pool = AdaptiveFusionPool(dim=encoder_dim)

        # Channel gating
        self.channel_gate = ChannelGate(encoder_dim, reduction=channel_reduction)

        # Fracture coefficient prediction head — log-space output, no activation function
        #   Output log_f ∈ (−∞, +∞); f = exp(log_f) guarantees f > 0
        self.scalar_head = nn.Sequential(
            nn.Linear(encoder_dim, scalar_intermediate),
            nn.BatchNorm1d(scalar_intermediate),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(scalar_intermediate, 1),
        )

    def forward(self, x, return_features=False):
        """x: (B,8,400) → (B,1) log_f. When return_features=True, also return pooled_feat."""
        # Input normalization: max|x| = 1, matching the training-time PhysicsGuidedSiameseNet
        # (per sample and time step, the largest |amplitude| across the 8 channels is the scaling
        # factor). Training fed normalized waveforms to SharedEncoder, so inference must do the same.
        x_abs_max = torch.abs(x).max(dim=1, keepdim=True)[0]   # (B, 1, L)
        x = x / (x_abs_max + 1e-8)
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
    Physics-guided single-tower Siamese network — single-well-segment feature extraction (Log-Space paradigm).

    Core design:
      - Real-time physical feature extraction: compute 56ch physical features from raw 8ch
        → makes fracture-induced attenuation/dispersion/wave-speed changes explicit as feature channels
      - Single-tower shared encoder: the same SharedEncoder encodes pre and post separately
        → guarantees feature-space consistency and directly comparable cross-condition representations
      - Log-Space output: log_f ∈ (−∞, +∞), no activation-function restriction
        → symmetric gradients: ∂log_R/∂log_f_post = +1, ∂log_R/∂log_f_pre = −1
        → f = exp(log_f) naturally guarantees f > 0, no saturation risk
      - Confidence mapping: g(R-1) = (R-1)/√((R-1)²+b²), R = exp(log_R)
        → R=1 (no change) → 0,  R>>1 (significant change) → +1
      - Channel gating: automatically learns fracture-sensitive channels after the encoder output
      - Domain-adversarial training (optional): GRL + domain classifier forces the encoder to learn domain-invariant features

    Args:
        dropout_rate:       classification-head Dropout rate (default 0.55)
        encoder_dim:        encoder output dimension (default 48)
        num_heads:          number of attention heads (default 4, must divide encoder_dim)
        channel_reduction:  channel-gating reduction ratio (default 4)
        dt:                 sampling interval (default 36μs)
        scalar_intermediate: scalar-head intermediate dimension (default 32)
        num_domains:        number of domains (domain-adversarial training disabled when 0 or ≤1)
        domain_classifier_hidden: domain-classifier hidden dimension (default 64)
        use_domain_adversarial:   whether to enable domain-adversarial training
    """
    def __init__(self, encoder_dim=48, num_heads=4,
                 dropout_rate=0.55, dt=0.000036, channel_reduction=4,
                 scalar_intermediate=32,
                 num_domains=0, domain_classifier_hidden=64,
                 use_domain_adversarial=True, num_encoder_blocks=4):
        super().__init__()

        # ---- Physical feature extractor (shared by pre/post) ----
        self.sharedEncoder = SharedEncoder(encoder_dim=encoder_dim, num_heads=num_heads,
                                          dropout_rate=dropout_rate, dt=dt,
                                          channel_reduction=channel_reduction,
                                          scalar_intermediate=scalar_intermediate,
                                          num_blocks=num_encoder_blocks)

        # ---- Domain-adversarial training modules ----
        # Share a single domain classifier: pre/post features pass through the same classifier instance.
        # Semantics: given a feature vector, determine which data domain it comes from (pre/post not distinguished).
        # pre and post share the same domain label (same well), so optimization naturally suppresses the classifier's
        # reliance on pre↔post differences, preventing GRL from polluting the main task's fracture signal.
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
        Log-space modeling paradigm — symmetric gradients, no saturation risk.

        Args:
            x: (B, 16, 400) — concat[pre(8ch raw), post(8ch raw)]
            grl_lambda: GRL gradient-reversal strength (used only with domain-adversarial training)

        Returns:
            log_f_post:  (B, 1) post-fracture log heterogeneity coefficient, log_f ∈ (−∞, +∞)
            log_f_pre:   (B, 1) pre-fracture log heterogeneity coefficient, log_f ∈ (−∞, +∞)
            log_R:       (B, 1) log_R = log_f_post − log_f_pre
                                Physical meaning: difference in extra scatterer density introduced by fracturing
                                ∂log_R/∂log_f_post = +1, ∂log_R/∂log_f_pre = −1 (symmetric gradients)
            R_value:     (B, 1) R = exp(log_R), f_post/f_pre ∈ (0, +∞)
            confidence:  (B, 1) g(R-1) ∈ (−1,1), g(t)=t/√(t²+b²)
                        R=1 → 0 (no-change baseline)
                        R>>1 → +1 (significant fracture signal)
                        R<1 → −1 (noise misidentified as reverse feature; needs a loss constraint)
            domain_logits: (B, num_domains) or None (domain classification logits; None when disabled)
        """
        # Split pre/post raw data
        pre_raw = x[:, :8, :]                            # (B, 8, 400)
        post_raw = x[:, 8:, :]                           # (B, 8, 400)

        pre_raw_abs_max = torch.abs(pre_raw).max(dim=1, keepdim=True)[0]
        post_raw_abs_max = torch.abs(post_raw).max(dim=1, keepdim=True)[0]

        pre_raw = pre_raw / (pre_raw_abs_max + 1e-8)
        post_raw = post_raw / (post_raw_abs_max + 1e-8)

        # ---- Encoder forward pass (extract pooled features for the domain classifier) ----
        if self.use_domain_adversarial:
            log_f_post, feat_post = self.sharedEncoder(post_raw, return_features=True)
            log_f_pre, feat_pre = self.sharedEncoder(pre_raw, return_features=True)
            # Shared domain classifier: pre and post use the same instance, each with an independent forward pass
            # Same domain label → the classifier learns to ignore pre↔post differences and focus only on domain features
            domain_logits_pre = self.domain_classifier(feat_pre, grl_lambda=grl_lambda)
            domain_logits_post = self.domain_classifier(feat_post, grl_lambda=grl_lambda)
            domain_logits = (domain_logits_pre + domain_logits_post) / 2.0
        else:
            log_f_post = self.sharedEncoder(post_raw)               # (B, 1) ∈ (−∞, +∞)
            log_f_pre  = self.sharedEncoder(pre_raw)                # (B, 1) ∈ (−∞, +∞)
            domain_logits = None

        log_R = log_f_post - log_f_pre                    # (B, 1) symmetric gradients: ±1
        R_value = torch.exp(log_R)                        # (B, 1) R = f_post / f_pre
        confidence = self._calculate_confidence(R_value)

        return log_f_post, log_f_pre, log_R, R_value, confidence, domain_logits

    def _calculate_confidence(self, R_value):
        """g(t) = t / √(t² + b²), t = R-1, range (-1,1).
        R=1→0 (no-change baseline), R>>1→+1 (significant fracturing), R<1→−1 (noise)."""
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
