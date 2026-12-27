"""
Advanced noise augmentation module (GPU-optimized version)

Provides multiple data-augmentation strategies simulating real logging environments, replacing simple Gaussian white noise.
All augmentation operations are followed by automatic max-absolute-value normalization (max(abs(x)) = 1).

Optimization points:
  - Fully batched GPU vectorized computation, eliminating all .item() synchronizations and Python for loops
  - Independent random decisions per sample, using _apply_conditional to apply augmentation only to selected samples
  - Time warping / time jitter / frequency-band masking are all implemented with torch.gather / indexing operations

Usage:
    from noise_augmentation import AdvancedNoiseAugmentor
    
    augmentor = AdvancedNoiseAugmentor()
    # x: (B, C, L) GPU tensor, called within the training loop
    augmented = augmentor.augment(x, training=True)
"""

import torch
import torch.nn.functional as F


class AdvancedNoiseAugmentor:
    """
    Advanced noise augmentor (GPU batch-optimized)
    
    Supports combinations of multiple logging data augmentation strategies.
    All methods accept (B, C, L) batch input and execute fully vectorized on the GPU.
    """
    
    def __init__(self, 
                 amplitude_noise_prob=0.3,
                 channel_dropout_prob=0.2,
                 time_warping_prob=0.2,
                 time_jitter_prob=0.3,
                 amplitude_scaling_prob=0.4,
                 frequency_masking_prob=0.2,
                 amplitude_noise_base_std=0.005,
                 channel_dropout_max=2,
                 time_warping_factor=0.05,
                 time_jitter_range=5,
                 amplitude_scaling_range=(0.95, 1.05),
                 frequency_mask_ratio=0.1):
        """
        Args:
            amplitude_noise_prob: probability of applying amplitude-dependent noise
            channel_dropout_prob: probability of applying channel dropout
            time_warping_prob: probability of applying time warping
            time_jitter_prob: probability of applying time jitter
            amplitude_scaling_prob: probability of applying amplitude scaling
            frequency_masking_prob: probability of applying frequency-band masking
            
            amplitude_noise_base_std: base standard deviation of amplitude-dependent noise
            channel_dropout_max: maximum number of channels to mask
            time_warping_factor: maximum time-warp ratio (±5%)
            time_jitter_range: maximum time-jitter shift range (in sampling points)
            amplitude_scaling_range: range of random factors for amplitude scaling
            frequency_mask_ratio: frequency-band masking ratio (fraction of the spectrum)
        """
        self.amplitude_noise_prob = amplitude_noise_prob
        self.channel_dropout_prob = channel_dropout_prob
        self.time_warping_prob = time_warping_prob
        self.time_jitter_prob = time_jitter_prob
        self.amplitude_scaling_prob = amplitude_scaling_prob
        self.frequency_masking_prob = frequency_masking_prob
        
        self.amplitude_noise_base_std = amplitude_noise_base_std
        self.channel_dropout_max = channel_dropout_max
        self.time_warping_factor = time_warping_factor
        self.time_jitter_range = time_jitter_range
        self.amplitude_scaling_range = amplitude_scaling_range
        self.frequency_mask_ratio = frequency_mask_ratio
    
    # ==================================================================
    #  Utility methods
    # ==================================================================
    
    def _normalize(self, x):
        """
        Max-absolute-value normalization: ensures max(abs(x)) = 1.
        Supports (C, L) and (B, C, L).
        """
        max_abs = torch.max(torch.abs(x)) + 1e-8
        return x / max_abs
    
    def _apply_conditional(self, x, mask, augment_fn):
        """
        Conditionally apply augmentation: run augment_fn only on samples with mask=True,
        leaving the other samples unchanged. Avoids wasting computation on samples that need no augmentation.
        
        Args:
            x: (B, C, L)
            mask: (B,) bool tensor
            augment_fn: (K, C, L) -> (K, C, L)
        
        Returns:
            (B, C, L)
        """
        if not mask.any():
            return x
        if mask.all():
            return augment_fn(x)
        
        # Process only the selected samples, then scatter them back in place
        x_selected = x[mask]                     # (K, C, L)
        x_augmented = augment_fn(x_selected)     # (K, C, L)
        x_out = x.clone()
        x_out[mask] = x_augmented
        return x_out
    
    # ==================================================================
    #  Augmentation strategies (all support (B, C, L) batch input)
    # ==================================================================
    
    def amplitude_dependent_noise(self, x):
        """
        Amplitude-dependent noise: noise standard deviation is proportional to the local signal amplitude.
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        kernel_size = 21
        padding = kernel_size // 2
        
        # Flatten (B, C, L) to (B*C, 1, L) for avg_pool1d
        x_flat = torch.abs(x).reshape(B * C, 1, L)
        local_amp = F.avg_pool1d(
            x_flat, kernel_size=kernel_size, stride=1, padding=padding
        ).reshape(B, C, L)
        
        noise_std = self.amplitude_noise_base_std * (1.0 + local_amp * 2.0)
        noise = torch.randn_like(x) * noise_std
        return x + noise
    
    def channel_dropout(self, x):
        """
        Channel dropout: independently and randomly mask several channels per sample, simulating instrument failure.
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        if C <= 1:
            return x
        
        max_drop = min(self.channel_dropout_max, C)
        # Randomly decide the number of masked channels per sample (1..max_drop)
        num_drop = torch.randint(1, max_drop + 1, (B,), device=x.device)
        drop_prob = num_drop.float() / C          # (B,)
        
        # Independently mask each channel with that probability (expected masked count = num_drop[b])
        rand_vals = torch.rand(B, C, device=x.device)  # (B, C)
        mask = (rand_vals >= drop_prob.unsqueeze(1)).to(x.dtype)  # (B, C)
        
        return x * mask.unsqueeze(-1)
    
    def time_warping(self, x):
        """
        Time warping: smooth stretching/compression along the time axis.
        Uses torch.gather to perform linear interpolation across all channels at once.
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        device = x.device
        warp_factor = self.time_warping_factor
        
        # Base uniform grid (L,)
        base_grid = torch.linspace(-1, 1, L, device=device)
        
        # Independent random perturbation per sample → smooth warped grid
        perturbation = torch.randn(B, L, device=device) * warp_factor * 0.1
        warped = base_grid.unsqueeze(0) + perturbation.cumsum(dim=1) * warp_factor  # (B, L)
        
        # Normalize per sample to [-1, 1]
        w_min = warped.min(dim=1, keepdim=True).values
        w_max = warped.max(dim=1, keepdim=True).values
        warped = 2.0 * (warped - w_min) / (w_max - w_min + 1e-8) - 1.0
        
        # Map to floating-point indices in [0, L-1]
        indices = (warped + 1.0) / 2.0 * (L - 1)           # (B, L)
        
        # Linear interpolation: floor / ceil indices + weight
        idx_floor = torch.floor(indices).long().clamp(0, L - 1)  # (B, L)
        idx_ceil = torch.ceil(indices).long().clamp(0, L - 1)    # (B, L)
        weight = indices - idx_floor.float()                     # (B, L)
        
        # Expand indices to the channel dimension → (B, C, L)
        idx_floor_exp = idx_floor.unsqueeze(1).expand(-1, C, -1)
        idx_ceil_exp = idx_ceil.unsqueeze(1).expand(-1, C, -1)
        weight_exp = weight.unsqueeze(1).expand(-1, C, -1)
        
        # Batched gather + linear blend
        x_floor = torch.gather(x, 2, idx_floor_exp)
        x_ceil = torch.gather(x, 2, idx_ceil_exp)
        
        return (1.0 - weight_exp) * x_floor + weight_exp * x_ceil
    
    def time_jitter(self, x):
        """
        Time jitter: independently apply a random circular shift along the time axis per sample.
        Uses indexing instead of torch.roll (because the shift amount differs across samples in a batch).
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        device = x.device
        
        # Independent random shift per sample
        shifts = torch.randint(
            -self.time_jitter_range, self.time_jitter_range + 1,
            (B,), device=device
        )  # (B,)
        
        # Build shifted indices (circular shift)
        base_idx = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)  # (B, L)
        shifted_idx = (base_idx - shifts.unsqueeze(1)) % L                     # (B, L)
        shifted_idx_exp = shifted_idx.unsqueeze(1).expand(-1, C, -1)           # (B, C, L)
        
        return torch.gather(x, 2, shifted_idx_exp)
    
    def amplitude_scaling(self, x):
        """
        Amplitude scaling: independently multiply each sample and channel by a random factor, simulating probe-coupling variation.
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C = x.shape[0], x.shape[1]
        scale_min, scale_max = self.amplitude_scaling_range
        scales = torch.rand(B, C, device=x.device) * (scale_max - scale_min) + scale_min
        return x * scales.unsqueeze(-1)
    
    def frequency_band_masking(self, x):
        """
        Frequency-band masking: independently mask a random frequency band per sample in the frequency domain.
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        device = x.device
        
        # FFT → frequency domain
        xf = torch.fft.rfft(x, dim=-1)              # (B, C, L//2+1)
        freq_len = xf.shape[-1]
        
        mask_width = max(1, int(freq_len * self.frequency_mask_ratio))
        if mask_width >= freq_len - 1:
            return x  # Band too wide, skip masking
        
        # Independent random start position per sample (avoid the DC component)
        start_idx = torch.randint(1, freq_len - mask_width, (B,), device=device)  # (B,)
        
        # Build (B, freq_len) mask
        freq_range = torch.arange(freq_len, device=device).unsqueeze(0)            # (1, freq_len)
        in_band = (freq_range >= start_idx.unsqueeze(1)) & \
                  (freq_range < (start_idx + mask_width).unsqueeze(1))             # (B, freq_len)
        mask = (~in_band).to(x.dtype).unsqueeze(1)  # (B, 1, freq_len), broadcast over C
        
        xf_masked = xf * mask
        return torch.fft.irfft(xf_masked, n=L, dim=-1)
    
    # ==================================================================
    #  Main entry point
    # ==================================================================
    
    def augment(self, x, training=True):
        """
        GPU batch augmentation entry point.
        
        Pre-generate all random decisions (GPU tensors, no CPU sync),
        then apply each augmentation strategy in sequence as needed.
        
        Args:
            x: (B, C, L) GPU tensor (also supports (C, L), automatically expanded)
            training: whether in training mode
        
        Returns:
            Augmented tensor with the same shape
        """
        if not training:
            return x
        
        # Standardize to 3D batch format
        squeeze_out = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze_out = True
        
        B = x.shape[0]
        device = x.device
        
        # ---- Pre-generate all augmentation decisions at once (GPU tensors, zero sync) ----
        decisions = {
            'amp_noise':   torch.rand(B, device=device) < self.amplitude_noise_prob,
            'ch_dropout':  torch.rand(B, device=device) < self.channel_dropout_prob,
            'time_warp':   torch.rand(B, device=device) < self.time_warping_prob,
            'time_jitter': torch.rand(B, device=device) < self.time_jitter_prob,
            'amp_scale':   torch.rand(B, device=device) < self.amplitude_scaling_prob,
            'freq_mask':   torch.rand(B, device=device) < self.frequency_masking_prob,
        }
        
        x_aug = x
        
        # ---- Apply conditionally in sequence (augment only selected samples) ----
        if decisions['amp_noise'].any():
            x_aug = self._apply_conditional(
                x_aug, decisions['amp_noise'], self.amplitude_dependent_noise)
        
        if decisions['ch_dropout'].any():
            x_aug = self._apply_conditional(
                x_aug, decisions['ch_dropout'], self.channel_dropout)
        
        if decisions['time_warp'].any():
            x_aug = self._apply_conditional(
                x_aug, decisions['time_warp'], self.time_warping)
        
        if decisions['time_jitter'].any():
            x_aug = self._apply_conditional(
                x_aug, decisions['time_jitter'], self.time_jitter)
        
        if decisions['amp_scale'].any():
            x_aug = self._apply_conditional(
                x_aug, decisions['amp_scale'], self.amplitude_scaling)
        
        if decisions['freq_mask'].any():
            x_aug = self._apply_conditional(
                x_aug, decisions['freq_mask'], self.frequency_band_masking)
        
        # ---- Final normalization ----
        x_aug = self._normalize(x_aug)
        
        if squeeze_out:
            x_aug = x_aug.squeeze(0)
        return x_aug


# ======================================================================
#  Convenience function (kept for backward compatibility)
# ======================================================================

def apply_noise_augmentation(x, training=True, **kwargs):
    """
    Convenience function: apply noise augmentation.
    
    Args:
        x: (B, C, L) or (C, L) GPU tensor
        training: whether in training mode
        **kwargs: arguments passed to AdvancedNoiseAugmentor
    
    Returns:
        Augmented tensor
    """
    augmentor = AdvancedNoiseAugmentor(**kwargs)
    return augmentor.augment(x, training=training)


# ======================================================================
#  Self-test
# ======================================================================

if __name__ == "__main__":
    print("测试 GPU 优化噪声增强模块...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"运行设备: {device}")
    
    # Test single sample (C, L)
    test_data = torch.randn(8, 400, device=device)
    print(f"\n原始数据形状: {test_data.shape}")
    print(f"原始数据范围: [{test_data.min():.4f}, {test_data.max():.4f}]")
    
    augmentor = AdvancedNoiseAugmentor()
    augmented_data = augmentor.augment(test_data, training=True)
    
    print(f"增强后数据形状: {augmented_data.shape}")
    print(f"增强后数据范围: [{augmented_data.min():.4f}, {augmented_data.max():.4f}]")
    print(f"最大绝对值: {torch.max(torch.abs(augmented_data)):.6f}")
    
    # Verify normalization
    assert torch.isclose(torch.max(torch.abs(augmented_data)), torch.tensor(1.0, device=device), atol=1e-6), \
        "归一化失败！"
    print("OK: normalization check passed")
        
    # Test batch data (B, C, L)
    batch_data = torch.randn(64, 8, 400, device=device)
    
    # Warm-up + timing
    import time
    _ = augmentor.augment(batch_data, training=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    t0 = time.time()
    n_iters = 50
    for _ in range(n_iters):
        augmented_batch = augmentor.augment(batch_data, training=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    
    print(f"\n批量数据形状: {batch_data.shape} -> {augmented_batch.shape}")
    print(f"批量最大绝对值: {torch.max(torch.abs(augmented_batch)):.6f}")
    print(f"{n_iters} 次增强耗时: {elapsed:.3f}s (平均 {elapsed/n_iters*1000:.2f}ms/batch)")
    
    # Verify training/eval mode
    eval_data = augmentor.augment(batch_data, training=False)
    assert torch.equal(eval_data, batch_data), "评估模式应原样返回！"
    print("OK: eval mode check passed")
        
    print("\nAll tests passed!")
