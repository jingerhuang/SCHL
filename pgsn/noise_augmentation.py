"""
高级噪声增强模块 (GPU 优化版)

提供模拟真实测井环境的多种数据增强策略，替代简单的高斯白噪声。
所有增强操作后会自动进行最大绝对值归一化（max(abs(x)) = 1）。

优化要点：
  - 全批量 GPU 向量化计算，消除所有 .item() 同步和 Python for 循环
  - 每样本独立随机决策，使用 _apply_conditional 仅对选中样本执行增强
  - 时序扭曲 / 时域抖动 / 频段掩蔽 均使用 torch.gather / 索引操作实现

使用方式：
    from noise_augmentation import AdvancedNoiseAugmentor
    
    augmentor = AdvancedNoiseAugmentor()
    # x: (B, C, L) GPU tensor, 训练循环中调用
    augmented = augmentor.augment(x, training=True)
"""

import torch
import torch.nn.functional as F


class AdvancedNoiseAugmentor:
    """
    高级噪声增强器 (GPU 批量优化)
    
    支持多种测井数据增强策略的组合应用。
    所有方法均接受 (B, C, L) 批量输入，在 GPU 上全向量化执行。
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
            amplitude_noise_prob: 幅值依赖噪声的应用概率
            channel_dropout_prob: 通道Dropout的应用概率
            time_warping_prob: 时序扭曲的应用概率
            time_jitter_prob: 时域抖动的应用概率
            amplitude_scaling_prob: 幅度缩放的应用概率
            frequency_masking_prob: 频段掩蔽的应用概率
            
            amplitude_noise_base_std: 幅值依赖噪声的基础标准差
            channel_dropout_max: 最多屏蔽的通道数
            time_warping_factor: 时序扭曲的最大比例（±5%）
            time_jitter_range: 时域抖动的最大平移范围（采样点数）
            amplitude_scaling_range: 幅度缩放的随机因子范围
            frequency_mask_ratio: 频段掩蔽的比例（占频谱的比例）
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
    #  工具方法
    # ==================================================================
    
    def _normalize(self, x):
        """
        最大绝对值归一化：确保 max(abs(x)) = 1。
        支持 (C, L) 和 (B, C, L)。
        """
        max_abs = torch.max(torch.abs(x)) + 1e-8
        return x / max_abs
    
    def _apply_conditional(self, x, mask, augment_fn):
        """
        条件应用增强：仅对 mask=True 的样本执行 augment_fn，
        其余样本保持原值。避免为不需要增强的样本浪费计算。
        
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
        
        # 仅处理选中的样本，然后散射回原位
        x_selected = x[mask]                     # (K, C, L)
        x_augmented = augment_fn(x_selected)     # (K, C, L)
        x_out = x.clone()
        x_out[mask] = x_augmented
        return x_out
    
    # ==================================================================
    #  增强策略 (均支持 (B, C, L) 批量输入)
    # ==================================================================
    
    def amplitude_dependent_noise(self, x):
        """
        幅值依赖噪声：噪声标准差与信号局部幅值成正比。
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        kernel_size = 21
        padding = kernel_size // 2
        
        # 将 (B, C, L) 展平为 (B*C, 1, L) 供 avg_pool1d
        x_flat = torch.abs(x).reshape(B * C, 1, L)
        local_amp = F.avg_pool1d(
            x_flat, kernel_size=kernel_size, stride=1, padding=padding
        ).reshape(B, C, L)
        
        noise_std = self.amplitude_noise_base_std * (1.0 + local_amp * 2.0)
        noise = torch.randn_like(x) * noise_std
        return x + noise
    
    def channel_dropout(self, x):
        """
        通道 Dropout：每样本独立随机屏蔽若干通道，模拟仪器故障。
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        if C <= 1:
            return x
        
        max_drop = min(self.channel_dropout_max, C)
        # 每样本随机决定屏蔽通道数 (1..max_drop)
        num_drop = torch.randint(1, max_drop + 1, (B,), device=x.device)
        drop_prob = num_drop.float() / C          # (B,)
        
        # 每通道按概率独立屏蔽 (期望屏蔽数 = num_drop[b])
        rand_vals = torch.rand(B, C, device=x.device)  # (B, C)
        mask = (rand_vals >= drop_prob.unsqueeze(1)).to(x.dtype)  # (B, C)
        
        return x * mask.unsqueeze(-1)
    
    def time_warping(self, x):
        """
        时序扭曲：对时间轴进行平滑拉伸/压缩。
        使用 torch.gather 一次性对所有通道做线性插值。
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        device = x.device
        warp_factor = self.time_warping_factor
        
        # 基础均匀网格 (L,)
        base_grid = torch.linspace(-1, 1, L, device=device)
        
        # 每样本独立随机扰动 → 平滑扭曲网格
        perturbation = torch.randn(B, L, device=device) * warp_factor * 0.1
        warped = base_grid.unsqueeze(0) + perturbation.cumsum(dim=1) * warp_factor  # (B, L)
        
        # 逐样本归一化到 [-1, 1]
        w_min = warped.min(dim=1, keepdim=True).values
        w_max = warped.max(dim=1, keepdim=True).values
        warped = 2.0 * (warped - w_min) / (w_max - w_min + 1e-8) - 1.0
        
        # 映射到 [0, L-1] 浮点索引
        indices = (warped + 1.0) / 2.0 * (L - 1)           # (B, L)
        
        # 线性插值: 地板 / 天花板索引 + 权重
        idx_floor = torch.floor(indices).long().clamp(0, L - 1)  # (B, L)
        idx_ceil = torch.ceil(indices).long().clamp(0, L - 1)    # (B, L)
        weight = indices - idx_floor.float()                     # (B, L)
        
        # 扩展索引到通道维度 → (B, C, L)
        idx_floor_exp = idx_floor.unsqueeze(1).expand(-1, C, -1)
        idx_ceil_exp = idx_ceil.unsqueeze(1).expand(-1, C, -1)
        weight_exp = weight.unsqueeze(1).expand(-1, C, -1)
        
        # 批量 gather + 线性混合
        x_floor = torch.gather(x, 2, idx_floor_exp)
        x_ceil = torch.gather(x, 2, idx_ceil_exp)
        
        return (1.0 - weight_exp) * x_floor + weight_exp * x_ceil
    
    def time_jitter(self, x):
        """
        时域抖动：每样本沿时间轴独立随机循环平移。
        使用索引操作替代 torch.roll（因为 batch 内各样本平移量不同）。
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        device = x.device
        
        # 每样本独立随机平移量
        shifts = torch.randint(
            -self.time_jitter_range, self.time_jitter_range + 1,
            (B,), device=device
        )  # (B,)
        
        # 构建平移后的索引 (循环移位)
        base_idx = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)  # (B, L)
        shifted_idx = (base_idx - shifts.unsqueeze(1)) % L                     # (B, L)
        shifted_idx_exp = shifted_idx.unsqueeze(1).expand(-1, C, -1)           # (B, C, L)
        
        return torch.gather(x, 2, shifted_idx_exp)
    
    def amplitude_scaling(self, x):
        """
        幅度缩放：每样本每通道独立乘以随机因子，模拟探头耦合变化。
        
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
        频段掩蔽：每样本在频域独立随机屏蔽某频带。
        
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        B, C, L = x.shape
        device = x.device
        
        # FFT → 频域
        xf = torch.fft.rfft(x, dim=-1)              # (B, C, L//2+1)
        freq_len = xf.shape[-1]
        
        mask_width = max(1, int(freq_len * self.frequency_mask_ratio))
        if mask_width >= freq_len - 1:
            return x  # 频带太宽，不屏蔽
        
        # 每样本独立随机起始位置 (避开直流分量)
        start_idx = torch.randint(1, freq_len - mask_width, (B,), device=device)  # (B,)
        
        # 构造 (B, freq_len) 掩码
        freq_range = torch.arange(freq_len, device=device).unsqueeze(0)            # (1, freq_len)
        in_band = (freq_range >= start_idx.unsqueeze(1)) & \
                  (freq_range < (start_idx + mask_width).unsqueeze(1))             # (B, freq_len)
        mask = (~in_band).to(x.dtype).unsqueeze(1)  # (B, 1, freq_len), broadcast over C
        
        xf_masked = xf * mask
        return torch.fft.irfft(xf_masked, n=L, dim=-1)
    
    # ==================================================================
    #  主入口
    # ==================================================================
    
    def augment(self, x, training=True):
        """
        GPU 批量增强入口。
        
        预生成全部随机决策 (GPU tensor, 无 CPU 同步)，
        然后按需依次应用各增强策略。
        
        Args:
            x: (B, C, L) GPU tensor (也支持 (C, L), 自动升维)
            training: 是否处于训练模式
        
        Returns:
            增强后的张量，同 shape
        """
        if not training:
            return x
        
        # 统一为 3D 批量格式
        squeeze_out = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze_out = True
        
        B = x.shape[0]
        device = x.device
        
        # ---- 一次性预生成所有增强决策 (GPU tensor, 零同步) ----
        decisions = {
            'amp_noise':   torch.rand(B, device=device) < self.amplitude_noise_prob,
            'ch_dropout':  torch.rand(B, device=device) < self.channel_dropout_prob,
            'time_warp':   torch.rand(B, device=device) < self.time_warping_prob,
            'time_jitter': torch.rand(B, device=device) < self.time_jitter_prob,
            'amp_scale':   torch.rand(B, device=device) < self.amplitude_scaling_prob,
            'freq_mask':   torch.rand(B, device=device) < self.frequency_masking_prob,
        }
        
        x_aug = x
        
        # ---- 依次条件应用 (仅对选中的样本执行增强) ----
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
        
        # ---- 最终归一化 ----
        x_aug = self._normalize(x_aug)
        
        if squeeze_out:
            x_aug = x_aug.squeeze(0)
        return x_aug


# ======================================================================
#  便捷函数 (保持向后兼容)
# ======================================================================

def apply_noise_augmentation(x, training=True, **kwargs):
    """
    便捷函数：应用噪声增强。
    
    Args:
        x: (B, C, L) 或 (C, L) GPU tensor
        training: 是否处于训练模式
        **kwargs: 传递给 AdvancedNoiseAugmentor 的参数
    
    Returns:
        增强后的张量
    """
    augmentor = AdvancedNoiseAugmentor(**kwargs)
    return augmentor.augment(x, training=training)


# ======================================================================
#  自测
# ======================================================================

if __name__ == "__main__":
    print("测试 GPU 优化噪声增强模块...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"运行设备: {device}")
    
    # 测试单样本 (C, L)
    test_data = torch.randn(8, 400, device=device)
    print(f"\n原始数据形状: {test_data.shape}")
    print(f"原始数据范围: [{test_data.min():.4f}, {test_data.max():.4f}]")
    
    augmentor = AdvancedNoiseAugmentor()
    augmented_data = augmentor.augment(test_data, training=True)
    
    print(f"增强后数据形状: {augmented_data.shape}")
    print(f"增强后数据范围: [{augmented_data.min():.4f}, {augmented_data.max():.4f}]")
    print(f"最大绝对值: {torch.max(torch.abs(augmented_data)):.6f}")
    
    # 验证归一化
    assert torch.isclose(torch.max(torch.abs(augmented_data)), torch.tensor(1.0, device=device), atol=1e-6), \
        "归一化失败！"
    print("OK: normalization check passed")
        
    # 测试批量数据 (B, C, L)
    batch_data = torch.randn(64, 8, 400, device=device)
    
    # 预热 + 计时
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
    
    # 验证训练/评估模式
    eval_data = augmentor.augment(batch_data, training=False)
    assert torch.equal(eval_data, batch_data), "评估模式应原样返回！"
    print("OK: eval mode check passed")
        
    print("\nAll tests passed!")
