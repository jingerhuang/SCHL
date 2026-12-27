"""
单信号编码器 — 从训练好的 PhysicsGuidedSiameseNet 中提取 SharedEncoder，
作为独立模型用于: 输入单条 8 通道波形 → 输出非均匀性系数 f。

提取原理:
    PhysicsGuidedSiameseNet.sharedEncoder 是一个 SharedEncoder 实例，
    接收 (B, 8, 400) 输入，输出 (B, 1) log_f。
    f = exp(log_f) 为正值非均匀性系数，值越大表示地层非均匀性越强。

使用方式:
    # 1) 从完整 checkpoint 提取并保存单信号模型
    python pgsn/single_signal_model.py --checkpoint pgsn/outputs/best_model.pth --output pgsn/outputs/single_encoder.pth

    # 2) 在代码中加载使用
    from pgsn.single_signal_model import load_single_encoder
    model = load_single_encoder('pgsn/outputs/single_encoder.pth', device='cuda')
    f_values = model.get_f(waveforms)  # waveforms: (N, 8, 400)
"""

import os
import sys
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

# 确保 pgsn/ 自身可导入 (模型组件定义在此)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 确保项目根目录可导入 (checkpoint pickle 引用了 pgsn.model 等)
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from pgsn.model import SharedEncoder, PhysicsGuidedSiameseNet
from pgsn.compat import load_checkpoint


# ═══════════════════════════════════════════════════════════════════
#  单信号编码器 — 等同于 SharedEncoder 的独立封装
# ═══════════════════════════════════════════════════════════════════

class SingleSignalEncoder(nn.Module):
    """
    单信号非均匀性编码器。

    从 PhysicsGuidedSiameseNet 中拆分得到，接收单个 8 通道偶极声波波形，
    输出对数非均匀性系数 log_f ∈ (−∞, +∞)。

    正向传播:
        waveform (B, 8, 400)
          → PhysicsExtractor (56 通道物理特征)
          → CNN Stem + PositionEmbedding
          → N × HybridEncoderBlock (CNN + MHA + SwiGLU)
          → AdaptiveFusionPool
          → ChannelGate
          → ScalarHead
          → log_f (B, 1)

    物理意义:
        f = exp(log_f) > 0 — 非均匀性系数
        f 越大，表示地层中裂缝/孔洞等非均匀体越多、非均匀性越强。
    """

    def __init__(self, encoder: SharedEncoder):
        super().__init__()
        self.encoder = encoder
        # 缓存，避免每次读取
        self._encoder_dim = None
        self._signal_length = None

    @property
    def encoder_dim(self) -> int:
        if self._encoder_dim is None:
            # 从 scalar_head 第一层推断
            self._encoder_dim = self.encoder.scalar_head[0].in_features
        return self._encoder_dim

    @property
    def signal_length(self) -> int:
        if self._signal_length is None:
            self._signal_length = self.encoder.position_embedding.shape[-1]
        return self._signal_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 8, L) 单条 8 通道波形 (L 通常为 400)

        Returns:
            log_f: (B, 1) 对数非均匀性系数
        """
        return self.encoder(x)

    @torch.no_grad()
    def get_f(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取非均匀性系数 f = exp(log_f)。

        Args:
            x: (B, 8, L)

        Returns:
            f: (B, 1) 正值，非均匀性系数
        """
        self.eval()
        log_f = self.encoder(x)
        return torch.exp(log_f)

    @torch.no_grad()
    def get_log_f(self, x: torch.Tensor) -> torch.Tensor:
        """获取 log_f。"""
        self.eval()
        return self.encoder(x)

    @torch.no_grad()
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取编码器池化特征 (用于 t-SNE 可视化等)。

        Args:
            x: (B, 8, L)

        Returns:
            features: (B, encoder_dim)
        """
        self.eval()
        _, feat = self.encoder(x, return_features=True)
        return feat

    @torch.no_grad()
    def predict_batch(self, x: torch.Tensor, batch_size: int = 256) -> np.ndarray:
        """
        批量推理，返回 numpy 数组。

        Args:
            x: (N, 8, L) 或 (8, L) 单个波形
            batch_size: 推理批大小

        Returns:
            f_np: (N,) 非均匀性系数
        """
        self.eval()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        N = x.shape[0]
        f_list = []
        device = next(self.parameters()).device
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch = x[start:end].to(device)
            f_batch = self.get_f(batch).cpu().numpy().flatten()
            f_list.append(f_batch)
        return np.concatenate(f_list)


# ═══════════════════════════════════════════════════════════════════
#  提取 / 加载函数
# ═══════════════════════════════════════════════════════════════════

def extract_encoder_from_checkpoint(
    checkpoint_path: str,
    device: torch.device = None,
) -> SingleSignalEncoder:
    """
    从完整模型 checkpoint 中提取 SharedEncoder。

    Args:
        checkpoint_path: best_model.pth 路径
        device: 目标设备 (None = 自动选择)

    Returns:
        SingleSignalEncoder (eval 模式)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 加载 checkpoint
    ckpt = load_checkpoint(checkpoint_path, device=device)

    # 2. 从保存的 config 重建模型结构参数
    saved_config = ckpt.get('config', {})
    if isinstance(saved_config, dict):
        config_dict = saved_config
    elif hasattr(saved_config, '__dict__'):
        config_dict = saved_config.__dict__
    else:
        config_dict = {}

    encoder_kwargs = {
        'encoder_dim':       config_dict.get('encoder_dim', 96),
        'num_heads':         config_dict.get('num_heads', 4),
        'dropout_rate':      config_dict.get('dropout_rate', 0.169),
        'dt':                config_dict.get('dt', 0.000036),
        'channel_reduction': config_dict.get('channel_reduction', 4),
        'scalar_intermediate': config_dict.get('scalar_intermediate', 32),
        'num_blocks':        config_dict.get('num_encoder_blocks', 4),
    }

    print(f'[提取] 编码器参数: {encoder_kwargs}')

    # 3. 创建完整模型，再取出 SharedEncoder
    full_model = PhysicsGuidedSiameseNet(
        encoder_dim=encoder_kwargs['encoder_dim'],
        num_heads=encoder_kwargs['num_heads'],
        dropout_rate=encoder_kwargs['dropout_rate'],
        dt=encoder_kwargs['dt'],
        channel_reduction=encoder_kwargs['channel_reduction'],
        scalar_intermediate=encoder_kwargs['scalar_intermediate'],
        use_domain_adversarial=False,
        num_encoder_blocks=encoder_kwargs['num_blocks'],
    )

    # 4. 提取 sharedEncoder 的权重
    full_state = ckpt['model_state_dict']
    encoder_state = {}
    prefix = 'sharedEncoder.'
    for key, value in full_state.items():
        if key.startswith(prefix):
            encoder_state[key[len(prefix):]] = value

    # 5. 加载到 standalone encoder
    full_model.sharedEncoder.load_state_dict(encoder_state, strict=True)
    full_model.sharedEncoder.to(device)
    full_model.sharedEncoder.eval()

    # 6. 深拷贝，断开与 full_model 的联系
    import copy
    standalone_encoder = copy.deepcopy(full_model.sharedEncoder)
    del full_model  # 释放完整模型的显存

    n_params = sum(p.numel() for p in standalone_encoder.parameters())
    print(f'[提取] 成功! 单信号编码器参数: {n_params:,}')
    print(f'[提取] 设备: {device}')

    wrapper = SingleSignalEncoder(standalone_encoder)
    return wrapper


def extract_and_save(
    checkpoint_path: str,
    output_path: str,
    device: torch.device = None,
):
    """
    从 checkpoint 提取单信号编码器并保存为独立文件。

    Args:
        checkpoint_path: 完整模型 checkpoint
        output_path: 输出路径
        device: 目标设备
    """
    wrapper = extract_encoder_from_checkpoint(checkpoint_path, device)

    # 保存 standalone encoder 的 state_dict + 元信息
    save_dict = {
        'model_state_dict': wrapper.encoder.state_dict(),
        'encoder_dim': wrapper.encoder_dim,
        'signal_length': wrapper.signal_length,
        'source_checkpoint': os.path.abspath(checkpoint_path),
        'description': '单信号非均匀性编码器 — 从 PhysicsGuidedSiameseNet 提取',
    }
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    torch.save(save_dict, output_path)
    print(f'[保存] 单信号编码器已保存至: {output_path}')

    return wrapper


def load_single_encoder(
    model_path: str,
    device: torch.device = None,
) -> SingleSignalEncoder:
    """
    加载已保存的单信号编码器。

    支持两种格式:
      - 独立的 single_encoder.pth (由 extract_and_save 保存)
      - 完整的 best_model.pth (自动提取 sharedEncoder)

    Args:
        model_path: 模型文件路径
        device: 目标设备

    Returns:
        SingleSignalEncoder (eval 模式)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = load_checkpoint(model_path, device=device)

    # 检测格式: 完整 checkpoint 的 state_dict 键以 "sharedEncoder." 开头
    _sd = ckpt.get('model_state_dict', {})
    if any(isinstance(k, str) and k.startswith('sharedEncoder.') for k in _sd):
        # 完整 checkpoint → 提取
        print('[加载] 检测到完整模型 checkpoint，自动提取共享编码器...')
        return extract_encoder_from_checkpoint(model_path, device)

    # 独立的 single_encoder 格式
    encoder_dim = ckpt.get('encoder_dim', 96)
    signal_length = ckpt.get('signal_length', 400)

    # 推断 num_blocks (从 state_dict 中 encoder_blocks 的数量)
    state = ckpt['model_state_dict']
    max_block_idx = -1
    for key in state:
        if key.startswith('encoder_blocks.'):
            idx = int(key.split('.')[1])
            max_block_idx = max(max_block_idx, idx)
    num_blocks = max_block_idx + 1 if max_block_idx >= 0 else 4

    print(f'[加载] 独立单信号编码器: dim={encoder_dim}, blocks={num_blocks}, len={signal_length}')

    encoder = SharedEncoder(
        encoder_dim=encoder_dim,
        num_heads=4,  # 安全默认值 (checkpoint 中由 state_dict 实际值覆盖)
        dropout_rate=0.1,
        channel_reduction=4,
        scalar_intermediate=32,
        num_blocks=num_blocks,
        signal_length=signal_length,
    )
    encoder.load_state_dict(state, strict=True)
    encoder.to(device)
    encoder.eval()

    n_params = sum(p.numel() for p in encoder.parameters())
    print(f'[加载] 成功! 参数: {n_params:,}')

    return SingleSignalEncoder(encoder)


# ═══════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='从 PhysicsGuidedSiameseNet 提取单信号编码器',
    )
    parser.add_argument('--checkpoint', type=str,
                        default='pgsn/outputs/best_model.pth',
                        help='完整模型 checkpoint 路径')
    parser.add_argument('--output', type=str,
                        default='pgsn/outputs/single_encoder.pth',
                        help='输出路径')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda/cpu, 默认自动)')
    parser.add_argument('--test', action='store_true',
                        help='提取后运行自测')

    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None

    wrapper = extract_and_save(args.checkpoint, args.output, device)

    if args.test:
        print('\n[自测] 运行推理测试...')
        # 随机波形
        test_wave = torch.randn(4, 8, 400)
        if device and device.type == 'cuda':
            test_wave = test_wave.cuda()

        wrapper.eval()
        with torch.no_grad():
            f_val = wrapper.get_f(test_wave)
            log_f = wrapper.get_log_f(test_wave)
            feat = wrapper.get_features(test_wave)

        print(f'  输入:  {test_wave.shape}')
        print(f'  f:     {f_val.squeeze(-1).cpu().numpy()}')
        print(f'  log_f: {log_f.squeeze(-1).cpu().numpy()}')
        print(f'  特征:  {feat.shape}')
        print('[自测] 通过!')


if __name__ == '__main__':
    main()
