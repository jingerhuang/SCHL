"""
Single-signal encoder — extract the SharedEncoder from a trained PhysicsGuidedSiameseNet,
used as a standalone model: input a single 8-channel waveform → output the heterogeneity coefficient f.

Extraction principle:
    PhysicsGuidedSiameseNet.sharedEncoder is a SharedEncoder instance,
    accepting (B, 8, 400) input and outputting (B, 1) log_f.
    f = exp(log_f) is the positive heterogeneity coefficient; larger values indicate stronger formation heterogeneity.

Usage:
    # 1) Extract from the full checkpoint and save the single-signal model
    python pgsn/single_signal_model.py --checkpoint pgsn/outputs/best_model.pth --output pgsn/outputs/single_encoder.pth

    # 2) Load and use in code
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

# Ensure pgsn/ itself is importable (model components are defined here)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Ensure the project root is importable (checkpoint pickle references pgsn.model etc.)
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from pgsn.model import SharedEncoder, PhysicsGuidedSiameseNet
from pgsn.compat import load_checkpoint


# ═══════════════════════════════════════════════════════════════════
#  Single-signal encoder — standalone wrapper equivalent to SharedEncoder
# ═══════════════════════════════════════════════════════════════════

class SingleSignalEncoder(nn.Module):
    """
    Single-signal heterogeneity encoder.

    Split out from PhysicsGuidedSiameseNet; accepts a single 8-channel dipole sonic waveform,
    outputs the log heterogeneity coefficient log_f ∈ (−∞, +∞).

    Forward pass:
        waveform (B, 8, 400)
          → PhysicsExtractor (56-channel physical features)
          → CNN Stem + PositionEmbedding
          → N × HybridEncoderBlock (CNN + MHA + SwiGLU)
          → AdaptiveFusionPool
          → ChannelGate
          → ScalarHead
          → log_f (B, 1)

    Physical meaning:
        f = exp(log_f) > 0 — heterogeneity coefficient
        Larger f means more heterogeneous bodies (fractures/vugs, etc.) in the formation and stronger heterogeneity.
    """

    def __init__(self, encoder: SharedEncoder):
        super().__init__()
        self.encoder = encoder
        # Cache to avoid recomputing on every access
        self._encoder_dim = None
        self._signal_length = None

    @property
    def encoder_dim(self) -> int:
        if self._encoder_dim is None:
            # Infer from the first layer of scalar_head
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
            x: (B, 8, L) single 8-channel waveform (L is usually 400)

        Returns:
            log_f: (B, 1) log heterogeneity coefficient
        """
        return self.encoder(x)

    @torch.no_grad()
    def get_f(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get the heterogeneity coefficient f = exp(log_f).

        Args:
            x: (B, 8, L)

        Returns:
            f: (B, 1) positive heterogeneity coefficient
        """
        self.eval()
        log_f = self.encoder(x)
        return torch.exp(log_f)

    @torch.no_grad()
    def get_log_f(self, x: torch.Tensor) -> torch.Tensor:
        """Get log_f."""
        self.eval()
        return self.encoder(x)

    @torch.no_grad()
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get the encoder's pooled features (for t-SNE visualization, etc.).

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
        Batch inference, returning a numpy array.

        Args:
            x: (N, 8, L) or (8, L) single waveform
            batch_size: inference batch size

        Returns:
            f_np: (N,) heterogeneity coefficients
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
#  Extraction / loading functions
# ═══════════════════════════════════════════════════════════════════

def extract_encoder_from_checkpoint(
    checkpoint_path: str,
    device: torch.device = None,
) -> SingleSignalEncoder:
    """
    Extract the SharedEncoder from a full-model checkpoint.

    Args:
        checkpoint_path: path to best_model.pth
        device: target device (None = choose automatically)

    Returns:
        SingleSignalEncoder (eval mode)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Load checkpoint
    ckpt = load_checkpoint(checkpoint_path, device=device)

    # 2. Rebuild model architecture parameters from the saved config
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

    # 3. Create the full model, then take out SharedEncoder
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

    # 4. Extract the sharedEncoder weights
    full_state = ckpt['model_state_dict']
    encoder_state = {}
    prefix = 'sharedEncoder.'
    for key, value in full_state.items():
        if key.startswith(prefix):
            encoder_state[key[len(prefix):]] = value

    # 5. Load into the standalone encoder
    full_model.sharedEncoder.load_state_dict(encoder_state, strict=True)
    full_model.sharedEncoder.to(device)
    full_model.sharedEncoder.eval()

    # 6. Deep-copy to detach from full_model
    import copy
    standalone_encoder = copy.deepcopy(full_model.sharedEncoder)
    del full_model  # free the full model's GPU memory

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
    Extract the single-signal encoder from a checkpoint and save it as a standalone file.

    Args:
        checkpoint_path: full-model checkpoint
        output_path: output path
        device: target device
    """
    wrapper = extract_encoder_from_checkpoint(checkpoint_path, device)

    # Save the standalone encoder's state_dict + metadata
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
    Load a saved single-signal encoder.

    Supports two formats:
      - standalone single_encoder.pth (saved by extract_and_save)
      - full best_model.pth (automatically extracts sharedEncoder)

    Args:
        model_path: model file path
        device: target device

    Returns:
        SingleSignalEncoder (eval mode)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = load_checkpoint(model_path, device=device)

    # Detect format: a full checkpoint's state_dict keys start with "sharedEncoder."
    _sd = ckpt.get('model_state_dict', {})
    if any(isinstance(k, str) and k.startswith('sharedEncoder.') for k in _sd):
        # Full checkpoint → extract
        print('[加载] 检测到完整模型 checkpoint，自动提取共享编码器...')
        return extract_encoder_from_checkpoint(model_path, device)

    # Standalone single_encoder format
    encoder_dim = ckpt.get('encoder_dim', 96)
    signal_length = ckpt.get('signal_length', 400)

    # Infer num_blocks (from the number of encoder_blocks in state_dict)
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
        num_heads=4,  # Safe default (overridden by actual values from state_dict in the checkpoint)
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
        # Random waveform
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
