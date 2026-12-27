"""
Training configuration management — all hyperparameters are defined centrally and can be overridden via command line/JSON.

Hyperparameter sources (staged HPO):
  - Model/loss/optimizer: HPO Round1 best (AUPRC_norm=0.5804)
  - Noise augmentation probabilities:    HPO Round2 best, frequency_masking_prob manually set to zero
"""
from dataclasses import dataclass, field
from typing import Optional, List
import json
import os


@dataclass
class TrainConfig:
    """Semi-supervised training configuration; all hyperparameters managed centrally."""

    # ---- Paths ----
    # Data directory lives under data/ at the repository root (not distributed with the repo, see data/README.md)
    data_root: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    output_dir: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'outputs')
    train_dir: str = 'trainDatas'
    val_dir: str = 'validateDatas'
    no_label_dir: str = 'no_label'
    test_dir: str = 'testDatas'

    # ---- Model architecture ----
    encoder_dim: int = 96
    num_heads: int = 4
    dropout_rate: float = 0.1694574846566584
    channel_reduction: int = 4
    scalar_intermediate: int = 32
    num_encoder_blocks: int = 4
    dt: float = 0.000036
    use_domain_adversarial: bool = True
    domain_classifier_hidden: int = 64
    grl_lambda: float = 0.528335973494509

    # ---- Training hyperparameters ----
    epochs: int = 300
    batch_size_labeled: int = 128
    batch_size_unlabeled: int = 256
    learning_rate: float = 0.0039985235014202486
    weight_decay: float = 0.007747002169228283
    warmup_epochs: int = 5
    T_0: int = 30
    T_mult: int = 2
    eta_min: float = 1e-6
    scheduler_type: str = 'cosine_restarts'
    grad_clip_norm: float = 1.0

    # ---- Loss weights (V3-style five components) ----
    lambda_smoothness_pre: float = 0.3965571978515854
    lambda_smoothness_post: float = 0.4289151832742591
    lambda_contrastive: float = 0.7889743794033885
    lambda_push: float = 0.4414822308296158
    lambda_r_reg: float = 0.05
    lambda_domain: float = 0.21197475519024006

    # ---- Loss internal parameters ----
    push_pos_scale: float = 7.268557122929698
    contrastive_margin: float = 0.39520236987612356
    r_soft_cap: float = 5.0

    # ---- MC Dropout pseudo-label parameters ----
    mc_top_pct: float = 0.09948719875691982
    mc_bottom_pct: float = 0.35221676505824995
    mc_n_forward: int = 2

    # ---- Noise augmentation (HPO Round1 defaults, not searched) ----
    amplitude_noise_prob: float = 0.3
    channel_dropout_prob: float = 0.2
    time_warping_prob: float = 0.2
    time_jitter_prob: float = 0.3
    amplitude_scaling_prob: float = 0.4
    frequency_masking_prob: float = 0.2

    # ---- Data balancing (migrated from V3) ----
    simulation_ratio: float = 0.5     # Fraction of simulation data in the total sampling budget
    ramp_epochs: int = 40               # Number of epochs for unlabeled-weight ramp-up
    max_unsup_weight: float = 0.098     # Maximum sampling weight for unlabeled samples

    # ---- Early stopping and saving ----
    patience: int = 15
    save_best: bool = True
    best_model_name: str = 'best_model.pth'

    # ---- Device and random seed ----
    device: str = 'cuda'
    seed: int = 2024720707

    # ---- Logging ----
    log_file: str = 'train.log'
    log_level: str = 'INFO'

    # ---- Progress bar ----
    progress_bar: bool = True      # Whether to show a tqdm progress bar in the training loop

    # ---- Domain mapping (built automatically at runtime) ----
    num_domains: int = 0
    domain_name_map: dict = field(default_factory=dict)

    def save(self, path: str):
        """Save configuration to a JSON file."""
        d = {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(d, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'TrainConfig':
        """Load configuration from a JSON file (overriding defaults)."""
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def update(self, **kwargs):
        """Command-line style override: config.update(epochs=200, lr=5e-5)."""
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self

    def __repr__(self) -> str:
        lines = ['TrainConfig:']
        for k, v in sorted(self.__dict__.items()):
            if not k.startswith('_'):
                lines.append(f'  {k}: {v}')
        return '\n'.join(lines)


def default_config(**overrides) -> TrainConfig:
    """Get a configuration with default values, supporting command-line overrides."""
    cfg = TrainConfig()
    cfg.update(**overrides)
    return cfg
