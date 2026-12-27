"""
训练配置管理 — 所有超参数集中定义，支持命令行/JSON 覆盖。

超参来源 (分阶段 HPO):
  - 模型/损失/优化器: HPO Round1 最优 (AUPRC_norm=0.5804)
  - 噪声增强概率:    HPO Round2 最优, frequency_masking_prob 手动置零
"""
from dataclasses import dataclass, field
from typing import Optional, List
import json
import os


@dataclass
class TrainConfig:
    """半监督训练配置，所有超参数集中管理。"""

    # ---- 路径 ----
    # 数据目录位于仓库根目录 data/ 下 (不随仓库发布, 见 data/README.md)
    data_root: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    output_dir: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'outputs')
    train_dir: str = 'trainDatas'
    val_dir: str = 'validateDatas'
    no_label_dir: str = 'no_label'
    test_dir: str = 'testDatas'

    # ---- 模型结构 ----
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

    # ---- 训练超参数 ----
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

    # ---- 损失权重 (V3 风格五组件) ----
    lambda_smoothness_pre: float = 0.3965571978515854
    lambda_smoothness_post: float = 0.4289151832742591
    lambda_contrastive: float = 0.7889743794033885
    lambda_push: float = 0.4414822308296158
    lambda_r_reg: float = 0.05
    lambda_domain: float = 0.21197475519024006

    # ---- 损失内部参数 ----
    push_pos_scale: float = 7.268557122929698
    contrastive_margin: float = 0.39520236987612356
    r_soft_cap: float = 5.0

    # ---- MC Dropout 伪标签参数 ----
    mc_top_pct: float = 0.09948719875691982
    mc_bottom_pct: float = 0.35221676505824995
    mc_n_forward: int = 2

    # ---- 噪声增强 (HPO Round1 默认值, 未参与搜索) ----
    amplitude_noise_prob: float = 0.3
    channel_dropout_prob: float = 0.2
    time_warping_prob: float = 0.2
    time_jitter_prob: float = 0.3
    amplitude_scaling_prob: float = 0.4
    frequency_masking_prob: float = 0.2

    # ---- 数据平衡 (迁移自 V3) ----
    simulation_ratio: float = 0.5     # 仿真数据占总采样预算的比例
    ramp_epochs: int = 40               # 无标签权重 ramp-up 轮数
    max_unsup_weight: float = 0.098     # 无标签样本最大采样权重

    # ---- 早停与保存 ----
    patience: int = 15
    save_best: bool = True
    best_model_name: str = 'best_model.pth'

    # ---- 设备与随机种子 ----
    device: str = 'cuda'
    seed: int = 2024720707

    # ---- 日志 ----
    log_file: str = 'train.log'
    log_level: str = 'INFO'

    # ---- 进度条 ----
    progress_bar: bool = True      # 是否在训练循环中显示 tqdm 进度条

    # ---- 域映射 (运行时自动构建) ----
    num_domains: int = 0
    domain_name_map: dict = field(default_factory=dict)

    def save(self, path: str):
        """保存配置到 JSON 文件。"""
        d = {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(d, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'TrainConfig':
        """从 JSON 文件加载配置（覆盖默认值）。"""
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def update(self, **kwargs):
        """命令行风格覆盖: config.update(epochs=200, lr=5e-5)。"""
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
    """获取带默认值的配置，支持命令行覆盖。"""
    cfg = TrainConfig()
    cfg.update(**overrides)
    return cfg
