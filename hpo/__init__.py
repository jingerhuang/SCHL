"""
hpo 模块 — 超参数自动优化 (HPO)。

基于 pgsn 训练逻辑, 使用 Optuna 框架自动化搜索最优超参数组合,
以验证集 AUPRC_norm 为优化目标, 支持自适应搜索范围扩展。

主要组件:
  - hpo_search:    Optuna 集成、目标函数、自适应搜索循环、CLI 入口
  - boundary:      搜索空间定义、边界检测器、范围扩展算法

使用方式:
    # 运行 HPO 搜索
    from hpo.hpo_search import run_hpo, train_with_best_config

    best_params, auprc_norm, best_config = run_hpo(n_trials=50, train_epochs=30)

    # 用最优配置训练最终模型
    model, final_auprc = train_with_best_config('outputs/best_config.json', epochs=100)

CLI 使用:
    python -m hpo.hpo_search --n-trials 50 --epochs 30
    python -m hpo.hpo_search --config best_config.json --epochs 100
"""

from hpo.boundary import (
    SearchDimension,
    BoundaryChecker,
    create_default_search_spaces,
)

from hpo.hpo_search import (
    run_hpo,
    train_with_best_config,
)

__all__ = [
    'SearchDimension',
    'BoundaryChecker',
    'create_default_search_spaces',
    'run_hpo',
    'train_with_best_config',
]
