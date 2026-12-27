"""
Hyperparameter optimization (HPO) main module — automated hyperparameter search based on Optuna.

Core features:
  1. Maximize validation AUPRC_norm by automatically searching for the best hyperparameter combination
  2. The search space covers key parameters such as learning rate, weight decay, loss weights, and noise-augmentation probabilities
  3. Boundary detection: if the optimum falls at the edge of the search range, automatically expand outward and re-search
  4. Output the best configuration and corresponding metrics; supports saving as a JSON config file

Usage:
    python -m hpo.hpo_search                          # use the default search space
    python -m hpo.hpo_search --n-trials 50 --epochs 30 # custom trial count and training epochs
    python -m hpo.hpo_search --config hpo/outputs/best_config.json --epochs 100  # retrain with the best config

Design principles:
  - Do not duplicate pgsn training logic: wrap pgsn.train.main(config) directly as the objective
  - Each trial uses its own output directory to avoid file conflicts
  - Support adaptive range expansion (up to 5 rounds) so the optimum never lies on a boundary
"""

import os
import sys
import time
import copy
import json
import logging
import argparse
from datetime import datetime
from typing import Dict, Optional, Tuple, Any

import optuna
from optuna.trial import TrialState
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pgsn.config import TrainConfig
from pgsn.train import main as train_main

from hpo.boundary import (
    SearchDimension,
    BoundaryChecker,
    create_default_search_spaces,
)


# ═══════════════════════════════════════════════════════════════════
#  Global configuration (shared across objective calls)
# ═══════════════════════════════════════════════════════════════════

# These variables are set in run_hpo and read in the objective
_HPO_CONTEXT = {
    'base_config': None,          # base TrainConfig
    'search_spaces': None,        # {name: SearchDimension}
    'train_epochs': 30,           # training epochs per trial
    'output_root': None,          # HPO output root directory
    'gpu_data_cache': None,       # (optional) preloaded GPU data to avoid repeated I/O
}


# ═══════════════════════════════════════════════════════════════════
#  Optuna objective (called once per trial)
# ═══════════════════════════════════════════════════════════════════

def _suggest_param(trial: optuna.Trial, dim: SearchDimension) -> float:
    """
    Suggest hyperparameters to Optuna according to the SearchDimension definitions.

    Supports both linear-scale and log-scale suggestions.
    """
    if dim.log_scale:
        return trial.suggest_float(dim.name, dim.low, dim.high, log=True)
    else:
        return trial.suggest_float(dim.name, dim.low, dim.high)


def _build_config_from_trial(trial: optuna.Trial,
                              base_config: TrainConfig,
                              search_spaces: Dict[str, SearchDimension],
                              train_epochs: int,
                              trial_output_dir: str) -> TrainConfig:
    """
    Build a TrainConfig from an Optuna trial.

    Args:
        trial: Optuna trial object
        base_config: base configuration (defaults for parameters not searched)
        search_spaces: search-space definitions
        train_epochs: training epochs per trial
        trial_output_dir: output directory for this trial

    Returns:
        Configured TrainConfig
    """
    config = copy.deepcopy(base_config)

    # Set trial-specific parameters
    config.epochs = train_epochs
    config.output_dir = trial_output_dir
    config.log_level = 'WARNING'       # reduce log verbosity
    config.log_file = 'trial.log'
    config.patience = max(10, train_epochs // 4)   # early-stopping patience proportional to training epochs
    config.progress_bar = True          # show the epoch progress bar inside the subprocess

    # Get search parameters from the trial
    param_map = {}
    for name, dim in search_spaces.items():
        val = _suggest_param(trial, dim)
        param_map[name] = val

        # Set directly on config (config attribute names match the search_spaces keys)
        # Note: do not use hasattr, because TrainConfig is a dataclass and
        # some parameters (e.g. noise-augmentation probabilities) are not predefined in the class body, so hasattr would wrongly return False
        setattr(config, name, val)

    # Extra constraint: mc_bottom_pct must be > mc_top_pct
    if 'mc_bottom_pct' in param_map and 'mc_top_pct' in param_map:
        if config.mc_bottom_pct <= config.mc_top_pct:
            config.mc_bottom_pct = config.mc_top_pct + 0.05

    # Store the parameter map for later logging
    trial.set_user_attr('param_map', json.dumps(param_map))

    return config


def objective(trial: optuna.Trial) -> float:
    """
    Optuna objective: run one training job and return validation AUPRC_norm.

    Wraps pgsn.train.main() with AUPRC_norm as the optimization objective.
    """
    ctx = _HPO_CONTEXT
    base_config = ctx['base_config']
    search_spaces = ctx['search_spaces']
    train_epochs = ctx['train_epochs']
    output_root = ctx['output_root']
    round_idx = ctx.get('round_idx', 1)

    # Create an independent output directory per trial (includes round number to avoid cross-round overwrites)
    trial_dir = os.path.join(output_root, f'round{round_idx}_trial_{trial.number:04d}')
    os.makedirs(trial_dir, exist_ok=True)

    # Build configuration
    config = _build_config_from_trial(
        trial, base_config, search_spaces, train_epochs, trial_dir)

    # Record the start time at the beginning of the trial
    t_start = time.time()

    try:
        # ---- Call the pgsn training main function ----
        # pgsn.train.main() returns (model, best_auprc_norm)
        _, auprc_norm = train_main(config)

        elapsed = time.time() - t_start
        trial.set_user_attr('train_time', elapsed)

        # Print key trial information to make progress easy to follow
        print(f'[Trial #{trial.number}] 完成, AUPRC_norm={auprc_norm:.4f}, 耗时={elapsed:.1f}s')

        # Optuna maximizes by default; higher AUPRC_norm is better
        return float(auprc_norm)

    except Exception as e:
        # Record failure information
        trial.set_user_attr('error', str(e))
        print(f'[Trial #{trial.number}] 失败: {e}')
        # Raise optuna.TrialPruned so the trial is skipped gracefully
        raise optuna.TrialPruned(f'Trial 失败: {e}')


# ═══════════════════════════════════════════════════════════════════
#  Adaptive search loop
# ═══════════════════════════════════════════════════════════════════

def _run_single_study(
    search_spaces: Dict[str, SearchDimension],
    n_trials: int,
    study_name: str,
    storage: Optional[str],
    seed: int,
) -> optuna.Study:
    """
    Run one round of an Optuna study.

    Args:
        search_spaces: current search space
        n_trials: number of trials
        study_name: study name
        storage: Optuna storage URL (None = in-memory mode)
        seed: random seed

    Returns:
        Completed optuna.Study
    """
    sampler = TPESampler(seed=seed, multivariate=True)
    pruner = MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=3,
        interval_steps=1,
    )

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        direction='maximize',       # maximize AUPRC_norm
        load_if_exists=False,
    )

    # Update the global search-space reference
    _HPO_CONTEXT['search_spaces'] = search_spaces

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,                   # serial execution (limited GPU memory)
        show_progress_bar=True,
    )

    return study


def _get_best_params(study: optuna.Study) -> Dict[str, float]:
    """Extract the best-hyperparameter dictionary from a completed study."""
    try:
        best_trial = study.best_trial
        param_map_str = best_trial.user_attrs.get('param_map', '{}')
        return json.loads(param_map_str)
    except ValueError:
        # No successful trial in the study
        return {}


def _print_study_summary(study: optuna.Study):
    """Print a summary of the study results."""
    print(f'\n{"="*60}')
    print(f'Study 结果摘要')
    print(f'{"="*60}')
    print(f'完成 Trial 数: {len(study.trials)}')
    print(f'成功 Trial 数: {len([t for t in study.trials if t.state == TrialState.COMPLETE])}')
    print(f'剪枝 Trial 数: {len([t for t in study.trials if t.state == TrialState.PRUNED])}')
    print(f'失败 Trial 数: {len([t for t in study.trials if t.state == TrialState.FAIL])}')
    print(f'\n最优 AUPRC_norm: {study.best_value:.4f}')
    print(f'最优 Trial: #{study.best_trial.number}')
    if 'train_time' in study.best_trial.user_attrs:
        print(f'训练耗时: {study.best_trial.user_attrs["train_time"]:.1f}s')
    print(f'{"="*60}')


def run_hpo(
    base_config: Optional[TrainConfig] = None,
    search_spaces: Optional[Dict[str, SearchDimension]] = None,
    n_trials: int = 50,
    train_epochs: int = 30,
    output_dir: Optional[str] = None,
    seed: int = 2024720707,
    boundary_threshold: float = 0.10,
    expand_factor: float = 2.0,
    max_adaptive_rounds: int = 5,
) -> Tuple[Dict[str, float], float, TrainConfig]:
    """
    Run the complete hyperparameter optimization pipeline.

    Pipeline:
      1. Create the search space (defaults cover 18 key hyperparameters)
      2. Run the Optuna study with AUPRC_norm as the maximization objective
      3. Check whether the best parameters lie near the search boundary
      4. If there are boundary issues, expand the search range and search again (up to max_adaptive_rounds rounds)
      5. Continue until all optima are stable strictly inside the ranges

    Args:
        base_config: base TrainConfig (uses pgsn defaults)
        search_spaces: custom search space (None = use the default)
        n_trials: number of Optuna trials per round
        train_epochs: training epochs per trial (20-50 suggested to speed up the search)
        output_dir: HPO output root directory (None = hpo/outputs/hpo_<timestamp>)
        seed: random seed
        boundary_threshold: boundary-detection threshold (default 10%)
        expand_factor: range expansion factor (default 2.0)
        max_adaptive_rounds: maximum number of adaptive rounds

    Returns:
        (best_params, best_auprc_norm, best_config):
            - best_params: best-hyperparameter dictionary
            - best_auprc_norm: corresponding AUPRC_norm
            - best_config: full TrainConfig containing the best parameters
    """
    # ---- Initialization ----
    if base_config is None:
        base_config = TrainConfig()

    if search_spaces is None:
        search_spaces = create_default_search_spaces()

    if output_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join(
            os.path.dirname(__file__), 'outputs', f'hpo_{timestamp}')

    os.makedirs(output_dir, exist_ok=True)

    # Set the global context
    _HPO_CONTEXT['base_config'] = base_config
    _HPO_CONTEXT['search_spaces'] = search_spaces
    _HPO_CONTEXT['train_epochs'] = train_epochs
    _HPO_CONTEXT['output_root'] = output_dir

    # ---- Set up logging ----
    log_path = os.path.join(output_dir, 'hpo.log')
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = logging.getLogger('HPO')
    logger.info(f'HPO 输出目录: {output_dir}')
    logger.info(f'搜索维度数: {len(search_spaces)}')
    logger.info(f'每轮 Trial 数: {n_trials}')
    logger.info(f'每个 Trial 训练轮数: {train_epochs}')
    logger.info(f'边界阈值: {boundary_threshold*100:.0f}%')
    logger.info(f'最大自适应轮数: {max_adaptive_rounds}')

    # ---- Boundary checker ----
    checker = BoundaryChecker(
        threshold_ratio=boundary_threshold,
        expand_factor=expand_factor,
        max_rounds=max_adaptive_rounds,
    )

    # ---- Adaptive search loop ----
    best_params = None
    best_auprc_norm = -float('inf')
    all_studies = []

    for round_idx in range(1, max_adaptive_rounds + 1):
        print(f'\n{"#"*60}')
        print(f'#  自适应搜索轮次: {round_idx}/{max_adaptive_rounds}')
        print(f'{"#"*60}')

        # Print the current search space
        print(f'\n当前搜索空间 ({len(search_spaces)} 维度):')
        for name, dim in search_spaces.items():
            print(f'  {dim}')

        # Set the current round (used by the objective)
        _HPO_CONTEXT['round_idx'] = round_idx

        # Run the study
        study_name = f'hpo_round_{round_idx}'
        study = _run_single_study(
            search_spaces=search_spaces,
            n_trials=n_trials,
            study_name=study_name,
            storage=None,
            seed=seed + round_idx,  # different seed each round
        )
        all_studies.append(study)

        # Extract the best parameters
        round_best_params = _get_best_params(study)
        round_best_value = study.best_value

        print(f'\n第 {round_idx} 轮最优 AUPRC_norm: {round_best_value:.4f}')

        # ---- Save this round's best_config immediately (prevent overwrite or loss on interruption) ----
        round_config = _build_final_config(base_config, round_best_params)
        round_config_path = os.path.join(output_dir, f'best_config_round{round_idx}.json')
        round_config.save(round_config_path)
        print(f'本轮最优配置已保存至: {round_config_path}')

        # Update the global optimum
        if round_best_value > best_auprc_norm:
            best_auprc_norm = round_best_value
            best_params = round_best_params

        # ---- Boundary detection ----
        boundary_issues = checker.check_all(search_spaces, round_best_params)
        checker.print_report(search_spaces, round_best_params, boundary_issues)

        if not boundary_issues:
            print('✓ 所有最优参数均在安全区间内，搜索完成!')
            break

        print(f'! 发现 {len(boundary_issues)} 个维度存在边界问题，扩展搜索范围...')
        search_spaces = checker.expand_spaces(search_spaces, boundary_issues)

    else:
        print(f'\n⚠ 已达到最大自适应轮数 ({max_adaptive_rounds}), 搜索终止。')
        print('  当前最优参数可能存在边界问题，请考虑手动调整搜索范围。')

    # ---- Print the best results ----
    print(f'\n{"="*60}')
    print(f'HPO 搜索完成!')
    print(f'{"="*60}')
    print(f'最优 AUPRC_norm: {best_auprc_norm:.4f}')
    print(f'\n最优超参数配置:')
    for name in sorted(best_params.keys()):
        dim = search_spaces.get(name)
        desc = f'  # {dim.description}' if dim and dim.description else ''
        print(f'  {name}: {best_params[name]:.6e}{desc}')

    # Build the full configuration
    best_config = _build_final_config(base_config, best_params)
    best_config.epochs = base_config.epochs  # restore the original epochs (for subsequent full training)

    # ---- Save the best configuration ----
    config_path = os.path.join(output_dir, 'best_config.json')
    best_config.save(config_path)
    print(f'\n最优配置已保存至: {config_path}')

    # Save the full result summary
    summary = {
        'best_auprc_norm': best_auprc_norm,
        'best_params': best_params,
        'search_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_rounds': len(all_studies),
        'total_trials': sum(len(s.trials) for s in all_studies),
        'train_epochs_per_trial': train_epochs,
        'boundary_threshold': boundary_threshold,
        'search_spaces_final': {
            name: {
                'low': dim.low, 'high': dim.high,
                'log_scale': dim.log_scale,
                'expansion_count': dim._expansion_count,
            }
            for name, dim in search_spaces.items()
        },
        'study_summaries': [
            {
                'round': i + 1,
                'n_trials': len(s.trials),
                'best_value': s.best_value,
                'best_trial': s.best_trial.number,
            }
            for i, s in enumerate(all_studies)
        ],
    }
    summary_path = os.path.join(output_dir, 'hpo_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'搜索摘要已保存至: {summary_path}')

    return best_params, best_auprc_norm, best_config


def _build_final_config(base_config: TrainConfig,
                         best_params: Dict[str, float]) -> TrainConfig:
    """Build the full TrainConfig from the best parameters."""
    config = copy.deepcopy(base_config)

    for name, val in best_params.items():
        setattr(config, name, val)

    return config


# ═══════════════════════════════════════════════════════════════════
#  Convenience function: train the final model with the best config
# ═══════════════════════════════════════════════════════════════════

def train_with_best_config(
    best_config_path: str,
    output_dir: Optional[str] = None,
    epochs: Optional[int] = None,
) -> Tuple[Any, float]:
    """
    Load the best configuration and run full training.

    Args:
        best_config_path: path to the best-config JSON file
        output_dir: output directory (overrides the setting in the config file)
        epochs: training epochs (overrides the setting in the config file)

    Returns:
        (model, best_auprc_norm)
    """
    config = TrainConfig.load(best_config_path)

    if output_dir is not None:
        config.output_dir = output_dir
    if epochs is not None:
        config.epochs = epochs

    # Full training uses the INFO log level
    config.log_level = 'INFO'
    config.save_best = True
    config.patience = max(15, config.epochs // 6)

    return train_main(config)


# ═══════════════════════════════════════════════════════════════════
#  CLI entry point
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='SCHL 超参数自动优化 (HPO) — 基于 Optuna',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 运行 HPO 搜索 (默认 50 trials, 每 trial 30 epochs)
  python -m hpo.hpo_search

  # 自定义 trial 数和训练轮数
  python -m hpo.hpo_search --n-trials 30 --epochs 40

  # 从已有最优配置开始完整训练
  python -m hpo.hpo_search --config hpo/outputs/hpo_xxx/best_config.json --epochs 100

  # 指定输出目录和随机种子
  python -m hpo.hpo_search --output hpo/outputs/my_hpo --seed 42
        """,
    )

    # Mode selection
    parser.add_argument('--config', type=str, default=None,
                        help='从最优配置 JSON 文件运行完整训练 (跳过 HPO 搜索)')

    # HPO search parameters
    parser.add_argument('--n-trials', type=int, default=50,
                        help='每个自适应轮次的 Optuna trial 数 (默认 50)')
    parser.add_argument('--epochs', type=int, default=30,
                        help='HPO 搜索阶段每 trial 训练轮数 (默认 30)')
    parser.add_argument('--output', type=str, default=None,
                        help='HPO 输出根目录 (默认 hpo/outputs/hpo_<timestamp>)')
    parser.add_argument('--seed', type=int, default=2024720707,
                        help='随机种子')

    # Boundary-detection parameters
    parser.add_argument('--boundary-threshold', type=float, default=0.10,
                        help='边界检测阈值 (默认 0.10 = 10%%)')
    parser.add_argument('--expand-factor', type=float, default=2.0,
                        help='搜索范围扩展因子 (默认 2.0)')
    parser.add_argument('--max-rounds', type=int, default=5,
                        help='最大自适应轮数 (默认 5)')

    args = parser.parse_args()

    # ---- Mode 1: train the final model from a config ----
    if args.config:
        print(f'从配置训练最终模型: {args.config}')
        model, auprc_norm = train_with_best_config(
            args.config,
            output_dir=args.output,
            epochs=args.epochs,
        )
        print(f'\n训练完成! 最优 AUPRC_norm: {auprc_norm:.4f}')
        return

    # ---- Mode 2: run HPO search ----
    print('=' * 60)
    print('SCHL 超参数自动优化 (HPO)')
    print(f'启动时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print('=' * 60)

    base_config = TrainConfig()
    search_spaces = create_default_search_spaces()

    print(f'\n搜索空间维度: {len(search_spaces)}')
    print('搜索参数:')
    for name, dim in search_spaces.items():
        print(f'  {dim}')

    best_params, best_auprc_norm, best_config = run_hpo(
        base_config=base_config,
        search_spaces=search_spaces,
        n_trials=args.n_trials,
        train_epochs=args.epochs,
        output_dir=args.output,
        seed=args.seed,
        boundary_threshold=args.boundary_threshold,
        expand_factor=args.expand_factor,
        max_adaptive_rounds=args.max_rounds,
    )

    print(f'\n全部完成! 最优 AUPRC_norm: {best_auprc_norm:.4f}')


if __name__ == '__main__':
    main()
