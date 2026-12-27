"""
超参数优化 (HPO) 主模块 — 基于 Optuna 的自动化超参数搜索。

核心功能:
  1. 以验证集 AUPRC_norm 为优化目标, 自动搜索最优超参数组合
  2. 搜索空间覆盖学习率、权重衰减、损失权重、噪声增强概率等关键参数
  3. 边界检测: 若最优值落在搜索范围边缘, 自动向外扩展并重新搜索
  4. 输出最优配置及对应指标, 支持保存为 JSON 配置文件

使用方式:
    python -m hpo.hpo_search                          # 使用默认搜索空间
    python -m hpo.hpo_search --n-trials 50 --epochs 30 # 自定义 trial 数和训练轮数
    python -m hpo.hpo_search --config hpo/outputs/best_config.json --epochs 100  # 用最优配置重训练

设计原则:
  - 不重复 pgsn 训练逻辑: 直接包装 pgsn.train.main(config) 作为目标函数
  - 每个 trial 使用独立的输出目录, 避免文件冲突
  - 支持自适应范围扩展 (最多 5 轮), 确保最优参数不落在边界上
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

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pgsn.config import TrainConfig
from pgsn.train import main as train_main

from hpo.boundary import (
    SearchDimension,
    BoundaryChecker,
    create_default_search_spaces,
)


# ═══════════════════════════════════════════════════════════════════
#  全局配置 (在 objective 函数间共享)
# ═══════════════════════════════════════════════════════════════════

# 这些变量在 run_hpo 中设置, 在 objective 中读取
_HPO_CONTEXT = {
    'base_config': None,          # 基础 TrainConfig
    'search_spaces': None,        # {name: SearchDimension}
    'train_epochs': 30,           # 每个 trial 的训练轮数
    'output_root': None,          # HPO 输出根目录
    'gpu_data_cache': None,       # (可选) 预加载的 GPU 数据, 避免重复 I/O
}


# ═══════════════════════════════════════════════════════════════════
#  Optuna 目标函数 (每个 trial 调用一次)
# ═══════════════════════════════════════════════════════════════════

def _suggest_param(trial: optuna.Trial, dim: SearchDimension) -> float:
    """
    根据 SearchDimension 定义向 Optuna 建议超参数。

    支持线性尺度和对数尺度两种建议方式。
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
    从 Optuna trial 构建 TrainConfig。

    Args:
        trial: Optuna trial 对象
        base_config: 基础配置 (提供未搜索参数的默认值)
        search_spaces: 搜索空间定义
        train_epochs: 每个 trial 的训练轮数
        trial_output_dir: 本 trial 的输出目录

    Returns:
        配置好的 TrainConfig
    """
    config = copy.deepcopy(base_config)

    # 设置 trial 专用参数
    config.epochs = train_epochs
    config.output_dir = trial_output_dir
    config.log_level = 'WARNING'       # 减少日志输出
    config.log_file = 'trial.log'
    config.patience = max(10, train_epochs // 4)   # 早停 patience 与训练轮数成比例
    config.progress_bar = True          # 子过程内显示 epoch 进度条

    # 从 trial 获取搜索参数
    param_map = {}
    for name, dim in search_spaces.items():
        val = _suggest_param(trial, dim)
        param_map[name] = val

        # 直接设置到 config 上 (config 属性名与 search_spaces key 一致)
        # 注意: 不使用 hasattr 检查, 因为 TrainConfig 是 dataclass,
        # 部分参数（如噪声增强概率）未在类体中预定义, hasattr 会误判为 False
        setattr(config, name, val)

    # 额外约束: mc_bottom_pct 必须 > mc_top_pct
    if 'mc_bottom_pct' in param_map and 'mc_top_pct' in param_map:
        if config.mc_bottom_pct <= config.mc_top_pct:
            config.mc_bottom_pct = config.mc_top_pct + 0.05

    # 存储参数映射以便后续记录
    trial.set_user_attr('param_map', json.dumps(param_map))

    return config


def objective(trial: optuna.Trial) -> float:
    """
    Optuna 目标函数: 运行一次训练, 返回验证集 AUPRC_norm。

    包装 pgsn.train.main(), 以 AUPRC_norm 为优化目标。
    """
    ctx = _HPO_CONTEXT
    base_config = ctx['base_config']
    search_spaces = ctx['search_spaces']
    train_epochs = ctx['train_epochs']
    output_root = ctx['output_root']
    round_idx = ctx.get('round_idx', 1)

    # 为每个 trial 创建独立输出目录 (含轮次号, 避免跨轮覆盖)
    trial_dir = os.path.join(output_root, f'round{round_idx}_trial_{trial.number:04d}')
    os.makedirs(trial_dir, exist_ok=True)

    # 构建配置
    config = _build_config_from_trial(
        trial, base_config, search_spaces, train_epochs, trial_dir)

    # 在 trial 开始时短暂记录
    t_start = time.time()

    try:
        # ---- 调用 pgsn 训练主函数 ----
        # pgsn.train.main() 返回 (model, best_auprc_norm)
        _, auprc_norm = train_main(config)

        elapsed = time.time() - t_start
        trial.set_user_attr('train_time', elapsed)

        # 打印本 trial 的关键信息，方便观察进度
        print(f'[Trial #{trial.number}] 完成, AUPRC_norm={auprc_norm:.4f}, 耗时={elapsed:.1f}s')

        # Optuna 默认最大化, AUPRC_norm 越大越好
        return float(auprc_norm)

    except Exception as e:
        # 记录失败信息
        trial.set_user_attr('error', str(e))
        print(f'[Trial #{trial.number}] 失败: {e}')
        # 引发 optuna.TrialPruned 使其优雅跳过
        raise optuna.TrialPruned(f'Trial 失败: {e}')


# ═══════════════════════════════════════════════════════════════════
#  自适应搜索循环
# ═══════════════════════════════════════════════════════════════════

def _run_single_study(
    search_spaces: Dict[str, SearchDimension],
    n_trials: int,
    study_name: str,
    storage: Optional[str],
    seed: int,
) -> optuna.Study:
    """
    运行单轮 Optuna study。

    Args:
        search_spaces: 当前搜索空间
        n_trials: trial 数量
        study_name: study 名称
        storage: Optuna storage URL (None = 内存模式)
        seed: 随机种子

    Returns:
        完成的 optuna.Study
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
        direction='maximize',       # AUPRC_norm 最大化
        load_if_exists=False,
    )

    # 更新全局搜索空间引用
    _HPO_CONTEXT['search_spaces'] = search_spaces

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,                   # 串行执行 (GPU 显存有限)
        show_progress_bar=True,
    )

    return study


def _get_best_params(study: optuna.Study) -> Dict[str, float]:
    """从完成的 study 中提取最优超参数字典。"""
    try:
        best_trial = study.best_trial
        param_map_str = best_trial.user_attrs.get('param_map', '{}')
        return json.loads(param_map_str)
    except ValueError:
        # study 中没有成功的 trial
        return {}


def _print_study_summary(study: optuna.Study):
    """打印 study 结果摘要。"""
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
    运行完整的超参数优化流程。

    流程:
      1. 创建搜索空间 (默认覆盖 18 个关键超参数)
      2. 运行 Optuna study, 以 AUPRC_norm 为最大化目标
      3. 检查最优参数是否落在边界附近
      4. 若有边界问题, 扩展搜索范围并重新搜索 (最多 max_adaptive_rounds 轮)
      5. 直到所有最优值稳定在区间内部

    Args:
        base_config: 基础 TrainConfig (使用 pgsn 默认值)
        search_spaces: 自定义搜索空间 (None = 使用默认)
        n_trials: 每轮 Optuna study 的 trial 数量
        train_epochs: 每个 trial 的训练轮数 (建议 20-50 以加速搜索)
        output_dir: HPO 输出根目录 (None = hpo/outputs/hpo_<timestamp>)
        seed: 随机种子
        boundary_threshold: 边界检测阈值 (默认 10%)
        expand_factor: 范围扩展因子 (默认 2.0)
        max_adaptive_rounds: 最大自适应轮数

    Returns:
        (best_params, best_auprc_norm, best_config):
            - best_params: 最优超参数字典
            - best_auprc_norm: 对应的 AUPRC_norm
            - best_config: 包含最优参数的完整 TrainConfig
    """
    # ---- 初始化 ----
    if base_config is None:
        base_config = TrainConfig()

    if search_spaces is None:
        search_spaces = create_default_search_spaces()

    if output_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join(
            os.path.dirname(__file__), 'outputs', f'hpo_{timestamp}')

    os.makedirs(output_dir, exist_ok=True)

    # 设置全局上下文
    _HPO_CONTEXT['base_config'] = base_config
    _HPO_CONTEXT['search_spaces'] = search_spaces
    _HPO_CONTEXT['train_epochs'] = train_epochs
    _HPO_CONTEXT['output_root'] = output_dir

    # ---- 设置日志 ----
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

    # ---- 边界检测器 ----
    checker = BoundaryChecker(
        threshold_ratio=boundary_threshold,
        expand_factor=expand_factor,
        max_rounds=max_adaptive_rounds,
    )

    # ---- 自适应搜索循环 ----
    best_params = None
    best_auprc_norm = -float('inf')
    all_studies = []

    for round_idx in range(1, max_adaptive_rounds + 1):
        print(f'\n{"#"*60}')
        print(f'#  自适应搜索轮次: {round_idx}/{max_adaptive_rounds}')
        print(f'{"#"*60}')

        # 打印当前搜索空间
        print(f'\n当前搜索空间 ({len(search_spaces)} 维度):')
        for name, dim in search_spaces.items():
            print(f'  {dim}')

        # 设置当前轮次 (供 objective 使用)
        _HPO_CONTEXT['round_idx'] = round_idx

        # 运行 study
        study_name = f'hpo_round_{round_idx}'
        study = _run_single_study(
            search_spaces=search_spaces,
            n_trials=n_trials,
            study_name=study_name,
            storage=None,
            seed=seed + round_idx,  # 每轮不同种子
        )
        all_studies.append(study)

        # 提取最优参数
        round_best_params = _get_best_params(study)
        round_best_value = study.best_value

        print(f'\n第 {round_idx} 轮最优 AUPRC_norm: {round_best_value:.4f}')

        # ---- 每轮立即保存本轮的 best_config (防止后续轮次覆盖或中断丢失) ----
        round_config = _build_final_config(base_config, round_best_params)
        round_config_path = os.path.join(output_dir, f'best_config_round{round_idx}.json')
        round_config.save(round_config_path)
        print(f'本轮最优配置已保存至: {round_config_path}')

        # 更新全局最优
        if round_best_value > best_auprc_norm:
            best_auprc_norm = round_best_value
            best_params = round_best_params

        # ---- 边界检测 ----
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

    # ---- 输出最优结果 ----
    print(f'\n{"="*60}')
    print(f'HPO 搜索完成!')
    print(f'{"="*60}')
    print(f'最优 AUPRC_norm: {best_auprc_norm:.4f}')
    print(f'\n最优超参数配置:')
    for name in sorted(best_params.keys()):
        dim = search_spaces.get(name)
        desc = f'  # {dim.description}' if dim and dim.description else ''
        print(f'  {name}: {best_params[name]:.6e}{desc}')

    # 构建完整配置
    best_config = _build_final_config(base_config, best_params)
    best_config.epochs = base_config.epochs  # 恢复原始 epochs（用于后续完整训练）

    # ---- 保存最优配置 ----
    config_path = os.path.join(output_dir, 'best_config.json')
    best_config.save(config_path)
    print(f'\n最优配置已保存至: {config_path}')

    # 保存完整结果摘要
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
    """根据最优参数构建完整的 TrainConfig。"""
    config = copy.deepcopy(base_config)

    for name, val in best_params.items():
        setattr(config, name, val)

    return config


# ═══════════════════════════════════════════════════════════════════
#  便捷函数: 使用最优配置训练最终模型
# ═══════════════════════════════════════════════════════════════════

def train_with_best_config(
    best_config_path: str,
    output_dir: Optional[str] = None,
    epochs: Optional[int] = None,
) -> Tuple[Any, float]:
    """
    加载最优配置并运行完整训练。

    Args:
        best_config_path: 最优配置 JSON 文件路径
        output_dir: 输出目录 (覆盖配置文件中的设置)
        epochs: 训练轮数 (覆盖配置文件中的设置)

    Returns:
        (model, best_auprc_norm)
    """
    config = TrainConfig.load(best_config_path)

    if output_dir is not None:
        config.output_dir = output_dir
    if epochs is not None:
        config.epochs = epochs

    # 完整训练使用 INFO 日志级别
    config.log_level = 'INFO'
    config.save_best = True
    config.patience = max(15, config.epochs // 6)

    return train_main(config)


# ═══════════════════════════════════════════════════════════════════
#  CLI 入口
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

    # 模式选择
    parser.add_argument('--config', type=str, default=None,
                        help='从最优配置 JSON 文件运行完整训练 (跳过 HPO 搜索)')

    # HPO 搜索参数
    parser.add_argument('--n-trials', type=int, default=50,
                        help='每个自适应轮次的 Optuna trial 数 (默认 50)')
    parser.add_argument('--epochs', type=int, default=30,
                        help='HPO 搜索阶段每 trial 训练轮数 (默认 30)')
    parser.add_argument('--output', type=str, default=None,
                        help='HPO 输出根目录 (默认 hpo/outputs/hpo_<timestamp>)')
    parser.add_argument('--seed', type=int, default=2024720707,
                        help='随机种子')

    # 边界检测参数
    parser.add_argument('--boundary-threshold', type=float, default=0.10,
                        help='边界检测阈值 (默认 0.10 = 10%%)')
    parser.add_argument('--expand-factor', type=float, default=2.0,
                        help='搜索范围扩展因子 (默认 2.0)')
    parser.add_argument('--max-rounds', type=int, default=5,
                        help='最大自适应轮数 (默认 5)')

    args = parser.parse_args()

    # ---- 模式 1: 从配置训练最终模型 ----
    if args.config:
        print(f'从配置训练最终模型: {args.config}')
        model, auprc_norm = train_with_best_config(
            args.config,
            output_dir=args.output,
            epochs=args.epochs,
        )
        print(f'\n训练完成! 最优 AUPRC_norm: {auprc_norm:.4f}')
        return

    # ---- 模式 2: 运行 HPO 搜索 ----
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
