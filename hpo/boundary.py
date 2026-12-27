"""
Boundary detection and adaptive search-range expansion module.

Used during Optuna hyperparameter optimization:
1. Check whether the best hyperparameters lie near the search-range boundary
2. If they lie near the boundary, automatically expand the search range outward
3. Support multiple iterations until the optima stabilize inside the intervals

Usage:
    from hpo.boundary import BoundaryChecker

    checker = BoundaryChecker(threshold_ratio=0.10, expand_factor=2.0)
    boundary_issues = checker.check(search_spaces, best_params)
    if boundary_issues:
        new_spaces = checker.expand_spaces(search_spaces, boundary_issues)
"""

import copy
import math
from typing import Dict, List, Optional, Tuple, Any


# ═══════════════════════════════════════════════════════════════════
#  Search-space definition
# ═══════════════════════════════════════════════════════════════════

class SearchDimension:
    """Configuration for a single search dimension, including its value range, suggestion type, and range-expansion logic."""

    def __init__(self, name: str, low: float, high: float,
                 log_scale: bool = False,
                 description: str = ''):
        """
        Args:
            name: parameter name (matches a TrainConfig attribute name)
            low: lower bound
            high: upper bound
            log_scale: whether to suggest on a log scale
            description: parameter description
        """
        self.name = name
        self.low = low
        self.high = high
        self.log_scale = log_scale
        self.description = description
        self._original_low = low
        self._original_high = high
        self._expansion_count = 0
        self._max_expansions = 3  # at most 3 expansions

    @property
    def range_len(self) -> float:
        return self.high - self.low

    @property
    def can_expand(self) -> bool:
        return self._expansion_count < self._max_expansions

    def expand(self, direction: str, expand_factor: float = 2.0):
        """
        Expand the search range in the specified direction.

        Args:
            direction: 'low', 'high', or 'both'
            expand_factor: expansion factor (new range length = old length × expand_factor)
        """
        if not self.can_expand:
            return

        old_range = self.range_len
        new_range = old_range * expand_factor
        expansion = (new_range - old_range) / 2.0

        if direction == 'low':
            self.low = self.low - expansion * 2
            # Safe clipping for the lower bound when log_scale is used
            if self.log_scale and self.low <= 0:
                self.low = max(self._original_low * 0.01, 1e-12)
            # Protect the lower bound >= 0 for non-negative parameters (e.g. probabilities)
            if not self.log_scale and self._original_low >= 0 and self.low < 0:
                self.low = 0.0
        elif direction == 'high':
            self.high = self.high + expansion * 2
            # Protect the upper bound <= 1.0 for probability-type parameters (if the original upper bound was 1.0)
            if self._original_high <= 1.0 and self.high > 1.0:
                self.high = 1.0
        elif direction == 'both':
            self.low = self.low - expansion
            self.high = self.high + expansion
            if self.log_scale and self.low <= 0:
                self.low = max(self._original_low * 0.01, 1e-12)
            if not self.log_scale and self._original_low >= 0 and self.low < 0:
                self.low = 0.0
            if self._original_high <= 1.0 and self.high > 1.0:
                self.high = 1.0

        self._expansion_count += 1

    def reset(self):
        """Reset to the original range."""
        self.low = self._original_low
        self.high = self._original_high
        self._expansion_count = 0

    def __repr__(self):
        return (f"SearchDimension({self.name}: [{self.low:.2e}, {self.high:.2e}]"
                f"{' (log)' if self.log_scale else ''}"
                f" {'[EXPANDED]' if self._expansion_count > 0 else ''})")


# ═══════════════════════════════════════════════════════════════════
#  Boundary checker
# ═══════════════════════════════════════════════════════════════════

class BoundaryChecker:
    """
    Controller for boundary detection and range expansion.

    After each Optuna study completes:
      1. For each search dimension, check whether the best value is within threshold_ratio × range length of a boundary
      2. If there are boundary issues, automatically expand the search range of the corresponding dimensions
      3. After expansion, reset the study and continue searching until all parameters stabilize inside the intervals
    """

    def __init__(self, threshold_ratio: float = 0.10,
                 expand_factor: float = 2.0,
                 max_rounds: int = 5):
        """
        Args:
            threshold_ratio: boundary threshold ratio (default 10%)
                If |best - low| ≤ threshold_ratio × range_len
                or |high - best| ≤ threshold_ratio × range_len → trigger expansion
            expand_factor: expansion factor (default 2.0×)
            max_rounds: maximum number of adaptive rounds (prevents infinite loops)
        """
        self.threshold_ratio = threshold_ratio
        self.expand_factor = expand_factor
        self.max_rounds = max_rounds

    def check_single(self, dim: SearchDimension,
                     best_value: float) -> Optional[str]:
        """
        Check whether the best value of a single dimension is near the boundary.

        Returns:
            None:  best value is inside the safe interval
            'low': best value is near the lower bound
            'high': best value is near the upper bound
        """
        if dim.range_len <= 0:
            return None

        margin = dim.range_len * self.threshold_ratio

        # Log scale: check in log space
        if dim.log_scale and dim.low > 0 and best_value > 0:
            log_low = math.log(dim.low)
            log_high = math.log(dim.high)
            log_val = math.log(best_value)
            log_range = log_high - log_low
            log_margin = log_range * self.threshold_ratio

            if log_val - log_low <= log_margin:
                return 'low'
            if log_high - log_val <= log_margin:
                return 'high'
            return None

        if best_value - dim.low <= margin:
            return 'low'
        if dim.high - best_value <= margin:
            return 'high'
        return None

    def check_all(self, search_spaces: Dict[str, SearchDimension],
                  best_params: Dict[str, float]) -> Dict[str, str]:
        """
        Check the boundary status of all search dimensions.

        Args:
            search_spaces: {param_name: SearchDimension}
            best_params:   {param_name: best_value}

        Returns:
            {param_name: 'low'|'high'}  returns only dimensions with boundary issues
        """
        issues = {}
        for name, dim in search_spaces.items():
            if name not in best_params:
                continue
            result = self.check_single(dim, best_params[name])
            if result is not None:
                issues[name] = result
        return issues

    def expand_spaces(self, search_spaces: Dict[str, SearchDimension],
                      issues: Dict[str, str]) -> Dict[str, SearchDimension]:
        """
        Expand the search range for dimensions with boundary issues.

        Args:
            search_spaces: current search space (modified in place)
            issues: {param_name: 'low'|'high'}

        Returns:
            modified search_spaces
        """
        for name, direction in issues.items():
            if name not in search_spaces:
                continue
            dim = search_spaces[name]
            if dim.can_expand:
                old_low, old_high = dim.low, dim.high
                dim.expand(direction, self.expand_factor)
                print(f'  [扩展] {name}: [{old_low:.2e}, {old_high:.2e}] '
                      f'→ [{dim.low:.2e}, {dim.high:.2e}] '
                      f'(方向={direction}, 第{dim._expansion_count}次扩展)')
            else:
                print(f'  [警告] {name}: 已达到最大扩展次数 ({dim._max_expansions}), 跳过扩展')

        return search_spaces

    def print_report(self, search_spaces: Dict[str, SearchDimension],
                     best_params: Dict[str, float],
                     boundary_issues: Dict[str, str]):
        """Print the boundary-detection report."""
        print(f'\n{"="*60}')
        print('边界检测报告')
        print(f'{"="*60}')
        print(f'边界阈值: {self.threshold_ratio*100:.0f}% 区间长度')
        print(f'有边界问题的维度: {len(boundary_issues)}/{len(search_spaces)}')

        if boundary_issues:
            print(f'\n-- 边界问题明细 --')
            for name, direction in boundary_issues.items():
                dim = search_spaces[name]
                val = best_params.get(name, float('nan'))
                if dim.log_scale and dim.low > 0:
                    ratio = ((math.log(val) - math.log(dim.low)) /
                             (math.log(dim.high) - math.log(dim.low)))
                else:
                    ratio = (val - dim.low) / dim.range_len if dim.range_len > 0 else 0
                print(f'  {name}: 最优值={val:.6e} | '
                      f'范围=[{dim.low:.2e}, {dim.high:.2e}] | '
                      f'位置={ratio*100:.1f}% | '
                      f'问题={direction}')

        print(f'\n-- 安全区间内的维度 --')
        safe_params = [n for n in search_spaces if n not in boundary_issues]
        for name in safe_params:
            if name not in best_params:
                continue
            dim = search_spaces[name]
            val = best_params[name]
            if dim.log_scale and dim.low > 0:
                ratio = ((math.log(val) - math.log(dim.low)) /
                         (math.log(dim.high) - math.log(dim.low)))
            else:
                ratio = (val - dim.low) / dim.range_len if dim.range_len > 0 else 0
            print(f'  {name}: 最优值={val:.6e} | '
                  f'范围=[{dim.low:.2e}, {dim.high:.2e}] | '
                  f'位置={ratio*100:.1f}% [OK]')

        print(f'{"="*60}\n')


def create_default_search_spaces() -> Dict[str, SearchDimension]:
    """
    Create the default hyperparameter search space (reset version after fixing the pipeline break).

    Change notes (after fixing the pipeline break):
      - The 6 noise-augmentation parameters were not actually active in previous scans (not passed to AdvancedNoiseAugmentor),
        so their "optimal values" were meaningless and have been reset to the full [0.0, 1.0] range for exploration
      - The other 14 parameters were optimized under default noise-augmentation values, so the environment was roughly correct;
        keep their tuned centers but moderately widen (±60% of interval length) to handle optimal-value shifts once noise parameters are tunable
      - Learning rate / weight decay (log scale) stay unchanged; the covered range is already sufficient

    Cover hyperparameters that significantly affect model performance:
      - Optimizer parameters: learning_rate, weight_decay
      - Loss weights: λ of each loss term
      - Intra-loss parameters: push_pos_scale, contrastive_margin
      - Noise augmentation: application probability of 6 augmentation strategies (full-range reset)
      - MC Dropout pseudo-labels: top_pct, bottom_pct
      - Regularization: dropout_rate, grl_lambda

    Returns:
        {param_name: SearchDimension}
    """
    spaces = {}

    # ---- Optimizer parameters (log scale, unchanged) ----
    spaces['learning_rate'] = SearchDimension(
        'learning_rate', 1e-3, 1e-2, log_scale=True,
        description='学习率 (AdamW)')
    spaces['weight_decay'] = SearchDimension(
        'weight_decay', 1e-6, 2e-2, log_scale=True,
        description='权重衰减系数')

    # ---- Loss weights (widened ±60%) ----
    spaces['lambda_smoothness_pre'] = SearchDimension(
        'lambda_smoothness_pre', 0.240, 0.554, log_scale=False,
        description='压前平滑损失权重')
    spaces['lambda_smoothness_post'] = SearchDimension(
        'lambda_smoothness_post', 0.281, 0.551, log_scale=False,
        description='压后平滑损失权重')
    spaces['lambda_contrastive'] = SearchDimension(
        'lambda_contrastive', 0.485, 1.0, log_scale=False,
        description='对比损失权重')
    spaces['lambda_push'] = SearchDimension(
        'lambda_push', 0.299, 0.547, log_scale=False,
        description='推动损失权重')
    spaces['lambda_domain'] = SearchDimension(
        'lambda_domain', 0.055, 0.369, log_scale=False,
        description='域对抗损失权重')

    # ---- Intra-loss parameters (widened ±60%) ----
    spaces['push_pos_scale'] = SearchDimension(
        'push_pos_scale', 1.19, 13.35, log_scale=False,
        description='正样本推动缩放系数')
    spaces['contrastive_margin'] = SearchDimension(
        'contrastive_margin', 0.251, 0.539, log_scale=False,
        description='对比损失 margin')

    # ---- Noise-augmentation probabilities (full-range reset: previous optima invalid after the fix) ----
    spaces['amplitude_noise_prob'] = SearchDimension(
        'amplitude_noise_prob', 0.0, 1.0, log_scale=False,
        description='幅值噪声概率')
    spaces['channel_dropout_prob'] = SearchDimension(
        'channel_dropout_prob', 0.0, 1.0, log_scale=False,
        description='通道 Dropout 概率')
    spaces['time_warping_prob'] = SearchDimension(
        'time_warping_prob', 0.0, 1.0, log_scale=False,
        description='时序扭曲概率')
    spaces['time_jitter_prob'] = SearchDimension(
        'time_jitter_prob', 0.0, 1.0, log_scale=False,
        description='时域抖动概率')
    spaces['amplitude_scaling_prob'] = SearchDimension(
        'amplitude_scaling_prob', 0.0, 1.0, log_scale=False,
        description='幅度缩放概率')
    spaces['frequency_masking_prob'] = SearchDimension(
        'frequency_masking_prob', 0.0, 1.0, log_scale=False,
        description='频段掩蔽概率')

    # ---- MC Dropout pseudo-label parameters (widened ±60%) ----
    spaces['mc_top_pct'] = SearchDimension(
        'mc_top_pct', 0.0, 0.252, log_scale=False,
        description='伪标签正样本百分位')
    spaces['mc_bottom_pct'] = SearchDimension(
        'mc_bottom_pct', 0.224, 0.480, log_scale=False,
        description='伪标签负样本百分位')

    # ---- Regularization parameters (widened ±60%) ----
    spaces['dropout_rate'] = SearchDimension(
        'dropout_rate', 0.025, 0.313, log_scale=False,
        description='Dropout 比率')
    spaces['grl_lambda'] = SearchDimension(
        'grl_lambda', 0.0, 1.413, log_scale=False,
        description='梯度反转层强度')

    return spaces
