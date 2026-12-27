"""
边界检测与搜索范围自适应扩展模块。

用于 Optuna 超参数优化过程中:
1. 检测最优超参数是否落在搜索范围边界附近
2. 若落在边界附近，自动向外扩展搜索范围
3. 支持多次迭代直到最优值稳定在区间内部

使用方式:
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
#  搜索空间定义
# ═══════════════════════════════════════════════════════════════════

class SearchDimension:
    """单个搜索维度的配置，包含值域、建议类型和范围扩展逻辑。"""

    def __init__(self, name: str, low: float, high: float,
                 log_scale: bool = False,
                 description: str = ''):
        """
        Args:
            name: 参数名 (对应 TrainConfig 属性名)
            low: 下界
            high: 上界
            log_scale: 是否使用对数尺度建议
            description: 参数说明
        """
        self.name = name
        self.low = low
        self.high = high
        self.log_scale = log_scale
        self.description = description
        self._original_low = low
        self._original_high = high
        self._expansion_count = 0
        self._max_expansions = 3  # 最多扩展 3 次

    @property
    def range_len(self) -> float:
        return self.high - self.low

    @property
    def can_expand(self) -> bool:
        return self._expansion_count < self._max_expansions

    def expand(self, direction: str, expand_factor: float = 2.0):
        """
        沿指定方向扩展搜索范围。

        Args:
            direction: 'low', 'high', 或 'both'
            expand_factor: 扩展因子 (新范围长度 = 原长度 × expand_factor)
        """
        if not self.can_expand:
            return

        old_range = self.range_len
        new_range = old_range * expand_factor
        expansion = (new_range - old_range) / 2.0

        if direction == 'low':
            self.low = self.low - expansion * 2
            # 对 log_scale 的下界做安全裁剪
            if self.log_scale and self.low <= 0:
                self.low = max(self._original_low * 0.01, 1e-12)
            # 对非负参数 (如概率) 保护下界 >= 0
            if not self.log_scale and self._original_low >= 0 and self.low < 0:
                self.low = 0.0
        elif direction == 'high':
            self.high = self.high + expansion * 2
            # 对概率类参数保护上界 <= 1.0 (若原上界为 1.0)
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
        """重置到原始范围。"""
        self.low = self._original_low
        self.high = self._original_high
        self._expansion_count = 0

    def __repr__(self):
        return (f"SearchDimension({self.name}: [{self.low:.2e}, {self.high:.2e}]"
                f"{' (log)' if self.log_scale else ''}"
                f" {'[EXPANDED]' if self._expansion_count > 0 else ''})")


# ═══════════════════════════════════════════════════════════════════
#  边界检测器
# ═══════════════════════════════════════════════════════════════════

class BoundaryChecker:
    """
    边界检测与范围扩展控制器。

    每次 Optuna study 完成后:
      1. 对每个搜索维度检查最优值是否距边界 ≤ threshold_ratio × 区间长度
      2. 若有边界问题，自动扩展对应维度的搜索范围
      3. 扩展后重置 study，继续搜索，直到所有参数稳定在区间内部
    """

    def __init__(self, threshold_ratio: float = 0.10,
                 expand_factor: float = 2.0,
                 max_rounds: int = 5):
        """
        Args:
            threshold_ratio: 边界阈值比例 (默认 10%)
                若 |best - low| ≤ threshold_ratio × range_len
                或 |high - best| ≤ threshold_ratio × range_len → 触发扩展
            expand_factor: 扩展因子 (默认 2.0 倍)
            max_rounds: 最大自适应轮数 (防止无限循环)
        """
        self.threshold_ratio = threshold_ratio
        self.expand_factor = expand_factor
        self.max_rounds = max_rounds

    def check_single(self, dim: SearchDimension,
                     best_value: float) -> Optional[str]:
        """
        检查单个维度的最优值是否靠近边界。

        Returns:
            None:  最优值在安全区间内
            'low': 最优值靠近下界
            'high': 最优值靠近上界
        """
        if dim.range_len <= 0:
            return None

        margin = dim.range_len * self.threshold_ratio

        # 对数尺度: 在对数空间中检查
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
        检查所有搜索维度的边界状态。

        Args:
            search_spaces: {param_name: SearchDimension}
            best_params:   {param_name: best_value}

        Returns:
            {param_name: 'low'|'high'}  仅返回有边界问题的维度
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
        对有边界问题的维度扩展搜索范围。

        Args:
            search_spaces: 当前搜索空间 (原地修改)
            issues: {param_name: 'low'|'high'}

        Returns:
            修改后的 search_spaces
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
        """打印边界检测报告。"""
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
    创建默认的超参数搜索空间（修复断裂后重置版）。

    变更说明 (修复 pipeline 断裂后):
      - 6 个噪声增强参数在之前扫描中未实际生效 (未传入 AdvancedNoiseAugmentor),
        其"最优值"无意义, 已重置为 [0.0, 1.0] 全范围探索
      - 其余 14 个参数在噪声增强默认值环境下优化, 环境大致正确,
        保留精调中心但适度放宽 (±60% 区间长度) 以应对噪声参数可调后的最优值偏移
      - 学习率/权重衰减 (log 尺度) 维持不变, 已覆盖足够范围

    覆盖对模型性能影响显著的超参数:
      - 优化器参数: learning_rate, weight_decay
      - 损失权重: 各损失项 λ
      - 损失内部参数: push_pos_scale, contrastive_margin
      - 噪声增强: 6 种增强策略的应用概率 (全范围重置)
      - MC Dropout 伪标签: top_pct, bottom_pct
      - 正则化: dropout_rate, grl_lambda

    Returns:
        {param_name: SearchDimension}
    """
    spaces = {}

    # ---- 优化器参数 (log 尺度, 维持不变) ----
    spaces['learning_rate'] = SearchDimension(
        'learning_rate', 1e-3, 1e-2, log_scale=True,
        description='学习率 (AdamW)')
    spaces['weight_decay'] = SearchDimension(
        'weight_decay', 1e-6, 2e-2, log_scale=True,
        description='权重衰减系数')

    # ---- 损失权重 (放宽 ±60%) ----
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

    # ---- 损失内部参数 (放宽 ±60%) ----
    spaces['push_pos_scale'] = SearchDimension(
        'push_pos_scale', 1.19, 13.35, log_scale=False,
        description='正样本推动缩放系数')
    spaces['contrastive_margin'] = SearchDimension(
        'contrastive_margin', 0.251, 0.539, log_scale=False,
        description='对比损失 margin')

    # ---- 噪声增强概率 (全范围重置: 修复断裂后之前的最优值无效) ----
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

    # ---- MC Dropout 伪标签参数 (放宽 ±60%) ----
    spaces['mc_top_pct'] = SearchDimension(
        'mc_top_pct', 0.0, 0.252, log_scale=False,
        description='伪标签正样本百分位')
    spaces['mc_bottom_pct'] = SearchDimension(
        'mc_bottom_pct', 0.224, 0.480, log_scale=False,
        description='伪标签负样本百分位')

    # ---- 正则化参数 (放宽 ±60%) ----
    spaces['dropout_rate'] = SearchDimension(
        'dropout_rate', 0.025, 0.313, log_scale=False,
        description='Dropout 比率')
    spaces['grl_lambda'] = SearchDimension(
        'grl_lambda', 0.0, 1.413, log_scale=False,
        description='梯度反转层强度')

    return spaces
