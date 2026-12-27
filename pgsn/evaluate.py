"""
评估与绘图模块 — 对现场井段批量推理并生成 R 值 / log_f 曲线图。
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import average_precision_score
from typing import List, Dict, Tuple, Optional

import sys as _sys  # noqa: E402
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from well_alias import alias as _well_alias, build_alias  # noqa: E402


# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def _load_well_data(file_path: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    加载单口井的 .npy 数据。

    Returns:
        pre_list:  list of (8,400) or np.ndarray (N, 8, 400)
        post_list: list of (8,400) or np.ndarray (N, 8, 400)
        labels:    (N,) or None
    """
    data = np.load(file_path, allow_pickle=True)

    if data.dtype == object:
        # object array 格式
        pre_list = np.stack([item[0] for item in data]).astype(np.float32)
        post_list = np.stack([item[1] for item in data]).astype(np.float32)
        if len(data[0]) >= 3:
            labels = np.array([item[2] for item in data], dtype=np.float32)
        else:
            labels = None
    else:
        # dense 格式 (N, 2, 8, 400)
        pre_list = data[:, 0].astype(np.float32)
        post_list = data[:, 1].astype(np.float32)
        labels = None

    return pre_list, post_list, labels


def evaluate_well(
    model,
    file_path: str,
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    """
    对单口井的 .npy 数据做前向推理。

    Returns:
        {
            'R_values':       (N,) R = f_post / f_pre
            'log_f_pre':      (N,) log(f_pre)
            'log_f_post':     (N,) log(f_post)
            'confidence':     (N,) confidence ∈ (−1, 1)
            'log_R':          (N,) log(R)
            'labels':         (N,) or None
            'n_samples':      int
        }
    """
    model.eval()
    pre_all, post_all, labels = _load_well_data(file_path)
    N = len(pre_all)

    R_vals = []
    log_f_pre_vals = []
    log_f_post_vals = []
    confidence_vals = []
    log_R_vals = []

    with torch.no_grad():
        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            pre_b = torch.from_numpy(pre_all[i:end]).float().to(device)
            post_b = torch.from_numpy(post_all[i:end]).float().to(device)
            x = torch.cat([pre_b, post_b], dim=1)  # (B, 16, 400)

            outputs = model(x)
            # outputs: (log_f_post, log_f_pre, log_R, R_value, confidence, ...)
            log_f_post_b = outputs[0].cpu().numpy().flatten()
            log_f_pre_b = outputs[1].cpu().numpy().flatten()
            log_R_b = outputs[2].cpu().numpy().flatten()
            R_b = outputs[3].cpu().numpy().flatten()
            conf_b = outputs[4].cpu().numpy().flatten()

            log_f_pre_vals.append(log_f_pre_b)
            log_f_post_vals.append(log_f_post_b)
            log_R_vals.append(log_R_b)
            R_vals.append(R_b)
            confidence_vals.append(conf_b)

    return {
        'R_values': np.concatenate(R_vals),
        'log_f_pre': np.concatenate(log_f_pre_vals),
        'log_f_post': np.concatenate(log_f_post_vals),
        'confidence': np.concatenate(confidence_vals),
        'log_R': np.concatenate(log_R_vals),
        'labels': labels,
        'n_samples': N,
    }


# ═══════════════════════════════════════════════════════════════════
#  绘图辅助 — 正样本区域背景标识
# ═══════════════════════════════════════════════════════════════════

def _add_positive_regions(ax, depths, labels, color='lightcoral', alpha=0.25):
    """
    在有标签数据中，为连续正样本 (label=1) 区域绘制半透明背景色块。
    使用 axvspan 将连续正样本段合并为一个区域。
    """
    if labels is None:
        return
    pos_mask = labels >= 0.5
    if not pos_mask.any():
        return

    n = len(depths)
    i = 0
    while i < n:
        if pos_mask[i]:
            start = depths[max(i - 1, 0)] if i > 0 else depths[i]
            while i < n and pos_mask[i]:
                i += 1
            end = depths[min(i, n - 1)] if i < n else depths[n - 1]
            # 扩展边界以覆盖相邻点之间的间隙
            if start > depths[0]:
                start = (start + depths[max(0, np.searchsorted(depths, start) - 1)]) / 2
            if end < depths[-1]:
                end = (end + depths[min(n - 1, np.searchsorted(depths, end) + 1)]) / 2
            ax.axvspan(start, end, facecolor=color, alpha=alpha, zorder=0)
        else:
            i += 1


# ═══════════════════════════════════════════════════════════════════
#  绘图函数
# ═══════════════════════════════════════════════════════════════════

def plot_R_curve(
    depths: np.ndarray,
    R_values: np.ndarray,
    well_name: str,
    save_path: str,
    labels: Optional[np.ndarray] = None,
    threshold: float = 2.0,
    figsize: Tuple[int, int] = (18, 6),
):
    """
    绘制沿井深的 R 值曲线（已删除概率/置信度子图）。

    Args:
        depths:    (N,) 深度索引 (或实际深度值)
        R_values:  (N,) R = f_post / f_pre
        well_name: 井名
        save_path: 保存路径
        labels:    可选标签 (0/1 压裂段)
        threshold: R 值阈值线
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # 正样本区域背景标识
    _add_positive_regions(ax, depths, labels)

    # R 值曲线
    ax.plot(depths, R_values, 'b-', linewidth=0.8, alpha=0.8, label='R = f_post / f_pre')
    ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1.0, alpha=0.5, label='R = 1')
    ax.axhline(y=threshold, color='red', linestyle='--', linewidth=1.0, alpha=0.7,
               label=f'R = {threshold:.1f} (阈值)')
    ax.set_ylabel('R 值', fontsize=12)
    ax.set_xlabel('深度索引', fontsize=12)
    ax.set_title(f'{well_name} — R 值曲线', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(MaxNLocator(integer=False))

    # 标注真实压裂段散点
    if labels is not None:
        pos_mask = labels >= 0.5
        if pos_mask.any():
            ax.scatter(depths[pos_mask], R_values[pos_mask],
                       c='red', s=10, alpha=0.4, marker='o',
                       edgecolors='darkred', linewidths=0.3,
                       label='真实压裂段', zorder=5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_log_f_curve(
    depths: np.ndarray,
    log_f_pre: np.ndarray,
    log_f_post: np.ndarray,
    well_name: str,
    save_path: str,
    labels: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (18, 6),
):
    """
    绘制沿井深的对数 f 值曲线 (仅压前/压后对比)，含正样本区域背景标识。

    Args:
        depths:      (N,) 深度索引
        log_f_pre:   (N,) log(f_pre)
        log_f_post:  (N,) log(f_post)
        well_name:   井名
        save_path:   保存路径
        labels:      可选标签
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # 正样本区域背景标识
    _add_positive_regions(ax, depths, labels)

    # log_f 曲线: 压前 vs 压后
    ax.plot(depths, log_f_pre, 'b-', linewidth=0.8, alpha=0.9, label='log(f_pre) 压前')
    ax.plot(depths, log_f_post, 'r-', linewidth=0.8, alpha=0.9, label='log(f_post) 压后')
    ax.set_ylabel('log(f)', fontsize=12)
    ax.set_xlabel('深度索引', fontsize=12)
    ax.set_title(f'{well_name} — 对数 f 值曲线', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    # 正样本散点叠加
    if labels is not None:
        pos_mask = labels >= 0.5
        if pos_mask.any():
            ax.scatter(depths[pos_mask], log_f_pre[pos_mask],
                       c='darkred', s=8, alpha=0.5, marker='.', zorder=4)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
#  合并绘图 — 对数f曲线 (上) + R值曲线 (下)
# ═══════════════════════════════════════════════════════════════════

def plot_combined_curve(
    depths: np.ndarray,
    log_f_pre: np.ndarray,
    log_f_post: np.ndarray,
    R_values: np.ndarray,
    well_name: str,
    save_path: str,
    labels: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (18, 9),
):
    """
    合并绘制对数 f 曲线 (上) + R 值曲线 (下)，含正样本区域背景标识。

    Args:
        depths:      (N,) 深度索引
        log_f_pre:   (N,) log(f_pre)
        log_f_post:  (N,) log(f_post)
        R_values:    (N,) R = f_post / f_pre
        well_name:   井名
        save_path:   保存路径
        labels:      可选标签 (0/1 压裂段)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    # ---- 上图: 对数 f 曲线 (压前/压后) ----
    _add_positive_regions(ax1, depths, labels)
    ax1.plot(depths, log_f_pre, 'b-', linewidth=0.8, alpha=0.9, label='log(f_pre) 压前')
    ax1.plot(depths, log_f_post, 'r-', linewidth=0.8, alpha=0.9, label='log(f_post) 压后')
    ax1.set_ylabel('log(f)', fontsize=12)
    ax1.set_title(f'{well_name} — 综合成果图', fontsize=14)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ---- 下图: log(R) 曲线 ----
    _add_positive_regions(ax2, depths, labels)
    log_R = log_f_post - log_f_pre
    ax2.plot(depths, log_R, 'b-', linewidth=0.8, alpha=0.9, label='log(R) = log(f_post) - log(f_pre)')
    ax2.axhline(y=0, color='green', linestyle='--', linewidth=1.2, alpha=0.8, label='log(R) = 0 (R=1)')
    ax2.set_ylabel('log(R)', fontsize=12)
    ax2.set_xlabel('深度索引', fontsize=12)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)

    # 正样本散点叠加
    if labels is not None:
        pos_mask = labels >= 0.5
        if pos_mask.any():
            ax1.scatter(depths[pos_mask], log_f_pre[pos_mask],
                       c='darkred', s=8, alpha=0.5, marker='.', zorder=4)
            ax2.scatter(depths[pos_mask], log_R[pos_mask],
                       c='red', s=10, alpha=0.4, marker='o',
                       edgecolors='darkred', linewidths=0.3, zorder=5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
#  批量评估入口
# ═══════════════════════════════════════════════════════════════════

def batch_evaluate_and_plot(
    model,
    data_dirs: List[str],
    save_dir: str,
    device: torch.device,
    file_pattern: str = '*.npy',
    logger=None,
):
    """
    对多个目录下的井段数据批量评估并绘图，同时输出每口井的 AUPRC / AUPRC_norm。

    对每个 .npy 文件:
      1. 前向推理得到 R, log_f 等
      2. 如有标签，计算 per-well AUPRC 和 AUPRC_norm
      3. 绘制合并曲线图并保存至 save_dir

    Args:
        model:       训练好的模型
        data_dirs:   数据目录列表
        save_dir:    图像输出目录
        device:      推理设备
        file_pattern: 文件匹配模式
        logger:      可选 logging.Logger, 传入后评估结果同步写入日志文件
    """
    os.makedirs(save_dir, exist_ok=True)
    import glob

    def _log(msg: str):
        """同时输出到控制台和日志 (若 logger 存在)。"""
        print(msg)
        if logger is not None:
            logger.info(msg)

    all_files = []
    for d in data_dirs:
        pattern = os.path.join(d, file_pattern)
        all_files.extend(glob.glob(pattern))

    all_files = sorted(all_files)
    # 涉密: 井名一律匿名化 (图题 / 图像文件名 / 日志)
    alias_table = build_alias(
        [os.path.splitext(os.path.basename(fp))[0] for fp in all_files])
    _log(f"\n批量评估: 共 {len(all_files)} 个井段数据文件")

    # ---- 收集每口井的指标 ----
    well_metrics = []  # list of dict

    n_plotted = 0
    for file_path in all_files:
        well_name = os.path.splitext(os.path.basename(file_path))[0]
        disp_name = _well_alias(well_name, alias_table)
        _log(f"  [{n_plotted+1}/{len(all_files)}] 评估: {disp_name}")

        try:
            result = evaluate_well(model, file_path, device)
        except Exception as e:
            _log(f"    错误: {e}")
            continue

        depths = np.arange(result['n_samples'])

        # ---- 如有标签，计算 per-well 指标 ----
        labels = result.get('labels')
        if labels is not None and len(np.unique(labels)) >= 2:
            score = (result['confidence'] + 1.0) / 2.0  # confidence ∈ (−1,1) → [0,1]
            auprc = float(average_precision_score(labels, score))
            pos_rate = float(labels.mean())
            denom = max(1.0 - pos_rate, 1e-8)
            auprc_norm = (auprc - pos_rate) / denom

            well_metrics.append({
                'well': well_name,
                'n_samples': result['n_samples'],
                'AUPRC': auprc,
                'AUPRC_norm': auprc_norm,
                'pos_rate': pos_rate,
            })
            _log(f"    AUPRC={auprc:.4f}  AUPRC_norm={auprc_norm:.4f}  pos_rate={pos_rate:.4f}")
        elif labels is not None:
            _log(f"    单类别，跳过 AUPRC 计算")

        # 合并图: 对数f曲线 + R值曲线
        combined_path = os.path.join(save_dir, f'{disp_name}.png')
        plot_combined_curve(
            depths,
            result['log_f_pre'], result['log_f_post'], result['R_values'],
            disp_name, combined_path,
            labels=result['labels'],
        )

        n_plotted += 1

    # ---- 汇总输出 ----
    if well_metrics:
        avg_auprc = np.mean([m['AUPRC'] for m in well_metrics])
        avg_norm = np.mean([m['AUPRC_norm'] for m in well_metrics])
        _log(f"\n{'='*60}")
        _log(f"AUPRC 汇总 (按井宏平均, {len(well_metrics)} 口有标签井):")
        _log(f"  AUPRC      = {avg_auprc:.4f}")
        _log(f"  AUPRC_norm = {avg_norm:.4f}")
        _log(f"{'='*60}\n")
        # 逐井明细
        _log(f"{'井名':<30s} {'样本数':>6s} {'AUPRC':>8s} {'AUPRC_norm':>10s} {'pos_rate':>9s}")
        _log('-' * 70)
        for m in well_metrics:
            _log(f"{m['well']:<30s} {m['n_samples']:>6d} {m['AUPRC']:>8.4f} {m['AUPRC_norm']:>10.4f} {m['pos_rate']:>9.4f}")
    else:
        _log(f"\n无带标签数据，跳过 AUPRC 计算。")

    _log(f"批量评估完成，共生成 {n_plotted} 张图，保存至: {save_dir}")
