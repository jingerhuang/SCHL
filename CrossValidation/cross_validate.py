"""
留一井交叉验证 (Leave-One-Well-Out Cross-Validation) — 基于 v1 训练流程。

动机:
  现场有标签数据仅 6 口井 (2754/1832/1189/1958/1772/295 样本), 固定
  train/val/test 划分会浪费数据且评估方差大。留一井交叉验证每次留出
  1 口井作为验证集, 其余现场井 + 全部仿真数据 + 其余井的无标签数据
  作为训练集, 循环 6 折, 每口井恰好被验证一次。

防泄露:
  - 留出井的有标签数据不进入训练
  - 留出井对应的无标签数据 (no_label 目录下同名文件) 同步剔除
  - 仿真数据始终保留在训练集 (物理先验, 与现场数据不同源)

使用方式:
    python CrossValidation/cross_validate.py                        # 全部 6 折
    python CrossValidation/cross_validate.py --epochs 150           # 缩短训练轮数
    python CrossValidation/cross_validate.py --max_folds 1 --epochs 2   # 冒烟测试
    python CrossValidation/cross_validate.py --cpu                  # 强制 CPU
"""
import os
import sys
import csv
import json
import argparse
import logging
import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from CrossValidation.config import TrainConfig
from CrossValidation.dataset import _load_npy_file
from CrossValidation.metrics import compute_auprc_norm
from CrossValidation.train import train_fold, setup_logging, set_seed
from well_alias import alias as _well_alias, build_alias  # noqa: E402

# 现场井文件名关键字:
#   - 有标签现场井: "...主方向..." (如 X5_主方向_0)
#   - 无标签现场井: "...副方向..." (如 X5_副方向_0, 与主方向同属一口井)
#   - 仿真文件:     "岩性_流体" (如 泥岩_地层水, 不含上述关键字)
FIELD_KEYWORD = '主方向'
FIELD_KEYWORD_UNLABELED = '副方向'


def _is_field_file(name: str) -> bool:
    """判断文件名是否为现场井数据 (主方向/副方向)。"""
    return FIELD_KEYWORD in name or FIELD_KEYWORD_UNLABELED in name


def _unlabeled_counterpart(field_name: str) -> str:
    """现场井名 → 对应的无标签井名 (主方向→副方向)。"""
    return field_name.replace(FIELD_KEYWORD, FIELD_KEYWORD_UNLABELED)


def _to_x_tensor(data: np.ndarray, device: torch.device) -> torch.Tensor:
    """将 .npy 数据转为 (N, 16, 400) GPU 张量 (concat pre/post)。"""
    if data.dtype == object:
        n = len(data)
        x = np.empty((n, 16, 400), dtype=np.float32)
        for i, item in enumerate(data):
            x[i, :8] = np.asarray(item[0], dtype=np.float32)
            x[i, 8:] = np.asarray(item[1], dtype=np.float32)
    else:
        # dense 格式 (N, 2, 8, 400)
        n = data.shape[0]
        x = np.empty((n, 16, 400), dtype=np.float32)
        x[:, :8] = data[:, 0].astype(np.float32)
        x[:, 8:] = data[:, 1].astype(np.float32)
    return torch.from_numpy(x).to(device)


def _to_y_tensor(data: np.ndarray, device: torch.device) -> torch.Tensor:
    """从有标签 object array 提取标签 (N,) GPU 张量。"""
    return torch.tensor([float(item[2]) for item in data],
                        dtype=torch.float32, device=device)


def load_all_files(config: TrainConfig, device: torch.device):
    """
    加载所有数据目录下的 .npy 文件 (按文件/井粒度组织)。

    Returns:
        labeled_files:   {文件名: {'x': (N,16,400) tensor, 'y': (N,) tensor,
                                   'is_sim': bool, 'domain_id': int}}
        unlabeled_files: {文件名: {'x': ..., 'y': None, 'is_sim': bool,
                                   'domain_id': int}}
        domain_map:      {文件名: domain_id}  (全局统一域映射)
    """
    labeled_files, unlabeled_files, domain_map = {}, {}, {}

    # 有标签目录: train / val / test
    for sub in (config.train_dir, config.val_dir, config.test_dir):
        d = os.path.join(config.data_root, sub)
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.endswith('.npy'):
                continue
            name = os.path.splitext(fname)[0]
            if name in labeled_files:
                continue  # 同名文件优先保留第一个目录
            data, has_label = _load_npy_file(os.path.join(d, fname))
            if not has_label:
                continue
            labeled_files[name] = {
                'x': _to_x_tensor(data, device),
                'y': _to_y_tensor(data, device),
                'is_sim': not _is_field_file(name),
                'domain_id': len(domain_map),
            }
            domain_map[name] = len(domain_map)

    # 无标签目录: no_label
    d = os.path.join(config.data_root, config.no_label_dir)
    if os.path.isdir(d):
        for fname in sorted(os.listdir(d)):
            if not fname.endswith('.npy'):
                continue
            name = os.path.splitext(fname)[0]
            if name in unlabeled_files:
                continue
            data, has_label = _load_npy_file(os.path.join(d, fname))
            if has_label:
                continue
            unlabeled_files[name] = {
                'x': _to_x_tensor(data, device),
                'y': None,
                'is_sim': not _is_field_file(name),
                'domain_id': len(domain_map),
            }
            domain_map[name] = len(domain_map)

    return labeled_files, unlabeled_files, domain_map


def build_fold_data(labeled_files: dict, unlabeled_files: dict,
                    holdout: str, device: torch.device) -> dict:
    """
    为留出井构建一折的 gpu_data (结构与 preload_all_data_to_gpu 一致)。

    - 训练有标签: 除留出井外的全部有标签文件 (其余现场井 + 全部仿真)
    - 训练无标签: 除留出井对应无标签文件 ("副方向") 外的全部无标签文件
    - 验证: 留出井 ("主方向")

    防泄露: 留出井对应的副方向无标签数据同步剔除。
    """
    train_labeled = [n for n, f in labeled_files.items() if n != holdout]
    holdout_unlabeled = _unlabeled_counterpart(holdout)
    train_unlabeled = [n for n, f in unlabeled_files.items()
                       if n != holdout_unlabeled]
    val = labeled_files[holdout]

    # ---- 有标签训练 ----
    x_parts, y_parts, d_parts, i_parts, s_parts = [], [], [], [], []
    for n in train_labeled:
        f = labeled_files[n]
        x_parts.append(f['x'])
        y_parts.append(f['y'])
        d_parts.append(torch.full((f['x'].shape[0],), f['domain_id'],
                                  dtype=torch.long, device=device))
        i_parts.append(torch.full((f['x'].shape[0],), f['is_sim'],
                                  dtype=torch.bool, device=device))
        s_parts.extend([n] * f['x'].shape[0])

    # ---- 无标签训练 ----
    xu_parts, du_parts, iu_parts, su_parts = [], [], [], []
    for n in train_unlabeled:
        f = unlabeled_files[n]
        xu_parts.append(f['x'])
        du_parts.append(torch.full((f['x'].shape[0],), f['domain_id'],
                                   dtype=torch.long, device=device))
        iu_parts.append(torch.full((f['x'].shape[0],), f['is_sim'],
                                   dtype=torch.bool, device=device))
        su_parts.extend([n] * f['x'].shape[0])

    # ---- 验证 (留出井) ----
    n_val = val['x'].shape[0]
    d_val = torch.full((n_val,), val['domain_id'], dtype=torch.long, device=device)

    return {
        'x_train': torch.cat(x_parts, dim=0),
        'y_train': torch.cat(y_parts, dim=0),
        'd_train': torch.cat(d_parts, dim=0),
        'i_train': torch.cat(i_parts, dim=0),
        's_train': s_parts,
        'x_unlabeled': torch.cat(xu_parts, dim=0) if xu_parts
        else torch.zeros(0, 16, 400, device=device),
        'd_unlabeled': torch.cat(du_parts, dim=0) if du_parts
        else torch.zeros(0, dtype=torch.long, device=device),
        'i_unlabeled': torch.cat(iu_parts, dim=0) if iu_parts
        else torch.zeros(0, dtype=torch.bool, device=device),
        's_unlabeled': su_parts,
        'x_val': val['x'],
        'y_val': val['y'],
        'd_val': d_val,
    }


@torch.no_grad()
def predict_holdout(model, gpu_data: dict, batch_size: int = 256):
    """对验证井推理, 返回 (score, labels, well_ids) 均为 numpy 数组。"""
    model.eval()
    x, y, d = gpu_data['x_val'], gpu_data['y_val'], gpu_data['d_val']
    scores, labels, well_ids = [], [], []
    for start in range(0, x.shape[0], batch_size):
        end = min(start + batch_size, x.shape[0])
        outputs = model(x[start:end])
        conf = outputs[4]  # (B,1) confidence ∈ (−1,1)
        score = (conf.squeeze(-1) + 1.0) / 2.0
        scores.append(score.cpu().numpy())
        labels.append(y[start:end].cpu().numpy())
        well_ids.append(d[start:end].cpu().numpy())
    return (np.concatenate(scores), np.concatenate(labels),
            np.concatenate(well_ids))


def plot_cv_results(fold_results: list, overall: dict, save_path: str):
    """绘制每井 AUPRC_norm 条形图。"""
    alias_table = build_alias([r['holdout_well'] for r in fold_results])
    wells = [_well_alias(r['holdout_well'], alias_table) for r in fold_results]
    norms = [r['AUPRC_norm'] for r in fold_results]
    auprcs = [r['AUPRC'] for r in fold_results]

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    x = np.arange(len(wells))
    ax.bar(x, norms, color='steelblue', alpha=0.85, label='AUPRC_norm')
    ax.axhline(overall['AUPRC_norm'], color='red', linestyle='--', linewidth=1.5,
               label=f"总体 AUPRC_norm = {overall['AUPRC_norm']:.4f}")
    for i, (n, a) in enumerate(zip(norms, auprcs)):
        ax.text(i, n + 0.02, f'{n:.4f}', ha='center', fontsize=9)
        ax.text(i, -0.13, f'AUPRC={a:.4f}', ha='center', fontsize=8,
                color='darkgreen')
    ax.set_xticks(x)
    ax.set_xticklabels(wells, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('AUPRC_norm')
    ax.set_title('留一井交叉验证 — 各井 AUPRC_norm')
    ax.legend(loc='lower right')
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='留一井交叉验证 (基于 v1)')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--max_folds', type=int, default=None,
                        help='最多执行的折数 (调试用)')
    parser.add_argument('--output', type=str, default=None, dest='output_dir',
                        help='交叉验证输出目录 (默认 CrossValidation/outputs/cross_validation)')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--cpu', action='store_true', help='强制使用 CPU')
    parser.add_argument('--progress', action='store_true', help='显示 tqdm 进度条')
    args = parser.parse_args()

    # ---- 配置 ----
    config = TrainConfig()
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.patience is not None:
        config.patience = args.patience
    if args.seed is not None:
        config.seed = args.seed
    if args.cpu:
        config.device = 'cpu'
    config.progress_bar = args.progress

    cv_dir = args.output_dir or os.path.join(
        os.path.dirname(__file__), 'outputs', 'cross_validation')
    os.makedirs(cv_dir, exist_ok=True)

    # ---- 种子 + 日志 ----
    set_seed(config.seed)
    logger = setup_logging(cv_dir, log_file='cv.log', level='INFO')

    # ---- 设备 ----
    if config.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f'使用 GPU: {torch.cuda.get_device_name(0)}')
    else:
        device = torch.device('cpu')
        logger.info('使用 CPU')

    # ---- 数据加载 (按井组织) ----
    logger.info('加载全部数据文件 (按井组织)...')
    labeled_files, unlabeled_files, domain_map = load_all_files(config, device)

    field_wells = sorted(n for n, f in labeled_files.items() if not f['is_sim'])
    # 涉密: 日志与图中井名一律走匿名编号 X1..Xn
    alias_table = build_alias(field_wells)
    sim_files = sorted(n for n, f in labeled_files.items() if f['is_sim'])
    unlabeled_names = sorted(unlabeled_files.keys())

    logger.info('=' * 60)
    logger.info(f'现场井 (留一井验证): {len(field_wells)} 口')
    for w in field_wells:
        f = labeled_files[w]
        pos = float(f['y'].cpu().numpy().mean())
        logger.info(f'  {_well_alias(w, alias_table)}: n={f["x"].shape[0]}, '
                    f'pos_rate={pos:.3f}')
    logger.info(f'仿真文件 (始终训练): {len(sim_files)} 个')
    logger.info(f'无标签文件 (剔除留出井): {len(unlabeled_names)} 个')
    logger.info(f'总域数: {len(domain_map)}')
    logger.info('=' * 60)

    if not field_wells:
        logger.error(f'未找到现场井数据 (文件名需包含 "{FIELD_KEYWORD}")')
        sys.exit(1)

    # ---- 交叉验证循环 ----
    n_folds = len(field_wells)
    if args.max_folds is not None:
        n_folds = min(n_folds, args.max_folds)

    fold_results = []
    all_probs, all_labels, all_well_ids = [], [], []

    for fold in range(n_folds):
        holdout = field_wells[fold]
        fold_dir = os.path.join(cv_dir, f'fold_{fold + 1:02d}_{holdout}')
        os.makedirs(fold_dir, exist_ok=True)

        logger.info(f'\n{"#" * 60}')
        logger.info(f'Fold {fold + 1}/{n_folds}: 验证井 = '
                    f'{_well_alias(holdout, alias_table)}')
        logger.info(f'{"#" * 60}')

        # 构建本折数据划分
        gpu_data = build_fold_data(labeled_files, unlabeled_files, holdout, device)
        logger.info(
            f'训练: 有标签={gpu_data["x_train"].shape[0]}, '
            f'无标签={gpu_data["x_unlabeled"].shape[0]}, '
            f'验证: {gpu_data["x_val"].shape[0]}')

        # 训练 (复用 v1 完整训练流程)
        config.num_domains = len(domain_map)
        config.domain_name_map = dict(domain_map)
        model, best_auprc_norm, best_epoch = train_fold(
            config, gpu_data, logger, device, save_dir=fold_dir)

        # 验证井推理
        score, labels, well_ids = predict_holdout(model, gpu_data)
        m = compute_auprc_norm(score, labels, well_ids)
        fold_results.append({
            'fold': fold + 1,
            'holdout_well': holdout,
            'n_samples': int(gpu_data['x_val'].shape[0]),
            'pos_rate': float(m['pos_rate']),
            'AUPRC': float(m['AUPRC']),
            'AUPRC_norm': float(m['AUPRC_norm']),
            'best_epoch': int(best_epoch),
        })
        logger.info(
            f'[Fold {fold + 1}] 验证井 {_well_alias(holdout, alias_table)}: '
            f'AUPRC={m["AUPRC"]:.4f}, AUPRC_norm={m["AUPRC_norm"]:.4f}, '
            f'pos_rate={m["pos_rate"]:.4f}, best_epoch={best_epoch}')

        # 汇总预测 (所有折拼接, 按井宏平均)
        all_probs.append(score)
        all_labels.append(labels)
        all_well_ids.append(well_ids)

    # ---- 汇总 ----
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    well_ids = np.concatenate(all_well_ids)
    overall = compute_auprc_norm(probs, labels, well_ids)

    logger.info(f'\n{"=" * 60}')
    logger.info('交叉验证完成! 汇总 (全部折预测拼接):')
    logger.info(f'  AUPRC      = {overall["AUPRC"]:.4f}')
    logger.info(f'  AUPRC_norm = {overall["AUPRC_norm"]:.4f}')
    logger.info(f'  宏平均 pos_rate = {overall["pos_rate"]:.4f}')
    logger.info('=' * 60)

    # ---- 保存结果 ----
    results = {'overall': overall, 'folds': fold_results}
    with open(os.path.join(cv_dir, 'cv_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if fold_results:
        with open(os.path.join(cv_dir, 'cv_results.csv'), 'w', newline='',
                  encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(fold_results[0].keys()))
            writer.writeheader()
            writer.writerows(fold_results)

    plot_cv_results(fold_results, overall,
                    os.path.join(cv_dir, 'cv_auprc_norm.png'))

    logger.info(f'结果已保存至: {cv_dir}')


if __name__ == '__main__':
    main()
