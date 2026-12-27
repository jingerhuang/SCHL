"""
Scan all HPO trial directories to find the hyperparameter configuration with the highest AUPRC_norm.

Usage:
    python hpo/scan_trials.py                          # scan the default directory
    python hpo/scan_trials.py --dir hpo/outputs/hpo_xxx  # specify a directory
    python hpo/scan_trials.py --top 10                  # show the top 10
    python hpo/scan_trials.py --save best.json          # save the best config as JSON
"""
import os
import sys
import json
import argparse
import glob


def scan_trials(hpo_dir):
    """Scan all trials; return a list of (trial_name, best_auprc_norm, best_epoch, config_path) sorted by AUPRC_norm descending."""
    results = []
    for trial_name in sorted(os.listdir(hpo_dir)):
        trial_path = os.path.join(hpo_dir, trial_name)
        if not os.path.isdir(trial_path) or not trial_name.startswith('trial_'):
            # also matches the round{N}_trial_ format
            if not os.path.isdir(trial_path):
                continue
            if 'trial_' not in trial_name:
                continue

        history_file = os.path.join(trial_path, 'train_history.json')
        config_file = os.path.join(trial_path, 'final_config.json')
        if not os.path.exists(history_file):
            continue

        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)

            auprc_norms = history.get('val_auprc_norm', [])
            if not auprc_norms:
                continue

            best_val = max(auprc_norms)
            best_epoch = auprc_norms.index(best_val) + 1
            results.append((trial_name, best_val, best_epoch, config_file))
        except (json.JSONDecodeError, KeyError, IOError) as e:
            print(f'  [跳过] {trial_name}: {e}')
            continue

    results.sort(key=lambda x: x[1], reverse=True)
    return results


def print_top(results, top_n=5):
    """Print the top top_n best results."""
    if not results:
        print('\n未找到有效的 trial 数据。')
        return None

    print(f"\n{'='*70}")
    print(f"  扫描完成！共 {len(results)} 个有效 trial")
    print(f"{'='*70}\n")

    for rank, (name, auprc, epoch, config_path) in enumerate(results[:top_n], 1):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
        except Exception:
            config = {}

        print(f"{'─'*70}")
        print(f"  #{rank}  {name}  |  AUPRC_norm = {auprc:.4f}  (最佳 epoch={epoch})")
        print(f"{'─'*70}")
        print(f"  关键超参数:")
        keys = [
            'learning_rate', 'weight_decay',
            'lambda_smoothness_pre', 'lambda_smoothness_post',
            'lambda_contrastive', 'lambda_push', 'lambda_domain',
            'push_pos_scale', 'contrastive_margin',
            'dropout_rate', 'grl_lambda',
            'mc_top_pct', 'mc_bottom_pct',
            'amplitude_noise_prob', 'channel_dropout_prob',
            'time_warping_prob', 'time_jitter_prob',
            'amplitude_scaling_prob', 'frequency_masking_prob',
        ]
        for k in keys:
            if k in config:
                print(f"    {k:30s} = {config[k]}")
        print()

    # Output the best-config path
    best = results[0]
    best_model = os.path.join(os.path.dirname(best[3]), 'best_model.pth')
    print(f"{'='*70}")
    print(f"  最优 trial:      {best[0]}")
    print(f"  AUPRC_norm:      {best[1]:.4f}  (epoch {best[2]})")
    print(f"  最优配置路径:    {best[3]}")
    print(f"  最优模型路径:    {best_model}")
    print(f"{'='*70}\n")

    return results[0]


def save_best_config(results, output_path):
    """Save the best config as a standalone JSON file."""
    if not results:
        return
    best = results[0]
    try:
        with open(best[3], 'r', encoding='utf-8') as f:
            config = json.load(f)
    except Exception:
        return

    # Add scan information
    config['_scan_info'] = {
        'trial_name': best[0],
        'best_auprc_norm': best[1],
        'best_epoch': best[2],
        'source_config': best[3],
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f'最优配置已保存至: {output_path}')


def main():
    parser = argparse.ArgumentParser(
        description='扫描 HPO trial 目录，找出最优超参数配置')
    parser.add_argument('--dir', type=str, default=None,
                        help='HPO 输出目录 (默认: 自动查找最新的)')
    parser.add_argument('--top', type=int, default=10,
                        help='显示前 N 个最优结果 (默认: 10)')
    parser.add_argument('--save', type=str, default=None,
                        help='保存最优配置到指定 JSON 文件')
    args = parser.parse_args()

    # Auto-find the latest HPO directory
    if args.dir is None:
        outputs_dir = os.path.join(os.path.dirname(__file__), 'outputs')
        if os.path.isdir(outputs_dir):
            hpo_dirs = sorted([
                d for d in os.listdir(outputs_dir)
                if d.startswith('hpo_') and os.path.isdir(os.path.join(outputs_dir, d))
            ], reverse=True)
            if hpo_dirs:
                args.dir = os.path.join(outputs_dir, hpo_dirs[0])
                print(f'自动选择最新 HPO 目录: {args.dir}')
            else:
                print('未找到 HPO 输出目录，请用 --dir 指定')
                return
        else:
            print('outputs 目录不存在')
            return

    results = scan_trials(args.dir)
    best = print_top(results, top_n=args.top)

    if best and args.save:
        save_best_config(results, args.save)


if __name__ == '__main__':
    main()
