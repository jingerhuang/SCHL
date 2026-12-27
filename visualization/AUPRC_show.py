"""
AUPRC 含义示意图（基于真实模型评估数据）
=========================================
复现 `pgsn/evaluate.py` 的真实评估流程：加载训练得到的最优模型
(`pgsn/outputs/best_model.pth`)，对真实现场井段样本
(`data/validateDatas/` 中带标签的 .npy 数据) 做前向推理，
获得模型预测分数与真实标签，计算一条真实的 Precision-Recall 曲线
与 AUPRC，并绘制一张解释 AUPRC 含义的示意图：

  - 真实 PR 曲线（来自真实评估，非随机模拟曲线）；
  - 随机分类基线（水平虚线，高度 = 正样本比例 π）；
  - AUPRC 填充（PR 曲线下方的整块面积），按随机基线分为两部分：
    基线以下为默认底色带，基线以上为增幅（gain）色带；曲线低于基线
    时该段全部为默认底色带；
  - 公式注释（AUPRC 积分式）；具体解释性图注在正文图注中给出，
    不写入图内。

图中除坐标轴刻度外不标注具体数值。
绘图风格与 `visualization/plot_noise_augmentation.py` 保持一致
（Times New Roman / 刻度朝内 / 600 dpi LZW TIF 期刊投稿格式）。
另外以相同结构绘制一张对照示意图：随机生成与标签无关的分数，
其 PR 曲线在随机基线附近波动（AUPRC ≈ π），用于对照说明。

输出: `visualization/outputs/auprc_illustration/`
    - fig_auprc_illustration.tif        : 真实评估, 600 dpi, LZW 压缩（期刊投稿用）
    - fig_auprc_illustration.png        : 300 dpi 预览
    - fig_auprc_illustration_random.tif : ≈随机基线的对照, 600 dpi, LZW 压缩
    - fig_auprc_illustration_random.png : 300 dpi 预览
    - fig_score_scatter.tif            : 正/负样本分数散点对照新图, 600 dpi, LZW
    - fig_score_scatter.png            : 300 dpi 预览

运行: 在项目根目录下执行 `python visualization/AUPRC_show.py`
（推理分数与标签会缓存为 .npz，重复运行不再重新推理。）
"""

import os
import sys
import glob

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, average_precision_score

# 项目根目录加入 path, 以便导入 pgsn 模块
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pgsn.model import PhysicsGuidedSiameseNet
from pgsn.compat import load_checkpoint
from pgsn.config import TrainConfig

# ---------- 全局绘图配置 (期刊风格: Times New Roman / 刻度朝内 / 600 dpi) ----------
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'axes.linewidth': 0.8,
    'lines.linewidth': 0.9,
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.unicode_minus': False,
    'legend.fontsize': 9,
})

# Okabe-Ito 色盲安全配色（与项目统一配色库 visualization/palette.py 一致）
CURVE_COLOR = '#0072B2'    # 真实 PR 曲线 / 正样本散点: 深蓝; 基线下默认底色带
BASELINE_COLOR = '#D55E00'  # 随机基线: 朱红
GAIN_COLOR = '#E69F00'      # 基线以上增幅色带: 橙 (Okabe-Ito)
NEG_COLOR = '#999999'       # 负样本散点: 中灰

CKPT_PATH = os.path.join(ROOT, 'pgsn', 'outputs', 'best_model.pth')
VAL_DIR = os.path.join(ROOT, 'data', 'validateDatas')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'outputs', 'auprc_illustration')
CACHE_PATH = os.path.join(OUT_DIR, 'auprc_eval_cache.npz')


def load_model(device):
    """加载 pgsn 训练保存的最优模型 (含配置)。"""
    ckpt = load_checkpoint(CKPT_PATH, device=device)
    cfg = ckpt.get('config') or TrainConfig.load(
        os.path.join(ROOT, 'pgsn', 'outputs', 'final_config.json'))
    num_domains = cfg.num_domains if cfg.use_domain_adversarial else 0
    model = PhysicsGuidedSiameseNet(
        encoder_dim=cfg.encoder_dim,
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        dt=cfg.dt,
        channel_reduction=cfg.channel_reduction,
        scalar_intermediate=cfg.scalar_intermediate,
        num_domains=num_domains,
        domain_classifier_hidden=cfg.domain_classifier_hidden,
        use_domain_adversarial=cfg.use_domain_adversarial,
        num_encoder_blocks=cfg.num_encoder_blocks,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def load_well_data(file_path):
    """加载井段 .npy (object array: [pre(8,400), post(8,400), label])。"""
    data = np.load(file_path, allow_pickle=True)
    pre = np.stack([item[0] for item in data]).astype(np.float32)
    post = np.stack([item[1] for item in data]).astype(np.float32)
    labels = np.array([item[2] for item in data], dtype=np.float32)
    return pre, post, labels


def select_evaluation_file():
    """选取正样本比例最低的验证井段（更典型的不平衡真实评估场景）。"""
    best_path, best_rate, best_data = None, np.inf, None
    for path in sorted(glob.glob(os.path.join(VAL_DIR, '*.npy'))):
        pre, post, labels = load_well_data(path)
        rate = float(labels.mean())
        print(f'候选数据: {os.path.basename(path)} | '
              f'样本数={len(labels)} | 正样本比例={rate:.4f}')
        if rate < best_rate:
            best_path, best_rate, best_data = path, rate, (pre, post, labels)
    return best_path, best_data


def run_inference(model, pre, post, labels, device, batch_size=128):
    """与 pgsn/evaluate.py 一致的推理: score = (confidence + 1) / 2。"""
    scores = []
    n = len(pre)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            pre_b = torch.from_numpy(pre[i:i + batch_size]).to(device)
            post_b = torch.from_numpy(post[i:i + batch_size]).to(device)
            x = torch.cat([pre_b, post_b], dim=1)  # (B, 16, 400)
            conf = model(x)[4]                     # (B, 1), ∈ (−1, 1)
            scores.append(((conf.squeeze(-1) + 1.0) / 2.0).cpu().numpy())
    return np.concatenate(scores), labels


def plot_auprc_schematic(recall, precision, auprc, pos_rate, out_base,
                         curve_label='PR curve',
                         note_xytext=(0.02, 0.015)):
    """绘制单张 AUPRC 含义示意图并保存为期刊级 TIF + 预览 PNG。"""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))

    # 1. AUPRC 填充: 按随机基线分为两部分——
    #    基线以下 (含曲线低于基线的段) 为默认底色带,
    #    基线以上为增幅 (gain) 色带; 两者合起来即曲线下整块面积。
    ax.fill_between(recall, 0, np.minimum(precision, pos_rate),
                    color=CURVE_COLOR, alpha=0.16, zorder=1)
    ax.fill_between(recall, pos_rate, precision,
                    where=precision > pos_rate,
                    color=GAIN_COLOR, alpha=0.30, zorder=1,
                    interpolate=True)

    # 3. PR 曲线
    ax.plot(recall, precision, color=CURVE_COLOR, linewidth=1.5, zorder=3,
            label=curve_label)

    # 4. 随机分类基线: Precision 恒等于正样本比例 π
    ax.axhline(pos_rate, color=BASELINE_COLOR, linestyle='--', linewidth=1.2,
               zorder=3, label='Random baseline')

    # ---- 注释: 公式与 AUPRC 含义（置于右上空白区，不遮挡曲线） ----
    # formula = (r'$\mathrm{AUPRC} = \int_{0}^{1} P(r)\,\mathrm{d}r$')
            #    '\narea under the PR curve;\nlarger shaded area $\\Rightarrow$ '
            #    'stronger\ndiscrimination over random ($\\pi$)')
    # ax.text(0.98, 0.98, formula, fontsize=8.5, color='#333333',
    #         ha='right', va='top', linespacing=1.5,
    #         bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
    #                   edgecolor='0.5', alpha=0.9, linewidth=0.6))

    # ---- 注释: 随机基线含义（单行置于空白带，箭头指向基线，位置由 note_xytext 指定） ----
    ax.annotate('Random classifier: Precision $\\equiv \\pi$ (positive rate)',
                xy=(0.30, pos_rate), xytext=note_xytext,
                fontsize=8.5, color=BASELINE_COLOR, ha='left', va='bottom',
                arrowprops=dict(arrowstyle='->', color=BASELINE_COLOR,
                                lw=0.9, connectionstyle='arc3,rad=-0.2'))

    # ---- 坐标轴 ----
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.minorticks_on()

    # ---- 图例: 置于右上角空白区, 圆角矩形外框 ----
    auprc_patch = mpatches.Patch(facecolor=CURVE_COLOR, alpha=0.16,
                                 label='Base')
    gain_patch = mpatches.Patch(facecolor=GAIN_COLOR, alpha=0.30,
                                label='Gain over baseline')
    ax.legend(handles=ax.get_lines() + [auprc_patch, gain_patch],
              loc='upper right', bbox_to_anchor=(0.99, 0.99),
              handlelength=1.6, labelspacing=0.35,
              frameon=True, framealpha=0.9, edgecolor='0.5',
              fancybox=True, borderpad=0.4)

    fig.tight_layout()
    save_figure(fig, out_base)
    print(f'AUPRC = {auprc:.4f} | 正样本比例 π = {pos_rate:.4f} '
          f'(数值仅打印于控制台, 未写入图中)')


def save_figure(fig, out_base):
    """保存期刊级 TIF (600 dpi, LZW) 与预览 PNG (300 dpi)。"""
    tif_path = out_base + '.tif'
    png_path = out_base + '.png'
    fig.savefig(tif_path, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f'已保存: {tif_path}')
    print(f'已保存: {png_path}')


def plot_score_scatter(cases, out_base):
    """独立新图: 正/负样本预测分数散点对照 (两面板)。

    横轴为预测分数, 正/负样本分两行加垂直抖动展开;
    两群分离程度直观解释 PR 曲线与 AUPRC 的高低。
    cases: [(scores, labels, panel_tag), ...]
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    rng = np.random.default_rng(7)
    for ax, (scores, labels, tag) in zip(axes, cases):
        for val, color in [(1, CURVE_COLOR), (0, NEG_COLOR)]:
            mask = labels == val
            y = val + rng.uniform(-0.35, 0.35, size=int(mask.sum()))
            ax.scatter(scores[mask], y, s=4, alpha=0.35, color=color,
                       edgecolors='none', zorder=2,
                       label='Positive samples' if val == 1
                       else 'Negative samples')
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 1.6)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Negative', 'Positive'])
        ax.set_xlabel('Score')
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.minorticks_on()
        ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontsize=10,
                fontweight='bold', va='bottom', ha='right')

    # 图例: 面板 (a) 两行散点之间的空白带, 圆角矩形外框
    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='', color='w',
               markerfacecolor=CURVE_COLOR, markersize=6,
               label='Positive samples'),
        Line2D([0], [0], marker='o', linestyle='', color='w',
               markerfacecolor=NEG_COLOR, markersize=6,
               label='Negative samples'),
    ]
    axes[0].legend(handles=legend_handles, loc='center',
                   bbox_to_anchor=(0.5, 0.5), handlelength=1.0,
                   labelspacing=0.35, frameon=True, framealpha=0.9,
                   edgecolor='0.5', fancybox=True, borderpad=0.4)

    fig.tight_layout()
    save_figure(fig, out_base)


def make_random_baseline_example(pos_rate, n=1958, seed=42):
    """随机生成一组与标签无关的分数: PR 曲线在随机基线附近波动。

    分数与标签完全独立（均匀随机）, 按分数降序取样本时正样本比例
    始终约等于 π, 因此 PR 曲线 ≈ 基线, AUPRC ≈ π。
    """
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < pos_rate).astype(np.float64)
    scores = rng.uniform(0.0, 1.0, size=n)
    return scores, labels


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- 获取真实评估的预测分数与标签 (带缓存) ----
    if os.path.exists(CACHE_PATH):
        cache = np.load(CACHE_PATH)
        scores, labels = cache['scores'], cache['labels']
        print(f'使用缓存的评估结果: {CACHE_PATH}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'运行设备: {device}')
        model = load_model(device)
        data_path, (pre, post, labels) = select_evaluation_file()
        print(f'评估数据: {data_path}')
        scores, labels = run_inference(model, pre, post, labels, device)
        np.savez_compressed(CACHE_PATH, scores=scores, labels=labels)
        print(f'评估结果已缓存: {CACHE_PATH}')

    # ---- 计算真实 PR 曲线与 AUPRC ----
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = float(average_precision_score(labels, scores))
    pos_rate = float(labels.mean())
    print(f'样本数: {len(labels)} | 正样本: {int(labels.sum())} | '
          f'负样本: {int((1 - labels).sum())}')

    plot_auprc_schematic(recall, precision, auprc, pos_rate,
                         os.path.join(OUT_DIR, 'fig_auprc_illustration'))

    # ---- 对照: ≈随机基线的示意图（随机生成与标签无关的分数） ----
    scores_b, labels_b = make_random_baseline_example(pos_rate)
    precision_b, recall_b, _ = precision_recall_curve(labels_b, scores_b)
    auprc_b = float(average_precision_score(labels_b, scores_b))
    pos_rate_b = float(labels_b.mean())
    plot_auprc_schematic(recall_b, precision_b, auprc_b, pos_rate_b,
                         os.path.join(OUT_DIR, 'fig_auprc_illustration_random'),
                         curve_label='PR curve (random)',
                         note_xytext=(0.02, 0.22))

    # ---- 新图: 正/负样本分数散点对照 (直观展示数据区分情况) ----
    plot_score_scatter([(scores, labels, '(a)'),
                        (scores_b, labels_b, '(b)')],
                       os.path.join(OUT_DIR, 'fig_score_scatter'))

    print(f'\n完成，输出目录: {OUT_DIR}')


if __name__ == '__main__':
    main()
