"""
各主方向井段 f / R 深度曲线绘制脚本 (使用 pgsn 模型)。

功能:
  1. 从 data/field 原始 CSV 的深度列重建每个主方向样本的实际深度,
     并用 deep.json 标注重新计算标签序列, 与 npy 内标签逐一比对校验对齐。
  2. 加载 pgsn 最优模型 (outputs/best_model.pth) 推理得到
     f_pre = exp(log_f_pre), f_post = exp(log_f_post), R = f_post / f_pre。
  3. 沿深度方向做 Savitzky-Golay 平滑。
  4. 每口井一张图: 左子图为压前/压后 f 曲线, 右子图为 R 曲线;
     纵坐标为深度 (上小下大, invert_yaxis), 深度方向 1 米一小格网格线。
输出:
  图像保存至本脚本所在文件夹。
"""
import os
import sys
import json
import importlib.util
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.signal import savgol_filter

# ---------------- 路径 ----------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pgsn.model import PhysicsGuidedSiameseNet  # noqa: E402
from pgsn.compat import load_checkpoint  # noqa: E402
from well_alias import alias as _alias, build_alias  # noqa: E402

plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

FIELD_DIR = os.path.join(ROOT, 'data', 'field')
V1_DATA_DIR = os.path.join(ROOT, 'data')
CKPT_PATH = os.path.join(ROOT, 'pgsn', 'outputs', 'best_model.pth')
CFG_PATH = os.path.join(ROOT, 'pgsn', 'outputs', 'final_config.json')

# 井名 -> (field 原始目录, pgsn 数据 npy 相对路径)
WELLS = {
    
}

# 井名 -> (英文图题名称, 英文文件名前缀)
WELL_EN = {
    
}

# 平滑窗口目标宽度 (米), 折合约 3m 窗口
SMOOTH_WIN_M = 3.0

# ---------------- Okabe-Ito 色盲友好学术配色 ----------------
C_PRE  = '#0072B2'   # 蓝      - 压前 f
C_POST = '#D55E00'   # 朱红    - 压后 f / 真实正样本区淡填充
C_R    = '#009E73'   # 蓝绿    - R 曲线
C_PRED = '#F0E442'   # 黄      - 预测正样本段
C_THR  = '#000000'   # 黑      - 分割线
C_REF  = '#D55E00'   # 朱红    - R = 1 参考线


# ═══════════════════════════════════════════════════════════════════
#  field_preprocess.py 辅助函数 (动态加载, 避免其模块级 os.chdir 干扰)
# ═══════════════════════════════════════════════════════════════════
def _load_fp_module():
    fp_path = os.path.join(ROOT, 'preprocessing', 'field_preprocess.py')
    spec = importlib.util.spec_from_file_location('field_preprocess_helpers', fp_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fp = _load_fp_module()
parse_deep_config = _fp.parse_deep_config
parse_usable_segments = _fp.parse_usable_segments
is_in_usable_range = _fp.is_in_usable_range
is_fracture_function_per_csv = _fp.is_fracture_function_per_csv
extract_csv_pair_key = _fp.extract_csv_pair_key


def _load_depths(csv_path: str) -> np.ndarray:
    """仅读取 CSV 第 1 列 (深度), 避免加载整段波形。"""
    df = pd.read_csv(csv_path, usecols=[0])
    return df.iloc[:, 0].values.astype(np.float64)


def reconstruct_well_depths(field_dir: str):
    """
    完全复刻 field_preprocess.main 的主方向样本生成顺序,
    仅重建每个样本的深度与标注标签 (不加载波形)。

    Returns:
        depths: (N,) 每个主方向样本的深度 (与 npy 内样本顺序一一对应)
        labels: (N,) 重建的压裂程度标签
    """
    deep_config_path = os.path.join(field_dir, 'deep.json')
    with open(deep_config_path, encoding='utf-8') as f:
        deep_config = json.load(f)

    per_csv_segments = parse_deep_config(deep_config)
    all_segs = per_csv_segments.get('__all__', [])
    per_csv_usable = parse_usable_segments(deep_config)
    all_usable = per_csv_usable.get('__all__', [])

    depths, labels = [], []
    files = os.listdir(field_dir)
    for file in files:
        if file.startswith('.') or not file.startswith('压后') or not file.endswith('.csv'):
            continue
        if 'xx' not in file.lower():
            continue  # 仅主方向

        pre_path = os.path.join(field_dir, '压前' + file[2:])
        post_path = os.path.join(field_dir, file)
        if not os.path.exists(pre_path):
            continue

        pre_depths = _load_depths(pre_path)
        post_depths = _load_depths(post_path)

        com_start = max(pre_depths[0], post_depths[0])
        com_end = min(pre_depths[-1], post_depths[-1])
        if com_start >= com_end:
            continue

        # 与 xtfClass.cut + deep_index 等价: 截取共有深度区间
        i0 = int(np.searchsorted(pre_depths, com_start, side='right')) - 1
        i1 = int(np.searchsorted(pre_depths, com_end, side='right')) - 1
        seg = pre_depths[max(i0, 0): i1 + 1]
        min_len = min(len(seg), len(post_depths))
        if min_len == 0:
            continue

        pair_key = extract_csv_pair_key(file)
        csv_segments = per_csv_segments.get(pair_key, [])
        if not csv_segments and all_segs:
            csv_segments = all_segs
        get_degree = is_fracture_function_per_csv(csv_segments)

        csv_usable = per_csv_usable.get(pair_key, [])
        if not csv_usable and all_usable:
            csv_usable = all_usable

        for deep in seg[:min_len]:
            if not is_in_usable_range(deep, csv_usable):
                continue
            depths.append(deep)
            labels.append(get_degree(deep))

    return np.asarray(depths, dtype=np.float64), np.asarray(labels, dtype=np.float64)


# ═══════════════════════════════════════════════════════════════════
#  模型加载与推理
# ═══════════════════════════════════════════════════════════════════
def build_model(device: torch.device) -> PhysicsGuidedSiameseNet:
    with open(CFG_PATH, encoding='utf-8') as f:
        cfg = json.load(f)
    model = PhysicsGuidedSiameseNet(
        encoder_dim=cfg['encoder_dim'],
        num_heads=cfg['num_heads'],
        dropout_rate=cfg['dropout_rate'],
        dt=cfg['dt'],
        channel_reduction=cfg['channel_reduction'],
        scalar_intermediate=cfg['scalar_intermediate'],
        num_domains=cfg['num_domains'],
        domain_classifier_hidden=cfg['domain_classifier_hidden'],
        use_domain_adversarial=cfg['use_domain_adversarial'],
        num_encoder_blocks=cfg['num_encoder_blocks'],
    ).to(device)
    ckpt = load_checkpoint(CKPT_PATH, device=device)
    state = ckpt['model_state_dict'] if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def load_well_npy(npy_path: str):
    data = np.load(npy_path, allow_pickle=True)
    if data.dtype == object:
        pre = np.stack([item[0] for item in data]).astype(np.float32)
        post = np.stack([item[1] for item in data]).astype(np.float32)
        labels = np.array([float(item[2]) for item in data], dtype=np.float64)
    else:
        pre = data[:, 0].astype(np.float32)
        post = data[:, 1].astype(np.float32)
        labels = None
    return pre, post, labels


@torch.no_grad()
def infer_well(model, pre: np.ndarray, post: np.ndarray, device: torch.device,
               batch_size: int = 256):
    n = len(pre)
    f_pre = np.empty(n, dtype=np.float64)
    f_post = np.empty(n, dtype=np.float64)
    for i in range(0, n, batch_size):
        x = torch.cat([
            torch.from_numpy(pre[i:i + batch_size]),
            torch.from_numpy(post[i:i + batch_size]),
        ], dim=1).to(device)
        log_f_post, log_f_pre, *_ = model(x)
        f_post[i:i + batch_size] = torch.exp(log_f_post).cpu().numpy().flatten()
        f_pre[i:i + batch_size] = torch.exp(log_f_pre).cpu().numpy().flatten()
    return f_pre, f_post


# ═══════════════════════════════════════════════════════════════════
#  平滑与绘图
# ═══════════════════════════════════════════════════════════════════
def smooth_along_depth(y: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """沿深度方向 Savitzky-Golay 平滑, 窗口宽度约 SMOOTH_WIN_M 米。"""
    n = len(y)
    if n < 5:
        return y
    step = float(np.median(np.diff(depths)))
    win = int(round(SMOOTH_WIN_M / max(step, 1e-9)))
    win = max(5, min(win, n if n % 2 == 1 else n - 1))
    if win % 2 == 0:
        win -= 1
    if win < 5:
        return y
    return savgol_filter(y, window_length=win, polyorder=2)


def _add_positive_regions(ax, depths, labels, color=C_POST, alpha=0.10):
    """在深度轴上为连续正样本 (label>=0.5) 区间绘制半透明背景色块。"""
    if labels is None:
        return
    pos = labels >= 0.5
    if not pos.any():
        return
    n = len(depths)
    i = 0
    while i < n:
        if pos[i]:
            start = depths[i]
            while i < n and pos[i]:
                i += 1
            end = depths[i - 1]
            # 扩展边界以覆盖相邻样本间隙
            lo = np.searchsorted(depths, start) - 1
            hi = np.searchsorted(depths, end)
            if lo >= 0:
                start = (start + depths[lo]) / 2
            if hi < n:
                end = (end + depths[hi]) / 2
            ax.axhspan(start, end, facecolor=color, alpha=alpha, zorder=0)
        else:
            i += 1


def _aggregate_by_depth(depths, f_pre, f_post, r_vals):
    """按深度排序; 对重复深度 (多趟/多分段重叠测量) 取平均, 得到单值测井曲线。"""
    order = np.argsort(depths, kind='stable')
    d = depths[order]
    fp = f_pre[order]
    fo = f_post[order]
    rv = r_vals[order]
    u, inv = np.unique(d, return_inverse=True)
    if len(u) == len(d):
        return d, fp, fo, rv
    fp_u = np.zeros_like(u, dtype=np.float64)
    fo_u = np.zeros_like(u, dtype=np.float64)
    rv_u = np.zeros_like(u, dtype=np.float64)
    np.add.at(fp_u, inv, fp)
    np.add.at(fo_u, inv, fo)
    np.add.at(rv_u, inv, rv)
    cnt = np.bincount(inv).astype(np.float64)
    return u, fp_u / cnt, fo_u / cnt, rv_u / cnt


def _otsu_threshold_log(r, nbins=256):
    """在 log10(R) 空间做 Otsu 最大类间方差分割, 返回 R 空间阈值。

    log10(R) 通常呈双峰分布 (未压裂/压裂两簇), Otsu 解落在两簇之间
    的谷底, 且完全不依赖标签, 属无监督划分方案。
    分箱范围用 0.5%~99.5% 分位数裁剪, 避免个别退化样本
    (R ≈ 1e-12) 或极端离群值拉爆值域导致阈值坍缩。
    """
    v = np.log10(np.maximum(r, 1e-12))
    lo, hi = np.percentile(v, [0.5, 99.5])
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        return float(10 ** lo)
    v = np.clip(v, lo, hi)
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.clip(np.digitize(v, edges) - 1, 0, nbins - 1)
    w = np.bincount(idx, minlength=nbins).astype(np.float64)
    m = np.bincount(idx, weights=v, minlength=nbins)
    tot_w, tot_c = w.sum(), m.sum()
    best, best_t = -1.0, 0.5 * (lo + hi)
    w0 = c0 = 0.0
    for i in range(nbins - 1):
        w0 += w[i]
        c0 += m[i]
        w1 = tot_w - w0
        if w0 <= 0 or w1 <= 0:
            continue
        mu0, mu1 = c0 / w0, (tot_c - c0) / w1
        sb = w0 * w1 * (mu0 - mu1) ** 2
        if sb > best:
            best = sb
            best_t = 0.5 * (edges[i] + edges[i + 1])
    return float(10 ** best_t)


def _contiguous_segments(depths, mask):
    """返回布尔掩码对应的连续深度段列表 [(z_start, z_end), ...], 段边界外扩半步距。"""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    segs = []
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            segs.append((start, prev))
            start = i
        prev = i
    segs.append((start, prev))
    out = []
    n = len(depths)
    for s, e in segs:
        z0, z1 = depths[s], depths[e]
        if s > 0:
            z0 = (z0 + depths[s - 1]) / 2
        if e < n - 1:
            z1 = (z1 + depths[e + 1]) / 2
        out.append((z0, z1))
    return out


def _setup_log_x(ax):
    """对数横轴 + 简洁刻度格式 (1/2/5×10^k), 避免缺省 mathtext 刻度乱码。"""
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(plt.LogLocator(base=10, subs=(1.0,)))
    ax.xaxis.set_minor_locator(plt.LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())


def plot_well(depths, f_pre, f_post, r_vals, labels, well_name, save_path):
    """测井综合成果图风格: 结论道 + 深度道 + f 道 + R 道; f/R 道严格 9:1。"""
    # 按深度排序并合并重复深度
    depths, f_pre, f_post, r_vals = _aggregate_by_depth(depths, f_pre, f_post, r_vals)
    if labels is not None:
        order = np.argsort(depths, kind='stable')
        _, inv = np.unique(depths[order], return_inverse=True)
        lab = np.zeros(len(np.unique(depths)), dtype=np.float64)
        np.add.at(lab, inv, labels[order])
        labels = lab / np.bincount(inv)

    f_pre_s = smooth_along_depth(f_pre, depths)
    f_post_s = smooth_along_depth(f_post, depths)
    r_s = smooth_along_depth(r_vals, depths)

    d_min, d_max = float(depths.min()), float(depths.max())
    span = d_max - d_min

    # ---- 布局 (英寸): 各道紧邻拼接, f/R 道 高:宽 = 9:1 ----
    H_ax = float(np.clip(span * 0.11, 8, 42))
    W_ax = H_ax / 9.0
    W_c, W_d = 0.5, 0.95                      # 结论道 / 深度道宽
    m_left, m_right = 0.25, 0.25
    m_bottom = 0.6
    H_row1, H_row2, H_row3 = 0.55, 0.32, 0.32  # 道头三行
    H_leg, H_sub, H_title = 0.42, 0.3, 0.5
    m_top = H_title + H_sub + H_leg + H_row1 + H_row2 + H_row3
    fig_w = m_left + W_c + W_d + 2 * W_ax + m_right
    fig_h = m_top + H_ax + m_bottom
    fig = plt.figure(figsize=(fig_w, fig_h))

    y0 = m_bottom / fig_h
    hfr = H_ax / fig_h
    x_c = m_left / fig_w
    x_d = (m_left + W_c) / fig_w
    x_f = (m_left + W_c + W_d) / fig_w
    x_r = (m_left + W_c + W_d + W_ax) / fig_w
    ax_c = fig.add_axes([x_c, y0, W_c / fig_w, hfr])
    ax_d = fig.add_axes([x_d, y0, W_d / fig_w, hfr], sharey=ax_c)
    ax_f = fig.add_axes([x_f, y0, W_ax / fig_w, hfr], sharey=ax_c)
    ax_r = fig.add_axes([x_r, y0, W_ax / fig_w, hfr], sharey=ax_c)

    # ---- 结论道: 红条 = 真实正样本段 ----
    ax_c.set_xlim(0, 1)
    ax_c.set_xticks([])
    ax_c.tick_params(axis='y', which='both', length=0, labelleft=False)
    if labels is not None:
        for z0, z1 in _contiguous_segments(depths, labels >= 0.5):
            ax_c.add_patch(plt.Rectangle((0.25, z0), 0.5, z1 - z0, facecolor='#E00000',
                                         edgecolor='#8B0000', linewidth=0.8, zorder=2))

    # ---- 深度道 ----
    ax_d.set_xticks([])
    ax_d.tick_params(axis='y', which='both', length=0, labelleft=False)

    # ---- f 道: 压前/压后曲线 (不填充) ----
    ax_f.plot(f_pre_s, depths, color=C_PRE, linewidth=0.9, zorder=2)
    ax_f.plot(f_post_s, depths, color=C_POST, linewidth=0.9, zorder=2)
    _setup_log_x(ax_f)
    ax_f.tick_params(axis='y', which='both', labelleft=False, labelsize=8)
    ax_f.tick_params(axis='x', labelsize=8)

    # ---- R 道: 曲线 + R=1 + 分割线 + 预测正样本段黄色 ----
    ax_r.plot(r_s, depths, color=C_R, linewidth=0.9, zorder=2)
    ax_r.axvline(x=1.0, color=C_REF, linestyle='--', linewidth=1.2, alpha=0.9, zorder=2)
    best_thr = _otsu_threshold_log(r_s)
    segs = _contiguous_segments(depths, r_s >= best_thr)
    thr_label = f'Threshold R = {best_thr:.3g} (Otsu on log$_{{10}}$R)'
    msg = f'  分割线 (Otsu): R = {best_thr:.4g} | 预测正样本段 {len(segs)} 个'
    if labels is not None:
        # 仅作参考评估, 不参与阈值确定
        pred = r_s >= best_thr
        y_true = labels >= 0.5
        tp = (pred & y_true).sum()
        prec = tp / max((pred & y_true).sum() + (pred & ~y_true).sum(), 1)
        rec = tp / max(y_true.sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        msg += f' | 参考 F1 = {f1 * 100:.1f}%'
    print(msg)
    # 黄色填充: 仅 R 曲线超过分割线 (基准线) 的部分
    ax_r.fill_betweenx(depths, best_thr, r_s, where=(r_s >= best_thr),
                       interpolate=True, color=C_PRED, alpha=0.8, zorder=1)
    ax_r.axvline(x=best_thr, color=C_THR, linestyle=':', linewidth=1.3, zorder=3)
    _setup_log_x(ax_r)
    ax_r.tick_params(axis='y', which='both', labelleft=False, labelsize=8)
    ax_r.tick_params(axis='x', labelsize=8)

    # ---- 深度轴: 上小下大; 1 米一小格, 大格随深度标签 ----
    step = 5 if span <= 150 else 10
    for ax in (ax_c, ax_d, ax_f, ax_r):
        ax.invert_yaxis()
        ax.yaxis.set_minor_locator(MultipleLocator(1))
        for s in ax.spines.values():
            s.set_edgecolor('black')
            s.set_linewidth(1.0)
    ax_d.yaxis.set_major_locator(MultipleLocator(step))
    for ax in (ax_f, ax_r):
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.grid(True, which='major', color='#999999', linewidth=0.55)
        ax.grid(True, which='minor', color='#dddddd', linewidth=0.35)
    ax_c.set_ylim(d_max + 0.5, d_min - 0.5)

    # 深度值居中绘制 (成果图风格)
    dv0 = int(np.ceil(d_min / step) * step)
    for dv in range(dv0, int(d_max) + 1, step):
        ax_d.text(0.5, dv, f'{dv}', ha='center', va='center', fontsize=9,
                  transform=ax_d.get_yaxis_transform())

    # ---- 道头三行表格 ----
    def _box(x_in, w_in, y_in, h_in):
        fig.patches.append(plt.Rectangle((x_in / fig_w, y_in / fig_h), w_in / fig_w, h_in / fig_h,
                                         transform=fig.transFigure, fill=False,
                                         edgecolor='black', linewidth=1.0))

    def _ftext(x_in, y_in, s, color='black', fs=9, ha='center'):
        fig.text(x_in / fig_w, y_in / fig_h, s, color=color, fontsize=fs, ha=ha, va='center')

    y3 = m_bottom + H_ax
    y2, y1 = y3 + H_row3, y3 + H_row3 + H_row2
    tracks_x = [(m_left, W_c), (m_left + W_c, W_d),
                (m_left + W_c + W_d, W_ax), (m_left + W_c + W_d + W_ax, W_ax)]
    for x_in, w_in in tracks_x:
        _box(x_in, w_in, y1, H_row1)
        _box(x_in, w_in, y2, H_row2)
        _box(x_in, w_in, y3, H_row3)

    _ftext(m_left + W_c / 2, y1 + H_row1 / 2, 'Fracture', fs=8)
    _ftext(m_left + W_c / 2, y2 + H_row2 / 2, 'label', fs=8)
    _ftext(m_left + W_c + W_d / 2, y1 + H_row1 / 2, 'Depth', fs=10)
    _ftext(m_left + W_c + W_d / 2, y3 + H_row3 / 2, '(m)', fs=9)

    _ftext(x_f * fig_w + W_ax / 2, y1 + H_row1 / 2, '$f$', fs=12)
    _ftext(x_f * fig_w + W_ax * 0.27, y2 + H_row2 / 2, '$f_{pre}$', color=C_PRE, fs=9)
    _ftext(x_f * fig_w + W_ax * 0.73, y2 + H_row2 / 2, '$f_{post}$', color=C_POST, fs=9)
    flo, fhi = ax_f.get_xlim()
    _ftext(x_f * fig_w + W_ax * 0.15, y3 + H_row3 / 2, f'{flo:.2g}', fs=8)
    _ftext(x_f * fig_w + W_ax * 0.5, y3 + H_row3 / 2, 'log', fs=8)
    _ftext(x_f * fig_w + W_ax * 0.85, y3 + H_row3 / 2, f'{fhi:.2g}', fs=8)

    _ftext(x_r * fig_w + W_ax / 2, y1 + H_row1 / 2, '$R$', fs=12)
    _ftext(x_r * fig_w + W_ax * 0.27, y2 + H_row2 / 2, '$R$', color=C_R, fs=9)
    _ftext(x_r * fig_w + W_ax * 0.73, y2 + H_row2 / 2, 'R = 1', color=C_REF, fs=9)
    rlo, rhi = ax_r.get_xlim()
    _ftext(x_r * fig_w + W_ax * 0.15, y3 + H_row3 / 2, f'{rlo:.2g}', fs=8)
    _ftext(x_r * fig_w + W_ax * 0.5, y3 + H_row3 / 2, 'log', fs=8)
    _ftext(x_r * fig_w + W_ax * 0.85, y3 + H_row3 / 2, f'{rhi:.2g}', fs=8)

    # ---- 图例行 + 总标题 ----
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([0], [0], color=C_PRE, lw=1.2, label='Pre-fracturing $f_{pre}$'),
        Line2D([0], [0], color=C_POST, lw=1.2, label='Post-fracturing $f_{post}$'),
        Line2D([0], [0], color=C_R, lw=1.2, label='$R = f_{post}/f_{pre}$'),
        Patch(facecolor=C_PRED, edgecolor='gray', lw=0.5, label='Predicted positive interval'),
    ]
    handles.append(Line2D([0], [0], color=C_THR, ls=':', lw=1.3, label=thr_label))
    if labels is not None:
        handles.append(Patch(facecolor='#E00000', edgecolor='#8B0000', lw=0.5,
                             label='Fracture label (true)'))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, (y1 + H_row1 + 0.03) / fig_h),
               columnspacing=1.2, handletextpad=0.5)
    yH = y1 + H_row1
    fig.text(0.5, (yH + H_leg + H_sub / 2 + 0.05) / fig_h, ha='center', fontsize=9,
             s='$f$: heterogeneity coefficient;  $R = f_{post}/f_{pre}$: fracturing response ratio (log scales)')
    fig.text(0.5, (fig_h - 0.28) / fig_h, ha='center', fontsize=13,
             s=f'{well_name} — Main-direction f / R depth curves (pgsn model)')

    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════════════════════
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}')

    print('加载 pgsn 模型 ...')
    model = build_model(device)

    alias_table = build_alias(list(WELLS))
    for well_name, (field_name, npy_rel) in WELLS.items():
        disp_name = _alias(well_name, alias_table)   # 涉密: 图内只用 X 编号
        print(f'\n==== {disp_name} ====')
        npy_path = os.path.join(V1_DATA_DIR, npy_rel)
        if not os.path.exists(npy_path):
            print(f'  跳过: 数据文件不存在 {npy_path}')
            continue

        pre, post, npy_labels = load_well_npy(npy_path)
        n = len(pre)

        # 重建深度并校验
        depths, recon_labels = reconstruct_well_depths(os.path.join(FIELD_DIR, field_name))
        if len(depths) != n:
            print(f'  警告: 深度重建数量 {len(depths)} != 样本数 {n}, 跳过该井')
            continue
        if npy_labels is not None:
            match = np.allclose(recon_labels, npy_labels, atol=1e-6)
            print(f'  样本数 {n} | 深度 [{depths.min():.2f}, {depths.max():.2f}] m '
                  f'| 标签对齐: {"通过" if match else "失败"}')
            if not match:
                n_bad = int(np.sum(np.abs(recon_labels - npy_labels) > 1e-6))
                print(f'  警告: {n_bad} 个样本标签不一致, 跳过该井以保证深度对齐正确')
                continue
        else:
            print(f'  样本数 {n} | 深度 [{depths.min():.2f}, {depths.max():.2f}] m (无标签)')

        # 推理
        f_pre, f_post = infer_well(model, pre, post, device)
        r_vals = f_post / np.maximum(f_pre, 1e-12)
        print(f'  f_pre ∈ [{f_pre.min():.3g}, {f_pre.max():.3g}] | '
              f'f_post ∈ [{f_post.min():.3g}, {f_post.max():.3g}] | '
              f'R ∈ [{r_vals.min():.3g}, {r_vals.max():.3g}]')

        title_en, stem_en = WELL_EN.get(well_name, (disp_name, disp_name))
        save_path = os.path.join(HERE, f'{stem_en}_main_direction_fR_curves.png')
        plot_well(depths, f_pre, f_post, r_vals, npy_labels, title_en, save_path)
        print(f'  已保存: {save_path}')

    print('\n全部完成。')


if __name__ == '__main__':
    main()
