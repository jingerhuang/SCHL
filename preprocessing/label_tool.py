#!/usr/bin/env python3
"""
Interactive labeling tool (Streamlit) - for annotating fracture segments in field data

Features:
- Show a (depth x time sample) difference heatmap, computed from post[1,:] - pre[1,:]
- Interactive thresholds (low/high): values below low or above high are set to low (background)
- Interactively annotate fracture segments, each with its own feathering width
- Overlay color blocks after confirming (core zone red, feathering zone orange)
- Support manual colorbar range adjustment and a one-click toggle for absolute values
- Save annotations to deep.json of the corresponding well section (per-CSV format)
- Each CSV pair is labeled independently

Usage:
    streamlit run preprocessing/label_tool.py
    or
    cd preprocessing && streamlit run label_tool.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import sys
import copy
from pathlib import Path
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# STC velocity analysis
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_stc import STCPipeline as STCPipelineMod

# ==================== Page configuration ====================
st.set_page_config(
    page_title="压裂段打标工具",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== Utility functions ====================


def get_field_dir() -> Path:
    """Get the absolute path of the field data directory"""
    script_dir = Path(__file__).resolve().parent
    return (script_dir.parent / 'field').resolve()


def discover_csv_pairs(folder_path: Path) -> list[str]:
    """
    Discover the CSV pairs in a folder.

    Returns: list of pair keys, e.g. ["SEG001", "SEG002", ...]
    """
    pairs = set()
    for f in folder_path.iterdir():
        if f.suffix != '.csv' or f.name.startswith('.'):
            continue
        name = f.stem  # without extension
        # Strip the 压前_ or 压后_ prefix to get the pair key
        for prefix in ('压后_', '压前_'):
            if name.startswith(prefix):
                pairs.add(name[len(prefix):])
                break
    return sorted(pairs)


def load_csv_pair(folder_path: Path, pair_key: str):
    """
    Load a pair of pre/post-fracturing CSV data.

    Returns: (pre_data, post_data, depth_array) or (None, None, None)
    pre_data/post_data have shape (n_depths, 8, 400)
    """
    pre_path = folder_path / f'压前_{pair_key}.csv'
    post_path = folder_path / f'压后_{pair_key}.csv'

    if not pre_path.exists() or not post_path.exists():
        return None, None, None

    pre_df = pd.read_csv(pre_path)
    post_df = pd.read_csv(post_path)

    depth_pre = pre_df.iloc[:, 0].values.astype(np.float64)
    depth_post = post_df.iloc[:, 0].values.astype(np.float64)
    pre_data = pre_df.iloc[:, 1:].values.astype(np.float64)
    post_data = post_df.iloc[:, 1:].values.astype(np.float64)

    # Find the overlapping depth range
    com_start = max(depth_pre[0], depth_post[0])
    com_end = min(depth_pre[-1], depth_post[-1])

    if com_start >= com_end:
        return None, None, None

    # Crop to the overlapping range
    pre_start = np.searchsorted(depth_pre, com_start, side='right') - 1
    pre_end = np.searchsorted(depth_pre, com_end, side='left') + 1
    post_start = np.searchsorted(depth_post, com_start, side='right') - 1
    post_end = np.searchsorted(depth_post, com_end, side='left') + 1

    depth = depth_post[post_start:post_end]
    pre_data = pre_data[pre_start:pre_end].reshape(-1, 8, 400)
    post_data = post_data[post_start:post_end].reshape(-1, 8, 400)

    # Ensure equal lengths (use the smaller one)
    min_len = min(len(pre_data), len(post_data))
    return pre_data[:min_len], post_data[:min_len], depth[:min_len]


def normalize_to_range(data):
    """
    Normalize the whole matrix to [-1, 1] by its maximum absolute value.
    Preserves amplitude contrast between channels (consistent with field_preprocess.py).
    """
    max_abs = np.max(np.abs(data))
    if max_abs < 1e-10:
        return np.zeros_like(data)
    return data / max_abs


def compute_diff_image(pre_data, post_data):
    """
    Compute the difference image: after normalizing pre/post (8,400) independently per depth point,
    compute the post - pre difference averaged over the 8 receivers.

    Returns: difference matrix of shape (n_depths, 400)
    """
    n_depths = len(pre_data)
    diff = np.zeros((n_depths, 400), dtype=np.float64)
    for i in range(n_depths):
        pre_norm = normalize_to_range(pre_data[i])   # (8, 400) -> [-1, 1]
        post_norm = normalize_to_range(post_data[i])  # (8, 400) -> [-1, 1]
        diff_per_az = post_norm - pre_norm            # (8, 400)
        diff[i] = diff_per_az.mean(axis=0)            # average over 8 azimuths -> (400,)
    return diff


def apply_threshold(data, low, high):
    """
    Apply threshold clamping: < low -> low, > high -> low
    Consistent with default_showFun in show_data.py
    """
    clamped = np.where(data < low, low, data)
    clamped = np.where(clamped > high, low, clamped)
    return clamped


def compute_velocity_profile(pre_data, post_data, depth_array,
                              out_v=50, stride=1, device=None):
    """
    Use model_stc.STCPipeline to compute the most likely wave velocity at each depth point before and after fracturing.
    Most likely velocity = velocity at the peak of the STC coherence image (velocity coordinate of the maximum coherence).
    The dominant frequency Fx is extracted automatically from each depth point's spectrum (peak frequency).

    Args:
        pre_data:   (n_depths, 8, 400) pre-fracturing data
        post_data:  (n_depths, 8, 400) post-fracturing data
        depth_array:(n_depths,) depth values
        out_v:      slowness/velocity resolution (number of points on the STC output velocity axis, default 50)
        stride:     compute STC every stride depth points (for speed)
        device:     compute device, chosen automatically by default

    Returns:
        v_pre_peak:  (n_depths,)  most likely velocity before fracturing (m/s)
        v_post_peak: (n_depths,)  most likely velocity after fracturing (m/s)
        fx_arr:      (n_depths,)  dominant frequency extracted at each depth point (Hz)
    """
    import torch
    n_depths = len(pre_data)
    indices = list(range(0, n_depths, max(1, stride)))

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    DT = 0.000036  # 36ns fixed time step

    # Automatically extract the dominant frequency (peak frequency) of each depth point
    def extract_fx(data_block):
        """Extract the dominant frequency (Hz) from an (8,400) waveform block"""
        spec = np.abs(np.fft.rfft(data_block, axis=1))  # (8, 201)
        spec_avg = spec.mean(axis=0)  # average spectrum of the 8 receivers
        freqs = np.fft.rfftfreq(400, d=DT)
        # Restrict the peak search to 500~10000 Hz
        mask = (freqs >= 500) & (freqs <= 10000)
        if mask.any():
            peak_idx = np.argmax(spec_avg[mask])
            return float(freqs[mask][peak_idx])
        return 3000.0  # default fallback

    fx_values = np.array([extract_fx(pre_data[i]) for i in indices])

    pipeline = STCPipelineMod(
        out_v=out_v, out_t=50,
        v_min=400, v_max=7000,
        max_time_starts=50,
    ).to(device)

    def compute_peak_velocity(data_blocks):
        """
        Compute STC for data_blocks (n_samples, 8, 400) and extract the peak velocity.
        Returns: (n_samples,) most likely velocity (m/s)
        """
        batch_data = torch.from_numpy(
            data_blocks[indices].astype(np.float64)
        ).to(device)
        fx_tensor = torch.from_numpy(fx_values.astype(np.float64)).to(device)

        with torch.no_grad():
            stc_out, s_edges, _, _ = pipeline(batch_data, fx_tensor)
        # stc_out: (B, out_v, out_t), s_edges: (B, 2) -> [s_min, s_max]

        stc_np = stc_out.cpu().numpy()        # (B, out_v, out_t)
        s_edges_np = s_edges.cpu().numpy()    # (B, 2)

        v_peaks = np.zeros(len(indices), dtype=np.float64)
        for b in range(len(indices)):
            s_min = float(s_edges_np[b, 0])   # minimum slowness
            s_max = float(s_edges_np[b, 1])   # maximum slowness
            # Slowness axis is linear -> velocity axis = 1/slowness
            s_axis = np.linspace(s_min, s_max, out_v)
            v_axis = 1.0 / s_axis             # (out_v,) velocity increases along the axis
            # Take max along the time axis to get the peak coherence for each velocity
            coherence_peak = stc_np[b].max(axis=1)  # (out_v,)
            best_idx = int(np.argmax(coherence_peak))
            v_peaks[b] = float(v_axis[best_idx])
        return v_peaks

    # Peak velocity before fracturing
    v_pre_peaks = compute_peak_velocity(pre_data)
    # Peak velocity after fracturing
    v_post_peaks = compute_peak_velocity(post_data)

    # Interpolate to all depth points
    v_pre_full = np.interp(depth_array, depth_array[indices], v_pre_peaks)
    v_post_full = np.interp(depth_array, depth_array[indices], v_post_peaks)
    fx_full = np.interp(depth_array, depth_array[indices], fx_values)

    return v_pre_full, v_post_full, fx_full


def load_deep_config(folder_path: Path) -> dict:
    """Load deep.json, supporting both old and new formats"""
    json_path = folder_path / 'deep.json'
    if not json_path.exists():
        return {
            'fractures': {},
            'usable_segments': {},
            'threshold_low': 0.2,
            'threshold_high': 0.7,
            'use_abs': False,
        }

    with open(json_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # Handle the old format: {"fractures": [[start, end], ...]} or the per-azimuth format
    fractures = config.get('fractures', {})
    if isinstance(fractures, list):
        # Oldest format: global list of annotated segments
        config['fractures'] = {'__legacy__': [
            {'start': float(s[0]), 'end': float(s[1]), 'feather': 1.0}
            for s in fractures
        ]}
    elif isinstance(fractures, dict):
        # Check whether this is the per-azimuth format (keys "0","1",...,"7")
        az_keys = {str(i) for i in range(8)}
        if az_keys & set(fractures.keys()):
            # per-azimuth format -> convert to per-CSV (cannot be mapped, kept as legacy)
            converted = {f'__legacy_az{k}__': v for k, v in fractures.items()}
            # Also try merging into a unified format
            all_segs = []
            for az_str, segs in fractures.items():
                for s in segs:
                    entry = s if isinstance(s, dict) else \
                        {'start': s[0], 'end': s[1], 'feather': s[2] if len(s) > 2 else 1.0}
                    all_segs.append(entry)
            if all_segs:
                converted['__legacy__'] = all_segs
            config['fractures'] = converted

    # Ensure default thresholds exist
    config.setdefault('threshold_low', 0.2)
    config.setdefault('threshold_high', 0.7)
    config.setdefault('use_abs', False)
    config.setdefault('usable_segments', {})

    return config


def save_deep_config(folder_path: Path, config: dict):
    """Save deep.json"""
    json_path = folder_path / 'deep.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def get_segments_for_key(config: dict, pair_key: str) -> list[dict]:
    """
    Get the annotated segments for the given CSV pair from the config.

    Returns: [{'start': float, 'end': float, 'feather': float}, ...]
    """
    fractures = config.get('fractures', {})
    segs = fractures.get(pair_key, [])
    if not segs and '__legacy__' in fractures:
        segs = fractures.get('__legacy__', [])

    # Normalize
    result = []
    for s in segs:
        if isinstance(s, dict):
            result.append({
                'start': float(s['start']),
                'end': float(s['end']),
                'feather': float(s.get('feather', 1.0)),
            })
        elif isinstance(s, (list, tuple)):
            result.append({
                'start': float(s[0]),
                'end': float(s[1]),
                'feather': float(s[2]) if len(s) > 2 else 1.0,
            })
    return sorted(result, key=lambda x: x['start'])


def get_usable_segments_for_key(config: dict, pair_key: str) -> list[dict]:
    """
    Get the usable segments for the given CSV pair from the config.

    Returns: [{'start': float, 'end': float}, ...]
    """
    usable = config.get('usable_segments', {})
    segs = usable.get(pair_key, [])
    if not segs and '__all__' in usable:
        segs = usable.get('__all__', [])

    result = []
    for s in segs:
        if isinstance(s, dict):
            result.append({
                'start': float(s['start']),
                'end': float(s['end']),
            })
        elif isinstance(s, (list, tuple)):
            result.append({
                'start': float(s[0]),
                'end': float(s[1]),
            })
    return sorted(result, key=lambda x: x['start'])


def compute_label(depth_val: float, segments: list[dict]) -> float:
    """
    Compute the label (0~1) from a depth value and the annotated segments.

    Core zone: 1.0, feathering zone: (0, 1), non-fractured zone: 0.0
    Takes the maximum when segments overlap.
    """
    degree = 0.0
    for seg in segments:
        start, end, feather = seg['start'], seg['end'], seg['feather']
        if depth_val < start - feather or depth_val > end + feather:
            continue
        if depth_val < start:
            val = (depth_val - (start - feather)) / feather
        elif depth_val > end:
            val = ((end + feather) - depth_val) / feather
        else:
            val = 1.0
        degree = max(degree, val)
    return degree


# ==================== Initialize Session State ====================


def init_session_state():
    """Initialize all session_state keys"""
    defaults = {
        'selected_folder': None,
        'selected_csv': None,
        'data_loaded': False,
        'pre_data': None,
        'post_data': None,
        'depth_array': None,
        'diff_raw': None,          # raw difference matrix (unclamped)
        'diff_display': None,      # difference matrix currently displayed (after clamping)
        'segments': [],            # annotated segments of the current CSV
        'usable_segments': [],     # usable segments of the current CSV
        'all_config': None,        # full deep.json config
        'folder_path_str': None,
        'pair_key': None,
        'last_selected_csv': None,  # used to detect CSV switches
        # Temporary segment being edited
        'edit_start': 0.0,
        'edit_end': 0.0,
        'edit_feather': 1.0,
        # STC velocity profile
        'stc_v_pre_peak': None,    # (n_depths,) most likely velocity before fracturing
        'stc_v_post_peak': None,   # (n_depths,) most likely velocity after fracturing
        'stc_fx_arr': None,        # (n_depths,) automatically extracted dominant frequency
        'stc_out_v': 50,           # slowness resolution (number of points on the velocity axis)
        'stc_stride': 5,           # sampling stride
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ==================== Main UI ====================


def main():
    init_session_state()

    st.title("🏷️ 压裂段交互打标工具")
    st.caption("基于压前/压后差值图像的交互式标注 | 每个CSV配对一个独立标签")

    field_dir = get_field_dir()

    # ========== Sidebar ==========
    with st.sidebar:
        st.header("📁 数据选择")

        # --- Folder selection ---
        folders = sorted(
            d.name for d in field_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        )
        if not folders:
            st.error("未找到任何现场数据文件夹")
            st.stop()

        folder_idx = 0
        if st.session_state['selected_folder'] in folders:
            folder_idx = folders.index(st.session_state['selected_folder'])

        selected_folder = st.selectbox(
            "数据文件夹",
            folders,
            index=folder_idx,
            key='folder_selector',
        )

        folder_path = field_dir / selected_folder

        # Reset when the folder changes
        if st.session_state['selected_folder'] != selected_folder:
            st.session_state['selected_folder'] = selected_folder
            st.session_state['selected_csv'] = None
            st.session_state['data_loaded'] = False
            st.session_state['all_config'] = load_deep_config(folder_path)

        # Load the config on first use
        if st.session_state['all_config'] is None:
            st.session_state['all_config'] = load_deep_config(folder_path)

        # --- CSV pair selection ---
        pairs = discover_csv_pairs(folder_path)
        if not pairs:
            st.error("未找到 CSV 配对文件")
            st.stop()

        csv_idx = 0
        if st.session_state['selected_csv'] in pairs:
            csv_idx = pairs.index(st.session_state['selected_csv'])

        selected_csv = st.selectbox(
            "CSV 配对",
            pairs,
            index=csv_idx,
            key='csv_selector',
            help="选择一个压前/压后 CSV 配对进行标注",
        )

        # Load data when the CSV changes
        csv_changed = (st.session_state['selected_csv'] != selected_csv or
                       not st.session_state['data_loaded'])
        if csv_changed:
            st.session_state['selected_csv'] = selected_csv
            with st.spinner(f"加载数据 {selected_csv}..."):
                pre, post, depth = load_csv_pair(folder_path, selected_csv)
                if pre is None:
                    st.error(f"无法加载配对: {selected_csv}")
                    st.stop()
                st.session_state['pre_data'] = pre
                st.session_state['post_data'] = post
                st.session_state['depth_array'] = depth
                st.session_state['diff_raw'] = compute_diff_image(pre, post)
                st.session_state['data_loaded'] = True
                st.session_state['folder_path_str'] = str(folder_path)
                st.session_state['pair_key'] = selected_csv
                # Load existing annotations for this pair
                st.session_state['segments'] = get_segments_for_key(
                    st.session_state['all_config'], selected_csv)
                # Load existing usable segments for this pair
                st.session_state['usable_segments'] = get_usable_segments_for_key(
                    st.session_state['all_config'], selected_csv)
                # Reset the edit depth range to the current data range
                st.session_state['edit_start'] = float(depth[0])
                st.session_state['edit_end'] = float(depth[-1])
                # Trigger the STC velocity computation
                st.session_state['stc_v_pre_peak'] = None
                st.session_state['stc_v_post_peak'] = None
                st.session_state['stc_fx_arr'] = None

        # --- Display settings ---
        st.divider()
        st.header("🎨 显示设置")

        # Thresholds
        config = st.session_state['all_config']
        th_low = st.slider(
            "低阈值 (low)", 0.0, 2.0,
            value=float(config.get('threshold_low', 0.2)),
            step=0.01,
            help="低于此值的差异置为背景值",
            key='slider_low',
        )
        th_high = st.slider(
            "高阈值 (high)", 0.0, 2.0,
            value=float(config.get('threshold_high', 0.7)),
            step=0.01,
            help="高于此值的差异置为背景值",
            key='slider_high',
        )

        use_abs = st.checkbox(
            "取绝对值",
            value=bool(config.get('use_abs', False)),
            help="切换显示 |diff| 或原始 diff",
            key='check_abs',
        )

        # Color range
        col1, col2 = st.columns(2)
        with col1:
            vmin = st.number_input(
                "vmin", value=None, step=0.01, format="%.2f",
                placeholder="auto",
                key='num_vmin',
                help="颜色条下限（留空自动）",
            )
        with col2:
            vmax = st.number_input(
                "vmax", value=None, step=0.01, format="%.2f",
                placeholder="auto",
                key='num_vmax',
                help="颜色条上限（留空自动）",
            )

        # Update the thresholds in the config
        st.session_state['all_config']['threshold_low'] = th_low
        st.session_state['all_config']['threshold_high'] = th_high
        st.session_state['all_config']['use_abs'] = use_abs

        # Compute the display data
        if st.session_state['data_loaded']:
            diff = st.session_state['diff_raw'].copy()
            if use_abs:
                diff = np.abs(diff)
            diff_clamped = apply_threshold(diff, th_low, th_high)
            st.session_state['diff_display'] = diff_clamped

        # --- STC velocity analysis ---
        st.divider()
        st.header("📡 地层速度 (STC)")

        st.caption("时间步长: 36ns | 主频: 自动提取 (500~10000Hz)")

        stc_out_v = st.slider(
            "慢度分辨率 (out_v)", 10, 200,
            value=int(st.session_state['stc_out_v']),
            step=10,
            key='input_out_v',
            help="STC 输出速度轴点数。越大越精细，计算越慢",
        )
        stc_stride = st.slider(
            "深度采样步长", 1, 50,
            value=int(st.session_state['stc_stride']),
            step=1,
            key='input_stride',
            help="每隔 N 个深度点计算 STC（值越小越精细但越慢）",
        )

        st.session_state['stc_out_v'] = stc_out_v
        st.session_state['stc_stride'] = stc_stride

        need_stc = (st.session_state['data_loaded'] and
                     (st.session_state['stc_v_pre_peak'] is None or
                      st.button("🔄 重新计算 STC 速度剖面", width='stretch')))

        if need_stc:
            with st.spinner(f"计算 STC 速度剖面 (out_v={stc_out_v}, 步长={stc_stride})..."):
                try:
                    v_pre, v_post, fx_arr = compute_velocity_profile(
                        st.session_state['pre_data'],
                        st.session_state['post_data'],
                        st.session_state['depth_array'],
                        out_v=stc_out_v,
                        stride=stc_stride,
                    )
                    st.session_state['stc_v_pre_peak'] = v_pre
                    st.session_state['stc_v_post_peak'] = v_post
                    st.session_state['stc_fx_arr'] = fx_arr
                except Exception as e:
                    st.warning(f"STC 计算失败: {e}")

        if st.session_state['stc_v_pre_peak'] is not None:
            v_pre = st.session_state['stc_v_pre_peak']
            v_post = st.session_state['stc_v_post_peak']
            fx_arr = st.session_state['stc_fx_arr']
            fx_str = ""
            if fx_arr is not None:
                fx_str = (f" | Fx: {fx_arr.min():.0f}~{fx_arr.max():.0f} Hz "
                          f"(均值 {fx_arr.mean():.0f})")
            st.caption(
                f"压前波速: {v_pre.min():.0f}~{v_pre.max():.0f} m/s (均值 {v_pre.mean():.0f}) | "
                f"压后波速: {v_post.min():.0f}~{v_post.max():.0f} m/s (均值 {v_post.mean():.0f})"
                f"{fx_str}"
            )

        # --- Annotated segment info ---
        st.divider()
        st.header("📋 当前标注段")
        if st.session_state['segments']:
            for i, seg in enumerate(st.session_state['segments']):
                st.text(
                    f"#{i+1}: [{seg['start']:.1f} - {seg['end']:.1f}]m  "
                    f"羽化={seg['feather']:.1f}m"
                )
        else:
            st.caption("（无标注段）")

        st.divider()
        total_segs = sum(
            len(v) if isinstance(v, list) else 0
            for k, v in st.session_state['all_config'].get('fractures', {}).items()
            if not k.startswith('__legacy')
        )
        st.metric("已标注 CSV 数", f"{total_segs} 段")

        # --- Usable segment info ---
        st.divider()
        st.header("🟢 可用段")
        st.caption("仅可用段范围内的数据会被预处理到数据集")
        if st.session_state['usable_segments']:
            for i, seg in enumerate(st.session_state['usable_segments']):
                st.text(f"#{i+1}: [{seg['start']:.1f} - {seg['end']:.1f}]m")
        else:
            st.caption("（无可用段 → 全深度可用）")

        total_usable = sum(
            len(v) if isinstance(v, list) else 0
            for k, v in st.session_state['all_config'].get('usable_segments', {}).items()
            if not k.startswith('__')
        )
        if total_usable > 0:
            st.caption(f"全局已设 {total_usable} 个可用段")

    # ========== Main panel ==========

    if not st.session_state['data_loaded']:
        st.info("👈 请从左侧边栏选择一个 CSV 配对")
        st.stop()

    depth = st.session_state['depth_array']
    diff_display = st.session_state['diff_display']
    n_depths = len(depth)
    depth_min, depth_max = float(depth[0]), float(depth[-1])

    # --- Heatmap + velocity profile (side by side) ---
    st.subheader(f"差值热力图 — {selected_csv}")
    n_time_cols = diff_display.shape[1]
    st.caption(
        f"深度: {depth_min:.2f} ~ {depth_max:.2f}m | "
        f"{n_depths} 深度点 × {n_time_cols} 时间采样 | "
        f"8接收器均值归一化压后-压前差值"
    )

    has_velocity = st.session_state['stc_v_pre_peak'] is not None
    if has_velocity:
        fig = make_subplots(
            rows=1, cols=2,
            column_widths=[0.62, 0.38],
            shared_yaxes=True,
            horizontal_spacing=0.04,
            subplot_titles=('差值热力图', '地层速度剖面'),
        )
    else:
        fig = go.Figure()

    zmin_val = vmin if vmin is not None else None
    zmax_val = vmax if vmax is not None else None
    colorscale = 'RdYlBu_r' if not use_abs else 'Viridis'

    # ---- Heatmap ----
    heatmap_trace = go.Heatmap(
        z=diff_display,
        x=list(range(n_time_cols)),
        y=depth,
        colorscale=colorscale,
        zmin=zmin_val,
        zmax=zmax_val,
        colorbar=dict(
            title='差值',
            thickness=15,
            len=0.85,
            x=1.01,
        ),
        hovertemplate=(
            '时间: %{x}<br>'
            '深度: %{y:.2f}m<br>'
            '差值: %{z:.4f}<extra></extra>'
        ),
        name='差值',
    )

    if has_velocity:
        fig.add_trace(heatmap_trace, row=1, col=1)
    else:
        fig.add_trace(heatmap_trace)

    # ---- Velocity profile ----
    if has_velocity:
        v_pre = st.session_state['stc_v_pre_peak']
        v_post = st.session_state['stc_v_post_peak']
        v_min_all = min(v_pre.min(), v_post.min()) * 0.9
        v_max_all = max(v_pre.max(), v_post.max()) * 1.1

        fig.add_trace(go.Scatter(
            x=v_pre, y=depth,
            mode='lines',
            line=dict(color='dodgerblue', width=1.8),
            name='压前波速',
            hovertemplate='压前: %{x:.0f} m/s<br>深度: %{y:.2f}m<extra></extra>',
        ), row=1, col=2)

        fig.add_trace(go.Scatter(
            x=v_post, y=depth,
            mode='lines',
            line=dict(color='crimson', width=1.8),
            name='压后波速',
            hovertemplate='压后: %{x:.0f} m/s<br>深度: %{y:.2f}m<extra></extra>',
        ), row=1, col=2)

        fig.update_xaxes(
            title_text='速度 (m/s)', row=1, col=2,
            range=[v_min_all, v_max_all],
        )

    # ---- Overlay annotated segments (heatmap) ----
    shapes_heatmap = []
    for seg in st.session_state['segments']:
        s, e, fv = seg['start'], seg['end'], seg['feather']
        # Core zone
        shapes_heatmap.append(dict(
            type='rect', x0=-0.5, x1=n_time_cols - 0.5, y0=s, y1=e,
            fillcolor='rgba(220, 38, 38, 0.30)',
            line=dict(width=1, color='rgba(180, 20, 20, 0.7)'),
            layer='above',
        ))
        # Feathering zone
        if fv > 0:
            fl = max(depth_min, s - fv)
            if fl < s:
                shapes_heatmap.append(dict(
                    type='rect', x0=-0.5, x1=n_time_cols - 0.5, y0=fl, y1=s,
                    fillcolor='rgba(255, 165, 0, 0.18)',
                    line=dict(width=0.5, color='rgba(255, 165, 0, 0.5)', dash='dash'),
                    layer='above',
                ))
            fh = min(depth_max, e + fv)
            if fh > e:
                shapes_heatmap.append(dict(
                    type='rect', x0=-0.5, x1=n_time_cols - 0.5, y0=e, y1=fh,
                    fillcolor='rgba(255, 165, 0, 0.18)',
                    line=dict(width=0.5, color='rgba(255, 165, 0, 0.5)', dash='dash'),
                    layer='above',
                ))

    # ---- Overlay annotated segments (velocity profile) ----
    shapes_velocity = []
    if has_velocity:
        for seg in st.session_state['segments']:
            s, e, fv = seg['start'], seg['end'], seg['feather']
            # Core zone - spans the velocity range
            shapes_velocity.append(dict(
                type='rect', x0=v_min_all, x1=v_max_all, y0=s, y1=e,
                fillcolor='rgba(220, 38, 38, 0.25)',
                line=dict(width=1, color='rgba(180, 20, 20, 0.6)'),
                layer='above',
                xref='x2', yref='y2',
            ))
            # Feathering zone
            if fv > 0:
                fl = max(depth_min, s - fv)
                if fl < s:
                    shapes_velocity.append(dict(
                        type='rect', x0=v_min_all, x1=v_max_all, y0=fl, y1=s,
                        fillcolor='rgba(255, 165, 0, 0.15)',
                        line=dict(width=0.5, color='rgba(255, 165, 0, 0.4)', dash='dash'),
                        layer='above',
                        xref='x2', yref='y2',
                    ))
                fh = min(depth_max, e + fv)
                if fh > e:
                    shapes_velocity.append(dict(
                        type='rect', x0=v_min_all, x1=v_max_all, y0=e, y1=fh,
                        fillcolor='rgba(255, 165, 0, 0.15)',
                        line=dict(width=0.5, color='rgba(255, 165, 0, 0.4)', dash='dash'),
                        layer='above',
                        xref='x2', yref='y2',
                    ))

    # ---- Overlay usable segments (heatmap) - semi-transparent green ----
    for seg in st.session_state['usable_segments']:
        s, e = seg['start'], seg['end']
        shapes_heatmap.append(dict(
            type='rect', x0=-0.5, x1=n_time_cols - 0.5, y0=s, y1=e,
            fillcolor='rgba(34, 197, 94, 0.22)',
            line=dict(width=2, color='rgba(22, 163, 74, 0.8)', dash='dashdot'),
            layer='above',
        ))

    # ---- Overlay usable segments (velocity profile) - semi-transparent green ----
    if has_velocity:
        for seg in st.session_state['usable_segments']:
            s, e = seg['start'], seg['end']
            shapes_velocity.append(dict(
                type='rect', x0=v_min_all, x1=v_max_all, y0=s, y1=e,
                fillcolor='rgba(34, 197, 94, 0.18)',
                line=dict(width=2, color='rgba(22, 163, 74, 0.7)', dash='dashdot'),
                layer='above',
                xref='x2', yref='y2',
            ))

    all_shapes = shapes_heatmap + shapes_velocity

    fig.update_layout(
        shapes=all_shapes,
        height=700,
        margin=dict(l=60, r=60, t=40, b=40),
        hovermode='closest',
        dragmode='pan',
        legend=dict(x=1.05, y=1),
    )

    # Update the heatmap axes
    if has_velocity:
        fig.update_xaxes(
            title_text='时间采样序号', row=1, col=1,
            side='bottom', fixedrange=False,
        )
        fig.update_yaxes(
            title_text='深度 (m)', row=1, col=1,
            autorange='reversed', fixedrange=False,
        )
        fig.update_yaxes(
            autorange='reversed', row=1, col=2,
            fixedrange=False,
        )
    else:
        fig.update_xaxes(
            title='时间采样序号',
            side='bottom', fixedrange=False,
        )
        fig.update_yaxes(
            title='深度 (m)',
            autorange='reversed', fixedrange=False,
        )

    st.plotly_chart(fig, width='stretch', key='main_heatmap')

    # --- Annotation controls ---
    st.divider()
    st.subheader("✏️ 标注操作")

    col_depth, col_feather, col_btns = st.columns([1.5, 0.8, 1.5])

    with col_depth:
        st.session_state['edit_start'] = st.number_input(
            "起始深度 (m)",
            min_value=depth_min, max_value=depth_max,
            value=min(st.session_state.get('edit_start', depth_min), depth_max),
            step=0.1, format="%.1f",
            key='input_start',
        )
        st.session_state['edit_end'] = st.number_input(
            "结束深度 (m)",
            min_value=depth_min, max_value=depth_max,
            value=min(st.session_state.get('edit_end', depth_max), depth_max),
            step=0.1, format="%.1f",
            key='input_end',
        )

    with col_feather:
        st.session_state['edit_feather'] = st.number_input(
            "羽化范围 (m)",
            min_value=0.0, max_value=50.0,
            value=float(st.session_state.get('edit_feather', 1.0)),
            step=0.1, format="%.1f",
            key='input_feather',
        )
        st.caption("核心区间两侧羽化")
        st.caption(f"实际区间: [{max(depth_min, st.session_state['edit_start'] - st.session_state['edit_feather']):.1f}, "
                    f"{min(depth_max, st.session_state['edit_end'] + st.session_state['edit_feather']):.1f}]")

    with col_btns:
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("➕ 添加段", width='stretch', type='primary'):
                s = st.session_state['edit_start']
                e = st.session_state['edit_end']
                if s >= e:
                    st.error("起始深度必须小于结束深度")
                else:
                    if s > e:
                        s, e = e, s
                    new_seg = {
                        'start': s, 'end': e,
                        'feather': st.session_state['edit_feather'],
                    }
                    st.session_state['segments'].append(new_seg)
                    st.session_state['segments'].sort(key=lambda x: x['start'])
                    st.rerun()

        with c2:
            if st.button("🗑️ 删除最后", width='stretch'):
                if st.session_state['segments']:
                    removed = st.session_state['segments'].pop()
                    st.toast(f"已删除: [{removed['start']:.1f}-{removed['end']:.1f}]")
                    st.rerun()
                else:
                    st.warning("无段可删")

        with c3:
            if st.button("🧹 清空全部", width='stretch'):
                st.session_state['segments'].clear()
                st.rerun()

    # --- Shortcut tips ---
    st.caption(
        "💡 提示: 在热力图上滚轮缩放、拖动平移查看细节 | "
        "修改深度范围后点击「添加段」确认 | "
        "每次标注后请点击「保存」写入 deep.json"
    )

    # --- Usable segment controls ---
    st.divider()
    st.subheader("🟢 可用段标注")
    st.caption("划定数据可用深度范围。设了可用段后，仅范围内的数据才会被预处理。不设则全深度可用。")

    col_usable_depth, col_usable_btns = st.columns([1.5, 1.0])

    with col_usable_depth:
        usable_start = st.number_input(
            "可用起始深度 (m)", min_value=depth_min, max_value=depth_max,
            value=min(st.session_state.get('usable_edit_start', depth_min), depth_max),
            step=0.1, format="%.1f",
            key='input_usable_start',
        )
        usable_end = st.number_input(
            "可用结束深度 (m)", min_value=depth_min, max_value=depth_max,
            value=min(st.session_state.get('usable_edit_end', depth_max), depth_max),
            step=0.1, format="%.1f",
            key='input_usable_end',
        )

    with col_usable_btns:
        st.caption("")  # spacing
        cu1, cu2, cu3 = st.columns(3)
        with cu1:
            if st.button("➕ 添加可用段", width='stretch', type='primary', key='btn_add_usable'):
                s = usable_start
                e = usable_end
                if s >= e:
                    st.error("起始深度必须小于结束深度")
                else:
                    if s > e:
                        s, e = e, s
                    st.session_state['usable_segments'].append({'start': s, 'end': e})
                    st.session_state['usable_segments'].sort(key=lambda x: x['start'])
                    st.rerun()
        with cu2:
            if st.button("🗑️ 删最后", width='stretch', key='btn_del_usable'):
                if st.session_state['usable_segments']:
                    removed = st.session_state['usable_segments'].pop()
                    st.toast(f"已删除可用段: [{removed['start']:.1f}-{removed['end']:.1f}]")
                    st.rerun()
                else:
                    st.warning("无可删可用段")
        with cu3:
            if st.button("🧹 清空", width='stretch', key='btn_clear_usable'):
                st.session_state['usable_segments'].clear()
                st.rerun()

    # --- Save ---
    st.divider()
    col_save, col_status = st.columns([1, 3])
    with col_save:
        if st.button("💾 保存到 deep.json", width='stretch', type='primary'):
            # Update the current CSV segments in the config
            fractures = st.session_state['all_config'].get('fractures', {})
            if isinstance(fractures, list):
                # Convert all old-format entries
                fractures = {}
            fractures[st.session_state['pair_key']] = st.session_state['segments']
            st.session_state['all_config']['fractures'] = fractures

            # Remove the __legacy__ keys
            to_del = [k for k in fractures if k.startswith('__legacy')]
            for k in to_del:
                del fractures[k]

            # Save usable segments
            usable_segs = st.session_state['all_config'].get('usable_segments', {})
            usable_segs[st.session_state['pair_key']] = st.session_state['usable_segments']
            st.session_state['all_config']['usable_segments'] = usable_segs

            save_deep_config(
                Path(st.session_state['folder_path_str']),
                st.session_state['all_config'],
            )
            st.toast("✅ 已保存!", icon="✅")

    # Show the save path
    json_path = Path(st.session_state['folder_path_str']) / 'deep.json'
    st.caption(f"保存路径: `{json_path}`")

    # --- Bottom debug info ---
    with st.expander("🔧 调试信息"):
        st.write("**原始数据形状**:", st.session_state['diff_raw'].shape)
        st.write("**显示数据形状**:", st.session_state['diff_display'].shape)
        st.write("**深度范围**:", f"{depth_min:.2f} ~ {depth_max:.2f}")
        st.write("**阈值**:", f"low={th_low}, high={th_high}")
        st.write("**绝对值**:", use_abs)
        st.write("**标注段**:", st.session_state['segments'])
        st.write("**完整配置**:", {k: v for k, v in st.session_state['all_config'].items()
                               if k != 'fractures'})
        st.write("**fractures keys**:", list(st.session_state['all_config'].get('fractures', {}).keys()))


if __name__ == '__main__':
    main()



































