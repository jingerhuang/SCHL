"""
PyTorch 实现的 STC (Slowness Time Coherence) 计算管道
输入固定: 8 接收器 × 400 时域采样, dt=3.6e-5 s, 间距=0.1524 m
利用矩阵并行计算替代双重 for 循环
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---- 固定物理参数 ----
_NUM_RECEIVERS = 8
_NUM_SAMPLES = 400
_TIME_STEP = 0.000036           # dt (s)
_SENSOR_SPACING = 0.1524        # 传感器间距 (m)
_S_SCALE = 10000.0              # 慢度缩放因子
_SenDt = _SENSOR_SPACING / _TIME_STEP  # ≈ 4233.333


def _prepare_stc_data(data, device=None):
    """
    准备 STC 计算所需的数据和参数（公共逻辑提取）

    Args:
        data:   np.ndarray 或 torch.Tensor, 形状 (8, 400)
        device: 计算设备，默认自动选择

    Returns:
        data:       (8, 400) torch.float64 张量
        device:     使用的设备
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).to(device=device, dtype=torch.float64)
    elif isinstance(data, torch.Tensor):
        data = data.to(device=device, dtype=torch.float64)
    else:
        raise TypeError("data 必须是 np.ndarray 或 torch.Tensor")
    assert data.shape == (_NUM_RECEIVERS, _NUM_SAMPLES), \
        f"期望输入形状 (8, 400)，实际为 {tuple(data.shape)}"
    return data, device


def _build_t_indices(num_starts_raw, max_time_starts, device):
    """构建时间起始索引（支持跳跃采样降低计算量）"""
    if max_time_starts is not None and num_starts_raw > max_time_starts:
        stride = int(np.ceil(num_starts_raw / max_time_starts))
        return torch.arange(0, num_starts_raw, stride, device=device)
    return torch.arange(num_starts_raw, device=device)


def _calculate_stc_core(data, s_list, Timewindow, max_time_starts=None):
    """
    STC 核心计算（无进度条，纯张量操作，供 Pipeline 复用）

    Args:
        data:            (8, 400) torch.float64 张量 (已在目标设备上)
        s_list:          (S,) 慢度轴 (缩放前的原始值，S_scale / velocity)
        Timewindow:      时间窗长度（采样点数）
        max_time_starts: 目标最大时间采样点数

    Returns:
        stc:     torch.Tensor (S, num_starts)  相干矩阵
        s_axis:  torch.Tensor (S,)             慢度轴 (s/m)
        t_axis:  torch.Tensor (num_starts,)    时间轴 (s)
    """
    device = data.device
    N = _NUM_RECEIVERS
    S = len(s_list)

    # ---- 时间轴 ----
    num_starts_raw = _NUM_SAMPLES - Timewindow
    t_indices = _build_t_indices(num_starts_raw, max_time_starts, device)
    num_starts = len(t_indices)

    # ---- 预计算常量 ----
    tw_indices = torch.arange(Timewindow, device=device)
    rec_idx = torch.arange(N, dtype=torch.float64, device=device)

    # ---- 慢度值（物理单位） ----
    s_vals = s_list / _S_SCALE  # (S,)

    # ---- 最大延迟 & 有效起始数（考虑跳跃采样 stride） ----
    max_delays = ((N - 1) * _SenDt * s_vals).long()  # (S,)
    # 对每个慢度，统计满足 t_indices < num_starts_raw - max_delay 的个数
    valid_limits = (num_starts_raw - max_delays).clamp(min=0)  # (S,)
    valid_counts = (t_indices.unsqueeze(0) < valid_limits.unsqueeze(1)).sum(dim=1)  # (S,)

    # ---- 预分配 ----
    stc = torch.zeros((S, num_starts), dtype=torch.float64, device=device)

    # ---- 逐慢度计算（S 通常为 50，循环开销可忽略） ----
    for i in range(S):
        v_cnt = int(valid_counts[i].item())
        if v_cnt <= 0:
            continue

        s_val = s_vals[i]
        base_delays = (rec_idx * _SenDt * s_val).long()  # (N,)

        # indices: (N, V, TW)
        indices = (
            base_delays[:, None, None]
            + t_indices[None, :v_cnt, None]
            + tw_indices[None, None, :]
        )  # (N, V, TW)

        windowed = torch.gather(data, 1,
                                indices.reshape(N, -1)).reshape(N, v_cnt, Timewindow)

        # upNum = Σ_tw (Σ_n data)²
        upNum = (windowed.sum(dim=0) ** 2).sum(dim=1)   # (V,)
        # lowNum = Σ_n Σ_tw data²
        lowNum = (windowed ** 2).sum(dim=(0, 2))         # (V,)

        stc[i, :v_cnt] = upNum / (lowNum * N + 1e-15)

    # ---- 翻转 & 坐标轴 ----
    stc = torch.flipud(stc)
    s_axis = s_list.flip(0) / _S_SCALE
    t_axis = t_indices * _TIME_STEP

    return stc, s_axis, t_axis


def calculate_stc(
    data,
    UpVelocity=8000,
    LowVelocity=1000,
    Timewindow=200,
    sResolution=600,
    device=None,
    progress_bar=True,
    max_time_starts=None,
):
    """
    计算 STC 慢度-时间相干矩阵

    Args:
        data: np.ndarray 或 torch.Tensor, 形状 (8, 400)
        UpVelocity: 高速阈值 (m/s)
        LowVelocity: 低速阈值 (m/s)
        Timewindow: 时间窗长度（采样点数）
        sResolution: 慢度分辨率（采样点数）
        device:  计算设备，默认自动选择
        progress_bar: （保留参数，已弃用）
        max_time_starts: 目标最大时间采样点数，超过则跳跃采样

    Returns:
        stc_matrix: torch.Tensor (sResolution, num_starts)
        s_axis:     torch.Tensor (sResolution,)  慢度轴 (s/m)
        t_axis:     torch.Tensor (num_starts,)   时间轴 (s)
    """
    data, device = _prepare_stc_data(data, device)
    s_list = torch.linspace(
        _S_SCALE / UpVelocity, _S_SCALE / LowVelocity, sResolution,
        dtype=torch.float64, device=device,
    )
    return _calculate_stc_core(data, s_list, Timewindow, max_time_starts)


# ---- 两遍扫描固定参数 ----
_TWO_PASS_V_MIN = 400   # 粗扫速度下限 (m/s)
_TWO_PASS_V_MAX = 7000  # 粗扫速度上限 (m/s)
_TWO_PASS_THRESHOLD_RATIO = 0.7  # 信号检测阈值比例
_TWO_PASS_MARGIN_RATIO = 0.1     # 信号范围外扩比例

# ---- 固定输出尺寸（400×400 匹配模型输入序列长度，无需额外插值）----
_STC_OUTPUT_TIME_POINTS = 50   # 时间轴固定输出点数
_STC_OUTPUT_VEL_POINTS = 50     # 速度轴固定输出点数


def calculate_stc_two_pass(data, Fx, progress_bar=False,
                           max_time_starts=None, output_size=None):
    """
    两遍扫描 STC：粗扫定位信号区域 → 精扫输出固定尺寸特征图

    Args:
        data:             np.ndarray 或 torch.Tensor, 形状 (8, 400)
        Fx:               主频 (Hz)
        progress_bar:     （保留参数，已弃用）
        max_time_starts:  目标最大时间采样点数；默认取 output_size 的时间维度
        output_size:      (v_points, t_points) 期望输出尺寸

    Returns:
        stc:     torch.Tensor (v_points, t_points)  相干矩阵
        s_axis:  torch.Tensor (v_points,)           慢度轴 (s/m)
        t_axis:  torch.Tensor (t_points,)           时间轴 (s)
        v_range: (v_low, v_high)                    精扫速度范围 (m/s)
    """
    data, _ = _prepare_stc_data(data)
    if output_size is None:
        out_v, out_t = _STC_OUTPUT_VEL_POINTS, _STC_OUTPUT_TIME_POINTS
    else:
        out_v, out_t = output_size
    mts = max_time_starts if max_time_starts is not None else out_t
    return _stc_two_pass_core(data, Fx, out_v, out_t, mts)


def stc_to_numpy(stc_matrix, s_axis, t_axis):
    """将结果转为 NumPy 数组"""
    return stc_matrix.cpu().numpy(), s_axis.cpu().numpy(), t_axis.cpu().numpy()


# ============================================================================
# STC Pipeline (nn.Module)
# ============================================================================

def _detect_effective_end(data):
    """
    自动检测数据有效时间尾端（剔除尾部零值区域）
    以各接收器能量总和 > 峰值*1e-6 判定有效

    Args:
        data: torch.Tensor, 形状 (8, 400)
    Returns:
        eff_end_sample: 有效数据最后一个样本索引+1 (Python int)
    """
    energy = (data ** 2).sum(dim=0)  # (400,)
    max_energy = energy.max()
    thresh = max_energy * 1e-6
    valid_mask = energy > thresh
    if not valid_mask.any():
        return _NUM_SAMPLES
    # 从尾部向前找第一个有效点
    eff_end = len(valid_mask) - torch.argmax(valid_mask.flip(0).int())
    return min(max(int(eff_end.item()), 1), _NUM_SAMPLES)


def _stc_two_pass_core(data, Fx, out_v, out_t, mts,
                       v_min=None, v_max=None,
                       threshold_ratio=None, margin_ratio=None):
    """
    两遍扫描 STC 核心（无进度条，纯张量操作）

    Args:
        data:   torch.Tensor (8, 400)，已在目标设备上
        Fx:     float, 主频 (Hz)
        out_v:  int, 输出速度轴点数
        out_t:  int, 输出时间轴点数
        mts:    int, max_time_starts
        v_min:  粗扫速度下限 (m/s)；None 则取默认 400
        v_max:  粗扫速度上限 (m/s)；None 则取默认 7000
        threshold_ratio: 信号检测阈值比例；None 则取默认 0.7
        margin_ratio:    信号范围外扩比例；None 则取默认 0.1

    Returns:
        stc:     torch.Tensor (out_v, out_t)
        s_axis:  torch.Tensor (out_v,)
        t_axis:  torch.Tensor (out_t,)
        v_range: tuple (v_low, v_high)
    """
    if v_min is None:
        v_min = _TWO_PASS_V_MIN
    if v_max is None:
        v_max = _TWO_PASS_V_MAX
    if threshold_ratio is None:
        threshold_ratio = _TWO_PASS_THRESHOLD_RATIO
    if margin_ratio is None:
        margin_ratio = _TWO_PASS_MARGIN_RATIO

    timeWindow_raw = 3.0 / (_TIME_STEP * Fx)
    if timeWindow_raw <= 1:
        timeWindow = 1
    else:
        timeWindow = int(2 ** np.ceil(np.log2(timeWindow_raw)))

    # ---- Pass 1: 粗扫全范围 ----
    s_list_coarse = torch.linspace(
        _S_SCALE / v_max, _S_SCALE / v_min, out_v,
        dtype=torch.float64, device=data.device,
    )
    stc_coarse, s_axis_coarse, t_axis = _calculate_stc_core(
        data, s_list_coarse, timeWindow, max_time_starts=mts,
    )

    # 速度轴（stc_coarse 已 flip，row 0=高速→V_max, row -1=低速→V_min）
    v_axis = 1.0 / s_axis_coarse  # (out_v,)

    # 峰值 & 阈值
    max_val = stc_coarse.max()
    threshold = max_val * threshold_ratio
    has_signal = (stc_coarse > threshold).any(dim=1)
    signal_rows = torch.where(has_signal)[0]

    if len(signal_rows) == 0:
        v_low, v_high = v_min, v_max
    else:
        v_low_signal = float(v_axis[signal_rows[0]].item())
        v_high_signal = float(v_axis[signal_rows[-1]].item())
        v_span = v_high_signal - v_low_signal
        v_low = max(v_min, v_low_signal - v_span * margin_ratio)
        v_high = min(v_max, v_high_signal + v_span * margin_ratio)
    v_range = (v_low, v_high)

    # ---- Pass 2: 精扫（范围变化时） ----
    range_unchanged = (v_low == v_min and v_high == v_max)
    if range_unchanged:
        stc, s_axis = stc_coarse, s_axis_coarse
    else:
        s_list_fine = torch.linspace(
            _S_SCALE / v_high, _S_SCALE / v_low, out_v,
            dtype=torch.float64, device=data.device,
        )
        stc, s_axis, t_axis = _calculate_stc_core(
            data, s_list_fine, timeWindow, max_time_starts=mts,
        )

    # ---- 裁剪尾部零值区域 ----
    eff_end = _detect_effective_end(data)
    t_eff = eff_end * _TIME_STEP
    keep = t_axis <= t_eff
    stc = stc[:, keep]
    t_axis = t_axis[keep]

    # ---- 时间轴重采样 ----
    n_t = stc.shape[1]
    if n_t != out_t:
        t_start = float(t_axis[0].item())
        t_end = float(t_axis[-1].item())
        stc = F.interpolate(
            stc.unsqueeze(0),
            size=out_t,
            mode='linear',
            align_corners=True,
        ).squeeze(0)
        t_axis = torch.linspace(t_start, t_end, out_t,
                                dtype=torch.float64, device=stc.device)

    return stc, s_axis, t_axis, v_range


class STCPipeline(nn.Module):
    """
    STC (Slowness Time Coherence) 计算管道 — PyTorch Module

    将原始多接收器波形数据 (B, 8, 400) 转换为 STC 相干特征图 (B, V, T)，
    可直接插入其他模型作为特征提取层。

    使用两遍扫描策略：粗扫定位信号区域 → 精扫输出固定尺寸特征图。
    STC 计算涉及整数索引操作（不可微分），在 torch.no_grad() 下执行。

    典型用法::

        pipeline = STCPipeline(out_v=50, out_t=50)
        stc, s_edges, t_edges, v_range = pipeline(waveform_data, Fx=3000)
        # 或从模型的频谱特征获取 Fx：
        # _, peak_freq = model.compute_spectral_features(x)
        # stc, s_edges, t_edges, v_range = pipeline(data, Fx=peak_freq[:, 0, 0])
        # stc:      (B, 50, 50) — STC 相干特征图
        # s_edges:  (B, 2) — [s_min, s_max] 慢度轴首尾 (s/m)
        # t_edges:  (B, 2) — [t_start, t_end] 时间轴首尾 (s)
        # v_range:  (B, 2) — [v_low, v_high] 检测信号速度范围 (m/s)

        # 与其他特征拼接后送入后续网络
        combined = torch.cat([other_features, stc], dim=1)

    Args:
        out_v:            输出速度轴点数 (默认 50)
        out_t:            输出时间轴点数 (默认 50)
        v_min:            粗扫速度下限 (m/s, 默认 400)
        v_max:            粗扫速度上限 (m/s, 默认 7000)
        threshold_ratio:  信号检测阈值比例 (默认 0.7)
        margin_ratio:     信号范围外扩比例 (默认 0.1)
        max_time_starts:  目标最大时间采样点数；None 则取 out_t
    """

    def __init__(self, out_v=50, out_t=50,
                 v_min=400, v_max=7000,
                 threshold_ratio=0.7, margin_ratio=0.1,
                 max_time_starts=None):
        super(STCPipeline, self).__init__()
        self.out_v = out_v
        self.out_t = out_t
        self.v_min = v_min
        self.v_max = v_max
        self.threshold_ratio = threshold_ratio
        self.margin_ratio = margin_ratio
        self.max_time_starts = max_time_starts

    def forward(self, data, Fx):
        """
        前向传播：批量计算 STC 相干特征图，同时返回坐标轴首尾点

        Fx 应通过 PhysicsPriorLayer.compute_spectral_features() 的 peak_freq 获取：
            peak_freq = model.compute_spectral_features(x)[1]  # (B, C, L)
            Fx = peak_freq[:, 0, 0]                            # 取接收器0的峰值频率

        Args:
            data: (B, 8, 400) 原始波形，或 (8, 400) 单样本
            Fx:   float 标量 或 (B,) 张量 — 主频 (Hz)，必传

        Returns:
            stc:      (B, out_v, out_t) 或 (out_v, out_t)
            s_edges:  (B, 2) 或 (2,) — [s_min, s_max] 慢度轴首尾 (s/m)
            t_edges:  (B, 2) 或 (2,) — [t_start, t_end] 时间轴首尾 (s)
            v_range:  (B, 2) 或 (2,) — [v_low, v_high] 检测到的信号速度范围 (m/s)
        """
        # ---- 处理单样本输入 ----
        single_input = (data.dim() == 2)
        if single_input:
            data = data.unsqueeze(0)  # (1, 8, 400)

        B = data.shape[0]

        # ---- Fx → list ----
        if isinstance(Fx, (int, float)):
            fx_list = [float(Fx)] * B
        elif isinstance(Fx, torch.Tensor):
            fx_list = [float(Fx[b].item()) for b in range(B)]
        else:
            fx_list = [float(f) for f in Fx]

        mts = self.max_time_starts if self.max_time_starts is not None else self.out_t

        # ---- 逐样本计算 STC（不可微分，使用 no_grad） ----
        stc_list, s_edges_list, t_edges_list, v_range_list = [], [], [], []
        with torch.no_grad():
            for b in range(B):
                sample = data[b].to(dtype=torch.float64)  # (8, 400)
                stc, s_axis, t_axis, v_range = _stc_two_pass_core(
                    sample, fx_list[b], self.out_v, self.out_t, mts,
                    v_min=self.v_min, v_max=self.v_max,
                    threshold_ratio=self.threshold_ratio,
                    margin_ratio=self.margin_ratio,
                )
                stc_list.append(stc.float())
                # s_axis 已翻转：s_axis[0]=最小慢度, s_axis[-1]=最大慢度
                s_edges_list.append(torch.tensor([s_axis[0].item(),
                                                  s_axis[-1].item()]))
                t_edges_list.append(torch.tensor([t_axis[0].item(),
                                                  t_axis[-1].item()]))
                v_range_list.append(torch.tensor([v_range[0], v_range[1]]))

        # ---- 堆叠为 batch ----
        stc_batch = torch.stack(stc_list, dim=0)          # (B, out_v, out_t)
        s_edges = torch.stack(s_edges_list, dim=0)       # (B, 2) 慢度 (s/m)
        t_edges = torch.stack(t_edges_list, dim=0)       # (B, 2) 时间 (s)
        v_range = torch.stack(v_range_list, dim=0)       # (B, 2) 速度 (m/s)

        if single_input:
            return stc_batch.squeeze(0), s_edges.squeeze(0), t_edges.squeeze(0), v_range.squeeze(0)
        return stc_batch, s_edges, t_edges, v_range

    def extra_repr(self):
        return (f"out_v={self.out_v}, out_t={self.out_t}, "
                f"v_range=[{self.v_min}, {self.v_max}], "
                f"threshold_ratio={self.threshold_ratio}")
