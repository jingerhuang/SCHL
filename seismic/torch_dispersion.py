"""
PyTorch 实现的频散 (Frequency-Slowness Coherence) 计算管道
利用矩阵并行计算替代双重 for 循环，支持间隔采样降低计算量

管道模式: STC 粗定慢度范围 + 峰值频率定频率范围 → 单遍精算
输入固定: N 接收器 × M 时域采样, dt=3.6e-5 s, 间距=0.1524 m
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---- 固定物理参数 ----
_NUM_SAMPLES = 400
_TIME_STEP = 0.000036           # dt (s)
_SENSOR_SPACING = 0.1524        # 传感器间距 (m)

# ---- 两遍扫描固定参数（保留向后兼容）----
_TWO_PASS_V_MIN = 400           # 粗扫速度下限 (m/s)
_TWO_PASS_V_MAX = 7000          # 粗扫速度上限 (m/s)
_TWO_PASS_COARSE_S_RES = 200    # 粗扫慢度分辨率
_TWO_PASS_COARSE_W_RES = 128    # 粗扫频率分辨率
_TWO_PASS_FINE_S_RES = 600      # 精扫慢度分辨率
_TWO_PASS_FINE_W_RES = 512      # 精扫频率分辨率
_TWO_PASS_THRESHOLD_RATIO = 0.7 # 信号检测阈值比例
_TWO_PASS_MARGIN_RATIO = 0.1    # 信号范围外扩比例
_TWO_PASS_W_MAX = 10000.0       # 频率上限 (Hz)

# ---- 管道路径默认输出尺寸 ----
_DS_OUTPUT_SLOWNESS_POINTS = 50  # 慢度轴固定输出点数
_DS_OUTPUT_FREQ_POINTS = 50      # 频率轴固定输出点数

# ---- STC 粗定位常量（用于管道内粗略定位慢度范围）----
_STC_S_SCALE = 10000.0           # 慢度缩放因子（与 torch_stc._S_SCALE 一致）
_STC_COARSE_V_POINTS = 50        # 粗定位 STC 速度轴点数
_STC_COARSE_T_STARTS = 50        # 粗定位 STC 时间轴点数


def _prepare_data(data, device=None):
    """准备数据：numpy/tensor → float64 tensor on target device"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).to(device=device, dtype=torch.float64)
    elif isinstance(data, torch.Tensor):
        data = data.to(device=device, dtype=torch.float64)
    else:
        raise TypeError("data 必须是 np.ndarray 或 torch.Tensor")
    return data, device


def _calc_dispersion_core(data, s_resolution, w_resolution,
                          s_min, s_max, w_min, w_max,
                          dt=_TIME_STEP, d=_SENSOR_SPACING):
    """
    频散核心计算：单遍扫描，在给定范围内做 FFT → 矩阵并行相干计算

    公式: P(ω, s) = |Σ X_n*(ω) · exp(-j·ω·s·d·n)| / sqrt(N · Σ |X_n(ω)|²)

    Args:
        data:          (N, M) torch.float64，已在目标设备
        s_resolution:  慢度输出点数
        w_resolution:  频率输出点数
        s_min, s_max:  慢度范围 (s/m)
        w_min, w_max:  频率范围 (Hz)
        dt:            时间步长 (s)
        d:             传感器间距 (m)

    Returns:
        P:      (s_resolution, w_resolution) 相干矩阵
        wList:  (w_resolution,)              频率轴 (Hz)
        sList:  (s_resolution,)              慢度轴 (s/m)
    """
    N_receivers, N_samples = data.shape
    device = data.device
    fs = 1.0 / dt

    # ---- FFT（用足够的 N_fft 保证目标频率分辨率）----
    goal_df = (w_max - w_min) / max(w_resolution, 1)
    N_fft = int(2 ** np.ceil(np.log2(max(fs / goal_df, 2))))
    X_full = torch.fft.fft(data, n=N_fft, dim=1)              # (N, N_fft)
    L_half = N_fft // 2 + 1
    X = X_full[:, :L_half]                                     # (N, L_half)
    f_list = torch.linspace(0, fs / 2, L_half,
                            dtype=torch.float64, device=device)
    df = f_list[1] - f_list[0]

    # ---- 裁剪目标频段 ----
    w_start_idx = max(0, int(w_min / df))
    w_end_idx = min(L_half - 1, int(w_max / df))
    if w_end_idx <= w_start_idx:
        w_end_idx = w_start_idx + 1
    wList_raw = f_list[w_start_idx : w_end_idx + 1]            # (F_raw,)
    X_crop = X[:, w_start_idx : w_end_idx + 1]                 # (N, F_raw)

    # ---- 慢度轴 ----
    sList_raw = torch.linspace(s_min, s_max, s_resolution,
                               dtype=torch.float64, device=device)  # (S_raw,)

    N = N_receivers
    F_raw = len(wList_raw)
    S_raw = len(sList_raw)

    # ---- 分母: sqrt(N * Σ_n |X_n|²) 仅依赖频率 ----
    power = (X_crop.real ** 2 + X_crop.imag ** 2).sum(dim=0)  # (F_raw,)
    denom = torch.sqrt(N * power)                               # (F_raw,)

    # ---- 相位矩阵: φ[n,f,s] = -ω[f] · s[s] · d · n ----
    omega = 2.0 * torch.pi * wList_raw                          # (F_raw,)
    omega_s_d = omega[:, None] * sList_raw[None, :] * d        # (F_raw, S_raw)
    n_idx = torch.arange(N, dtype=torch.float64, device=device) # (N,)
    phase = -omega_s_d[None, :, :] * n_idx[:, None, None]      # (N, F_raw, S_raw)

    rot_real = torch.cos(phase)                                  # (N, F_raw, S_raw)
    rot_imag = torch.sin(phase)                                  # (N, F_raw, S_raw)

    # ---- 复乘: X_conj × rot ----
    X_conj_real = X_crop.real                                    # (N, F_raw)
    X_conj_imag = -X_crop.imag                                   # (N, F_raw)
    Xcr = X_conj_real[:, :, None]                                # (N, F_raw, 1)
    Xci = X_conj_imag[:, :, None]                                # (N, F_raw, 1)

    num_real = Xcr * rot_real - Xci * rot_imag                   # (N, F_raw, S_raw)
    num_imag = Xcr * rot_imag + Xci * rot_real                   # (N, F_raw, S_raw)

    num_real_sum = num_real.sum(dim=0)                           # (F_raw, S_raw)
    num_imag_sum = num_imag.sum(dim=0)                           # (F_raw, S_raw)
    num_mag = torch.sqrt(num_real_sum ** 2 + num_imag_sum ** 2)  # (F_raw, S_raw)

    safe_denom = denom[:, None]                                   # (F_raw, 1)
    mask = safe_denom > 1e-15
    P_raw = torch.where(mask,
                        num_mag / safe_denom.clamp(min=1e-15),
                        torch.zeros_like(num_mag))
    P_raw = P_raw.clamp(0.0, 1.0)                                # (F_raw, S_raw)
    out_raw = P_raw.T                                             # (S_raw, F_raw)

    # ---- 插值到目标尺寸（S 维度和 W 维度分别处理）----
    if out_raw.shape[0] != s_resolution or out_raw.shape[1] != w_resolution:
        out = F.interpolate(
            out_raw.unsqueeze(0).unsqueeze(0),
            size=(s_resolution, w_resolution),
            mode='bilinear', align_corners=True,
        ).squeeze(0).squeeze(0)
    else:
        out = out_raw

    wList = torch.linspace(float(wList_raw[0]), float(wList_raw[-1]),
                           w_resolution, dtype=torch.float64, device=device)
    sList = torch.linspace(float(sList_raw[0]), float(sList_raw[-1]),
                           s_resolution, dtype=torch.float64, device=device)

    return out, wList, sList


def calculate_dispersion(
    data,
    d: float = _SENSOR_SPACING,
    V_max: float = 8000,
    V_min: float = 1000,
    W_max: float = None,
    W_min: float = 0.0,
    S_resolution: int = 600,
    W_resolution: int = 512,
    dt: float = _TIME_STEP,
    device=None,
):
    """
    计算频散矩阵 (Frequency-Slowness Coherence)，PyTorch 全矩阵并行版本。

    公式: P(ω, s) = |Σ X_n*(ω) · exp(-j·ω·s·d·n)| / sqrt(N · Σ |X_n(ω)|²)

    通过一次性的 (N, F, S) 三维张量广播取代原始双重 for 循环，
    在 GPU 上可获得数十倍加速。

    Args:
        data:          np.ndarray 或 torch.Tensor, 形状 (N_receivers, N_samples)
        d:             接收器间距 (m)，默认 0.1524
        V_max:         高速阈值 (m/s)
        V_min:         低速阈值 (m/s)
        W_max:         高频阈值 (Hz)，默认 10000 Hz
        W_min:         低频阈值 (Hz)，默认 0
        S_resolution:  慢度分辨率
        W_resolution:  频率分辨率
        dt:            时间步长 (s)，默认 3.6e-5
        device:        计算设备，默认自动选择

    Returns:
        out:    torch.Tensor (S_resolution, num_freqs)  相干矩阵
        wList:  torch.Tensor (num_freqs,)               频率轴 (Hz)
        sList:  torch.Tensor (S_resolution,)            慢度轴 (s/m)
    """
    data, _ = _prepare_data(data, device)
    if W_max is None:
        W_max = _TWO_PASS_W_MAX
    s_min = 1.0 / V_max
    s_max = 1.0 / V_min
    return _calc_dispersion_core(data, S_resolution, W_resolution,
                                 s_min, s_max, W_min, W_max, dt, d)


def calculate_dispersion_two_pass(data):
    """
    两遍扫描频散：粗扫 400~7000 m/s 定位 → 精扫输出

    Pass 1: 低分辨率粗扫全速度范围 (0~10000 Hz)，以 max×0.7 圈定信号分布范围
    Pass 2: 高分辨率精扫目标速度范围（外扩 10%）
    输出重采样至固定尺寸 (600, 200)，坐标轴自动缩放

    Args:
        data: np.ndarray 或 torch.Tensor, 形状 (N_receivers, N_samples)

    Returns:
        stc:     torch.Tensor (600, 200)      相干矩阵（固定尺寸）
        s_axis:  torch.Tensor (600,)          慢度轴 (s/m)（自动缩放）
        w_axis:  torch.Tensor (200,)          频率轴 (Hz)（自动缩放）
        v_range: (v_low, v_high)              精扫速度范围 (m/s)
    """
    # ---- Pass 1: 粗扫全范围 ----
    stc_coarse, w_axis_coarse, s_axis_coarse = calculate_dispersion(
        data,
        V_max=_TWO_PASS_V_MAX,
        V_min=_TWO_PASS_V_MIN,
        W_max=_TWO_PASS_W_MAX,
        W_min=0.0,
        S_resolution=_TWO_PASS_COARSE_S_RES,
        W_resolution=_TWO_PASS_COARSE_W_RES,
    )

    # 速度轴（row 0=高速 V_max, row -1=低速 V_min）
    v_axis = 1.0 / s_axis_coarse

    # 峰值 & 阈值
    max_val = stc_coarse.max().item()
    threshold = max_val * _TWO_PASS_THRESHOLD_RATIO

    # 找出有信号的连续速度范围
    has_signal = (stc_coarse > threshold).any(dim=1)
    signal_rows = torch.where(has_signal)[0]

    if len(signal_rows) == 0:
        v_low, v_high = _TWO_PASS_V_MIN, _TWO_PASS_V_MAX
    else:
        v_low_signal = v_axis[signal_rows[-1]].item()
        v_high_signal = v_axis[signal_rows[0]].item()
        v_span = v_high_signal - v_low_signal
        v_low = max(_TWO_PASS_V_MIN, v_low_signal - v_span * _TWO_PASS_MARGIN_RATIO)
        v_high = min(_TWO_PASS_V_MAX, v_high_signal + v_span * _TWO_PASS_MARGIN_RATIO)

    v_range = (v_low, v_high)

    # ---- Pass 2: 精扫目标范围 ----
    stc, w_axis, s_axis = calculate_dispersion(
        data,
        V_max=v_high,
        V_min=v_low,
        W_max=_TWO_PASS_W_MAX,
        W_min=0.0,
        S_resolution=_TWO_PASS_FINE_S_RES,
        W_resolution=_TWO_PASS_FINE_W_RES,
    )

    # ---- 重采样到固定尺寸网格 ----
    n_s = stc.shape[0]
    n_w = stc.shape[1]
    if n_s != _TWO_PASS_FINE_S_RES or n_w != _TWO_PASS_FINE_W_RES:
        s_start = s_axis[0].item()
        s_end = s_axis[-1].item()
        w_start = w_axis[0].item()
        w_end = w_axis[-1].item()
        stc = F.interpolate(
            stc.unsqueeze(0).unsqueeze(0),
            size=(_TWO_PASS_FINE_S_RES, _TWO_PASS_FINE_W_RES),
            mode='bilinear',
            align_corners=True,
        ).squeeze(0).squeeze(0)
        s_axis = torch.linspace(s_start, s_end, _TWO_PASS_FINE_S_RES,
                                dtype=torch.float64, device=stc.device)
        w_axis = torch.linspace(w_start, w_end, _TWO_PASS_FINE_W_RES,
                                dtype=torch.float64, device=stc.device)

    return stc, s_axis, w_axis, v_range


def dispersion_to_numpy(stc_matrix, s_axis, w_axis):
    """将结果转为 NumPy 数组"""
    return stc_matrix.cpu().numpy(), s_axis.cpu().numpy(), w_axis.cpu().numpy()


# ============================================================================
# Dispersion Pipeline (nn.Module)
# ============================================================================

class DispersionPipeline(nn.Module):
    """
    频散 (Frequency-Slowness Coherence) 计算管道 — PyTorch Module

    将原始多接收器波形数据 (B, N, M) 转换为频散相干特征图 (B, S, W)，
    可直接插入其他模型作为特征提取层。

    与 STCPipeline 不同，本管道采用 **单遍扫描** 策略：
      1. STC 粗扫 → 定位信号慢度范围
      2. 峰值频率 (Fx) → 窄化频率范围
      3. 窄范围内单次频散计算，间隔采样至目标尺寸

    频散计算涉及复数 FFT（不可微分），在 torch.no_grad() 下执行。

    典型用法::

        pipeline = DispersionPipeline(out_s=50, out_w=50)
        disp, s_edges, w_edges = pipeline(waveform_data, Fx=3000)
        # disp:     (B, 50, 50) — 频散相干特征图
        # s_edges:  (B, 2) — [s_min, s_max] 慢度轴首尾 (s/m)
        # w_edges:  (B, 2) — [w_min, w_max] 频率轴首尾 (Hz)

        # Fx 可从模型频谱特征获取:
        # _, peak_freq = model.compute_spectral_features(x)
        # disp, s_edges, w_edges = pipeline(data, Fx=peak_freq[:, 0, 0])

    Args:
        out_s:            输出慢度轴点数 (默认 50)
        out_w:            输出频率轴点数 (默认 50)
        v_min:            STC 粗扫速度下限 (m/s, 默认 400)
        v_max:            STC 粗扫速度上限 (m/s, 默认 7000)
        freq_ratio_low:   频率下界比例（相对 Fx，默认 0.1）
        freq_ratio_high:  频率上界比例（相对 Fx，默认 3.0）
        threshold_ratio:  STC 信号检测阈值比例 (默认 0.7)
        margin_ratio:     STC 信号范围外扩比例 (默认 0.1)
    """

    def __init__(self, out_s=50, out_w=50,
                 v_min=400, v_max=7000,
                 freq_ratio_low=0.1, freq_ratio_high=3.0,
                 threshold_ratio=0.7, margin_ratio=0.1):
        super(DispersionPipeline, self).__init__()
        self.out_s = out_s
        self.out_w = out_w
        self.v_min = v_min
        self.v_max = v_max
        self.freq_ratio_low = freq_ratio_low
        self.freq_ratio_high = freq_ratio_high
        self.threshold_ratio = threshold_ratio
        self.margin_ratio = margin_ratio

    def forward(self, data, Fx):
        """
        前向传播：批量计算频散相干特征图

        Args:
            data: (B, N, M) 原始波形，或 (N, M) 单样本
            Fx:   float 标量 或 (B,) 张量 — 主频 (Hz)，必传

        Returns:
            disp:     (B, out_s, out_w) 或 (out_s, out_w)
            s_edges:  (B, 2) 或 (2,) — [s_min, s_max] 慢度轴首尾 (s/m)
            w_edges:  (B, 2) 或 (2,) — [w_min, w_max] 频率轴首尾 (Hz)
        """
        # ---- 处理单样本输入 ----
        single_input = (data.dim() == 2)
        if single_input:
            data = data.unsqueeze(0)

        B = data.shape[0]

        # ---- Fx → list ----
        if isinstance(Fx, (int, float)):
            fx_list = [float(Fx)] * B
        elif isinstance(Fx, torch.Tensor):
            fx_list = [float(Fx[b].item()) for b in range(B)]
        else:
            fx_list = [float(f) for f in Fx]

        # ---- 延迟导入 STC 核心，避免循环依赖 ----
        from .torch_stc import _calculate_stc_core, _S_SCALE

        disp_list, s_edges_list, w_edges_list = [], [], []
        with torch.no_grad():
            for b in range(B):
                sample = data[b].to(dtype=torch.float64)  # (N, M)
                fx = fx_list[b]

                # === 1. STC 粗扫 → 窄化慢度范围 ===
                timeWindow_raw = 3.0 / (_TIME_STEP * fx)
                if timeWindow_raw <= 1:
                    timeWindow = 1
                else:
                    timeWindow = int(2 ** np.ceil(np.log2(timeWindow_raw)))

                s_list_stc = torch.linspace(
                    _S_SCALE / self.v_max, _S_SCALE / self.v_min,
                    _STC_COARSE_V_POINTS,
                    dtype=torch.float64, device=sample.device,
                )
                stc_coarse, s_axis_stc, _ = _calculate_stc_core(
                    sample, s_list_stc, timeWindow,
                    max_time_starts=_STC_COARSE_T_STARTS,
                )
                # stc_coarse 已 flip: row 0=高速→s_min, row -1=低速→s_max
                v_axis = 1.0 / s_axis_stc

                max_val = stc_coarse.max()
                thr = max_val * self.threshold_ratio
                has_signal = (stc_coarse > thr).any(dim=1)
                signal_rows = torch.where(has_signal)[0]

                if len(signal_rows) == 0:
                    s_disp_min = 1.0 / self.v_max
                    s_disp_max = 1.0 / self.v_min
                else:
                    v_low_sig = float(v_axis[signal_rows[0]].item())
                    v_high_sig = float(v_axis[signal_rows[-1]].item())
                    v_span = v_high_sig - v_low_sig
                    v_low = max(self.v_min,
                                v_low_sig - v_span * self.margin_ratio)
                    v_high = min(self.v_max,
                                 v_high_sig + v_span * self.margin_ratio)
                    s_disp_min = 1.0 / v_high
                    s_disp_max = 1.0 / v_low

                # === 2. Fx → 窄化频率范围 ===
                w_min = max(0.0, fx * self.freq_ratio_low)
                w_max = min(_TWO_PASS_W_MAX, fx * self.freq_ratio_high)
                if w_max <= w_min:
                    w_max = w_min + 100.0

                # === 3. 单遍频散计算 ===
                disp, w_axis, s_axis = _calc_dispersion_core(
                    sample, self.out_s, self.out_w,
                    s_disp_min, s_disp_max, w_min, w_max,
                )

                disp_list.append(disp.float())
                s_edges_list.append(torch.tensor(
                    [float(s_axis[0]), float(s_axis[-1])]))
                w_edges_list.append(torch.tensor(
                    [float(w_axis[0]), float(w_axis[-1])]))

        # ---- 堆叠为 batch ----
        disp_batch = torch.stack(disp_list, dim=0)        # (B, out_s, out_w)
        s_edges = torch.stack(s_edges_list, dim=0)        # (B, 2)
        w_edges = torch.stack(w_edges_list, dim=0)        # (B, 2)

        if single_input:
            return disp_batch.squeeze(0), s_edges.squeeze(0), w_edges.squeeze(0)
        return disp_batch, s_edges, w_edges

    def extra_repr(self):
        return (f"out_s={self.out_s}, out_w={self.out_w}, "
                f"v_range=[{self.v_min}, {self.v_max}], "
                f"freq_ratio=[{self.freq_ratio_low}, {self.freq_ratio_high}]")
