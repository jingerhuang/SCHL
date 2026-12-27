"""
PyTorch implementation of the dispersion (Frequency-Slowness Coherence) computation pipeline
Uses matrix-parallel computation instead of double for loops; supports strided sampling to reduce computation

Pipeline mode: coarse STC determines the slowness range + peak frequency determines the frequency range → single-pass fine computation
Fixed input: N receivers × M time samples, dt=3.6e-5 s, spacing=0.1524 m
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---- Fixed physical parameters ----
_NUM_SAMPLES = 400
_TIME_STEP = 0.000036           # dt (s)
_SENSOR_SPACING = 0.1524        # sensor spacing (m)

# ---- Fixed parameters for two-pass scan (kept for backward compatibility)----
_TWO_PASS_V_MIN = 400           # coarse-scan minimum velocity (m/s)
_TWO_PASS_V_MAX = 7000          # coarse-scan maximum velocity (m/s)
_TWO_PASS_COARSE_S_RES = 200    # coarse-scan slowness resolution
_TWO_PASS_COARSE_W_RES = 128    # coarse-scan frequency resolution
_TWO_PASS_FINE_S_RES = 600      # fine-scan slowness resolution
_TWO_PASS_FINE_W_RES = 512      # fine-scan frequency resolution
_TWO_PASS_THRESHOLD_RATIO = 0.7 # signal detection threshold ratio
_TWO_PASS_MARGIN_RATIO = 0.1    # signal range margin ratio
_TWO_PASS_W_MAX = 10000.0       # upper frequency limit (Hz)

# ---- Default output size for the pipeline path ----
_DS_OUTPUT_SLOWNESS_POINTS = 50  # fixed number of output points on the slowness axis
_DS_OUTPUT_FREQ_POINTS = 50      # fixed number of output points on the frequency axis

# ---- Coarse STC constants (used inside the pipeline for coarse slowness-range localization)----
_STC_S_SCALE = 10000.0           # slowness scale factor (consistent with torch_stc._S_SCALE)
_STC_COARSE_V_POINTS = 50        # number of points on the coarse-STC velocity axis
_STC_COARSE_T_STARTS = 50        # number of points on the coarse-STC time axis


def _prepare_data(data, device=None):
    """Prepare data: numpy/tensor → float64 tensor on target device"""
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
    Dispersion core computation: single-pass scan, FFT within the given range → matrix-parallel coherence computation

    Formula: P(ω, s) = |Σ X_n*(ω) · exp(-j·ω·s·d·n)| / sqrt(N · Σ |X_n(ω)|²)

    Args:
        data:          (N, M) torch.float64, already on the target device
        s_resolution:  number of output slowness points
        w_resolution:  number of output frequency points
        s_min, s_max:  slowness range (s/m)
        w_min, w_max:  frequency range (Hz)
        dt:            time step (s)
        d:             sensor spacing (m)

    Returns:
        P:      (s_resolution, w_resolution) coherence matrix
        wList:  (w_resolution,)              frequency axis (Hz)
        sList:  (s_resolution,)              slowness axis (s/m)
    """
    N_receivers, N_samples = data.shape
    device = data.device
    fs = 1.0 / dt

    # ---- FFT (use a large enough N_fft to guarantee the target frequency resolution) ----
    goal_df = (w_max - w_min) / max(w_resolution, 1)
    N_fft = int(2 ** np.ceil(np.log2(max(fs / goal_df, 2))))
    X_full = torch.fft.fft(data, n=N_fft, dim=1)              # (N, N_fft)
    L_half = N_fft // 2 + 1
    X = X_full[:, :L_half]                                     # (N, L_half)
    f_list = torch.linspace(0, fs / 2, L_half,
                            dtype=torch.float64, device=device)
    df = f_list[1] - f_list[0]

    # ---- Crop the target frequency band ----
    w_start_idx = max(0, int(w_min / df))
    w_end_idx = min(L_half - 1, int(w_max / df))
    if w_end_idx <= w_start_idx:
        w_end_idx = w_start_idx + 1
    wList_raw = f_list[w_start_idx : w_end_idx + 1]            # (F_raw,)
    X_crop = X[:, w_start_idx : w_end_idx + 1]                 # (N, F_raw)

    # ---- Slowness axis ----
    sList_raw = torch.linspace(s_min, s_max, s_resolution,
                               dtype=torch.float64, device=device)  # (S_raw,)

    N = N_receivers
    F_raw = len(wList_raw)
    S_raw = len(sList_raw)

    # ---- Denominator: sqrt(N * Σ_n |X_n|²), depends only on frequency ----
    power = (X_crop.real ** 2 + X_crop.imag ** 2).sum(dim=0)  # (F_raw,)
    denom = torch.sqrt(N * power)                               # (F_raw,)

    # ---- Phase matrix: φ[n,f,s] = -ω[f] · s[s] · d · n ----
    omega = 2.0 * torch.pi * wList_raw                          # (F_raw,)
    omega_s_d = omega[:, None] * sList_raw[None, :] * d        # (F_raw, S_raw)
    n_idx = torch.arange(N, dtype=torch.float64, device=device) # (N,)
    phase = -omega_s_d[None, :, :] * n_idx[:, None, None]      # (N, F_raw, S_raw)

    rot_real = torch.cos(phase)                                  # (N, F_raw, S_raw)
    rot_imag = torch.sin(phase)                                  # (N, F_raw, S_raw)

    # ---- Complex multiplication: X_conj × rot ----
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

    # ---- Interpolate to the target size (S and W dimensions handled separately) ----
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
    Compute the dispersion matrix (Frequency-Slowness Coherence), fully matrix-parallel PyTorch version.

    Formula: P(ω, s) = |Σ X_n*(ω) · exp(-j·ω·s·d·n)| / sqrt(N · Σ |X_n(ω)|²)

    Replaces the original double for loops with a single (N, F, S) three-dimensional tensor broadcast,
    achieving tens of times speedup on GPU.

    Args:
        data:          np.ndarray or torch.Tensor, shape (N_receivers, N_samples)
        d:             receiver spacing (m), default 0.1524
        V_max:         upper velocity bound (m/s)
        V_min:         lower velocity bound (m/s)
        W_max:         upper frequency bound (Hz), default 10000 Hz
        W_min:         lower frequency bound (Hz), default 0
        S_resolution:  slowness resolution
        W_resolution:  frequency resolution
        dt:            time step (s), default 3.6e-5
        device:        computation device; chosen automatically by default

    Returns:
        out:    torch.Tensor (S_resolution, num_freqs)  coherence matrix
        wList:  torch.Tensor (num_freqs,)               frequency axis (Hz)
        sList:  torch.Tensor (S_resolution,)            slowness axis (s/m)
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
    Two-pass dispersion: coarse scan 400~7000 m/s to localize → fine scan output

    Pass 1: low-resolution coarse scan over the full velocity range (0~10000 Hz), delimiting the signal distribution with max×0.7
    Pass 2: high-resolution fine scan over the target velocity range (expanded by 10%)
    Output resampled to the fixed size (600, 200), axes scaled automatically

    Args:
        data: np.ndarray or torch.Tensor, shape (N_receivers, N_samples)

    Returns:
        stc:     torch.Tensor (600, 200)      coherence matrix (fixed size)
        s_axis:  torch.Tensor (600,)          slowness axis (s/m) (auto-scaled)
        w_axis:  torch.Tensor (200,)          frequency axis (Hz) (auto-scaled)
        v_range: (v_low, v_high)              fine-scan velocity range (m/s)
    """
    # ---- Pass 1: coarse scan over the full range ----
    stc_coarse, w_axis_coarse, s_axis_coarse = calculate_dispersion(
        data,
        V_max=_TWO_PASS_V_MAX,
        V_min=_TWO_PASS_V_MIN,
        W_max=_TWO_PASS_W_MAX,
        W_min=0.0,
        S_resolution=_TWO_PASS_COARSE_S_RES,
        W_resolution=_TWO_PASS_COARSE_W_RES,
    )

    # Velocity axis (row 0 = high velocity V_max, row -1 = low velocity V_min)
    v_axis = 1.0 / s_axis_coarse

    # Peak & threshold
    max_val = stc_coarse.max().item()
    threshold = max_val * _TWO_PASS_THRESHOLD_RATIO

    # Find the contiguous velocity range with signal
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

    # ---- Pass 2: fine scan over the target range ----
    stc, w_axis, s_axis = calculate_dispersion(
        data,
        V_max=v_high,
        V_min=v_low,
        W_max=_TWO_PASS_W_MAX,
        W_min=0.0,
        S_resolution=_TWO_PASS_FINE_S_RES,
        W_resolution=_TWO_PASS_FINE_W_RES,
    )

    # ---- Resample to the fixed-size grid ----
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
    """Convert the results to NumPy arrays"""
    return stc_matrix.cpu().numpy(), s_axis.cpu().numpy(), w_axis.cpu().numpy()


# ============================================================================
# Dispersion Pipeline (nn.Module)
# ============================================================================

class DispersionPipeline(nn.Module):
    """
    Dispersion (Frequency-Slowness Coherence) computation pipeline — PyTorch Module

    Converts raw multi-receiver waveform data (B, N, M) into dispersion coherence feature maps (B, S, W),
    and can be inserted directly into other models as a feature extraction layer.

    Unlike STCPipeline, this pipeline uses a **single-pass scan** strategy:
      1. Coarse STC scan → locate the signal slowness range
      2. Peak frequency (Fx) → narrow the frequency range
      3. Single dispersion computation within the narrowed range, strided sampling to the target size

    Dispersion computation involves complex FFT (non-differentiable) and is executed under torch.no_grad().

    Typical usage::

        pipeline = DispersionPipeline(out_s=50, out_w=50)
        disp, s_edges, w_edges = pipeline(waveform_data, Fx=3000)
        # disp:     (B, 50, 50) — dispersion coherence feature map
        # s_edges:  (B, 2) — [s_min, s_max] ends of the slowness axis (s/m)
        # w_edges:  (B, 2) — [w_min, w_max] ends of the frequency axis (Hz)

        # Fx can be obtained from the model's spectral features:
        # _, peak_freq = model.compute_spectral_features(x)
        # disp, s_edges, w_edges = pipeline(data, Fx=peak_freq[:, 0, 0])

    Args:
        out_s:            number of output slowness-axis points (default 50)
        out_w:            number of output frequency-axis points (default 50)
        v_min:            coarse-STC minimum velocity (m/s, default 400)
        v_max:            coarse-STC maximum velocity (m/s, default 7000)
        freq_ratio_low:   lower frequency bound ratio (relative to Fx, default 0.1)
        freq_ratio_high:  upper frequency bound ratio (relative to Fx, default 3.0)
        threshold_ratio:  STC signal detection threshold ratio (default 0.7)
        margin_ratio:     STC signal range margin ratio (default 0.1)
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
        Forward pass: compute dispersion coherence feature maps in a batch

        Args:
            data: (B, N, M) raw waveforms, or (N, M) single sample
            Fx:   float scalar or (B,) tensor — dominant frequency (Hz), required

        Returns:
            disp:     (B, out_s, out_w) or (out_s, out_w)
            s_edges:  (B, 2) or (2,) — [s_min, s_max] ends of the slowness axis (s/m)
            w_edges:  (B, 2) or (2,) — [w_min, w_max] ends of the frequency axis (Hz)
        """
        # ---- Handle single-sample input ----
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

        # ---- Lazily import the STC core to avoid circular dependency ----
        from .torch_stc import _calculate_stc_core, _S_SCALE

        disp_list, s_edges_list, w_edges_list = [], [], []
        with torch.no_grad():
            for b in range(B):
                sample = data[b].to(dtype=torch.float64)  # (N, M)
                fx = fx_list[b]

                # === 1. Coarse STC scan → narrow the slowness range ===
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
                # stc_coarse is already flipped: row 0 = high velocity → s_min, row -1 = low velocity → s_max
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

                # === 2. Fx → narrow the frequency range ===
                w_min = max(0.0, fx * self.freq_ratio_low)
                w_max = min(_TWO_PASS_W_MAX, fx * self.freq_ratio_high)
                if w_max <= w_min:
                    w_max = w_min + 100.0

                # === 3. Single-pass dispersion computation ===
                disp, w_axis, s_axis = _calc_dispersion_core(
                    sample, self.out_s, self.out_w,
                    s_disp_min, s_disp_max, w_min, w_max,
                )

                disp_list.append(disp.float())
                s_edges_list.append(torch.tensor(
                    [float(s_axis[0]), float(s_axis[-1])]))
                w_edges_list.append(torch.tensor(
                    [float(w_axis[0]), float(w_axis[-1])]))

        # ---- Stack into a batch ----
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
