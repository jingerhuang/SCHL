"""
PyTorch implementation of the STC (Slowness Time Coherence) computation pipeline
Fixed input: 8 receivers × 400 time samples, dt=3.6e-5 s, spacing=0.1524 m
Uses matrix-parallel computation instead of double for loops
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---- Fixed physical parameters ----
_NUM_RECEIVERS = 8
_NUM_SAMPLES = 400
_TIME_STEP = 0.000036           # dt (s)
_SENSOR_SPACING = 0.1524        # sensor spacing (m)
_S_SCALE = 10000.0              # slowness scale factor
_SenDt = _SENSOR_SPACING / _TIME_STEP  # ≈ 4233.333


def _prepare_stc_data(data, device=None):
    """
    Prepare the data and parameters required for STC computation (shared logic)

    Args:
        data:   np.ndarray or torch.Tensor, shape (8, 400)
        device: computation device; chosen automatically by default

    Returns:
        data:       (8, 400) torch.float64 tensor
        device:     device used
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
    """Build time start indices (supports strided sampling to reduce computation)"""
    if max_time_starts is not None and num_starts_raw > max_time_starts:
        stride = int(np.ceil(num_starts_raw / max_time_starts))
        return torch.arange(0, num_starts_raw, stride, device=device)
    return torch.arange(num_starts_raw, device=device)


def _calculate_stc_core(data, s_list, Timewindow, max_time_starts=None):
    """
    STC core computation (no progress bar, pure tensor operations, reusable by Pipeline)

    Args:
        data:            (8, 400) torch.float64 tensor (already on the target device)
        s_list:          (S,) slowness axis (raw values before scaling, S_scale / velocity)
        Timewindow:      time window length (samples)
        max_time_starts: target maximum number of time start samples

    Returns:
        stc:     torch.Tensor (S, num_starts)  coherence matrix
        s_axis:  torch.Tensor (S,)             slowness axis (s/m)
        t_axis:  torch.Tensor (num_starts,)    time axis (s)
    """
    device = data.device
    N = _NUM_RECEIVERS
    S = len(s_list)

    # ---- Time axis ----
    num_starts_raw = _NUM_SAMPLES - Timewindow
    t_indices = _build_t_indices(num_starts_raw, max_time_starts, device)
    num_starts = len(t_indices)

    # ---- Precomputed constants ----
    tw_indices = torch.arange(Timewindow, device=device)
    rec_idx = torch.arange(N, dtype=torch.float64, device=device)

    # ---- Slowness values (physical units) ----
    s_vals = s_list / _S_SCALE  # (S,)

    # ---- Maximum delay & valid start count (accounting for stride) ----
    max_delays = ((N - 1) * _SenDt * s_vals).long()  # (S,)
    # For each slowness, count entries satisfying t_indices < num_starts_raw - max_delay
    valid_limits = (num_starts_raw - max_delays).clamp(min=0)  # (S,)
    valid_counts = (t_indices.unsqueeze(0) < valid_limits.unsqueeze(1)).sum(dim=1)  # (S,)

    # ---- Preallocate ----
    stc = torch.zeros((S, num_starts), dtype=torch.float64, device=device)

    # ---- Compute slowness by slowness (S is usually 50; loop overhead is negligible) ----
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

    # ---- Flip & axes ----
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
    Compute the STC slowness-time coherence matrix

    Args:
        data: np.ndarray or torch.Tensor, shape (8, 400)
        UpVelocity: upper velocity bound (m/s)
        LowVelocity: lower velocity bound (m/s)
        Timewindow: time window length (samples)
        sResolution: slowness resolution (number of points)
        device:  computation device; chosen automatically by default
        progress_bar: (retained parameter, deprecated)
        max_time_starts: target maximum number of time start samples; strided sampling is used if exceeded

    Returns:
        stc_matrix: torch.Tensor (sResolution, num_starts)
        s_axis:     torch.Tensor (sResolution,)  slowness axis (s/m)
        t_axis:     torch.Tensor (num_starts,)   time axis (s)
    """
    data, device = _prepare_stc_data(data, device)
    s_list = torch.linspace(
        _S_SCALE / UpVelocity, _S_SCALE / LowVelocity, sResolution,
        dtype=torch.float64, device=device,
    )
    return _calculate_stc_core(data, s_list, Timewindow, max_time_starts)


# ---- Fixed parameters for two-pass scan ----
_TWO_PASS_V_MIN = 400   # coarse-scan minimum velocity (m/s)
_TWO_PASS_V_MAX = 7000  # coarse-scan maximum velocity (m/s)
_TWO_PASS_THRESHOLD_RATIO = 0.7  # signal detection threshold ratio
_TWO_PASS_MARGIN_RATIO = 0.1     # signal range margin ratio

# ---- Fixed output size (400×400 matches the model input sequence length, no extra interpolation needed)----
_STC_OUTPUT_TIME_POINTS = 50   # fixed number of output points on the time axis
_STC_OUTPUT_VEL_POINTS = 50     # fixed number of output points on the velocity axis


def calculate_stc_two_pass(data, Fx, progress_bar=False,
                           max_time_starts=None, output_size=None):
    """
    Two-pass STC: coarse scan locates the signal region → fine scan outputs a fixed-size feature map

    Args:
        data:             np.ndarray or torch.Tensor, shape (8, 400)
        Fx:               dominant frequency (Hz)
        progress_bar:     (retained parameter, deprecated)
        max_time_starts:  target maximum number of time start samples; defaults to the time dimension of output_size
        output_size:      (v_points, t_points) desired output size

    Returns:
        stc:     torch.Tensor (v_points, t_points)  coherence matrix
        s_axis:  torch.Tensor (v_points,)           slowness axis (s/m)
        t_axis:  torch.Tensor (t_points,)           time axis (s)
        v_range: (v_low, v_high)                    fine-scan velocity range (m/s)
    """
    data, _ = _prepare_stc_data(data)
    if output_size is None:
        out_v, out_t = _STC_OUTPUT_VEL_POINTS, _STC_OUTPUT_TIME_POINTS
    else:
        out_v, out_t = output_size
    mts = max_time_starts if max_time_starts is not None else out_t
    return _stc_two_pass_core(data, Fx, out_v, out_t, mts)


def stc_to_numpy(stc_matrix, s_axis, t_axis):
    """Convert the results to NumPy arrays"""
    return stc_matrix.cpu().numpy(), s_axis.cpu().numpy(), t_axis.cpu().numpy()


# ============================================================================
# STC Pipeline (nn.Module)
# ============================================================================

def _detect_effective_end(data):
    """
    Automatically detect the effective time end of the data (trim trailing zero regions)
    Valid if the total energy across receivers > peak * 1e-6

    Args:
        data: torch.Tensor, shape (8, 400)
    Returns:
        eff_end_sample: index + 1 of the last valid sample (Python int)
    """
    energy = (data ** 2).sum(dim=0)  # (400,)
    max_energy = energy.max()
    thresh = max_energy * 1e-6
    valid_mask = energy > thresh
    if not valid_mask.any():
        return _NUM_SAMPLES
    # Search backwards from the tail for the first valid point
    eff_end = len(valid_mask) - torch.argmax(valid_mask.flip(0).int())
    return min(max(int(eff_end.item()), 1), _NUM_SAMPLES)


def _stc_two_pass_core(data, Fx, out_v, out_t, mts,
                       v_min=None, v_max=None,
                       threshold_ratio=None, margin_ratio=None):
    """
    Two-pass STC core (no progress bar, pure tensor operations)

    Args:
        data:   torch.Tensor (8, 400), already on the target device
        Fx:     float, dominant frequency (Hz)
        out_v:  int, number of output velocity-axis points
        out_t:  int, number of output time-axis points
        mts:    int, max_time_starts
        v_min:  coarse-scan minimum velocity (m/s); None uses the default 400
        v_max:  coarse-scan maximum velocity (m/s); None uses the default 7000
        threshold_ratio: signal detection threshold ratio; None uses the default 0.7
        margin_ratio:    signal range margin ratio; None uses the default 0.1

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

    # ---- Pass 1: coarse scan over the full range ----
    s_list_coarse = torch.linspace(
        _S_SCALE / v_max, _S_SCALE / v_min, out_v,
        dtype=torch.float64, device=data.device,
    )
    stc_coarse, s_axis_coarse, t_axis = _calculate_stc_core(
        data, s_list_coarse, timeWindow, max_time_starts=mts,
    )

    # Velocity axis (stc_coarse is already flipped: row 0 = high velocity → V_max, row -1 = low velocity → V_min)
    v_axis = 1.0 / s_axis_coarse  # (out_v,)

    # Peak & threshold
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

    # ---- Pass 2: fine scan (when the range changes) ----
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

    # ---- Trim the trailing zero region ----
    eff_end = _detect_effective_end(data)
    t_eff = eff_end * _TIME_STEP
    keep = t_axis <= t_eff
    stc = stc[:, keep]
    t_axis = t_axis[keep]

    # ---- Resample the time axis ----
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
    STC (Slowness Time Coherence) computation pipeline — PyTorch Module

    Converts raw multi-receiver waveform data (B, 8, 400) into STC coherence feature maps (B, V, T),
    and can be inserted directly into other models as a feature extraction layer.

    Uses a two-pass scan strategy: coarse scan locates the signal region → fine scan outputs a fixed-size feature map.
    STC computation involves integer indexing operations (non-differentiable) and is executed under torch.no_grad().

    Typical usage::

        pipeline = STCPipeline(out_v=50, out_t=50)
        stc, s_edges, t_edges, v_range = pipeline(waveform_data, Fx=3000)
        # Or obtain Fx from the model's spectral features:
        # _, peak_freq = model.compute_spectral_features(x)
        # stc, s_edges, t_edges, v_range = pipeline(data, Fx=peak_freq[:, 0, 0])
        # stc:      (B, 50, 50) — STC coherence feature map
        # s_edges:  (B, 2) — [s_min, s_max] ends of the slowness axis (s/m)
        # t_edges:  (B, 2) — [t_start, t_end] ends of the time axis (s)
        # v_range:  (B, 2) — [v_low, v_high] detected signal velocity range (m/s)

        # Concatenate with other features and feed to subsequent networks
        combined = torch.cat([other_features, stc], dim=1)

    Args:
        out_v:            number of output velocity-axis points (default 50)
        out_t:            number of output time-axis points (default 50)
        v_min:            coarse-scan minimum velocity (m/s, default 400)
        v_max:            coarse-scan maximum velocity (m/s, default 7000)
        threshold_ratio:  signal detection threshold ratio (default 0.7)
        margin_ratio:     signal range margin ratio (default 0.1)
        max_time_starts:  target maximum number of time start samples; None uses out_t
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
        Forward pass: compute STC coherence feature maps in a batch, also returning the endpoints of the axes

        Fx should be obtained from the peak_freq of PhysicsPriorLayer.compute_spectral_features():
            peak_freq = model.compute_spectral_features(x)[1]  # (B, C, L)
            Fx = peak_freq[:, 0, 0]                            # peak frequency of receiver 0

        Args:
            data: (B, 8, 400) raw waveforms, or (8, 400) single sample
            Fx:   float scalar or (B,) tensor — dominant frequency (Hz), required

        Returns:
            stc:      (B, out_v, out_t) or (out_v, out_t)
            s_edges:  (B, 2) or (2,) — [s_min, s_max] ends of the slowness axis (s/m)
            t_edges:  (B, 2) or (2,) — [t_start, t_end] ends of the time axis (s)
            v_range:  (B, 2) or (2,) — [v_low, v_high] detected signal velocity range (m/s)
        """
        # ---- Handle single-sample input ----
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

        # ---- Compute STC sample by sample (non-differentiable, uses no_grad) ----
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
                # s_axis is flipped: s_axis[0] = minimum slowness, s_axis[-1] = maximum slowness
                s_edges_list.append(torch.tensor([s_axis[0].item(),
                                                  s_axis[-1].item()]))
                t_edges_list.append(torch.tensor([t_axis[0].item(),
                                                  t_axis[-1].item()]))
                v_range_list.append(torch.tensor([v_range[0], v_range[1]]))

        # ---- Stack into a batch ----
        stc_batch = torch.stack(stc_list, dim=0)          # (B, out_v, out_t)
        s_edges = torch.stack(s_edges_list, dim=0)       # (B, 2) slowness (s/m)
        t_edges = torch.stack(t_edges_list, dim=0)       # (B, 2) time (s)
        v_range = torch.stack(v_range_list, dim=0)       # (B, 2) velocity (m/s)

        if single_input:
            return stc_batch.squeeze(0), s_edges.squeeze(0), t_edges.squeeze(0), v_range.squeeze(0)
        return stc_batch, s_edges, t_edges, v_range

    def extra_repr(self):
        return (f"out_v={self.out_v}, out_t={self.out_t}, "
                f"v_range=[{self.v_min}, {self.v_max}], "
                f"threshold_ratio={self.threshold_ratio}")
