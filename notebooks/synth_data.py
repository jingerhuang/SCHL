"""Synthetic waveforms and a tiny training loop for the demo notebooks.

The notebooks must run without the confidential field/simulation data, so they
use the simple surrogate below.  Each 8-channel record is a direct arrival
(Gaussian-modulated cosine with a small receiver moveout) plus a coda that
starts after the direct wave; the coda amplitude is proportional to a latent
"heterogeneity level" ``h``.  Pairs with a larger ``h`` in ``x_b`` than in
``x_a`` are positive, pairs with equal ``h`` are negative.  This reproduces the
*ordered-pair* supervision of the paper, not its geophysics.
"""
from __future__ import annotations

import numpy as np
import torch

N_SAMPLES = 400


def _direct_wave(n=N_SAMPLES, t0=40.0, f=0.045, sigma=11.0):
    t = np.arange(n, dtype=np.float32)
    return np.exp(-0.5 * ((t - t0) / sigma) ** 2) * np.cos(2 * np.pi * f * (t - t0))


def _coda(n=N_SAMPLES, rng=None, start=95, stop=390, smooth=13):
    """Windowed, smoothed noise between ``start`` and ``stop`` (unit RMS)."""
    x = rng.standard_normal(n).astype(np.float32)
    win = np.hanning(smooth)
    win /= win.sum()
    x = np.convolve(x, win, mode="same")
    w = np.zeros(n, dtype=np.float32)
    w[start:stop] = 1.0
    k = 25
    w = np.convolve(w, np.ones(k, dtype=np.float32) / k, mode="same")
    x = x * w
    rms = np.sqrt((x ** 2).mean()) + 1e-8
    return x / rms


def make_record(h: float, rng=None, n_ch: int = 8, n=N_SAMPLES, noise: float = 0.01,
                coda=None) -> np.ndarray:
    """Return one ``(n_ch, n)`` float32 record at heterogeneity level ``h``.

    ``coda`` (shape ``(n_ch, n)``) can be supplied to share the scatterer
    realisation between the two records of a pair.
    """
    base = _direct_wave(n)
    rec = np.zeros((n_ch, n), dtype=np.float32)
    if coda is None:
        coda = np.stack([_coda(n, rng) for _ in range(n_ch)])
    for ch in range(n_ch):
        d = np.roll(base, ch * 2)                       # small receiver moveout
        nz = noise * rng.standard_normal(n).astype(np.float32) if rng is not None else 0.0
        rec[ch] = d + h * coda[ch] + nz
    return rec


def make_pairs(n_pairs: int, seed: int = 0, n_ch: int = 8, noise: float = 0.01):
    """Return ``(pre, post, labels)`` arrays with ``(N, n_ch, 400)`` waveforms."""
    rng = np.random.default_rng(seed)
    pre = np.zeros((n_pairs, n_ch, N_SAMPLES), dtype=np.float32)
    post = np.zeros((n_pairs, n_ch, N_SAMPLES), dtype=np.float32)
    labels = np.zeros(n_pairs, dtype=np.float32)
    for i in range(n_pairs):
        coda = np.stack([_coda(N_SAMPLES, rng) for _ in range(n_ch)])
        if i % 2 == 0:  # positive: heterogeneity increases
            ha = rng.uniform(0.05, 0.45)
            hb = ha + rng.uniform(0.20, 0.45)
            labels[i] = 1.0
        else:           # negative: unchanged heterogeneity
            ha = rng.uniform(0.05, 0.95)
            hb = ha
            labels[i] = 0.0
        pre[i] = make_record(ha, rng, n_ch, noise=noise, coda=coda)
        post[i] = make_record(hb, rng, n_ch, noise=noise, coda=coda)
    return pre, post, labels


def train_tiny(model, criterion, pre, post, labels, epochs: int = 60, batch_size: int = 32,
               lr: float = 3e-3, device: str = "cpu", seed: int = 0):
    """Short CPU training loop on the synthetic pairs. Returns per-epoch loss list."""
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    x = torch.cat([torch.from_numpy(pre), torch.from_numpy(post)], dim=1)  # (N, 16, 400)
    y = torch.from_numpy(labels)
    n = len(y)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        nb = 0
        for j in range(0, n, batch_size):
            idx = perm[j:j + batch_size]
            if len(idx) < 2:
                continue
            xb, yb = x[idx].to(device), y[idx].to(device)
            log_f_post, log_f_pre, log_R, R_value, conf, dom_logits = model(xb)
            total, parts = criterion(
                log_f_post, log_f_pre, log_R, R_value, conf, yb,
                domain_logits=dom_logits,
                domain_labels=torch.zeros(len(idx), dtype=torch.long, device=device),
            )
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(parts["total"])
            nb += 1
        hist.append(ep_loss / max(nb, 1))
    model.eval()
    return hist


def spearman(a, b):
    """Spearman rank correlation without SciPy."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum()) + 1e-12
    return float((ra * rb).sum() / denom)
