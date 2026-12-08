"""Long-duration-safe light-curve detrending for single-transit exoplanet searches.

Implements:
- Two-pass iterative outlier-masked Tukey biweight detrending (Hippke et al.
  2019, wotan methodology) using W = 3 * T14_max (default 4.5 d for 36 h) so
  long-period transits (e.g., TOI-2180 b's 24-hour dip) retain > 92% depth.
- Automatic gap-splitting at TESS orbit breaks (> 0.5 d) and upward flare
  clipping.
- Harmonic rotational detrending (`detrend_fast_rotator`) for active stars
  with rotation periods P_rot <= 10 d where wide biweight windows cannot track
  spot modulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lombscargle

from exomono.config import DetrendConfig


@dataclass(frozen=True)
class DetrendResult:
    """Output of long-duration-safe detrending, preserving raw flux for vetting."""

    time_btjd: np.ndarray
    raw_flux: np.ndarray
    trend: np.ndarray
    detrended_flux: np.ndarray
    dip_mask: np.ndarray  # True on cadences masked as candidate dips in Pass 2.
    rms_mad_ppm: float


def _mad_sigma(values: np.ndarray) -> float:
    """Robust Gaussian-equivalent standard deviation via 1.4826 * MAD."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    return 1.4826 * mad


def _tukey_biweight_location(y: np.ndarray, c: float = 5.0, n_iter: int = 4) -> float:
    """Iterative Tukey's biweight location estimator (Hippke et al. 2019)."""
    if y.size == 0:
        return float("nan")
    loc = float(np.median(y))
    mad = float(np.median(np.abs(y - loc)))
    if mad <= 0.0:
        return loc
    scale = c * mad
    for _ in range(n_iter):
        u = (y - loc) / scale
        inside = np.abs(u) < 1.0
        if not np.any(inside):
            break
        w = (1.0 - u[inside] ** 2) ** 2
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            break
        loc = float(np.sum(w * y[inside]) / w_sum)
    return loc


def _fit_segment_biweight(
    t: np.ndarray,
    y: np.ndarray,
    valid_mask: np.ndarray,
    window_days: float,
    c: float = 5.0,
) -> np.ndarray:
    """Evaluate Tukey biweight trend on a time grid and interpolate onto `t`."""
    t_valid = t[valid_mask]
    y_valid = y[valid_mask]
    if t_valid.size == 0:
        return np.ones_like(t, dtype=float)
    if t_valid.size < 5 or (t_valid[-1] - t_valid[0]) <= 0.0:
        return np.full_like(t, float(np.median(y_valid)), dtype=float)

    half_w = 0.5 * window_days
    step = max(window_days / 24.0, 0.05)
    n_grid = max(3, int(np.ceil((t[-1] - t[0]) / step)) + 1)
    t_grid = np.linspace(t[0], t[-1], n_grid)
    trend_grid = np.empty(n_grid, dtype=float)

    left_idx = np.searchsorted(t_valid, t_grid - half_w, side="left")
    right_idx = np.searchsorted(t_valid, t_grid + half_w, side="right")
    fallback_med = float(np.median(y_valid))

    for i in range(n_grid):
        lo, hi = int(left_idx[i]), int(right_idx[i])
        if hi - lo >= 3:
            trend_grid[i] = _tukey_biweight_location(y_valid[lo:hi], c=c)
        else:
            trend_grid[i] = float("nan")

    good_grid = np.isfinite(trend_grid)
    if not np.any(good_grid):
        return np.full_like(t, fallback_med, dtype=float)
    return np.interp(t, t_grid[good_grid], trend_grid[good_grid])


def _split_segments(t: np.ndarray, break_tolerance_days: float) -> list[tuple[int, int]]:
    """Split sorted timestamps into contiguous orbit segments at gaps > break_tolerance."""
    if t.size == 0:
        return []
    gaps = np.where(np.diff(t) > break_tolerance_days)[0] + 1
    bounds = [0, *gaps.tolist(), int(t.size)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _dilate_time_mask(t: np.ndarray, mask: np.ndarray, pad_days: float) -> np.ndarray:
    """Expand a boolean mask by `±pad_days` in time to cover transit ingress/egress."""
    if not np.any(mask) or pad_days <= 0.0:
        return mask.copy()
    masked_times = t[mask]
    # Find contiguous runs in `masked_times` for fast O(N_runs * log N) dilation.
    run_breaks = np.where(np.diff(masked_times) > 2.0 * pad_days)[0] + 1
    starts = np.concatenate([[0], run_breaks])
    ends = np.concatenate([run_breaks - 1, [masked_times.size - 1]])
    out = mask.copy()
    for s, e in zip(starts, ends):
        lo = int(np.searchsorted(t, masked_times[s] - pad_days, side="left"))
        hi = int(np.searchsorted(t, masked_times[e] + pad_days, side="right"))
        out[lo:hi] = True
    return out


def detrend_lightcurve(
    time_btjd: np.ndarray,
    flux: np.ndarray,
    cfg: DetrendConfig | None = None,
    dip_pad_days: float = 0.25,
) -> DetrendResult:
    """Two-pass iterative outlier-masked biweight detrender.

    Pass 1 fits a wide biweight trend (W = ratio * T14_max, default 4.5 d) per
    orbit segment, clips upward flares (> +5 sigma) and downward dips
    (< -iterative_sigma_clip * sigma, dilated by `dip_pad_days`). Pass 2 refits
    the trend strictly on unmasked baseline cadences so deep long-duration
    transits do not pull down the baseline.
    """
    cfg = cfg or DetrendConfig()
    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(flux, dtype=float)
    finite = np.isfinite(t) & np.isfinite(f) & (f > 0.0)
    t = t[finite]
    f = f[finite]

    order = np.argsort(t)
    t = t[order]
    f = f[order]

    # Normalize raw flux to unit median for numerical stability.
    med_raw = float(np.median(f)) if f.size else 1.0
    f_norm = f / med_raw if med_raw > 0.0 else f.copy()

    window_days = cfg.window_length_days
    segments = _split_segments(t, cfg.break_tolerance_days)

    trend_pass1 = np.ones_like(f_norm)
    for lo, hi in segments:
        seg_t = t[lo:hi]
        seg_f = f_norm[lo:hi]
        trend_pass1[lo:hi] = _fit_segment_biweight(
            seg_t, seg_f, np.ones(seg_t.size, dtype=bool), window_days
        )

    resid1 = f_norm / np.maximum(trend_pass1, 1e-6) - 1.0
    sigma1 = _mad_sigma(resid1)
    if not np.isfinite(sigma1) or sigma1 <= 0.0:
        sigma1 = 1e-4

    flare_mask = resid1 > (5.0 * sigma1)
    raw_dip_mask = resid1 < (-cfg.iterative_sigma_clip * sigma1)
    dip_mask = _dilate_time_mask(t, raw_dip_mask, pad_days=dip_pad_days)
    baseline_mask = ~(flare_mask | dip_mask)

    trend_pass2 = np.ones_like(f_norm)
    for lo, hi in segments:
        seg_t = t[lo:hi]
        seg_f = f_norm[lo:hi]
        seg_base = baseline_mask[lo:hi]
        if int(np.sum(seg_base)) < 5:
            seg_base = np.ones(seg_t.size, dtype=bool)
        trend_pass2[lo:hi] = _fit_segment_biweight(
            seg_t, seg_f, seg_base, window_days
        )

    detrended = f_norm / np.maximum(trend_pass2, 1e-6)
    rms_ppm = _mad_sigma(detrended[baseline_mask] - 1.0) * 1e6 if np.any(baseline_mask) else (
        _mad_sigma(detrended - 1.0) * 1e6
    )

    return DetrendResult(
        time_btjd=t,
        raw_flux=f_norm,
        trend=trend_pass2,
        detrended_flux=detrended,
        dip_mask=dip_mask,
        rms_mad_ppm=float(rms_ppm),
    )


def detrend_fast_rotator(
    time_btjd: np.ndarray,
    flux: np.ndarray,
    rotation_period_days: float | None = None,
    n_harmonics: int = 3,
    min_rot_period_days: float = 0.5,
    max_rot_period_days: float = 10.0,
    iterative_sigma_clip: float = 3.0,
    dip_pad_days: float = 0.2,
) -> DetrendResult:
    """Iterative harmonic Fourier detrender for active fast-rotating stars (P_rot <= 10 d).

    Fits a linear trend + `n_harmonics` Fourier terms at `rotation_period_days`
    (auto-detected via Lomb-Scargle if None) with two-pass iterative dip masking
    so rotational spot modulation is removed without erasing single transits.
    """
    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(flux, dtype=float)
    finite = np.isfinite(t) & np.isfinite(f) & (f > 0.0)
    t, f = t[finite], f[finite]
    order = np.argsort(t)
    t, f = t[order], f[order]

    if t.size == 0:
        return DetrendResult(
            time_btjd=t,
            raw_flux=f,
            trend=np.array([], dtype=float),
            detrended_flux=np.array([], dtype=float),
            dip_mask=np.array([], dtype=bool),
            rms_mad_ppm=float("nan"),
        )

    med_raw = float(np.median(f))
    f_norm = f / med_raw if med_raw > 0.0 else f.copy()
    t0 = float(t[0])
    dt = t - t0

    if rotation_period_days is None:
        freqs = np.linspace(
            2.0 * np.pi / max_rot_period_days,
            2.0 * np.pi / min_rot_period_days,
            2000,
        )
        pgram = lombscargle(dt, f_norm - float(np.mean(f_norm)), freqs)
        best_ang_freq = float(freqs[int(np.argmax(pgram))])
        rotation_period_days = 2.0 * np.pi / best_ang_freq

    def _design_matrix(dt_arr: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(dt_arr), dt_arr / max(float(np.ptp(dt_arr)), 1.0)]
        for k in range(1, n_harmonics + 1):
            phase = 2.0 * np.pi * k * dt_arr / rotation_period_days
            cols.append(np.cos(phase))
            cols.append(np.sin(phase))
        return np.column_stack(cols)

    X = _design_matrix(dt)
    coef1, *_ = np.linalg.lstsq(X, f_norm, rcond=None)
    trend1 = X @ coef1
    resid1 = f_norm / np.maximum(trend1, 1e-6) - 1.0
    sigma1 = _mad_sigma(resid1)
    if not np.isfinite(sigma1) or sigma1 <= 0.0:
        sigma1 = 1e-4

    flare_mask = resid1 > (5.0 * sigma1)
    dip_mask = _dilate_time_mask(
        t, resid1 < (-iterative_sigma_clip * sigma1), pad_days=dip_pad_days
    )
    baseline = ~(flare_mask | dip_mask)
    if int(np.sum(baseline)) < X.shape[1] + 5:
        baseline = np.ones(t.size, dtype=bool)

    coef2, *_ = np.linalg.lstsq(X[baseline], f_norm[baseline], rcond=None)
    trend2 = X @ coef2
    detrended = f_norm / np.maximum(trend2, 1e-6)
    rms_ppm = _mad_sigma(detrended[baseline] - 1.0) * 1e6

    return DetrendResult(
        time_btjd=t,
        raw_flux=f_norm,
        trend=trend2,
        detrended_flux=detrended,
        dip_mask=dip_mask,
        rms_mad_ppm=float(rms_ppm),
    )
