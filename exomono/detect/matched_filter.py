"""Dense multi-scale single-transit matched filter & empirical FAR calibration.

Implements Mode B blind single-transit detection:
- Dense log-spaced duration bank (ratio r <= 1.25, epoch step <= D/4) with
  trapezoidal ingress/egress templates normalized against local out-of-transit
  wings (rejecting monotonic ramps).
- Red-noise-calibrated SNR using empirical MAD scatter of the matched-filter
  series within the same sector at each duration.
- Symmetry and coverage filters to reject momentum-dump steps and gap edges.
- Inverted-flux empirical False-Alarm Rate (FAR) calibration (Kepler DR25
  methodology; Coughlin 2017, Thompson et al. 2018).
- Synthetic trapezoid injection helper for identical-pipeline injection-recovery.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field

from exomono.config import MatchedFilterConfig


class SingleTransitCandidate(BaseModel):
    """A single-transit (monotransit) dip detected by the matched filter."""

    tic_id: int | None = None
    sector: int | None = None
    t0_btjd: float
    duration_hours: float
    ingress_fraction: float
    depth_ppm: float
    depth_err_ppm: float
    snr_red: float
    snr_white: float
    symmetry_score: float = Field(ge=0.0, le=1.0)
    coverage_fraction: float = Field(ge=0.0, le=1.0)
    in_transit_points: int


def trapezoid_model(
    time_btjd: np.ndarray,
    t0_btjd: float,
    duration_days: float,
    depth_frac: float,
    ingress_fraction: float = 0.15,
) -> np.ndarray:
    """Symmetric trapezoidal transit flux model (1.0 out of transit, 1 - depth at flat bottom)."""
    t = np.asarray(time_btjd, dtype=float)
    half_d = 0.5 * duration_days
    tau = max(1e-6, min(0.499, ingress_fraction)) * duration_days
    half_flat = max(0.0, half_d - tau)

    dt = np.abs(t - t0_btjd)
    dip = np.zeros_like(t, dtype=float)
    in_flat = dt <= half_flat
    dip[in_flat] = depth_frac
    in_slope = (dt > half_flat) & (dt < half_d)
    dip[in_slope] = depth_frac * (half_d - dt[in_slope]) / tau
    return 1.0 - dip


def inject_trapezoid_transit(
    time_btjd: np.ndarray,
    flux: np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    ingress_fraction: float = 0.15,
) -> np.ndarray:
    """Multiplicatively inject a synthetic trapezoidal transit into `flux`."""
    model = trapezoid_model(
        time_btjd,
        t0_btjd=t0_btjd,
        duration_days=duration_hours / 24.0,
        depth_frac=depth_ppm * 1e-6,
        ingress_fraction=ingress_fraction,
    )
    return np.asarray(flux, dtype=float) * model


def _template_weight(
    dt_abs: np.ndarray, half_d: float, tau: float
) -> np.ndarray:
    """Unit-depth trapezoid shape w(t) in [0, 1] inside |t - t0| < half_d."""
    half_flat = max(0.0, half_d - tau)
    w = np.zeros_like(dt_abs, dtype=float)
    in_flat = dt_abs <= half_flat
    w[in_flat] = 1.0
    in_slope = (dt_abs > half_flat) & (dt_abs < half_d)
    w[in_slope] = (half_d - dt_abs[in_slope]) / max(tau, 1e-9)
    return w


def _eval_single_duration(
    t: np.ndarray,
    f: np.ndarray,
    duration_hours: float,
    ingress_fraction: float,
    epoch_step_fraction: float,
    min_in_transit_points: int,
    min_coverage_fraction: float,
    window_btjd: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate matched-filter depth, white error, symmetry, coverage, and count across grid."""
    d_days = duration_hours / 24.0
    half_d = 0.5 * d_days
    wing_outer = 1.5 * d_days
    tau = max(1e-6, min(0.499, ingress_fraction)) * d_days
    step = max(d_days * epoch_step_fraction, 1.0 / 24.0 * 0.25)

    t_start = float(t[0]) + half_d
    t_end = float(t[-1]) - half_d
    if window_btjd is not None:
        t_start = max(t_start, window_btjd[0])
        t_end = min(t_end, window_btjd[1])
    if t_end <= t_start:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty, empty, np.array([], dtype=int)

    n_grid = max(1, int(math.floor((t_end - t_start) / step)) + 1)
    grid = np.linspace(t_start, t_end, n_grid)

    # Precompute index ranges via vectorized searchsorted.
    lo_outer = np.searchsorted(t, grid - wing_outer, side="left")
    lo_in = np.searchsorted(t, grid - half_d, side="left")
    hi_in = np.searchsorted(t, grid + half_d, side="right")
    hi_outer = np.searchsorted(t, grid + wing_outer, side="right")

    depths = np.full(n_grid, np.nan, dtype=float)
    depth_errs = np.full(n_grid, np.nan, dtype=float)
    symmetries = np.zeros(n_grid, dtype=float)
    coverages = np.zeros(n_grid, dtype=float)
    n_pts = np.zeros(n_grid, dtype=int)

    # Estimate typical cadence and transit-immune sector point-to-point noise floor.
    diffs = np.diff(t)
    cadence_days = float(np.median(diffs[diffs > 0])) if diffs.size else (1.0 / 48.0)
    expected_in_pts = max(1.0, d_days / max(cadence_days, 1e-5))
    df_p2p = np.diff(f)
    sector_sigma = (
        1.4826 * float(np.median(np.abs(df_p2p - np.median(df_p2p)))) / math.sqrt(2.0)
        if df_p2p.size >= 5
        else 1e-5
    )
    sector_sigma = max(sector_sigma, 1e-6)

    for i in range(n_grid):
        a_in, b_in = int(lo_in[i]), int(hi_in[i])
        count_in = b_in - a_in
        if count_in < min_in_transit_points:
            continue
        a_out_l, b_out_r = int(lo_outer[i]), int(hi_outer[i])
        n_left_wing = a_in - a_out_l
        n_right_wing = b_out_r - b_in
        if n_left_wing < 3 or n_right_wing < 3:
            continue

        t_in = t[a_in:b_in]
        f_in = f[a_in:b_in]
        # Coverage fraction: check both point count and temporal span across left & right halves.
        cov_pts = min(1.0, count_in / expected_in_pts)
        span_frac = min(1.0, float(t_in[-1] - t_in[0]) / max(d_days * 0.9, 1e-6))
        cov = min(cov_pts, span_frac)
        if cov < min_coverage_fraction:
            continue

        # Local baseline from both wings (linear median prevents ramp leakage).
        left_med = float(np.median(f[a_out_l:a_in]))
        right_med = float(np.median(f[b_in:b_out_r]))
        t_left_med = float(np.median(t[a_out_l:a_in]))
        t_right_med = float(np.median(t[b_in:b_out_r]))
        slope = (right_med - left_med) / max(t_right_med - t_left_med, 1e-6)
        local_base = left_med + slope * (t_in - t_left_med)

        # Matched-filter optimal depth estimator: d_hat = sum(w * (base - f)) / sum(w^2)
        w = _template_weight(np.abs(t_in - grid[i]), half_d, tau)
        w2_sum = float(np.sum(w * w))
        if w2_sum <= 0.0:
            continue
        delta_f = local_base - f_in
        d_hat = float(np.sum(w * delta_f) / w2_sum)

        # Wing-step guard: reject step discontinuities where the out-of-transit
        # baseline shifts by >= 50% of the candidate depth or the dip does not
        # drop below BOTH wings.
        wing_step = abs(right_med - left_med)
        in_med = float(np.median(f_in))
        if d_hat > 0.0 and (
            wing_step > 0.5 * d_hat or in_med >= min(left_med, right_med)
        ):
            continue

        # Local white-noise estimate from out-of-transit wing MAD, floored at
        # sector-wide point-to-point noise so tiny-sample wings cannot blow up SNR.
        wing_flux = np.concatenate([f[a_out_l:a_in] - left_med, f[b_in:b_out_r] - right_med])
        wing_sigma = 1.4826 * float(np.median(np.abs(wing_flux - np.median(wing_flux))))
        wing_sigma = max(wing_sigma, sector_sigma)
        d_err = wing_sigma / math.sqrt(w2_sum)

        # Left-half vs right-half symmetry score (rejects step-downs & ramps).
        left_in = delta_f[t_in <= grid[i]]
        right_in = delta_f[t_in > grid[i]]
        if left_in.size >= 1 and right_in.size >= 1:
            dl = float(np.median(left_in))
            dr = float(np.median(right_in))
            denom = max(abs(dl), abs(dr), 1e-9)
            sym = max(0.0, 1.0 - abs(dl - dr) / denom) if (dl > 0.0 and dr > 0.0) else 0.0
        else:
            sym = 0.0

        depths[i] = d_hat
        depth_errs[i] = d_err
        symmetries[i] = sym
        coverages[i] = cov
        n_pts[i] = count_in

    return grid, depths, depth_errs, symmetries, coverages, n_pts


def scan_single_transits(
    time_btjd: np.ndarray,
    detrended_flux: np.ndarray,
    cfg: MatchedFilterConfig | None = None,
    tic_id: int | None = None,
    sector: int | None = None,
    min_snr: float | None = None,
    min_symmetry: float = 0.35,
    min_coverage_fraction: float = 0.50,
    min_in_transit_points: int = 4,
    search_window_btjd: tuple[float, float] | None = None,
) -> list[SingleTransitCandidate]:
    """Run the dense multi-scale single-transit matched filter with non-max suppression."""
    cfg = cfg or MatchedFilterConfig()
    snr_thresh = (
        min_snr
        if min_snr is not None
        else (cfg.min_snr_targeted if search_window_btjd is not None else cfg.min_snr_blind)
    )

    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(detrended_flux, dtype=float)
    finite = np.isfinite(t) & np.isfinite(f)
    t, f = t[finite], f[finite]
    if t.size < 20:
        return []
    order = np.argsort(t)
    t, f = t[order], f[order]

    raw_hits: list[SingleTransitCandidate] = []
    for dur_hr in cfg.durations_hours:
        for ing_frac in cfg.ingress_fractions:
            # Always evaluate across the full sector so `z_med` and `beta_red`
            # are calibrated on the full out-of-transit baseline rather than a
            # narrow `search_window_btjd` that could be self-contaminated.
            grid, depths, depth_errs, syms, covs, n_pts = _eval_single_duration(
                t,
                f,
                duration_hours=dur_hr,
                ingress_fraction=ing_frac,
                epoch_step_fraction=cfg.epoch_step_fraction,
                min_in_transit_points=min_in_transit_points,
                min_coverage_fraction=min_coverage_fraction,
                window_btjd=None,
            )
            valid = np.isfinite(depths) & np.isfinite(depth_errs) & (depth_errs > 0.0)
            if not np.any(valid):
                continue

            # Pont et al. (2006) red-noise calibration: standardize the whitened
            # matched-filter statistic z = d_hat / depth_err by its empirical
            # out-of-transit scatter beta(D) = max(1.0, 1.4826 * MAD(z)).
            # When a targeted window is specified, prefer out-of-window baseline
            # points for calibrating beta_red if enough exist.
            if search_window_btjd is not None:
                out_of_win = valid & (
                    (grid < search_window_btjd[0]) | (grid > search_window_btjd[1])
                )
                cal_mask = out_of_win if int(np.sum(out_of_win)) >= 10 else valid
            else:
                cal_mask = valid

            z_cal = depths[cal_mask] / depth_errs[cal_mask]
            z_med = float(np.median(z_cal))
            beta_red = max(
                1.0,
                1.4826 * float(np.median(np.abs(z_cal - z_med))),
            )

            for idx in np.where(valid)[0]:
                if search_window_btjd is not None and not (
                    search_window_btjd[0] <= grid[idx] <= search_window_btjd[1]
                ):
                    continue
                d_hat = float(depths[idx])
                if d_hat <= 0.0:
                    continue
                snr_white = d_hat / float(depth_errs[idx])
                snr_red = (snr_white - z_med) / beta_red
                if snr_red < snr_thresh or syms[idx] < min_symmetry:
                    continue
                raw_hits.append(
                    SingleTransitCandidate(
                        tic_id=tic_id,
                        sector=sector,
                        t0_btjd=float(grid[idx]),
                        duration_hours=float(dur_hr),
                        ingress_fraction=float(ing_frac),
                        depth_ppm=float(d_hat * 1e6),
                        depth_err_ppm=float(depth_errs[idx] * beta_red * 1e6),
                        snr_red=float(snr_red),
                        snr_white=float(snr_white),
                        symmetry_score=float(syms[idx]),
                        coverage_fraction=float(covs[idx]),
                        in_transit_points=int(n_pts[idx]),
                    )
                )

    # Non-maximum suppression: keep highest snr_red among overlapping detections.
    raw_hits.sort(key=lambda c: c.snr_red, reverse=True)
    kept: list[SingleTransitCandidate] = []
    for cand in raw_hits:
        overlaps = False
        for existing in kept:
            merge_radius_days = max(cand.duration_hours, existing.duration_hours) / 24.0
            if abs(cand.t0_btjd - existing.t0_btjd) <= merge_radius_days:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
    return kept


def calibrate_empirical_threshold(
    lightcurves: list[tuple[np.ndarray, np.ndarray]],
    cfg: MatchedFilterConfig | None = None,
    target_far_per_star: float = 1e-2,
    min_floor_snr: float = 5.0,
) -> float:
    """Empirically calibrate `snr_red` threshold on inverted-flux light curves (Kepler DR25).

    Inverts each detrended light curve (`2.0 - flux`) so real downward transits
    become upward spikes, while symmetric red noise and systematics retain their
    heavy-tailed distribution. Returns the `snr_red` threshold above which the
    empirical false-alarm rate per star is `<= target_far_per_star`.
    """
    cfg = cfg or MatchedFilterConfig()
    max_null_snrs: list[float] = []
    for t, f in lightcurves:
        inverted = 2.0 - np.asarray(f, dtype=float)
        hits = scan_single_transits(
            t,
            inverted,
            cfg=cfg,
            min_snr=min_floor_snr,
            min_symmetry=0.35,
        )
        max_null_snrs.append(hits[0].snr_red if hits else 0.0)

    if not max_null_snrs:
        return cfg.min_snr_blind
    quantile = max(0.0, min(1.0, 1.0 - target_far_per_star))
    return float(max(min_floor_snr, np.quantile(max_null_snrs, quantile)))
