"""Physical transit modeling, single-transit period posteriors, and host vetting (Phase 3b).

Implements:
1. High-accuracy quadratic limb-darkened Mandel & Agol (2002) transit model and
   dilution-aware Levenberg-Marquardt / TRF morphology fit (cool-giant radius
   thresholds per Thorngren & Fortney 2018; grazing V-shape -> WARN).
2. Exact circular and eccentric transit duration -> period inversion (Seager &
   Mallen-Ornelas 2003; Winn 2010; Dawson & Johnson 2012) and rho_star check.
3. Full Bayesian single-transit period posterior with Kipping (2013, 2018) priors,
   Barnes (2007) / Kipping (2014) geometric boost, and probabilistic SNR-aware
   TESS + archival + Gaia epoch-photometry window exclusion + optional MonoTools
   cross-check hook.
4. Eccentric secondary-eclipse search across posterior (P, e, omega_p) draws and
   host-star classification (RGB/red-clump log g < 3.5 and YSO/dipper flags).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from absl import logging
import numpy as np
from pydantic import BaseModel, Field
from scipy import optimize, signal

from exomono import config
from exomono.constants import (
    FLAG_SEVERE_MASK,
    G_SI,
    HOURS_PER_DAY,
    R_JUP_M,
    R_SUN_M,
    SECONDS_PER_DAY,
)
from exomono.vet.schema import CheckResult, CheckStatus

# Precompute 32-point Gauss-Legendre quadrature nodes/weights on [0, pi/2]
# for singularity-free radial integration of the Mandel & Agol (2002) profile.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_THETA_NODES = 0.25 * math.pi * (_GL_X + 1.0)
_THETA_WEIGHTS = 0.25 * math.pi * _GL_W
_SIN_THETA = np.sin(_THETA_NODES)
_SIN2_THETA = _SIN_THETA * _SIN_THETA
_SIN2_COS2_THETA = 2.0 * _SIN_THETA * np.cos(_THETA_NODES)


class PeriodPosteriorResult(BaseModel):
    """Structured Bayesian single-transit period posterior and exclusion summary."""

    period_grid_days: list[float]
    posterior_pdf: list[float]
    posterior_cdf: list[float]
    p16_days: float
    p50_days: float
    p84_days: float
    map_period_days: float
    p_min_excluded_days: float | None = None
    excluded_period_frac: float = 0.0
    monotools_p50_days: float | None = None


def mandel_agol_quad_flux(
    z: np.ndarray | float,
    k: float,
    u1: float = 0.35,
    u2: float = 0.25,
) -> np.ndarray:
    """Quadratic limb-darkened transit flux (Mandel & Agol 2002) to < 1e-9 accuracy.

    Uses radial integration in r with the exact breakpoint split [0, |z-k|] and
    [|z-k|, z+k] and sin^2(theta) change of variables, canceling all square-root
    endpoint singularities at r = |z-k|, r = z+k, and r = 1.
    """
    z_arr = np.asarray(z, dtype=float)
    scalar = z_arr.ndim == 0
    z_flat = np.atleast_1d(np.abs(z_arr)).ravel()
    flux = np.ones_like(z_flat, dtype=float)

    norm = 1.0 - u1 / 3.0 - u2 / 6.0
    if k <= 0.0 or norm <= 0.0:
        return flux[0] if scalar else flux.reshape(z_arr.shape)

    occ_mask = z_flat < (1.0 + k)
    if not np.any(occ_mask):
        return flux[0] if scalar else flux.reshape(z_arr.shape)

    z_occ = z_flat[occ_mask]
    # Completely inside planet disk if k >= 1 and z <= k - 1 -> flux = 0.
    full_cov = (k >= 1.0) & (z_occ <= k - 1.0)

    # 1. Fully covered inner core [0, r_a] when z < k: alpha(r) = 1.
    r_a = np.clip(np.abs(z_occ - k), 0.0, 1.0)
    r_b = np.clip(z_occ + k, 0.0, 1.0)

    # Analytic integral of I(r) * 2r dr from 0 to r_a:
    # Let mu_a = sqrt(1 - r_a^2). int_0^r_a I(r) 2r dr = 2 * int_mu_a^1 I(mu) mu dmu
    inner_int = np.zeros_like(z_occ)
    has_inner = (z_occ < k) & (r_a > 0.0)
    if np.any(has_inner):
        mu_a = np.sqrt(np.maximum(0.0, 1.0 - r_a[has_inner] ** 2))
        c0 = 1.0 - u1 - u2
        c1 = u1 + 2.0 * u2
        c2 = -u2

        def _antideriv(mu: np.ndarray) -> np.ndarray:
            return 2.0 * (
                0.5 * c0 * mu**2 + (c1 / 3.0) * mu**3 + 0.25 * c2 * mu**4
            )

        inner_int[has_inner] = _antideriv(np.ones_like(mu_a)) - _antideriv(mu_a)

    # 2. Partially occulted annulus [r_a, r_b] using r = r_a + (r_b - r_a) * sin^2(theta).
    ann_int = np.zeros_like(z_occ)
    has_ann = (r_b > r_a) & (~full_cov)
    if np.any(has_ann):
        ra_h = r_a[has_ann][:, None]
        rb_h = r_b[has_ann][:, None]
        z_h = z_occ[has_ann][:, None]
        dr = rb_h - ra_h
        r_pts = ra_h + dr * _SIN2_THETA[None, :]
        mu_pts = np.sqrt(np.maximum(0.0, 1.0 - r_pts * r_pts))
        one_minus_mu = 1.0 - mu_pts
        intensity = 1.0 - u1 * one_minus_mu - u2 * (one_minus_mu * one_minus_mu)

        # Handle z_h near 0 safely (when z=0, r_a == r_b == k so has_ann is False).
        denom = np.maximum(2.0 * z_h * r_pts, 1e-30)
        cos_phi = np.clip((r_pts * r_pts + z_h * z_h - k * k) / denom, -1.0, 1.0)
        alpha = np.arccos(cos_phi) / math.pi

        integrand = intensity * alpha * (2.0 * r_pts) * (dr * _SIN2_COS2_THETA[None, :])
        ann_int[has_ann] = np.sum(integrand * _THETA_WEIGHTS[None, :], axis=1)

    total_blocked = np.where(full_cov, norm, inner_int + ann_int)
    flux_occ = np.clip(1.0 - total_blocked / norm, 0.0, 1.0)
    flux[occ_mask] = flux_occ
    return float(flux[0]) if scalar else flux.reshape(z_arr.shape)


def _diluted_transit_flux(
    time_btjd: np.ndarray,
    t0_btjd: float,
    k_true: float,
    b: float,
    t14_days: float,
    baseline: float,
    slope: float,
    dilution_factor: float,
    u1: float,
    u2: float,
) -> np.ndarray:
    half_d = max(0.5 * t14_days, 1e-5)
    chord_half = math.sqrt(max(1e-8, (1.0 + k_true) ** 2 - b * b))
    x_proj = ((time_btjd - t0_btjd) / half_d) * chord_half
    z = np.sqrt(b * b + x_proj * x_proj)
    f_undil = mandel_agol_quad_flux(z, k_true, u1=u1, u2=u2)
    f_dil = 1.0 - (1.0 - f_undil) / max(dilution_factor, 1.0)
    return (baseline + slope * (time_btjd - t0_btjd)) * f_dil


def fit_transit_morphology(
    time_btjd: Sequence[float] | np.ndarray,
    flux: Sequence[float] | np.ndarray,
    flux_err: Sequence[float] | np.ndarray | None,
    t0_init: float,
    duration_init_hr: float,
    depth_init_ppm: float,
    host_radius_rsun: float,
    host_radius_err_rsun: float = 0.0,
    dilution_factor: float = 1.0,
    u1: float = 0.35,
    u2: float = 0.25,
    estimated_period_days: float | None = None,
    is_monotransit: bool = True,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Fit a quadratic limb-darkened Mandel-Agol transit and check cool-giant morphology."""
    cfg = cfg or config.VettingConfig()
    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(flux, dtype=float)
    if flux_err is None:
        oot = np.abs(t - t0_init) > 0.6 * (duration_init_hr / HOURS_PER_DAY)
        oot_f = f[oot & np.isfinite(f)]
        sig0 = (
            1.4826 * float(np.median(np.abs(oot_f - np.median(oot_f))))
            if oot_f.size >= 5
            else 1e-3
        )
        ferr = np.full_like(f, max(sig0, 1e-5))
    else:
        ferr = np.asarray(flux_err, dtype=float)

    d_init_days = max(float(duration_init_hr) / HOURS_PER_DAY, 0.5 / HOURS_PER_DAY)
    win = np.isfinite(t) & np.isfinite(f) & np.isfinite(ferr) & (ferr > 0.0)
    win &= np.abs(t - t0_init) <= max(2.5 * d_init_days, 1.0)
    if int(np.sum(win)) < 8:
        win = np.isfinite(t) & np.isfinite(f) & np.isfinite(ferr) & (ferr > 0.0)

    t_w, f_w, e_w = t[win], f[win], ferr[win]
    if t_w.size < 6:
        return CheckResult(
            name="transit_fit_morphology",
            status="WARN",
            score=0.5,
            metrics={"n_fit_points": int(t_w.size), "dilution_factor": float(dilution_factor)},
            explanation="Insufficient valid flux points around transit for Mandel-Agol fit.",
        )

    dil = max(float(dilution_factor), 1.0)
    delta_obs_init = max(float(depth_init_ppm) * 1e-6, 1e-5)
    delta_true_init = min(0.95, delta_obs_init * dil)
    k_init = float(np.clip(math.sqrt(delta_true_init), 1e-3, 0.90))
    oot_mask = np.abs(t_w - t0_init) > 0.55 * d_init_days
    base_init = float(np.median(f_w[oot_mask])) if np.any(oot_mask) else 1.0

    def _res_fn(theta: np.ndarray) -> np.ndarray:
        t0_p, k_p, b_p, d_p, base_p, slope_p = theta
        # Keep chord positive: b < 1 + k - 0.01
        b_eff = min(b_p, 0.99 * (1.0 + k_p))
        model = _diluted_transit_flux(
            t_w, t0_p, k_p, b_eff, d_p, base_p, slope_p, dil, u1, u2
        )
        return (f_w - model) / e_w

    lb = np.array(
        [
            t0_init - 0.5 * d_init_days,
            1e-4,
            0.0,
            max(0.02, 0.25 * d_init_days),
            0.5,
            -0.2,
        ],
        dtype=float,
    )
    ub = np.array(
        [
            t0_init + 0.5 * d_init_days,
            0.95,
            1.8,
            min(5.0, 3.0 * d_init_days),
            1.5,
            0.2,
        ],
        dtype=float,
    )

    best_res = None
    for b_seed in (0.2, 0.8):
        x0 = np.clip(
            np.array([t0_init, k_init, b_seed, d_init_days, base_init, 0.0], dtype=float),
            lb + 1e-6,
            ub - 1e-6,
        )
        cand = optimize.least_squares(_res_fn, x0=x0, bounds=(lb, ub), method="trf")
        if best_res is None or cand.cost < best_res.cost:
            best_res = cand
    assert best_res is not None

    t0_hat, k_hat, b_hat, d_hat, base_hat, slope_hat = [float(v) for v in best_res.x]
    b_hat = min(b_hat, 0.99 * (1.0 + k_hat))
    dof = max(t_w.size - 6, 1)
    chi2_red = float(np.sum(best_res.fun**2) / dof)

    jtj = best_res.jac.T @ best_res.jac
    cov = np.linalg.pinv(jtj) * max(1.0, chi2_red)
    k_err = float(math.sqrt(max(cov[1, 1], 1e-16)))

    # Observed transit depth at mid-transit (including limb darkening & dilution).
    f0_undil = float(mandel_agol_quad_flux(b_hat, k_hat, u1=u1, u2=u2))
    depth_true_frac = max(0.0, 1.0 - f0_undil)
    depth_obs_ppm = (depth_true_frac / dil) * 1e6

    # Companion physical radius in R_Jup with host radius + k uncertainty propagation.
    rsun_to_rjup = R_SUN_M / R_JUP_M
    rp_rjup = float(k_hat * host_radius_rsun * rsun_to_rjup)
    rel_k_err = k_err / max(k_hat, 1e-6)
    rel_r_err = max(host_radius_err_rsun, 0.0) / max(host_radius_rsun, 1e-6)
    rp_err_rjup = float(rp_rjup * math.hypot(rel_k_err, rel_r_err))

    # Grazing V-shape test: b > 1 - k.
    v_shaped = bool(b_hat > max(0.0, 1.0 - k_hat))

    # Split-half ingress vs egress symmetry check on residuals from the symmetric template.
    in_left = (t_w >= t0_hat - 0.5 * d_hat) & (t_w < t0_hat)
    in_right = (t_w > t0_hat) & (t_w <= t0_hat + 0.5 * d_hat)
    asym_sigma = 0.0
    if int(np.sum(in_left)) >= 2 and int(np.sum(in_right)) >= 2:
        best_model = _diluted_transit_flux(
            t_w, t0_hat, k_hat, b_hat, d_hat, base_hat, slope_hat, dil, u1, u2
        )
        resid = f_w - best_model
        mean_l = float(np.mean(resid[in_left]))
        mean_r = float(np.mean(resid[in_right]))
        err_l = float(np.sqrt(np.sum(e_w[in_left] ** 2)) / np.sum(in_left))
        err_r = float(np.sqrt(np.sum(e_w[in_right] ** 2)) / np.sum(in_right))
        asym_sigma = float(abs(mean_l - mean_r) / max(math.hypot(err_l, err_r), 1e-9))

    apply_cool_giant_rule = bool(
        is_monotransit or (estimated_period_days is not None and estimated_period_days > 50.0)
    )
    reasons: list[str] = []
    sub_statuses: list[CheckStatus] = []

    if apply_cool_giant_rule:
        if rp_rjup > cfg.max_planet_radius_rjup:
            sub_statuses.append("FAIL")
            reasons.append(
                f"cool-giant radius Rp={rp_rjup:.2f}+/-{rp_err_rjup:.2f} R_J > "
                f"{cfg.max_planet_radius_rjup:.1f} R_J (stellar/inflated-EB regime, dilution={dil:.3f})"
            )
        elif rp_rjup > cfg.warn_planet_radius_rjup:
            sub_statuses.append("WARN")
            reasons.append(
                f"cool-giant radius Rp={rp_rjup:.2f}+/-{rp_err_rjup:.2f} R_J > "
                f"{cfg.warn_planet_radius_rjup:.1f} R_J (Thorngren & Fortney 2018 warning, dilution={dil:.3f})"
            )

    if v_shaped:
        sub_statuses.append("WARN")
        reasons.append(
            f"grazing V-shaped morphology (b={b_hat:.2f} > 1 - k={1.0 - k_hat:.2f})"
        )

    if asym_sigma >= 5.0:
        sub_statuses.append("WARN")
        reasons.append(f"ingress/egress asymmetry ({asym_sigma:.1f} sigma)")

    if "FAIL" in sub_statuses:
        status: CheckStatus = "FAIL"
        score = 0.0
    elif "WARN" in sub_statuses:
        status = "WARN"
        score = 0.55
    else:
        status = "PASS"
        score = 1.0

    dur_hr_hat = d_hat * HOURS_PER_DAY
    explanation = (
        "; ".join(reasons)
        if reasons
        else (
            f"Physical transit fit clean: Rp={rp_rjup:.2f}+/-{rp_err_rjup:.2f} R_J "
            f"(k={k_hat:.4f}, b={b_hat:.2f}, T14={dur_hr_hat:.2f} h, dilution={dil:.3f})."
        )
    )

    return CheckResult(
        name="transit_fit_morphology",
        status=status,
        score=score,
        metrics={
            "t0_btjd": float(t0_hat),
            "duration_hours": float(dur_hr_hat),
            "depth_ppm": float(depth_obs_ppm),
            "k_ratio": float(k_hat),
            "impact_parameter_b": float(b_hat),
            "rp_rjup": float(rp_rjup),
            "rp_err_rjup": float(rp_err_rjup),
            "dilution_factor": float(dil),
            "v_shaped": bool(v_shaped),
            "asymmetry_sigma": float(asym_sigma),
            "chi2_reduced": float(chi2_red),
        },
        explanation=explanation,
    )


def transit_duration_hours_exact(
    period_days: np.ndarray | float,
    rho_star_cgs: np.ndarray | float,
    k: float,
    b: np.ndarray | float,
    e: np.ndarray | float = 0.0,
    omega_rad: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Exact circular/eccentric transit duration T14 (hours; Winn 2010 Eq. 14-16).

    Uses the planet argument of periastron `omega_rad` (inferior conjunction at
    nu_p + omega_p = pi/2). When converting from Gaia photocentre `omega_star`,
    pass `omega_rad = omega_star + pi`.
    """
    p_arr = np.asarray(period_days, dtype=float)
    rho_si = np.asarray(rho_star_cgs, dtype=float) * 1000.0
    e_arr = np.asarray(e, dtype=float)
    w_arr = np.asarray(omega_rad, dtype=float)
    b_arr = np.asarray(b, dtype=float)

    p_sec = p_arr * SECONDS_PER_DAY
    a_rs = np.cbrt((G_SI * rho_si * (p_sec * p_sec)) / (3.0 * math.pi))
    one_minus_e2 = np.maximum(1e-6, 1.0 - e_arr * e_arr)
    ecc_scale = one_minus_e2 / np.maximum(1e-6, 1.0 + e_arr * np.sin(w_arr))
    g = np.sqrt(one_minus_e2) / np.maximum(1e-6, 1.0 + e_arr * np.sin(w_arr))

    cos_i = b_arr / np.maximum(a_rs * ecc_scale, 1e-9)
    sin_i = np.sqrt(np.maximum(1e-12, 1.0 - np.clip(cos_i, -0.999999, 0.999999) ** 2))
    chord = np.sqrt(np.maximum(0.0, (1.0 + k) ** 2 - b_arr * b_arr))
    arg = np.clip(chord / np.maximum(a_rs * sin_i, 1e-9), 0.0, 1.0)
    t14_days = (p_arr / math.pi) * np.arcsin(arg) * g
    t14_hr = np.where((cos_i >= 1.0) | (chord <= 0.0), 0.0, t14_days * HOURS_PER_DAY)
    if np.ndim(period_days) == 0 and np.ndim(e) == 0 and np.ndim(omega_rad) == 0 and np.ndim(rho_star_cgs) == 0 and np.ndim(b) == 0:
        return float(t14_hr)
    return t14_hr


def estimate_period_from_duration(
    t14_hours: float,
    rho_star_cgs: float,
    k: float,
    b: float,
    e: float = 0.0,
    omega_rad: float = 0.0,
) -> float:
    """Invert exact transit duration T14 -> orbital period P (days).

    Seeds with the small-angle analytic expression:
      P_small = (pi^2 * G * rho_star / 3) * (T14 / (g * sqrt((1+k)^2 - b^2)))^3
    and refines via exact `T14_exact(P) = t14_hours` root finding.
    Uses planet periastron `omega_rad` (Winn 2010).
    """
    if t14_hours <= 0.0 or rho_star_cgs <= 0.0:
        raise ValueError("t14_hours and rho_star_cgs must be positive.")
    chord = math.sqrt(max(1e-8, (1.0 + k) ** 2 - b * b))
    g = math.sqrt(max(1e-6, 1.0 - e * e)) / max(1e-6, 1.0 + e * math.sin(omega_rad))
    rho_si = rho_star_cgs * 1000.0
    t14_sec = t14_hours * 3600.0
    p_small_sec = ((math.pi**2) * G_SI * rho_si / 3.0) * (t14_sec / (g * chord)) ** 3
    p_small_days = p_small_sec / SECONDS_PER_DAY

    def _f(p_d: float) -> float:
        return float(transit_duration_hours_exact(p_d, rho_star_cgs, k, b, e, omega_rad)) - t14_hours

    lo = max(0.05, 0.2 * p_small_days)
    hi = max(lo * 10.0, 5.0 * p_small_days)
    while _f(lo) > 0.0 and lo > 1e-3:
        lo *= 0.5
    while _f(hi) < 0.0 and hi < 1e6:
        hi *= 2.0
    if _f(lo) <= 0.0 <= _f(hi):
        return float(optimize.brentq(_f, lo, hi, rtol=1e-7))
    return float(p_small_days)


def rho_star_from_circular_transit(
    t14_hours: float,
    period_days: float,
    k: float,
    b: float,
) -> float:
    """Compute circular transit-implied stellar density rho_star,circ (g/cm^3)."""
    if t14_hours <= 0.0 or period_days <= 0.0:
        raise ValueError("t14_hours and period_days must be positive.")
    t14_days = t14_hours / HOURS_PER_DAY
    sin_term = max(math.sin(math.pi * min(t14_days / period_days, 0.499)), 1e-8)
    chord_sq = max(1e-8, (1.0 + k) ** 2 - b * b)
    a_rs_3 = ((chord_sq / (sin_term * sin_term)) + b * b) ** 1.5
    p_sec = period_days * SECONDS_PER_DAY
    rho_si = (3.0 * math.pi * a_rs_3) / (G_SI * p_sec * p_sec)
    return float(rho_si / 1000.0)


def check_rho_star_consistency(
    rho_star_transit_circ_cgs: float,
    rho_star_stellar_cgs: float,
    rho_star_stellar_err_cgs: float,
) -> CheckResult:
    """Check circular transit-implied rho_star against Gaia/TIC stellar density."""
    if rho_star_stellar_cgs <= 0.0 or rho_star_transit_circ_cgs <= 0.0:
        return CheckResult(
            name="rho_star_consistency",
            status="WARN",
            score=0.5,
            metrics={
                "rho_star_transit_circ_cgs": float(rho_star_transit_circ_cgs),
                "rho_star_stellar_cgs": float(rho_star_stellar_cgs),
                "rho_ratio": None,
                "rho_zscore": None,
            },
            explanation="Non-positive stellar or transit density supplied.",
        )

    ratio = float(rho_star_transit_circ_cgs / rho_star_stellar_cgs)
    eff_err = max(float(rho_star_stellar_err_cgs), 0.05 * rho_star_stellar_cgs)
    zscore = float((rho_star_transit_circ_cgs - rho_star_stellar_cgs) / eff_err)

    # Note: moderate photo-eccentric offsets (0.15 <= ratio <= 6.5) are physically
    # expected for eccentric long-period planets (Dawson & Johnson 2012).
    if ratio > 50.0 or ratio < 0.02:
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"Extreme rho_star mismatch (rho_circ/rho_star={ratio:.2f}, z={zscore:.1f}): "
            "strongly disfavors target host (likely blend or giant star)."
        )
    elif ratio > 6.5 or ratio < 0.15 or abs(zscore) > 4.0:
        status = "WARN"
        score = 0.55
        explanation = (
            f"Photo-eccentric or host-density tension (rho_circ/rho_star={ratio:.2f}, "
            f"z={zscore:.1f}): indicates high eccentricity or blended host."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Transit circular density consistent with host star "
            f"(rho_circ={rho_star_transit_circ_cgs:.3f} vs rho_star={rho_star_stellar_cgs:.3f} g/cm^3, "
            f"ratio={ratio:.2f})."
        )

    return CheckResult(
        name="rho_star_consistency",
        status=status,
        score=score,
        metrics={
            "rho_star_transit_circ_cgs": float(rho_star_transit_circ_cgs),
            "rho_star_stellar_cgs": float(rho_star_stellar_cgs),
            "rho_ratio": ratio,
            "rho_zscore": zscore,
        },
        explanation=explanation,
    )


def _snr_aware_miss_prob_at_epoch(
    t_obs: np.ndarray,
    epoch_btjd: float,
    dur_days: float,
    depth_ppm: float,
    local_noise_ppm: float,
    cadence_days: float,
    ttv_slack_days: float,
) -> float:
    """Compute Pr(miss transit at `epoch_btjd`) maximized over +/- `ttv_slack_days`."""
    if t_obs.size < 2:
        return 1.0
    n_offsets = 5 if ttv_slack_days > 0.0 else 1
    offsets = np.linspace(-ttv_slack_days, ttv_slack_days, n_offsets) if n_offsets > 1 else np.array([0.0])
    half_d = 0.5 * dur_days
    expected_pts = max(1.0, dur_days / max(cadence_days, 1e-4))

    max_miss = 0.0
    for dt in offsets:
        tc = epoch_btjd + float(dt)
        lo = int(np.searchsorted(t_obs, tc - half_d, side="left"))
        hi = int(np.searchsorted(t_obs, tc + half_d, side="right"))
        n_in = hi - lo
        if n_in < 2:
            return 1.0  # TTV could hide transit in gap
        t_in = t_obs[lo:hi]
        cov_pts = min(1.0, n_in / expected_pts)
        cov_span = min(1.0, float(t_in[-1] - t_in[0]) / max(0.9 * dur_days, 1e-5))
        f_cov = min(cov_pts, cov_span)

        # Require ingress or egress coverage for full transit detection confidence.
        has_ingress = bool(np.any((t_in >= tc - half_d) & (t_in <= tc - 0.15 * dur_days)))
        has_egress = bool(np.any((t_in >= tc + 0.15 * dur_days) & (t_in <= tc + half_d)))
        has_edge = has_ingress or has_egress

        snr_exp = (depth_ppm / max(local_noise_ppm, 1.0)) * math.sqrt(float(n_in))

        if f_cov >= 0.70 and has_edge and snr_exp >= 10.0:
            p_det = 1.0
        elif f_cov < 0.20 or snr_exp < 2.0 or not has_edge:
            p_det = 0.0
        else:
            p_snr = 0.5 * (1.0 + math.erf((snr_exp - 6.0) / (math.sqrt(2.0) * 1.5)))
            p_cov = min(1.0, f_cov / 0.70)
            p_det = p_cov * p_snr

        max_miss = max(max_miss, 1.0 - p_det)
    return float(np.clip(max_miss, 0.0, 1.0))


def _archival_miss_prob_at_epoch(
    t_arch: np.ndarray,
    err_arch: np.ndarray,
    epoch_btjd: float,
    dur_days: float,
    depth_ppm: float,
    ttv_slack_days: float,
) -> float:
    """SNR-aware sparse/ground archival miss probability at `epoch_btjd`."""
    if t_arch.size == 0:
        return 1.0
    half_d = 0.5 * dur_days + ttv_slack_days
    lo = int(np.searchsorted(t_arch, epoch_btjd - half_d, side="left"))
    hi = int(np.searchsorted(t_arch, epoch_btjd + half_d, side="right"))
    if hi <= lo:
        return 1.0
    errs = err_arch[lo:hi]
    valid = np.isfinite(errs) & (errs > 0.0)
    if not np.any(valid):
        return 1.0
    inv_var = float(np.sum(1.0 / (errs[valid] ** 2)))
    snr_exp = (depth_ppm * 1e-6) * math.sqrt(inv_var)
    if snr_exp < 5.0:
        return 1.0
    if snr_exp >= 10.0:
        return 0.0
    p_det = 0.5 * (1.0 + math.erf((snr_exp - 6.5) / (math.sqrt(2.0) * 1.2)))
    return float(np.clip(1.0 - p_det, 0.0, 1.0))


def try_monotools_period_posterior(
    t14_hours: float,
    t14_err_hours: float,
    depth_ppm: float,
    rho_star_cgs: float,
    rho_star_err_cgs: float,
    p_min_days: float = 10.0,
    p_max_days: float = 3000.0,
) -> dict[str, float] | None:
    """Optional cross-check hook against `MonoTools` if installed in the environment."""
    try:
        import MonoTools  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return None
    try:
        from MonoTools import lightcurve as mt_lc  # type: ignore[import-not-found]

        if hasattr(mt_lc, "period_posterior"):
            res = mt_lc.period_posterior(
                dur=t14_hours / HOURS_PER_DAY,
                dur_err=t14_err_hours / HOURS_PER_DAY,
                depth=depth_ppm * 1e-6,
                rho=rho_star_cgs,
                rho_err=rho_star_err_cgs,
                p_min=p_min_days,
                p_max=p_max_days,
            )
            if isinstance(res, dict) and "p50" in res:
                return {str(k): float(v) for k, v in res.items()}
    except Exception as exc:  # pylint: disable=broad-except
        logging.debug("MonoTools optional cross-check failed: %s", exc)
    return None


def compute_period_posterior(
    t14_hours: float,
    t14_err_hours: float,
    depth_ppm: float,
    k: float,
    b_est: float,
    rho_star_cgs: float,
    rho_star_err_cgs: float,
    observed_times_btjd: Sequence[float] | np.ndarray,
    local_noise_ppm: float | None = None,
    quality: Sequence[int] | np.ndarray | None = None,
    t0_btjd: float | None = None,
    archival_photometry: Sequence[Any] | None = None,
    gaia_epoch_photometry: Any | None = None,
    p_min_days: float = 10.0,
    p_max_days: float = 3000.0,
    n_grid: int = 400,
    n_ecc_draws: int = 500,
    ttv_slack_days: float = 0.5,
    seed: int = 42,
) -> tuple[PeriodPosteriorResult, CheckResult]:
    """Compute full Bayesian single-transit period posterior with SNR-aware window exclusion."""
    if t14_hours <= 0.0 or rho_star_cgs <= 0.0:
        raise ValueError("t14_hours and rho_star_cgs must be positive.")

    t_obs = np.asarray(observed_times_btjd, dtype=float)
    valid_t = np.isfinite(t_obs)
    if quality is not None and len(quality) == len(t_obs):
        q = np.asarray(quality, dtype=np.int64)
        valid_t &= (q & FLAG_SEVERE_MASK) == 0
    t_obs = np.sort(t_obs[valid_t])

    if t_obs.size >= 2:
        diffs = np.diff(t_obs)
        short_diffs = diffs[(diffs > 0.0) & (diffs < 0.25)]
        cadence_days = float(np.median(short_diffs)) if short_diffs.size > 0 else (1.0 / 48.0)
        t_obs_min = float(t_obs[0])
        t_obs_max = float(t_obs[-1])
        total_obs_days = float(t_obs.size * cadence_days)
    else:
        cadence_days = 1.0 / 48.0
        t_obs_min = (t0_btjd or 0.0) - 13.5
        t_obs_max = (t0_btjd or 0.0) + 13.5
        total_obs_days = 27.0

    noise_ppm = (
        float(local_noise_ppm)
        if local_noise_ppm is not None and local_noise_ppm > 0.0
        else max(depth_ppm / 15.0, 250.0)
    )
    dur_days = t14_hours / HOURS_PER_DAY
    t14_sigma = max(float(t14_err_hours), 0.03 * t14_hours, 0.2)

    # Prepare archival light-curve arrays (sorted by time).
    arch_series: list[tuple[np.ndarray, np.ndarray]] = []
    if archival_photometry:
        for item in archival_photometry:
            if isinstance(item, dict):
                ta = np.asarray(item.get("time_btjd", []), dtype=float)
                ea = np.asarray(item.get("flux_err", []), dtype=float)
            elif isinstance(item, (tuple, list)) and len(item) >= 3:
                # Supports (t, f, e) or (survey_name, t, f, e)
                if len(item) == 4:
                    _, ta_raw, _, ea_raw = item
                else:
                    ta_raw, _, ea_raw = item[0], item[1], item[2]
                ta = np.asarray(ta_raw, dtype=float)
                ea = np.asarray(ea_raw, dtype=float)
            else:
                continue
            ok = np.isfinite(ta) & np.isfinite(ea) & (ea > 0.0)
            if np.any(ok):
                ord_a = np.argsort(ta[ok])
                arch_series.append((ta[ok][ord_a], ea[ok][ord_a]))

    if gaia_epoch_photometry is not None:
        tg = np.asarray(getattr(gaia_epoch_photometry, "t_btjd", []), dtype=float)
        fg = np.asarray(getattr(gaia_epoch_photometry, "g_flux", []), dtype=float)
        eg = np.asarray(getattr(gaia_epoch_photometry, "g_flux_err", []), dtype=float)
        ok_g = np.isfinite(tg) & np.isfinite(fg) & np.isfinite(eg) & (fg > 0.0) & (eg > 0.0)
        if np.any(ok_g):
            med_fg = float(np.median(fg[ok_g]))
            rel_eg = eg[ok_g] / max(med_fg, 1e-12)
            ord_g = np.argsort(tg[ok_g])
            arch_series.append((tg[ok_g][ord_g], rel_eg[ord_g]))

    p_grid = np.geomspace(p_min_days, p_max_days, n_grid)
    rng = np.random.default_rng(seed)

    # Common random numbers for smooth likelihood across period grid.
    u_short = rng.beta(0.867, 3.03, size=n_ecc_draws)
    u_long = rng.beta(1.12, 3.09, size=n_ecc_draws)  # Kipping (2013) P > 382 d
    omega_draws = rng.uniform(0.0, 2.0 * math.pi, size=n_ecc_draws)
    rel_rho_err = max(float(rho_star_err_cgs), 1e-4) / max(float(rho_star_cgs), 1e-4)
    sigma_ln_rho = math.sqrt(math.log1p(rel_rho_err * rel_rho_err))
    rho_draws = float(rho_star_cgs) * np.exp(
        rng.normal(-0.5 * sigma_ln_rho * sigma_ln_rho, sigma_ln_rho, size=n_ecc_draws)
    )
    b_draws = np.clip(
        rng.normal(b_est, 0.12, size=n_ecc_draws),
        0.0,
        min(0.98, 0.99 * (1.0 + k)),
    )

    unnormalized_pdf = np.zeros(n_grid, dtype=float)
    window_weights = np.ones(n_grid, dtype=float)
    t0_ref = float(t0_btjd) if t0_btjd is not None else (
        float(t_obs[t_obs.size // 2]) if t_obs.size > 0 else 0.0
    )

    for idx, p_day in enumerate(p_grid):
        e_draws = u_long if p_day > 382.0 else u_short
        t14_mod = transit_duration_hours_exact(
            np.full(n_ecc_draws, p_day),
            rho_draws,
            k,
            b_draws,
            e=e_draws,
            omega_rad=omega_draws,
        )
        # Duration likelihood L(D | P, e, omega_p, b, rho_star)
        ll = -0.5 * ((t14_mod - t14_hours) / t14_sigma) ** 2
        lik = np.exp(np.clip(ll, -200.0, 0.0))

        # Geometric transit probability (R_star / a) * (1 + e sin w) / (1 - e^2)
        p_sec = p_day * SECONDS_PER_DAY
        a_rs = np.cbrt((G_SI * (rho_draws * 1000.0) * p_sec * p_sec) / (3.0 * math.pi))
        geom_weight = (1.0 / np.maximum(a_rs, 1.0)) * (
            (1.0 + e_draws * np.sin(omega_draws)) / np.maximum(1e-6, 1.0 - e_draws**2)
        )
        marginal_lik = float(np.mean(lik * geom_weight))

        # Intrinsic period prior p_int(P) ~ P^-1 (Kipping 2018)
        p_int = 1.0 / p_day

        # Window factor: Pr(1 transit observed | P, window)
        # 1) Probability that a random phase lands on observed coverage: min(1, T_obs / P)
        p_single_cov = min(1.0, total_obs_days / p_day)
        # 2) Probability of missing all other cycles m != 0 inside TESS + archival spans
        p_miss_all = 1.0
        if t0_btjd is not None and t_obs.size >= 2:
            m_min = math.ceil((t_obs_min - 0.5 * dur_days - t0_ref) / p_day)
            m_max = math.floor((t_obs_max + 0.5 * dur_days - t0_ref) / p_day)
            for m in range(m_min, m_max + 1):
                if m == 0:
                    continue
                t_m = t0_ref + m * p_day
                p_miss_all *= _snr_aware_miss_prob_at_epoch(
                    t_obs,
                    t_m,
                    dur_days,
                    depth_ppm,
                    noise_ppm,
                    cadence_days,
                    ttv_slack_days,
                )
                if p_miss_all == 0.0:
                    break

        if p_miss_all > 0.0 and t0_btjd is not None and arch_series:
            for ta, ea in arch_series:
                am_min = math.ceil((float(ta[0]) - 0.5 * dur_days - t0_ref) / p_day)
                am_max = math.floor((float(ta[-1]) + 0.5 * dur_days - t0_ref) / p_day)
                for m in range(am_min, am_max + 1):
                    if m == 0:
                        continue
                    t_m = t0_ref + m * p_day
                    p_miss_all *= _archival_miss_prob_at_epoch(
                        ta, ea, t_m, dur_days, depth_ppm, ttv_slack_days
                    )
                    if p_miss_all == 0.0:
                        break
                if p_miss_all == 0.0:
                    break

        window_weights[idx] = p_miss_all
        unnormalized_pdf[idx] = marginal_lik * p_int * p_single_cov * p_miss_all

    integral = float(np.trapezoid(unnormalized_pdf, p_grid))
    if integral <= 0.0 or not np.isfinite(integral):
        # Fallback to unmasked duration prior if all periods were unexpectedly zeroed.
        pdf = np.ones_like(p_grid) / max(p_max_days - p_min_days, 1.0)
    else:
        pdf = unnormalized_pdf / integral

    # Trapezoidal CDF on period grid.
    seg_areas = 0.5 * (pdf[:-1] + pdf[1:]) * np.diff(p_grid)
    cdf = np.concatenate([[0.0], np.cumsum(seg_areas)])
    if cdf[-1] > 0.0:
        cdf = cdf / cdf[-1]

    p16 = float(np.interp(0.15865, cdf, p_grid))
    p50 = float(np.interp(0.50, cdf, p_grid))
    p84 = float(np.interp(0.84135, cdf, p_grid))
    p_map = float(p_grid[int(np.argmax(pdf))])

    excluded_mask = window_weights < 0.05
    excluded_frac = float(np.mean(excluded_mask))
    allowed_p = p_grid[~excluded_mask]
    p_min_excl = float(allowed_p[0]) if allowed_p.size > 0 else None

    mt_res = try_monotools_period_posterior(
        t14_hours=t14_hours,
        t14_err_hours=t14_err_hours,
        depth_ppm=depth_ppm,
        rho_star_cgs=rho_star_cgs,
        rho_star_err_cgs=rho_star_err_cgs,
        p_min_days=p_min_days,
        p_max_days=p_max_days,
    )
    mt_p50 = mt_res.get("p50") if mt_res else None

    posterior = PeriodPosteriorResult(
        period_grid_days=[float(x) for x in p_grid],
        posterior_pdf=[float(x) for x in pdf],
        posterior_cdf=[float(x) for x in cdf],
        p16_days=p16,
        p50_days=p50,
        p84_days=p84,
        map_period_days=p_map,
        p_min_excluded_days=p_min_excl,
        excluded_period_frac=excluded_frac,
        monotools_p50_days=mt_p50,
    )

    check = CheckResult(
        name="period_posterior_window",
        status="PASS",
        score=1.0,
        metrics={
            "period_p16_days": p16,
            "period_p50_days": p50,
            "period_p84_days": p84,
            "period_map_days": p_map,
            "excluded_period_frac": excluded_frac,
        },
        explanation=(
            f"Period posterior P = {p50:.1f} (+{p84 - p50:.1f} / -{p50 - p16:.1f}) d "
            f"(MAP={p_map:.1f} d; {100.0 * excluded_frac:.1f}% of log-P grid suppressed by window/archival exclusion)."
        ),
    )
    return posterior, check


def _true_anomaly_to_mean_anomaly(nu: float, e: float) -> float:
    half_e = math.atan2(
        math.sqrt(max(0.0, 1.0 - e)) * math.sin(0.5 * nu),
        math.sqrt(1.0 + e) * math.cos(0.5 * nu),
    )
    m = 2.0 * half_e - e * math.sin(2.0 * half_e)
    return m % (2.0 * math.pi)


def check_secondary_eclipse(
    time_btjd: Sequence[float] | np.ndarray,
    flux: Sequence[float] | np.ndarray,
    t0_btjd: float,
    t14_hours: float,
    primary_depth_ppm: float,
    period_posterior: PeriodPosteriorResult,
    flux_err: Sequence[float] | np.ndarray | None = None,
    n_posterior_draws: int = 200,
    warn_snr: float = 4.0,
    fail_snr: float = 6.0,
    seed: int = 42,
) -> CheckResult:
    """Search for secondary eclipses across posterior `(P, e, omega_p)` draws."""
    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(flux, dtype=float)
    valid = np.isfinite(t) & np.isfinite(f)
    if flux_err is not None and len(flux_err) == len(t):
        fe = np.asarray(flux_err, dtype=float)
        valid &= np.isfinite(fe) & (fe > 0.0)
        t, f, fe = t[valid], f[valid], fe[valid]
    else:
        t, f = t[valid], f[valid]
        med_f = float(np.median(f)) if f.size else 1.0
        mad = 1.4826 * float(np.median(np.abs(f - med_f))) if f.size >= 5 else 1e-3
        fe = np.full_like(f, max(mad, 1e-5))

    order = np.argsort(t)
    t, f, fe = t[order], f[order], fe[order]
    if t.size < 20:
        return CheckResult(
            name="secondary_eclipse",
            status="WARN",
            score=0.6,
            metrics={
                "max_secondary_snr": 0.0,
                "best_secondary_depth_ppm": 0.0,
                "best_secondary_btjd": None,
                "n_posterior_epochs_tested": 0,
            },
            explanation="Insufficient photometry to test secondary eclipses.",
        )

    p_grid = np.asarray(period_posterior.period_grid_days, dtype=float)
    cdf = np.asarray(period_posterior.posterior_cdf, dtype=float)
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=n_posterior_draws)
    p_draws = np.interp(u, cdf, p_grid)

    t_min, t_max = float(t[0]), float(t[-1])
    dur_prim_days = t14_hours / HOURS_PER_DAY

    tested_epochs: list[tuple[float, float]] = []
    for p_d in p_draws:
        e = float(rng.beta(1.12, 3.09) if p_d > 382.0 else rng.beta(0.867, 3.03))
        w = float(rng.uniform(0.0, 2.0 * math.pi))
        nu_prim = 0.5 * math.pi - w
        nu_sec = 1.5 * math.pi - w
        m_prim = _true_anomaly_to_mean_anomaly(nu_prim, e)
        m_sec = _true_anomaly_to_mean_anomaly(nu_sec, e)
        dt_sec = ((m_sec - m_prim) % (2.0 * math.pi)) / (2.0 * math.pi) * p_d
        dur_sec_days = dur_prim_days * (1.0 + e * math.sin(w)) / max(1.0 - e * math.sin(w), 0.1)
        dur_sec_days = float(np.clip(dur_sec_days, 0.25 * dur_prim_days, 3.0 * dur_prim_days))

        k_min = math.ceil((t_min - (t0_btjd + dt_sec)) / p_d)
        k_max = math.floor((t_max - (t0_btjd + dt_sec)) / p_d)
        for k_cyc in range(k_min, k_max + 1):
            t_sec = t0_btjd + dt_sec + k_cyc * p_d
            # Skip overlap with the primary transit itself.
            if abs(t_sec - t0_btjd) < max(dur_prim_days, dur_sec_days):
                continue
            tested_epochs.append((t_sec, dur_sec_days))

    # Deduplicate nearby candidate secondary epochs (within 0.05 d) for efficiency.
    tested_epochs.sort(key=lambda x: x[0])
    dedup_epochs: list[tuple[float, float]] = []
    for ts, ds in tested_epochs:
        if not dedup_epochs or abs(ts - dedup_epochs[-1][0]) > 0.05:
            dedup_epochs.append((ts, ds))

    max_snr = 0.0
    best_depth_ppm = 0.0
    best_btjd: float | None = None
    n_tested = 0

    # Precompute empirical Pont et al. (2006) red-noise scaling beta_red on `dur_prim_days`
    # by sliding local wing-subtracted box depths across out-of-primary photometry.
    oot_prim = np.abs(t - t0_btjd) > 0.75 * dur_prim_days
    t_oot_all = t[oot_prim]
    f_oot_all = f[oot_prim]
    fe_oot_all = fe[oot_prim]
    beta_red = 1.0
    if t_oot_all.size >= 40:
        step_cal = max(0.25 * dur_prim_days, 0.05)
        grid_cal = np.arange(
            float(t_oot_all[0]) + 1.5 * dur_prim_days,
            float(t_oot_all[-1]) - 1.5 * dur_prim_days,
            step_cal,
        )
        z_cal: list[float] = []
        for tc in grid_cal:
            in_c = np.abs(t_oot_all - tc) <= 0.5 * dur_prim_days
            lw_c = (t_oot_all >= tc - 2.0 * dur_prim_days) & (t_oot_all <= tc - 0.65 * dur_prim_days)
            rw_c = (t_oot_all >= tc + 0.65 * dur_prim_days) & (t_oot_all <= tc + 2.0 * dur_prim_days)
            if int(np.sum(in_c)) < 3 or int(np.sum(lw_c)) < 4 or int(np.sum(rw_c)) < 4:
                continue
            fl_c = float(np.median(f_oot_all[lw_c]))
            fr_c = float(np.median(f_oot_all[rw_c]))
            tl_c = float(np.median(t_oot_all[lw_c]))
            tr_c = float(np.median(t_oot_all[rw_c]))
            sl_c = (fr_c - fl_c) / max(tr_c - tl_c, 1e-6)
            base_c = fl_c + sl_c * (t_oot_all[in_c] - tl_c)
            w_c = 1.0 / (fe_oot_all[in_c] ** 2)
            d_c = float(np.sum(w_c * (base_c - f_oot_all[in_c])) / np.sum(w_c))
            e_c = 1.0 / math.sqrt(float(np.sum(w_c)))
            z_cal.append(d_c / max(e_c, 1e-9))
        if len(z_cal) >= 8:
            z_arr = np.asarray(z_cal, dtype=float)
            beta_red = max(1.0, 1.4826 * float(np.median(np.abs(z_arr - np.median(z_arr)))))

    for t_sec, dur_sec in dedup_epochs:
        half_sec = 0.5 * dur_sec
        in_sec = (t >= t_sec - half_sec) & (t <= t_sec + half_sec)
        left_wing = (t >= t_sec - 2.5 * dur_sec) & (t <= t_sec - 0.65 * dur_sec)
        right_wing = (t >= t_sec + 0.65 * dur_sec) & (t <= t_sec + 2.5 * dur_sec)
        if int(np.sum(in_sec)) < 3 or int(np.sum(left_wing)) < 4 or int(np.sum(right_wing)) < 4:
            continue
        # Reject secondary-eclipse windows straddling a downlink/orbit gap (>= 0.25 d)
        # where linear interpolation across the gap fabricates a false dip.
        win_t = t[(t >= t_sec - 2.5 * dur_sec) & (t <= t_sec + 2.5 * dur_sec)]
        if win_t.size >= 2 and float(np.max(np.diff(win_t))) >= 0.25:
            continue
        n_tested += 1
        t_l = float(np.median(t[left_wing]))
        t_r = float(np.median(t[right_wing]))
        f_l = float(np.median(f[left_wing]))
        f_r = float(np.median(f[right_wing]))
        med_in = float(np.median(f[in_sec]))
        # Require a true localized dip below BOTH out-of-eclipse wings (rejects monotonic ramps).
        if med_in >= min(f_l, f_r):
            continue
        slope = (f_r - f_l) / max(t_r - t_l, 1e-6)
        local_base_in = f_l + slope * (t[in_sec] - t_l)
        oot_resid = np.concatenate([f[left_wing] - f_l, f[right_wing] - f_r])
        oot_mad = 1.4826 * float(np.median(np.abs(oot_resid - np.median(oot_resid))))
        in_resid = local_base_in - f[in_sec]
        weights = 1.0 / (fe[in_sec] ** 2)
        depth_frac = float(np.sum(weights * in_resid) / np.sum(weights))
        if depth_frac <= 0.0:
            continue
        n_in = int(np.sum(in_sec))
        wing_step = abs(f_r - f_l)
        white_err = max(
            1.0 / math.sqrt(float(np.sum(weights))),
            oot_mad / math.sqrt(float(n_in)),
        )
        # Scale red-noise factor when testing wider eccentric secondary durations (dur_sec > dur_prim).
        dur_red_scale = math.sqrt(max(1.0, dur_sec / max(dur_prim_days, 1e-4)))
        depth_err = max(white_err * beta_red * dur_red_scale, 0.35 * wing_step)
        snr = depth_frac / max(depth_err, 1e-9)
        if snr > max_snr:
            max_snr = float(snr)
            best_depth_ppm = float(depth_frac * 1e6)
            best_btjd = float(t_sec)

    if max_snr >= fail_snr:
        # 1) A true secondary eclipse cannot be substantially deeper than the primary transit
        #    (e.g., an unrelated deeper dip or another planet transit in the same sector).
        # 2) In an unconstrained single-transit sector scan (many tested epochs), a shallow
        #    secondary dip (< 3000 ppm) paired with a shallow primary (< 3000 ppm) is frequently
        #    an inner transiting planet in a multi-planet system (e.g. HIP 9618 b/c).
        if (
            primary_depth_ppm > 0.0
            and best_depth_ppm > 1.25 * primary_depth_ppm
            and n_tested >= 10
        ):
            status: CheckStatus = "WARN"
            score = 0.45
            explanation = (
                f"Additional deeper dip detected at BTJD {best_btjd:.3f} "
                f"(depth={best_depth_ppm:.0f} ppm > 1.25x primary {primary_depth_ppm:.0f} ppm, "
                f"SNR={max_snr:.1f}): downgraded to WARN (multi-event / unrelated dip rather than secondary eclipse)."
            )
        elif n_tested >= 15 and primary_depth_ppm < 3000.0 and best_depth_ppm < 3000.0:
            status = "WARN"
            score = 0.45
            explanation = (
                f"Additional shallow dip detected at BTJD {best_btjd:.3f} "
                f"(depth={best_depth_ppm:.0f} ppm, SNR={max_snr:.1f} >= {fail_snr:.1f}) "
                "in a shallow-primary single-transit sector: downgraded to WARN "
                "(possible multi-planet system transit or secondary eclipse)."
            )
        else:
            status = "FAIL"
            score = 0.0
            explanation = (
                f"Significant secondary eclipse detected at BTJD {best_btjd:.3f} "
                f"(depth={best_depth_ppm:.0f} ppm, SNR={max_snr:.1f} >= {fail_snr:.1f}): "
                "kills candidate as stellar eclipsing binary."
            )
    elif max_snr >= warn_snr:
        status = "WARN"
        score = 0.45
        explanation = (
            f"Marginal secondary-eclipse feature at BTJD {best_btjd:.3f} "
            f"(depth={best_depth_ppm:.0f} ppm, SNR={max_snr:.1f})."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"No significant secondary eclipse across {n_tested} posterior epochs "
            f"(max SNR={max_snr:.2f}, primary={primary_depth_ppm:.0f} ppm)."
        )

    return CheckResult(
        name="secondary_eclipse",
        status=status,
        score=score,
        metrics={
            "max_secondary_snr": float(max_snr),
            "best_secondary_depth_ppm": float(best_depth_ppm),
            "best_secondary_btjd": best_btjd,
            "n_posterior_epochs_tested": int(n_tested),
        },
        explanation=explanation,
    )


def check_host_classification(
    logg: float | None,
    teff_k: float | None = None,
    is_yso_or_dipper: bool = False,
    allow_evolved: bool = False,
    min_dwarf_logg: float = 3.5,
) -> CheckResult:
    """Flag evolved RGB/red-clump hosts (log g < 3.5) and YSO/dippers."""
    is_giant = bool(logg is not None and logg < min_dwarf_logg)
    reasons: list[str] = []
    sub_statuses: list[CheckStatus] = []

    if is_giant:
        if allow_evolved:
            sub_statuses.append("WARN")
            reasons.append(
                f"evolved giant/clump host (log g={logg:.2f} < {min_dwarf_logg:.1f}, allow_evolved=True)"
            )
        else:
            sub_statuses.append("FAIL")
            reasons.append(
                f"evolved RGB/red-clump host (log g={logg:.2f} < {min_dwarf_logg:.1f}): "
                "high granulation false-alarm rate in blind Mode B"
            )

    if is_yso_or_dipper:
        sub_statuses.append("WARN")
        reasons.append("young stellar object (YSO) or circumstellar dipper classification")

    if logg is None:
        sub_statuses.append("WARN")
        reasons.append("host log g unavailable")

    if "FAIL" in sub_statuses:
        status: CheckStatus = "FAIL"
        score = 0.0
    elif "WARN" in sub_statuses:
        status = "WARN"
        score = 0.5
    else:
        status = "PASS"
        score = 1.0

    explanation = (
        "; ".join(reasons)
        if reasons
        else f"Main-sequence/subgiant host (log g={logg:.2f}, Teff={teff_k or 0.0:.0f} K)."
    )
    return CheckResult(
        name="host_classification",
        status=status,
        score=score,
        metrics={
            "logg": float(logg) if logg is not None else None,
            "teff_k": float(teff_k) if teff_k is not None else None,
            "is_giant_or_clump": is_giant,
            "is_yso_or_dipper": bool(is_yso_or_dipper),
        },
        explanation=explanation,
    )


def _bin_hourly_median(t: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin sorted `(t, f)` into 1-hour median bins; returns `(t_bin, f_bin, bin_idx)`."""
    t0 = float(t[0])
    bins = np.floor((t - t0) * HOURS_PER_DAY).astype(np.int64)
    ub, inv = np.unique(bins, return_inverse=True)
    tb = np.empty(ub.size, dtype=float)
    fb = np.empty(ub.size, dtype=float)
    for i in range(ub.size):
        m = inv == i
        tb[i] = float(np.median(t[m]))
        fb[i] = float(np.median(f[m]))
    return tb, fb, ub - ub[0]


def _lomb_scargle_peak(
    tb: np.ndarray,
    fb: np.ndarray,
    min_period_days: float = 0.5,
    max_period_days: float = 15.0,
) -> tuple[float, float, float, float]:
    """Compute normalized Lomb-Scargle peak `(period_d, power, fap, semi_amp_ppm)`."""
    span = float(tb[-1] - tb[0])
    p_hi = min(max_period_days, 0.65 * span)
    if tb.size < 15 or p_hi <= min_period_days:
        return 0.0, 0.0, 1.0, 0.0

    y = fb - float(np.mean(fb))
    if float(np.std(y)) <= 1e-12:
        return 0.0, 0.0, 1.0, 0.0

    f_min = 1.0 / p_hi
    f_max = 1.0 / min_period_days
    n_freq = max(400, int(math.ceil(5.0 * (f_max - f_min) * span)))
    n_freq = min(n_freq, 3000)
    freqs = np.linspace(f_min, f_max, n_freq)
    ang_freqs = 2.0 * math.pi * freqs
    try:
        pgram = signal.lombscargle(tb, y, ang_freqs, normalize=True, floating_mean=True)
    except TypeError:
        pgram = signal.lombscargle(tb, y, ang_freqs, normalize=True)
    pgram = np.clip(np.nan_to_num(pgram, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    bi = int(np.argmax(pgram))
    best_f = float(freqs[bi])
    best_p = 1.0 / best_f
    best_pwr = float(pgram[bi])

    # Analytical false-alarm probability for normalized standard Lomb-Scargle power.
    n_pts = int(tb.size)
    p_single = (1.0 - min(best_pwr, 1.0 - 1e-12)) ** (0.5 * max(n_pts - 3, 1))
    n_indep = max(1.0, (f_max - f_min) * span)
    if p_single >= 1.0:
        fap = 1.0
    elif p_single <= 0.0:
        fap = 0.0
    else:
        fap = float(-math.expm1(n_indep * math.log1p(-min(p_single, 1.0 - 1e-15))))
        fap = float(np.clip(fap, 0.0, 1.0))

    # Fit sinusoid at best_f for exact semi-amplitude in ppm.
    phase = 2.0 * math.pi * best_f * (tb - tb[0])
    design = np.column_stack([np.ones_like(tb), np.cos(phase), np.sin(phase)])
    coef, *_ = np.linalg.lstsq(design, fb, rcond=None)
    semi_amp_ppm = float(math.hypot(float(coef[1]), float(coef[2])) * 1e6)
    return best_p, best_pwr, fap, semi_amp_ppm


def _acf_first_periodic_peak(
    fb: np.ndarray,
    bin_idx: np.ndarray,
    max_period_days: float = 15.0,
) -> tuple[float, float]:
    """McQuillan et al. (2013) ACF local-maximum peak `(acf_peak, acf_period_days)` on 1-hr grid."""
    if bin_idx.size < 30:
        return 0.0, 0.0
    n_grid = int(bin_idx[-1]) + 1
    max_lag = min(int(max_period_days * HOURS_PER_DAY), n_grid // 2)
    if max_lag < 12:
        return 0.0, 0.0

    # Global-mean-subtracted series per McQuillan et al. (2013) Eq. 1.
    # Avoids per-lag re-centering, which would spuriously give ACF ~ +1.0 for monotonic linear drifts.
    y_grid = np.full(n_grid, np.nan, dtype=float)
    y_grid[bin_idx] = fb - float(np.mean(fb))
    y_fin = y_grid[np.isfinite(y_grid)]
    total_var = float(np.sum(y_fin * y_fin))
    if total_var <= 0.0:
        return 0.0, 0.0

    acf = np.full(max_lag + 1, np.nan, dtype=float)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        a = y_grid[:-lag]
        b = y_grid[lag:]
        m = np.isfinite(a) & np.isfinite(b)
        if int(np.sum(m)) >= 24:
            am = a[m]
            bm = b[m]
            denom = math.sqrt(float(np.sum(am * am) * np.sum(bm * bm)))
            if denom > 0.0:
                acf[lag] = float(np.sum(am * bm) / denom)

    # 3-point smoothing to suppress single-hour noise spikes.
    smooth = np.copy(acf)
    for k in range(1, max_lag):
        win = acf[k - 1 : k + 2]
        fin = win[np.isfinite(win)]
        if fin.size > 0:
            smooth[k] = float(np.mean(fin))

    # Find first genuine trough (zero-crossing or local minimum < 0.5) after lag >= 4 h,
    # avoiding tiny high-ACF noise wiggles on monotonic drifts.
    start_search = None
    trough_val = 0.0
    for k in range(4, max_lag - 1):
        if not np.isfinite(smooth[k]):
            continue
        if smooth[k] <= 0.0:
            start_search = k
            trough_val = float(smooth[k])
            break
        if (
            smooth[k] < 0.5
            and np.isfinite(smooth[k - 1])
            and np.isfinite(smooth[k + 1])
            and smooth[k] <= smooth[k - 1]
            and smooth[k] < smooth[k + 1]
        ):
            start_search = k
            trough_val = float(smooth[k])
            break
    if start_search is None:
        return 0.0, 0.0

    best_r = 0.0
    best_lag = 0
    running_min = trough_val
    for k in range(max(start_search + 1, 6), max_lag):
        if not (np.isfinite(smooth[k - 1]) and np.isfinite(smooth[k]) and np.isfinite(smooth[k + 1])):
            continue
        if smooth[k] < running_min:
            running_min = float(smooth[k])
        # Require genuine periodic rebound prominence (>= 0.10 above preceding trough).
        if (
            smooth[k] >= smooth[k - 1]
            and smooth[k] >= smooth[k + 1]
            and (smooth[k] - running_min) >= 0.10
            and smooth[k] > best_r
        ):
            best_r = float(smooth[k])
            best_lag = k

    return best_r, (float(best_lag) / HOURS_PER_DAY if best_lag > 0 else 0.0)


def _periods_match_harmonic(p1: float, p2: float, rel_tol: float = 0.25) -> bool:
    """Return True if `p1` and `p2` agree within `rel_tol` at 1x, 0.5x, or 2x harmonic."""
    if p1 <= 0.0 or p2 <= 0.0:
        return False
    for mult in (0.5, 1.0, 2.0):
        if abs(p1 - mult * p2) / max(mult * p2, 1e-6) <= rel_tol:
            return True
    return False


def check_stellar_rotation(
    time_btjd: Sequence[float] | np.ndarray,
    raw_flux: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    extra_sectors: Sequence[tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] | None = None,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Lomb-Scargle + Autocorrelation (ACF) stellar-rotation / starspot guard.

    Masks out the candidate transit (`|t - t0| <= 0.75 * T14`) and tests whether
    the out-of-transit raw light curve exhibits coherent periodic starspot
    modulation whose amplitude is comparable to the candidate dip depth.
    """
    cfg = cfg or config.VettingConfig()
    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(raw_flux, dtype=float)
    valid = np.isfinite(t) & np.isfinite(f) & (f > 0.0)
    if int(np.sum(valid)) < 20:
        return CheckResult(
            name="stellar_rotation",
            status="PASS",
            score=1.0,
            metrics={
                "ls_period_days": None,
                "ls_power": 0.0,
                "ls_fap": 1.0,
                "ls_semi_amp_ppm": 0.0,
                "amp_to_depth_ratio": 0.0,
                "acf_peak": 0.0,
                "acf_period_days": None,
                "acf_harmonic_match": False,
                "n_consistent_sectors": 0,
            },
            explanation="Insufficient raw photometry for stellar-rotation check.",
        )

    order = np.argsort(t[valid])
    t_s = t[valid][order]
    f_s = f[valid][order]
    med_f = float(np.median(f_s))
    f_norm = f_s / med_f

    dur_days = max(float(duration_hours) / HOURS_PER_DAY, 1.0 / HOURS_PER_DAY)
    oot = np.abs(t_s - float(t0_btjd)) > 0.75 * dur_days
    t_oot, f_oot = t_s[oot], f_norm[oot]
    if t_oot.size < 20 or float(t_oot[-1] - t_oot[0]) < 4.0:
        return CheckResult(
            name="stellar_rotation",
            status="PASS",
            score=1.0,
            metrics={
                "ls_period_days": None,
                "ls_power": 0.0,
                "ls_fap": 1.0,
                "ls_semi_amp_ppm": 0.0,
                "amp_to_depth_ratio": 0.0,
                "acf_peak": 0.0,
                "acf_period_days": None,
                "acf_harmonic_match": False,
                "n_consistent_sectors": 0,
            },
            explanation="Out-of-transit baseline < 4 d; skipped stellar-rotation periodogram.",
        )

    tb, fb, bin_idx = _bin_hourly_median(t_oot, f_oot)
    ls_p, ls_pwr, ls_fap, ls_amp_ppm = _lomb_scargle_peak(tb, fb)
    acf_peak, acf_p = _acf_first_periodic_peak(fb, bin_idx)
    acf_match = _periods_match_harmonic(acf_p, ls_p, rel_tol=0.25)

    eff_depth = max(float(depth_ppm), 1.0)
    amp_to_depth = float(ls_amp_ppm / eff_depth)
    t14_to_prot = float(dur_days / ls_p) if ls_p > 0.0 else 0.0

    # Optional multi-sector coherence check across additional sectors.
    n_consistent_sectors = 1 if (ls_pwr >= cfg.rotation_ls_power_warn and ls_fap < 1e-3) else 0
    if extra_sectors and ls_p > 0.0:
        for t_ex_raw, f_ex_raw in extra_sectors:
            te = np.asarray(t_ex_raw, dtype=float)
            fe = np.asarray(f_ex_raw, dtype=float)
            ok = np.isfinite(te) & np.isfinite(fe) & (fe > 0.0)
            if int(np.sum(ok)) < 20:
                continue
            ord_e = np.argsort(te[ok])
            te_s = te[ok][ord_e]
            fe_s = fe[ok][ord_e] / float(np.median(fe[ok]))
            if float(te_s[-1] - te_s[0]) < 4.0:
                continue
            tbe, fbe, _ = _bin_hourly_median(te_s, fe_s)
            p_e, pwr_e, fap_e, _ = _lomb_scargle_peak(tbe, fbe)
            if (
                pwr_e >= cfg.rotation_ls_power_warn
                and fap_e < 1e-3
                and _periods_match_harmonic(p_e, ls_p, rel_tol=0.25)
            ):
                n_consistent_sectors += 1

    strong_ls = (ls_pwr >= cfg.rotation_ls_power_fail) and (ls_fap < 1e-4)
    moderate_ls = (ls_pwr >= cfg.rotation_ls_power_warn) and (ls_fap < 1e-3)
    acf_confirmed = (acf_peak >= cfg.rotation_acf_peak_confirm) and acf_match
    multi_sector_confirmed = n_consistent_sectors >= 2
    # Physical timescale gate: a starspot trough cannot mimic a short sharp transit
    # (T14 << P_rot) unless the spot amplitude overwhelms the transit depth (>= 1.5x).
    timescale_plausible = (t14_to_prot >= 0.04) or (amp_to_depth >= 1.5)

    if (
        (strong_ls or (moderate_ls and multi_sector_confirmed))
        and amp_to_depth >= cfg.rotation_amp_to_depth_fail
        and timescale_plausible
    ):
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"Coherent stellar rotation / starspot modulation detected "
            f"(P_LS={ls_p:.2f} d, power={ls_pwr:.3f}, FAP={ls_fap:.1e}, "
            f"semi-amp={ls_amp_ppm:.0f} ppm = {amp_to_depth:.2f}x depth, "
            f"ACF_peak={acf_peak:.2f} at {acf_p:.2f} d): high risk of starspot trough false positive."
        )
    elif moderate_ls and amp_to_depth >= cfg.rotation_amp_to_depth_warn:
        status = "WARN"
        score = 0.45
        explanation = (
            f"Moderate periodic stellar variability (P_LS={ls_p:.2f} d, power={ls_pwr:.3f}, "
            f"semi-amp={ls_amp_ppm:.0f} ppm = {amp_to_depth:.2f}x depth, ACF_peak={acf_peak:.2f})."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"No disqualifying stellar-rotation modulation "
            f"(P_LS={ls_p:.2f} d, power={ls_pwr:.3f}, semi-amp/depth={amp_to_depth:.2f}, "
            f"ACF_peak={acf_peak:.2f})."
        )

    return CheckResult(
        name="stellar_rotation",
        status=status,
        score=score,
        metrics={
            "ls_period_days": float(ls_p) if ls_p > 0.0 else None,
            "ls_power": float(ls_pwr),
            "ls_fap": float(ls_fap),
            "ls_semi_amp_ppm": float(ls_amp_ppm),
            "amp_to_depth_ratio": float(amp_to_depth),
            "t14_to_prot_ratio": float(t14_to_prot),
            "acf_peak": float(acf_peak),
            "acf_period_days": float(acf_p) if acf_p > 0.0 else None,
            "acf_harmonic_match": bool(acf_match),
            "n_consistent_sectors": int(n_consistent_sectors),
        },
        explanation=explanation,
    )
