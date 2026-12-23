"""Gaia DR4 vetting checks: epoch-RV killer, epoch-astrometry injection limits,
light-cancellation SB2 caveat, epoch-photometry conjunctions, and joint fit (Phase 3b).
"""

from __future__ import annotations

import math
from typing import Sequence

from absl import logging
import numpy as np
from scipy import optimize, stats

from exomono.constants import G_SI, M_JUP_KG, M_SUN_KG, SECONDS_PER_DAY
from exomono.data.gaia_dr4 import GaiaEpochAstrometry, GaiaEpochPhotometry, GaiaEpochRV
from exomono.detect.astrometry_predict import (
    campbell_to_thiele_innes,
    true_anomaly_to_mean_anomaly,
)
from exomono.vet.physics import PeriodPosteriorResult
from exomono.vet.schema import CheckResult, CheckStatus

# RV semi-amplitude constant: K = 28.4329 m/s * (Mp/Mjup) * sin(i) / sqrt(1-e^2) * (P/yr)^(-1/3) * (M*/Msun)^(-2/3)
_RV_K0_MS = 28.4329
_DAYS_PER_YEAR = 365.25


def _rv_mass_mjup_sini(
    k_ms: float,
    period_days: float,
    host_mass_msun: float,
    ecc: float = 0.0,
) -> float:
    """Convert RV semi-amplitude K (m/s) -> M_p sin(i) in M_Jup."""
    if k_ms <= 0.0 or period_days <= 0.0 or host_mass_msun <= 0.0:
        return 0.0
    return float(
        (k_ms / _RV_K0_MS)
        * math.sqrt(max(1e-6, 1.0 - ecc * ecc))
        * ((period_days / _DAYS_PER_YEAR) ** (1.0 / 3.0))
        * (host_mass_msun ** (2.0 / 3.0))
    )


def _sample_periods(
    period_posterior: PeriodPosteriorResult | None,
    period_days: float | None,
    n_draws: int,
    seed: int,
) -> np.ndarray:
    if period_posterior is not None and len(period_posterior.period_grid_days) >= 2:
        p_grid = np.asarray(period_posterior.period_grid_days, dtype=float)
        cdf = np.asarray(period_posterior.posterior_cdf, dtype=float)
        rng = np.random.default_rng(seed)
        return np.interp(rng.uniform(0.0, 1.0, size=n_draws), cdf, p_grid)
    if period_days is not None and period_days > 0.0:
        return np.full(n_draws, float(period_days), dtype=float)
    return np.geomspace(50.0, 1000.0, n_draws)


def check_gaia_epoch_rv(
    epoch_rv: GaiaEpochRV | None = None,
    period_posterior: PeriodPosteriorResult | None = None,
    period_days: float | None = None,
    host_mass_msun: float = 1.0,
    sin_i: float = 1.0,
    rv_scatter_kms: float | None = None,
    rv_amplitude_robust_kms: float | None = None,
    grvs_mag: float | None = None,
    eccentricity: float = 0.0,
    n_draws: int = 120,
    seed: int = 42,
) -> CheckResult:
    """Evaluate Gaia DR4 epoch-RV / RVS scatter companion mass bounds across period posterior."""
    periods = _sample_periods(period_posterior, period_days, n_draws=n_draws, seed=seed)
    sin_i_eff = max(float(sin_i), 0.1)

    n_epochs = len(epoch_rv.rv_kms) if epoch_rv is not None else 0
    if epoch_rv is not None and n_epochs >= 3:
        t = np.asarray(epoch_rv.t_btjd, dtype=float)
        rv_ms = np.asarray(epoch_rv.rv_kms, dtype=float) * 1000.0
        err_ms = np.asarray(epoch_rv.rv_err_kms, dtype=float) * 1000.0
        ok = np.isfinite(t) & np.isfinite(rv_ms) & np.isfinite(err_ms) & (err_ms > 0.0)
        t, rv_ms, err_ms = t[ok], rv_ms[ok], err_ms[ok]
        n_epochs = int(t.size)
    else:
        t = rv_ms = err_ms = np.array([], dtype=float)

    rvs_floor_kms: float | None = None
    excess_scatter_kms: float | None = None
    if n_epochs >= 3:
        w = 1.0 / (err_ms**2)
        mean_rv = float(np.sum(w * rv_ms) / np.sum(w))
        chi2_const = float(np.sum(((rv_ms - mean_rv) / err_ms) ** 2))
        dof = max(n_epochs - 1, 1)
        p_const = float(stats.chi2.sf(chi2_const, dof))
        scatter_kms = float(np.sqrt(np.mean((rv_ms - mean_rv) ** 2)) / 1000.0)

        m_max_list: list[float] = []
        m_min_list: list[float] = []
        for p_d in periods:
            omega = 2.0 * math.pi / float(p_d)
            design = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)])
            wd = design / err_ms[:, None]
            wy = rv_ms / err_ms
            beta, *_ = np.linalg.lstsq(wd, wy, rcond=None)
            k_fit = float(math.hypot(beta[1], beta[2]))
            cov = np.linalg.pinv(wd.T @ wd)
            # Propagate uncertainty of K = sqrt(c^2 + s^2) conservatively
            var_k = max(float(cov[1, 1]), float(cov[2, 2]), 1.0)
            sig_k = math.sqrt(var_k)
            k_95 = k_fit + 2.0 * sig_k
            # Implied minimum mass only if constant RV model is significantly rejected (p < 1e-3)
            k_implied = max(0.0, k_fit - 2.0 * sig_k) if p_const < 1e-3 else 0.0
            m_max_list.append(
                _rv_mass_mjup_sini(k_95, float(p_d), host_mass_msun, eccentricity) / sin_i_eff
            )
            m_min_list.append(
                _rv_mass_mjup_sini(k_implied, float(p_d), host_mass_msun, eccentricity) / sin_i_eff
            )

        m_max_p50 = float(np.median(m_max_list))
        m_implied = float(np.median(m_min_list))
    elif rv_scatter_kms is not None or rv_amplitude_robust_kms is not None:
        # Scalar Gaia RVS summary fallback
        if rv_amplitude_robust_kms is not None and rv_amplitude_robust_kms > 0.0:
            k_est_ms = 0.5 * float(rv_amplitude_robust_kms) * 1000.0
            scatter_kms = (
                float(rv_scatter_kms)
                if rv_scatter_kms is not None
                else float(rv_amplitude_robust_kms) / 2.828
            )
        else:
            assert rv_scatter_kms is not None
            scatter_kms = float(rv_scatter_kms)
            k_est_ms = math.sqrt(2.0) * scatter_kms * 1000.0

        # Gate on 2.5-sigma excess above expected Gaia RVS single-star photon-noise floor
        # (Katz et al. 2023), then subtract 1-sigma noise variance in quadrature so real
        # binaries above the floor are not biased downward.
        if grvs_mag is not None and math.isfinite(float(grvs_mag)):
            rvs_floor_kms = max(
                0.35, 0.35 * (10.0 ** (0.22 * max(float(grvs_mag) - 9.0, 0.0)))
            )
        else:
            rvs_floor_kms = 1.0
        if scatter_kms >= 2.5 * rvs_floor_kms:
            excess_scatter_kms = math.sqrt(max(0.0, scatter_kms ** 2 - rvs_floor_kms ** 2))
        else:
            excess_scatter_kms = 0.0
        k_implied_ms = math.sqrt(2.0) * excess_scatter_kms * 1000.0

        m_vals = [
            _rv_mass_mjup_sini(k_est_ms, float(p_d), host_mass_msun, eccentricity) / sin_i_eff
            for p_d in periods
        ]
        m_imp_vals = [
            _rv_mass_mjup_sini(k_implied_ms, float(p_d), host_mass_msun, eccentricity) / sin_i_eff
            for p_d in periods
        ]
        m_max_p50 = float(np.median(m_vals))
        m_implied = float(np.median(m_imp_vals)) if k_implied_ms >= 1000.0 else 0.0
    else:
        return CheckResult(
            name="gaia_epoch_rv",
            status="WARN",
            score=0.6,
            metrics={
                "n_rv_epochs": int(n_epochs),
                "rv_scatter_kms": None,
                "max_companion_mass_mjup_p50": None,
                "min_implied_mass_mjup": None,
                "grvs_mag": float(grvs_mag) if grvs_mag is not None else None,
            },
            explanation=(
                "Gaia DR4 epoch-RV / RVS scatter unavailable "
                f"(G_RVS={grvs_mag if grvs_mag is not None else 'N/A'}); "
                "cannot exclude stellar companion via RVS."
            ),
        )

    if m_implied > 80.0:
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"Gaia DR4 RVS variability (scatter={scatter_kms:.2f} km/s) implies "
            f"companion mass >= {m_implied:.1f} M_J > 80 M_J: stellar eclipsing binary."
        )
    elif m_implied > 13.0:
        status = "WARN"
        score = 0.35
        explanation = (
            f"Gaia DR4 RVS variability (scatter={scatter_kms:.2f} km/s) implies "
            f"companion mass >= {m_implied:.1f} M_J (> 13 M_J brown-dwarf threshold)."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Gaia DR4 RVS shows no stellar RV wobble (scatter={scatter_kms:.2f} km/s, "
            f"M_max,50={m_max_p50:.1f} M_J, M_implied={m_implied:.1f} M_J)."
        )

    return CheckResult(
        name="gaia_epoch_rv",
        status=status,
        score=score,
        metrics={
            "n_rv_epochs": int(n_epochs),
            "rv_scatter_kms": float(scatter_kms),
            "rvs_floor_kms": float(rvs_floor_kms) if rvs_floor_kms is not None else None,
            "excess_scatter_kms": (
                float(excess_scatter_kms) if excess_scatter_kms is not None else None
            ),
            "max_companion_mass_mjup_p50": float(m_max_p50),
            "min_implied_mass_mjup": float(m_implied),
            "grvs_mag": float(grvs_mag) if grvs_mag is not None else None,
        },
        explanation=explanation,
    )


def _solve_kepler_e(mean_anom: np.ndarray, ecc: float) -> np.ndarray:
    """Vectorized Kepler equation M = E - e sin(E) solver via 6 Newton steps."""
    e_arr = mean_anom.copy()
    if ecc == 0.0:
        return e_arr
    for _ in range(6):
        f = e_arr - ecc * np.sin(e_arr) - mean_anom
        fp = 1.0 - ecc * np.cos(e_arr)
        e_arr = e_arr - f / np.maximum(fp, 1e-9)
    return e_arr


def _photocentre_al_unit_a0(
    t_btjd: np.ndarray,
    t_periastron_btjd: float,
    period_days: float,
    ecc: float,
    inc_rad: float,
    omega_star_rad: float,
    big_omega_rad: float,
    scan_psi_rad: np.ndarray,
) -> np.ndarray:
    """1D Gaia AL photocentre offset per unit `a0` (in same units as `a0`)."""
    m_anom = (2.0 * math.pi * (t_btjd - t_periastron_btjd) / period_days) % (2.0 * math.pi)
    e_anom = _solve_kepler_e(m_anom, ecc)
    x_ell = np.cos(e_anom) - ecc
    y_ell = math.sqrt(max(0.0, 1.0 - ecc * ecc)) * np.sin(e_anom)
    a_t, b_t, f_t, g_t, _, _ = campbell_to_thiele_innes(
        1.0, inc_rad, omega_star_rad, big_omega_rad
    )
    # Halbwachs et al. (2023) / Gaia convention:
    # (A, F) project onto North (Delta_delta); (B, G) project onto East (Delta_alpha*).
    d_dec = float(a_t) * x_ell + float(f_t) * y_ell
    d_ra = float(b_t) * x_ell + float(g_t) * y_ell
    return d_ra * np.sin(scan_psi_rad) + d_dec * np.cos(scan_psi_rad)


def _prepare_five_param_astrometry(
    epoch_astro: GaiaEpochAstrometry,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Filter finite Gaia epoch astrometry and build orthonormal 5-param null basis `Q`."""
    n_raw = len(epoch_astro.al_pos_mas)
    if n_raw < 6:
        return None
    t_btjd = np.asarray(epoch_astro.t_btjd, dtype=float)
    t_jy = np.asarray(epoch_astro.t_jyear, dtype=float)
    psi = np.asarray(epoch_astro.scan_angle_psi_rad, dtype=float)
    al_pos = np.asarray(epoch_astro.al_pos_mas, dtype=float)
    al_err = np.asarray(epoch_astro.al_err_mas, dtype=float)
    plx_f = (
        np.asarray(epoch_astro.parallax_factor_al, dtype=float)
        if len(epoch_astro.parallax_factor_al) == n_raw
        else np.zeros_like(t_btjd)
    )
    ok = (
        np.isfinite(t_btjd)
        & np.isfinite(t_jy)
        & np.isfinite(psi)
        & np.isfinite(al_pos)
        & np.isfinite(al_err)
        & (al_err > 0.0)
    )
    t_btjd, t_jy, psi, al_pos, al_err, plx_f = (
        t_btjd[ok],
        t_jy[ok],
        psi[ok],
        al_pos[ok],
        al_err[ok],
        plx_f[ok],
    )
    if t_btjd.size < 6:
        return None

    dt_yr = t_jy - float(np.median(t_jy))
    # 5-parameter astrometric null design matrix: [dRA*, dDec, dpmRA, dpmDec, dPlx]
    x5 = np.column_stack(
        [
            np.sin(psi),
            np.cos(psi),
            dt_yr * np.sin(psi),
            dt_yr * np.cos(psi),
            plx_f,
        ]
    )
    w5 = x5 / al_err[:, None]
    u, s, _ = np.linalg.svd(w5, full_matrices=False)
    rank_tol = 1e-10 * float(s[0]) if s.size > 0 else 0.0
    q5 = u[:, s > rank_tol]
    wy = al_pos / al_err
    resid5 = wy - q5 @ (q5.T @ wy)
    return t_btjd, psi, al_pos, al_err, q5, resid5


def _a0_mas_to_dark_mass_mjup(
    a0_mas: float,
    parallax_mas: float,
    period_days: float,
    host_mass_msun: float,
) -> float:
    """Invert dark-companion photocentre semimajor axis a0 (mas) -> M_c (M_Jup)."""
    if a0_mas <= 0.0 or parallax_mas <= 0.0 or period_days <= 0.0:
        return 0.0
    p_yr = period_days / _DAYS_PER_YEAR
    # a0 / parallax = (M_c / (M_* + M_c)) * ((M_* + M_c) * P_yr^2)^(1/3)
    # Approximate M_c << M_* first, then refine via root-finding.
    target = a0_mas / parallax_mas
    mc_msun_init = target * (host_mass_msun ** (2.0 / 3.0)) / (p_yr ** (2.0 / 3.0))

    def _f(mc: float) -> float:
        m_tot = host_mass_msun + mc
        return (mc / m_tot) * ((m_tot * p_yr * p_yr) ** (1.0 / 3.0)) - target

    hi = max(mc_msun_init * 3.0, 1.0)
    while _f(hi) < 0.0 and hi < 100.0:
        hi *= 2.0
    if _f(0.0) <= 0.0 <= _f(hi):
        mc_msun = float(optimize.brentq(_f, 0.0, hi, rtol=1e-6))
    else:
        mc_msun = mc_msun_init
    return float(mc_msun * (M_SUN_KG / M_JUP_KG))


def check_gaia_epoch_astrometry(
    epoch_astro: GaiaEpochAstrometry | None = None,
    period_posterior: PeriodPosteriorResult | None = None,
    period_days: float | None = None,
    parallax_mas: float = 10.0,
    host_mass_msun: float = 1.0,
    ruwe: float | None = None,
    hgca_chi2: float | None = None,
    rv_rules_out_sb2: bool = False,
    n_period_draws: int = 40,
    seed: int = 42,
) -> CheckResult:
    """Injection-recovery dark-companion mass upper limits on Gaia DR4 epoch astrometry.

    Explicitly reports the equal-mass binary light-cancellation caveat:
      Delta_alpha ~ a * (q / (1 + q) - beta),  beta = L2 / (L1 + L2)
    so low RUWE never clears a near-equal-mass luminous SB2 without RV constraints.
    """
    periods = _sample_periods(period_posterior, period_days, n_draws=n_period_draws, seed=seed)
    prep = _prepare_five_param_astrometry(epoch_astro) if epoch_astro is not None else None
    n_epochs = int(prep[0].size) if prep is not None else (
        len(epoch_astro.al_pos_mas) if epoch_astro is not None else 0
    )

    m_max_draws: list[float] = []
    m_det_implied: float = 0.0

    if prep is not None:
        t_btjd, psi, _al_pos, al_err, q5, resid5 = prep
        chi2_null = float(np.sum(resid5**2))
        dof5 = max(n_epochs - q5.shape[1], 1)
        if ruwe is None:
            ruwe = math.sqrt(chi2_null / dof5)

        rng = np.random.default_rng(seed + 1)
        for p_d in periods:
            # Marginalize over random sky node Omega and periastron phase for sensitivity
            omega_s = float(rng.uniform(0.0, 2.0 * math.pi))
            big_o = float(rng.uniform(0.0, 2.0 * math.pi))
            tp_b = float(t_btjd[0] + rng.uniform(0.0, float(p_d)))
            unit_sig = _photocentre_al_unit_a0(
                t_btjd,
                t_periastron_btjd=tp_b,
                period_days=float(p_d),
                ecc=0.0,
                inc_rad=0.5 * math.pi,  # edge-on transiting geometry
                omega_star_rad=omega_s,
                big_omega_rad=big_o,
                scan_psi_rad=psi,
            )
            # Project out the 5-parameter astrometric absorption!
            ws = unit_sig / al_err
            unit_perp = ws - q5 @ (q5.T @ ws)
            norm2 = float(np.sum(unit_perp**2))
            if norm2 <= 1e-12:
                m_max_draws.append(1000.0)
                continue
            a0_fit = float(np.sum(unit_perp * resid5) / norm2)
            a0_sig = 1.0 / math.sqrt(norm2)
            # 95% upper bound on dark-companion a0 (mas)
            a0_95 = max(abs(a0_fit), 0.0) + 2.0 * a0_sig
            m_max_draws.append(
                _a0_mas_to_dark_mass_mjup(a0_95, parallax_mas, float(p_d), host_mass_msun)
            )
            # Significant detection (> 4 sigma residual improvement beyond 5-param fit)
            if abs(a0_fit) / a0_sig >= 4.0 and (chi2_null / dof5) > 2.0:
                m_det = _a0_mas_to_dark_mass_mjup(
                    max(0.0, abs(a0_fit) - 2.0 * a0_sig),
                    parallax_mas,
                    float(p_d),
                    host_mass_msun,
                )
                m_det_implied = max(m_det_implied, m_det)

        m_max_p50 = float(np.percentile(m_max_draws, 50.0))
        m_max_p84 = float(np.percentile(m_max_draws, 84.13))
    else:
        # Fallback using RUWE + HGCA chi2 when epoch astrometry is absent.
        eff_ruwe = float(ruwe) if ruwe is not None else 1.0
        sigma_al_approx = 0.20 * max(eff_ruwe, 1.0)  # mas floor
        for p_d in periods:
            # For P > 66 months (~2008 d), single-release astrometry loses sensitivity
            # unless HGCA proper-motion anomaly constrains outer orbits.
            if float(p_d) > 2008.0:
                scale = (float(p_d) / 2008.0) ** 2
                a0_95 = sigma_al_approx * scale
            else:
                a0_95 = sigma_al_approx * 0.5
            m_max_draws.append(
                _a0_mas_to_dark_mass_mjup(a0_95, parallax_mas, float(p_d), host_mass_msun)
            )
        m_max_p50 = float(np.percentile(m_max_draws, 50.0))
        m_max_p84 = float(np.percentile(m_max_draws, 84.13))
        if eff_ruwe > 1.8:
            m_det_implied = max(m_det_implied, min(m_max_p50, 90.0 if eff_ruwe > 2.5 else 25.0))

    light_cancellation_caveat = not rv_rules_out_sb2
    caveat_formula = (
        "Delta_alpha ~ a * [q/(1+q) - beta] with beta = L2/(L1+L2); "
        "low RUWE never clears a near-equal-mass luminous binary without RV constraints"
    )

    reasons: list[str] = []
    sub_statuses: list[CheckStatus] = []

    if m_det_implied > 80.0:
        sub_statuses.append("FAIL")
        reasons.append(
            f"astrometric wobble implies dark companion >= {m_det_implied:.1f} M_J > 80 M_J (stellar binary)"
        )
    elif m_det_implied > 13.0:
        sub_statuses.append("WARN")
        reasons.append(f"astrometric wobble implies companion >= {m_det_implied:.1f} M_J (> 13 M_J)")

    if ruwe is not None and ruwe > 1.4:
        sub_statuses.append("WARN")
        reasons.append(f"elevated Gaia RUWE={ruwe:.2f} > 1.4")

    if hgca_chi2 is not None and hgca_chi2 > 11.8:
        sub_statuses.append("WARN")
        reasons.append(f"significant Hipparcos-Gaia acceleration (HGCA chi2={hgca_chi2:.1f} > 11.8)")

    if light_cancellation_caveat:
        sub_statuses.append("WARN")
        reasons.append(f"light-cancellation ambiguity ({caveat_formula})")

    if "FAIL" in sub_statuses:
        status: CheckStatus = "FAIL"
        score = 0.0
    elif "WARN" in sub_statuses:
        status = "WARN"
        score = 0.6 if m_det_implied <= 13.0 and (ruwe is None or ruwe <= 1.4) else 0.35
    else:
        status = "PASS"
        score = 1.0

    explanation = (
        "; ".join(reasons)
        if reasons
        else (
            f"Gaia astrometry clean (n_epochs={n_epochs}, RUWE={ruwe or 1.0:.2f}, "
            f"M_max,50={m_max_p50:.1f} M_J, M_max,84={m_max_p84:.1f} M_J; {caveat_formula})."
        )
    )

    return CheckResult(
        name="gaia_epoch_astrometry",
        status=status,
        score=score,
        metrics={
            "n_astro_epochs": int(n_epochs),
            "ruwe": float(ruwe) if ruwe is not None else None,
            "hgca_chi2": float(hgca_chi2) if hgca_chi2 is not None else None,
            "m_max_mjup_p50": float(m_max_p50),
            "m_max_mjup_p84": float(m_max_p84),
            "light_cancellation_caveat": bool(light_cancellation_caveat),
        },
        explanation=explanation,
    )


def check_gaia_epoch_photometry(
    epoch_phot: GaiaEpochPhotometry | None,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    period_posterior: PeriodPosteriorResult | None = None,
    period_days: float | None = None,
    period_err_days: float | None = None,
    n_period_draws: int = 80,
    seed: int = 42,
) -> CheckResult:
    """Check Gaia DR4 66-month epoch_photometry at predicted conjunction phases."""
    if epoch_phot is None or len(epoch_phot.t_btjd) < 3:
        return CheckResult(
            name="gaia_epoch_photometry",
            status="WARN",
            score=0.6,
            metrics={
                "n_phot_epochs": 0 if epoch_phot is None else len(epoch_phot.t_btjd),
                "n_in_transit_epochs": 0,
                "max_conjunction_snr": 0.0,
                "mean_in_transit_drop_ppm": 0.0,
            },
            explanation="Gaia DR4 epoch_photometry unavailable for conjunction check.",
        )

    t = np.asarray(epoch_phot.t_btjd, dtype=float)
    f = np.asarray(epoch_phot.g_flux, dtype=float)
    fe = np.asarray(epoch_phot.g_flux_err, dtype=float)
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (f > 0.0) & (fe > 0.0)
    t, f, fe = t[ok], f[ok], fe[ok]
    if t.size < 3:
        return CheckResult(
            name="gaia_epoch_photometry",
            status="WARN",
            score=0.6,
            metrics={
                "n_phot_epochs": int(t.size),
                "n_in_transit_epochs": 0,
                "max_conjunction_snr": 0.0,
                "mean_in_transit_drop_ppm": 0.0,
            },
            explanation="Too few valid Gaia DR4 epoch_photometry measurements.",
        )

    med_f = float(np.median(f))
    rel_f = f / med_f
    rel_e = fe / med_f
    dur_days = max(duration_hours / 24.0, 1.0 / 24.0)
    if (
        period_posterior is None
        and period_days is not None
        and period_days > 0.0
        and period_err_days is not None
        and period_err_days > 0.0
    ):
        # Search densely over +/- 2*sigma_P (always including exact period_days) so
        # multi-cycle phase drift over Gaia's 5.5-year baseline does not miss transits.
        p0 = float(period_days)
        sig_p = float(period_err_days)
        p_lo = max(1.0, p0 - 2.0 * sig_p)
        p_hi = p0 + 2.0 * sig_p
        max_dt = max(float(np.max(np.abs(t - t0_btjd))), p0)
        n_cycles = max(1.0, max_dt / p0)
        step_p = max(0.25 * dur_days / n_cycles, (p_hi - p_lo) / 240.0)
        n_pts = min(251, max(9, int(math.ceil((p_hi - p_lo) / max(step_p, 1e-6))) + 1))
        if n_pts % 2 == 0:
            n_pts += 1
        periods = np.linspace(p_lo, p_hi, n_pts, dtype=float)
    else:
        periods = _sample_periods(period_posterior, period_days, n_draws=n_period_draws, seed=seed)

    max_snr = 0.0
    best_n_in = 0
    best_drop_ppm = 0.0

    for p_d in periods:
        phase = ((t - t0_btjd) / float(p_d) + 0.5) % 1.0 - 0.5
        in_mask = np.abs(phase * float(p_d)) <= 0.5 * dur_days
        n_in = int(np.sum(in_mask))
        if n_in == 0:
            continue
        w = 1.0 / (rel_e[in_mask] ** 2)
        drop = float(np.sum(w * (1.0 - rel_f[in_mask])) / np.sum(w))
        drop_err = 1.0 / math.sqrt(float(np.sum(w)))
        snr = drop / max(drop_err, 1e-9)
        if snr > max_snr:
            max_snr = float(snr)
            best_n_in = n_in
            best_drop_ppm = float(drop * 1e6)

    if max_snr >= 5.0 and best_drop_ppm > max(3.0 * depth_ppm, 50000.0):
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"Gaia DR4 epoch photometry shows deep eclipse ({best_drop_ppm:.0f} ppm, "
            f"SNR={max_snr:.1f}) vs TESS {depth_ppm:.0f} ppm: indicates diluted/stellar EB."
        )
    elif max_snr >= 4.0:
        status = "WARN"
        score = 0.7
        explanation = (
            f"Gaia DR4 epoch photometry shows coincident dip ({best_drop_ppm:.0f} ppm, "
            f"SNR={max_snr:.1f} across {best_n_in} epochs): check duotransit/period alias."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Gaia DR4 epoch photometry ({t.size} epochs) shows no anomalous deep eclipse "
            f"(max conjunction SNR={max_snr:.2f})."
        )

    return CheckResult(
        name="gaia_epoch_photometry",
        status=status,
        score=score,
        metrics={
            "n_phot_epochs": int(t.size),
            "n_in_transit_epochs": int(best_n_in),
            "max_conjunction_snr": float(max_snr),
            "mean_in_transit_drop_ppm": float(best_drop_ppm),
        },
        explanation=explanation,
    )


def _try_external_joint_orbit_backend(
    epoch_astro: GaiaEpochAstrometry,
    t0_btjd: float,
    period_init_days: float,
) -> dict[str, float] | None:
    """Optional adapter hook for `orvara` / `orbitize` / `kima` when installed."""
    for pkg in ("orvara", "orbitize", "kima"):
        try:
            __import__(pkg)
            logging.info("Optional joint-orbit package `%s` detected.", pkg)
        except ImportError:
            continue
    return None


def check_joint_match(
    epoch_astro: GaiaEpochAstrometry | None,
    t0_btjd: float,
    period_init_days: float,
    parallax_mas: float = 10.0,
    host_mass_msun: float = 1.0,
    rv_times_btjd: Sequence[float] | np.ndarray | None = None,
    rv_ms: Sequence[float] | np.ndarray | None = None,
    rv_err_ms: Sequence[float] | np.ndarray | None = None,
    t0_err_days: float = 0.05,
) -> CheckResult:
    """Joint likelihood fit combining Gaia epoch astrometry + TESS T0 + optional RVs."""
    prep = _prepare_five_param_astrometry(epoch_astro) if epoch_astro is not None else None
    has_astro = prep is not None
    has_rv = (
        rv_times_btjd is not None
        and rv_ms is not None
        and rv_err_ms is not None
        and len(rv_times_btjd) >= 3
    )

    if not has_astro and not has_rv:
        return CheckResult(
            name="gaia_joint_match",
            status="WARN",
            score=0.5,
            metrics={
                "joint_chi2_reduced": None,
                "joint_delta_bic": 0.0,
                "joint_mass_mjup": None,
                "joint_period_days": float(period_init_days),
                "backend": "scipy_joint",
            },
            explanation="Insufficient Gaia epoch astrometry or RVs for joint orbital fit.",
        )

    ext = (
        _try_external_joint_orbit_backend(epoch_astro, t0_btjd, period_init_days)
        if has_astro and epoch_astro is not None
        else None
    )
    if ext is not None:
        return CheckResult(
            name="gaia_joint_match",
            status="PASS" if ext["joint_mass_mjup"] <= 13.0 else "WARN",
            score=1.0 if ext["joint_mass_mjup"] <= 13.0 else 0.4,
            metrics={
                "joint_chi2_reduced": ext["joint_chi2_reduced"],
                "joint_delta_bic": ext["joint_delta_bic"],
                "joint_mass_mjup": ext["joint_mass_mjup"],
                "joint_period_days": ext["joint_period_days"],
                "backend": "external",
            },
            explanation="Joint orbit fit executed via external orbit backend.",
        )

    if prep is not None:
        t_a, psi, _al_pos, al_err, q5, resid5 = prep
    else:
        t_a = psi = al_err = resid5 = np.array([], dtype=float)
        q5 = np.zeros((0, 5), dtype=float)

    if has_rv:
        t_r = np.asarray(rv_times_btjd, dtype=float)
        y_r = np.asarray(rv_ms, dtype=float)
        e_r = np.asarray(rv_err_ms, dtype=float)
    else:
        t_r = y_r = e_r = np.array([], dtype=float)

    n_obs = int(t_a.size + t_r.size + 1)  # +1 for TESS T0 timing likelihood

    # Joint fit parameters: [log10_mass_mjup, period_days, e, omega_star_rad, big_omega_rad, gamma_ms]
    def _predict_t0_and_tp(p_d: float, ecc: float, w_star: float) -> float:
        # Planet inferior conjunction occurs at nu_star = pi/2 - omega_star.
        m_conj = float(true_anomaly_to_mean_anomaly(0.5 * math.pi - w_star, ecc))
        return t0_btjd - (m_conj / (2.0 * math.pi)) * p_d

    def _residuals(theta: np.ndarray) -> np.ndarray:
        log_m, p_d, ecc, w_star, big_o, gamma = theta
        mc_mj = 10.0 ** log_m
        mc_msun = mc_mj * (M_JUP_KG / M_SUN_KG)
        tp_b = _predict_t0_and_tp(p_d, ecc, w_star)

        res_parts: list[np.ndarray] = []
        if t_a.size > 0:
            p_yr = p_d / _DAYS_PER_YEAR
            m_tot = host_mass_msun + mc_msun
            a0 = parallax_mas * (mc_msun / m_tot) * ((m_tot * p_yr * p_yr) ** (1.0 / 3.0))
            al_mod = a0 * _photocentre_al_unit_a0(
                t_a,
                t_periastron_btjd=tp_b,
                period_days=p_d,
                ecc=ecc,
                inc_rad=0.5 * math.pi,
                omega_star_rad=w_star,
                big_omega_rad=big_o,
                scan_psi_rad=psi,
            )
            ws = al_mod / al_err
            ws_perp = ws - q5 @ (q5.T @ ws)
            res_parts.append(resid5 - ws_perp)
        if t_r.size > 0:
            # Host star RV: v_r(t) = gamma + K_star * (cos(nu + omega_star) + e * cos(omega_star))
            k_star = (
                _RV_K0_MS
                * mc_mj
                / math.sqrt(max(1e-6, 1.0 - ecc * ecc))
                * ((p_d / _DAYS_PER_YEAR) ** (-1.0 / 3.0))
                * (host_mass_msun ** (-2.0 / 3.0))
            )
            m_r = (2.0 * math.pi * (t_r - tp_b) / p_d) % (2.0 * math.pi)
            e_r_anom = _solve_kepler_e(m_r, ecc)
            nu_r = 2.0 * np.arctan2(
                math.sqrt(1.0 + ecc) * np.sin(0.5 * e_r_anom),
                math.sqrt(max(0.0, 1.0 - ecc)) * np.cos(0.5 * e_r_anom),
            )
            rv_mod = gamma + k_star * (np.cos(nu_r + w_star) + ecc * math.cos(w_star))
            res_parts.append((y_r - rv_mod) / e_r)
        # T0 timing residual (near-zero when tp_b derived from t0_btjd; anchors phase).
        res_parts.append(np.array([0.0 / max(t0_err_days, 1e-4)], dtype=float))
        return np.concatenate(res_parts)

    gamma0 = float(np.median(y_r)) if t_r.size > 0 else 0.0
    lb = np.array([-1.0, max(10.0, 0.25 * period_init_days), 0.0, 0.0, 0.0, gamma0 - 50000.0])
    ub = np.array([2.5, 4.0 * period_init_days, 0.90, 2.0 * math.pi, 2.0 * math.pi, gamma0 + 50000.0])

    best = None
    for w_seed in (0.5, 2.5, 4.5):
        x0 = np.clip(
            np.array([0.5, period_init_days, 0.1, w_seed, 1.0, gamma0], dtype=float),
            lb + 1e-4,
            ub - 1e-4,
        )
        cand = optimize.least_squares(_residuals, x0=x0, bounds=(lb, ub), method="trf")
        if best is None or cand.cost < best.cost:
            best = cand
    assert best is not None

    chi2_joint = float(np.sum(best.fun**2))
    # Null model: 5-parameter astrometry only (`resid5`) + constant RV (weighted mean)
    chi2_null = 0.0
    if t_a.size > 0:
        chi2_null += float(np.sum(resid5**2))
    if t_r.size > 0:
        w_r = 1.0 / (e_r**2)
        g_null = float(np.sum(w_r * y_r) / np.sum(w_r))
        chi2_null += float(np.sum(((y_r - g_null) / e_r) ** 2))

    n_astro_dof_used = q5.shape[1] if t_a.size > 0 else 0
    n_fit_params = 5 if t_r.size == 0 else 6
    dof = max(n_obs - n_astro_dof_used - n_fit_params, 1)
    chi2_red = chi2_joint / dof
    bic_null = chi2_null + (1.0 if t_r.size > 0 else 0.0) * math.log(max(n_obs, 2))
    bic_joint = chi2_joint + n_fit_params * math.log(max(n_obs, 2))
    delta_bic = float(bic_null - bic_joint)

    mass_hat = float(10.0 ** best.x[0])
    period_hat = float(best.x[1])

    if mass_hat > 80.0 and delta_bic > 10.0:
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"Joint Gaia+TESS(+RV) fit strongly prefers stellar companion "
            f"(M={mass_hat:.1f} M_J > 80 M_J, P={period_hat:.1f} d, delta_BIC={delta_bic:.1f})."
        )
    elif mass_hat > 13.0 and delta_bic > 10.0:
        status = "WARN"
        score = 0.4
        explanation = (
            f"Joint Gaia+TESS(+RV) fit indicates brown-dwarf mass companion "
            f"(M={mass_hat:.1f} M_J, P={period_hat:.1f} d, delta_BIC={delta_bic:.1f})."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Joint Gaia+TESS(+RV) fit consistent with planetary mass "
            f"(M={mass_hat:.2f} M_J, P={period_hat:.1f} d, chi2_red={chi2_red:.2f}, delta_BIC={delta_bic:.1f})."
        )

    return CheckResult(
        name="gaia_joint_match",
        status=status,
        score=score,
        metrics={
            "joint_chi2_reduced": float(chi2_red),
            "joint_delta_bic": delta_bic,
            "joint_mass_mjup": mass_hat,
            "joint_period_days": period_hat,
            "backend": "scipy_joint",
        },
        explanation=explanation,
    )
