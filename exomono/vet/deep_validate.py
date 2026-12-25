"""Publication-grade periodic candidate validation: MCMC transit fit, Gaia DR4 epoch phot, & FPP.

Provides:
1. Dilution-aware, cadence-supersampled Mandel & Agol (2002) MCMC transit fitting
   via `emcee` (with a built-in Goodman & Weare 2010 affine-invariant stretch-move
   fallback when `emcee` is unavailable in minimal test sandboxes).
2. Schema-safe Gaia DR4 host binarity & DataLink `EPOCH_PHOTOMETRY` phase-fold
   validation at 0.1" Gaia angular resolution + joint Gaia+TESS ephemeris refinement.
3. Full 13-scenario TRICERATOPS-framework Bayesian FPP/NFPP calculation against
   all Gaia DR4 neighbors within 60".
4. Strict Go / No-Go disclosure verdict (`PASS_FOR_RNAAS`,
   `CTOI_ONLY_NEEDS_FOLLOWUP`, or `REJECT_FALSE_POSITIVE`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from pydantic import BaseModel, Field

from exomono.constants import G_SI, HOURS_PER_DAY, R_JUP_M, R_SUN_M, SECONDS_PER_DAY
from exomono.vet import fpp as fpp_mod
from exomono.vet import physics, pixel_vet
from exomono.vet.schema import CheckStatus

GAIA_TO_BTJD_OFFSET = 1802.5  # (JD - 2455197.5) - (JD - 2457000.0)


class McmcTransitFitResult(BaseModel):
    """Posterior summary for a periodic dilution-aware Mandel-Agol MCMC fit."""

    sampler_backend: str
    n_walkers: int
    n_steps: int
    burn_in: int
    acceptance_fraction: float
    period_days: float
    t0_p50_btjd: float
    t0_err_days: float
    k_p50: float
    k_err_minus: float
    k_err_plus: float
    rp_rjup_p16: float
    rp_rjup_p50: float
    rp_rjup_p84: float
    b_p16: float
    b_p50: float
    b_p84: float
    a_over_rs_p50: float
    a_over_rs_err: float
    rho_star_fit_cgs: float
    rho_star_obs_cgs: float | None = None
    rho_ratio_fit_to_obs: float | None = None
    u1_p50: float
    u2_p50: float
    jitter_ppm_p50: float
    t14_hours_p50: float
    reduced_chi2: float
    contratio_used: float


class GaiaEpochValidationResult(BaseModel):
    """Gaia DR4 source binarity & 0.1\"-resolution G-band epoch photometry check."""

    source_id: int
    ruwe: float | None = None
    ipd_frac_multi_peak: float | None = None
    radial_velocity_kms: float | None = None
    radial_velocity_error_kms: float | None = None
    rv_nb_transits: int | None = None
    non_single_star: int | None = None
    has_nss_two_body_orbit: bool = False
    has_nss_acceleration: bool = False
    nss_summary: dict[str, Any] = Field(default_factory=dict)
    n_epoch_phot_points: int = 0
    n_epoch_phot_in_transit: int = 0
    gaia_g_depth_ppm: float | None = None
    gaia_g_depth_err_ppm: float | None = None
    gaia_g_transit_snr: float | None = None
    joint_period_days: float | None = None
    joint_period_err_days: float | None = None
    n_cycles_gaia_to_tess: int | None = None


class DeepValidationReport(BaseModel):
    """Complete Go / No-Go publication validation report for a periodic candidate."""

    tic_id: int
    gaia_source_id: int
    ra_deg: float
    dec_deg: float
    tmag: float | None = None
    gmag: float | None = None
    r_star_rsun: float
    m_star_msun: float
    teff_k: float | None = None
    logg: float | None = None
    contratio: float
    pipeline_depths_ppm: dict[str, float] = Field(default_factory=dict)
    mcmc_fit: McmcTransitFitResult
    gaia_epoch: GaiaEpochValidationResult
    fpp: float
    nfpp: float
    scenario_probs: dict[str, float] = Field(default_factory=dict)
    n_blend_neighbors: int = 0
    strongest_neighbor_summary: str | None = None
    secondary_snr: float = 0.0
    odd_even_sigma: float = 0.0
    dia_offset_arcsec: float | None = None
    disclosure_verdict: str
    verdict_reasons: list[str] = Field(default_factory=list)
    figure_path: str | None = None


def kipping_q_to_u(q1: float, q2: float) -> tuple[float, float]:
    """Convert Kipping (2013) triangular sampling parameters (q1, q2) in [0,1] to (u1, u2)."""
    sq1 = math.sqrt(max(0.0, min(1.0, q1)))
    u1 = 2.0 * sq1 * q2
    u2 = sq1 * (1.0 - 2.0 * q2)
    return u1, u2


def periodic_transit_model_flux(
    time_btjd: np.ndarray,
    t0_btjd: float,
    period_days: float,
    k: float,
    b: float,
    a_over_rs: float,
    u1: float,
    u2: float,
    contratio: float = 0.0,
    exp_time_days: float = 200.0 / SECONDS_PER_DAY,
    n_supersample: int = 5,
) -> np.ndarray:
    """Evaluate cadence-supersampled, dilution-aware Mandel-Agol flux for a periodic orbit."""
    t_arr = np.asarray(time_btjd, dtype=float)
    if a_over_rs <= 1.0 or b >= a_over_rs or k <= 0.0:
        return np.ones_like(t_arr)
    cos_i = b / a_over_rs

    if n_supersample > 1 and exp_time_days > 0.0:
        offsets = np.linspace(-0.5 * exp_time_days, 0.5 * exp_time_days, n_supersample)
        t_eval = t_arr[:, None] + offsets[None, :]
        flat_t = t_eval.ravel()
    else:
        flat_t = t_arr

    phase = (flat_t - t0_btjd) / period_days
    phase = phase - np.round(phase)
    phi = 2.0 * math.pi * phase
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    z = a_over_rs * np.sqrt(sin_phi * sin_phi + (cos_i * cos_phi) ** 2)

    flux_true = np.ones_like(flat_t)
    in_tr = (cos_phi > 0.0) & (z < (1.0 + k))
    if np.any(in_tr):
        flux_true[in_tr] = physics.mandel_agol_quad_flux(z[in_tr], k=k, u1=u1, u2=u2)

    if n_supersample > 1 and exp_time_days > 0.0:
        flux_true = np.mean(flux_true.reshape(t_arr.size, n_supersample), axis=1)

    c = max(0.0, float(contratio))
    return (flux_true + c) / (1.0 + c)


def _stellar_density_from_a_over_rs(a_over_rs: float, period_days: float) -> float:
    """Kepler's 3rd law stellar mean density in g/cm^3 from (a/R*, P)."""
    p_sec = period_days * SECONDS_PER_DAY
    rho_si = (3.0 * math.pi / (G_SI * p_sec * p_sec)) * (a_over_rs**3)
    return rho_si * 1e-3  # kg/m^3 -> g/cm^3


def _run_stretch_move_fallback(
    log_prob_fn: Callable[[np.ndarray], float],
    p0: np.ndarray,
    n_steps: int,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy Goodman & Weare (2010) affine-invariant ensemble sampler fallback."""
    rng = np.random.default_rng(seed)
    n_walkers, n_dim = p0.shape
    chain = np.empty((n_steps, n_walkers, n_dim), dtype=float)
    pos = np.array(p0, dtype=float)
    lp = np.array([log_prob_fn(pos[i]) for i in range(n_walkers)], dtype=float)
    half = n_walkers // 2
    n_acc = 0
    a_scale = 2.0

    for step in range(n_steps):
        for s_idx, c_idx in ((slice(0, half), slice(half, n_walkers)), (slice(half, n_walkers), slice(0, half))):
            comp = pos[c_idx]
            n_comp = comp.shape[0]
            for i in range(s_idx.start, s_idx.stop):
                j = int(rng.integers(0, n_comp))
                z = ((a_scale - 1.0) * rng.random() + 1.0) ** 2 / a_scale
                prop = comp[j] + z * (pos[i] - comp[j])
                prop_lp = log_prob_fn(prop)
                if np.isfinite(prop_lp):
                    log_acc = (n_dim - 1) * math.log(z) + (prop_lp - lp[i])
                    if math.log(rng.random()) < log_acc:
                        pos[i] = prop
                        lp[i] = prop_lp
                        n_acc += 1
        chain[step] = pos
    acc_frac = n_acc / max(n_steps * n_walkers, 1)
    return chain, float(acc_frac)


def fit_periodic_transit_mcmc(
    time_btjd: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    period_days: float,
    t0_init_btjd: float,
    duration_hours_init: float,
    r_star_rsun: float,
    m_star_msun: float,
    contratio: float = 0.0,
    exp_time_days: float = 200.0 / SECONDS_PER_DAY,
    n_walkers: int = 24,
    n_steps: int = 600,
    burn_in: int = 200,
    seed: int = 42,
) -> tuple[McmcTransitFitResult, np.ndarray]:
    """Run an MCMC Mandel-Agol fit around transit windows and return summary + flat chain."""
    t_all = np.asarray(time_btjd, dtype=float)
    f_all = np.asarray(flux, dtype=float)
    phase = (t_all - t0_init_btjd) / period_days
    phase = phase - np.round(phase)
    # Restrict to +/- 2.5 * duration around transits for fast, focused MCMC likelihood
    half_win_ph = max(2.5 * (duration_hours_init / HOURS_PER_DAY) / period_days, 0.025)
    mask = np.isfinite(t_all) & np.isfinite(f_all) & (np.abs(phase) <= half_win_ph)
    t_fit = t_all[mask]
    f_fit = f_all[mask]

    if flux_err is not None:
        e_fit = np.asarray(flux_err, dtype=float)[mask]
        med_err = float(np.nanmedian(e_fit[np.isfinite(e_fit) & (e_fit > 0)])) if np.any(e_fit > 0) else 1e-3
        e_fit = np.where(np.isfinite(e_fit) & (e_fit > 0), e_fit, med_err)
    else:
        oot = np.abs(phase[mask]) >= max(0.8 * (duration_hours_init / HOURS_PER_DAY) / period_days, 0.01)
        sig = 1.4826 * float(np.nanmedian(np.abs(f_fit[oot] - np.nanmedian(f_fit[oot])))) if oot.sum() >= 10 else 1e-3
        e_fit = np.full_like(f_fit, max(sig, 1e-4))

    # Observed stellar density & rough uncertainty (~25% typical TIC v8.2)
    rho_sun_cgs = 1.408
    rho_obs = rho_sun_cgs * m_star_msun / (r_star_rsun**3)
    rho_err = max(0.25 * rho_obs, 0.05)

    # Initial guesses
    a_rs_init = 4.208 * (m_star_msun ** (1.0 / 3.0) / r_star_rsun) * (period_days ** (2.0 / 3.0))
    in_m = np.abs(phase[mask]) <= 0.4 * (duration_hours_init / HOURS_PER_DAY) / period_days
    dep_init = max(1.0 - float(np.nanmedian(f_fit[in_m])), 2e-4) if in_m.sum() >= 3 else 0.005
    k_init = min(0.35, max(0.02, math.sqrt(dep_init * (1.0 + max(0.0, contratio)))))

    # Parameter vector: [dt0_days, k, b, log_a_over_rs, q1, q2, log_jit]
    # dt0_days is offset from t0_init_btjd for numerical stability
    theta0 = np.array([0.0, k_init, 0.35, math.log(max(a_rs_init, 2.0)), 0.35, 0.35, math.log(2e-4)], dtype=float)
    n_dim = theta0.size
    max_dt0 = max(0.5 * (duration_hours_init / HOURS_PER_DAY), 0.05)

    def log_prob(theta: np.ndarray) -> float:
        dt0, k, b, log_ars, q1, q2, log_jit = theta
        if abs(dt0) > max_dt0:
            return -np.inf
        if not (0.005 < k < 0.45):
            return -np.inf
        if not (0.0 <= b < 1.0 + k):
            return -np.inf
        if not (math.log(1.5) < log_ars < math.log(100.0)):
            return -np.inf
        if not (0.0 < q1 < 1.0 and 0.0 < q2 < 1.0):
            return -np.inf
        if not (-14.0 < log_jit < -3.0):
            return -np.inf

        a_rs = math.exp(log_ars)
        if b >= a_rs:
            return -np.inf
        rho_fit = _stellar_density_from_a_over_rs(a_rs, period_days)
        lp = -0.5 * ((rho_fit - rho_obs) / rho_err) ** 2

        u1, u2 = kipping_q_to_u(q1, q2)
        model = periodic_transit_model_flux(
            t_fit,
            t0_btjd=t0_init_btjd + dt0,
            period_days=period_days,
            k=k,
            b=b,
            a_over_rs=a_rs,
            u1=u1,
            u2=u2,
            contratio=contratio,
            exp_time_days=exp_time_days,
            n_supersample=5,
        )
        jit = math.exp(log_jit)
        var = e_fit * e_fit + jit * jit
        resid = f_fit - model
        lp += -0.5 * float(np.sum(resid * resid / var + np.log(2.0 * math.pi * var)))
        return lp

    rng = np.random.default_rng(seed)
    scales = np.array([1e-3, 5e-3, 0.05, 0.03, 0.05, 0.05, 0.2], dtype=float)
    p0 = np.zeros((n_walkers, n_dim), dtype=float)
    for w in range(n_walkers):
        for _ in range(50):
            cand = theta0 + rng.normal(0.0, scales)
            cand[2] = abs(cand[2])
            cand[4] = np.clip(cand[4], 0.05, 0.95)
            cand[5] = np.clip(cand[5], 0.05, 0.95)
            if np.isfinite(log_prob(cand)):
                p0[w] = cand
                break
        else:
            p0[w] = theta0

    try:
        import emcee  # type: ignore[import-not-found]

        sampler = emcee.EnsembleSampler(n_walkers, n_dim, log_prob)
        sampler.run_mcmc(p0, n_steps, progress=False)
        chain = sampler.get_chain()  # (n_steps, n_walkers, n_dim)
        acc_frac = float(np.mean(sampler.acceptance_fraction))
        backend = f"emcee-{getattr(emcee, '__version__', 'unknown')}"
    except ImportError:
        chain, acc_frac = _run_stretch_move_fallback(log_prob, p0, n_steps=n_steps, seed=seed)
        backend = "numpy-stretch-move"

    flat = chain[burn_in:].reshape(-1, n_dim)
    dt0_p16, dt0_p50, dt0_p84 = np.percentile(flat[:, 0], [16, 50, 84])
    k_p16, k_p50, k_p84 = np.percentile(flat[:, 1], [16, 50, 84])
    b_p16, b_p50, b_p84 = np.percentile(flat[:, 2], [16, 50, 84])
    ars_samples = np.exp(flat[:, 3])
    ars_p16, ars_p50, ars_p84 = np.percentile(ars_samples, [16, 50, 84])
    q1_p50 = float(np.median(flat[:, 4]))
    q2_p50 = float(np.median(flat[:, 5]))
    jit_p50 = float(np.median(np.exp(flat[:, 6])))
    u1_p50, u2_p50 = kipping_q_to_u(q1_p50, q2_p50)

    rjup_per_rsun = R_SUN_M / R_JUP_M
    rp_samples = flat[:, 1] * r_star_rsun * rjup_per_rsun
    rp_p16, rp_p50, rp_p84 = np.percentile(rp_samples, [16, 50, 84])

    rho_fit_p50 = _stellar_density_from_a_over_rs(float(ars_p50), period_days)
    # Duration T14 at median parameters (Winn 2010 eq. 14)
    arg = math.sqrt(max(0.0, (1.0 + float(k_p50)) ** 2 - float(b_p50) ** 2)) / (
        float(ars_p50) * math.sqrt(max(1e-8, 1.0 - (float(b_p50) / float(ars_p50)) ** 2))
    )
    t14_h = (period_days * HOURS_PER_DAY / math.pi) * math.asin(min(1.0, arg))

    best_model = periodic_transit_model_flux(
        t_fit,
        t0_btjd=t0_init_btjd + float(dt0_p50),
        period_days=period_days,
        k=float(k_p50),
        b=float(b_p50),
        a_over_rs=float(ars_p50),
        u1=u1_p50,
        u2=u2_p50,
        contratio=contratio,
        exp_time_days=exp_time_days,
        n_supersample=5,
    )
    chi2 = float(np.sum(((f_fit - best_model) / np.sqrt(e_fit * e_fit + jit_p50 * jit_p50)) ** 2))
    dof = max(len(f_fit) - n_dim, 1)

    res = McmcTransitFitResult(
        sampler_backend=backend,
        n_walkers=n_walkers,
        n_steps=n_steps,
        burn_in=burn_in,
        acceptance_fraction=acc_frac,
        period_days=period_days,
        t0_p50_btjd=t0_init_btjd + float(dt0_p50),
        t0_err_days=0.5 * float(dt0_p84 - dt0_p16),
        k_p50=float(k_p50),
        k_err_minus=float(k_p50 - k_p16),
        k_err_plus=float(k_p84 - k_p50),
        rp_rjup_p16=float(rp_p16),
        rp_rjup_p50=float(rp_p50),
        rp_rjup_p84=float(rp_p84),
        b_p16=float(b_p16),
        b_p50=float(b_p50),
        b_p84=float(b_p84),
        a_over_rs_p50=float(ars_p50),
        a_over_rs_err=0.5 * float(ars_p84 - ars_p16),
        rho_star_fit_cgs=rho_fit_p50,
        rho_star_obs_cgs=rho_obs,
        rho_ratio_fit_to_obs=rho_fit_p50 / rho_obs if rho_obs > 0 else None,
        u1_p50=u1_p50,
        u2_p50=u2_p50,
        jitter_ppm_p50=jit_p50 * 1e6,
        t14_hours_p50=t14_h,
        reduced_chi2=chi2 / dof,
        contratio_used=contratio,
    )
    return res, flat


def compute_joint_ephemeris(
    gaia_tref_tcb: float,
    tess_t0_btjd: float,
    tess_t0_err_days: float,
    gaia_period_days: float,
    gaia_tref_err_days: float = 0.01,
) -> tuple[float, float, int]:
    """Refine linear orbital period across the ~10-year Gaia DR4 -> TESS baseline."""
    gaia_t0_btjd = gaia_tref_tcb - GAIA_TO_BTJD_OFFSET
    n_cycles = int(round((tess_t0_btjd - gaia_t0_btjd) / gaia_period_days))
    if n_cycles == 0:
        return gaia_period_days, gaia_tref_err_days, 0
    p_joint = (tess_t0_btjd - gaia_t0_btjd) / n_cycles
    p_err = math.hypot(tess_t0_err_days, gaia_tref_err_days) / abs(n_cycles)
    return p_joint, p_err, n_cycles


def phase_fold_gaia_epoch_photometry(
    g_time_tcb: Sequence[float],
    g_flux_or_mag: Sequence[float],
    period_days: float,
    t0_btjd: float,
    duration_hours: float,
    is_mag: bool = True,
) -> tuple[int, int, float | None, float | None, float | None]:
    """Phase-fold Gaia DR4 G-band epoch photometry at (P, T0) and measure depth & SNR."""
    t_arr = np.asarray(g_time_tcb, dtype=float)
    y_arr = np.asarray(g_flux_or_mag, dtype=float)
    good = np.isfinite(t_arr) & np.isfinite(y_arr)
    t_arr, y_arr = t_arr[good], y_arr[good]
    n_tot = int(t_arr.size)
    if n_tot < 10:
        return n_tot, 0, None, None, None

    t_btjd = t_arr - GAIA_TO_BTJD_OFFSET
    phase = (t_btjd - t0_btjd) / period_days
    phase = phase - np.round(phase)
    half_dur_ph = max(0.5 * (duration_hours / HOURS_PER_DAY) / period_days, 0.002)

    in_m = np.abs(phase) <= 0.7 * half_dur_ph
    oot_m = np.abs(phase) >= 1.5 * half_dur_ph
    n_in = int(in_m.sum())
    if n_in < 2 or int(oot_m.sum()) < 5:
        return n_tot, n_in, None, None, None

    if is_mag:
        # Convert delta_mag to fractional flux drop: 1 - 10^(-0.4 * dmag)
        oot_med = float(np.nanmedian(y_arr[oot_m]))
        in_med = float(np.nanmedian(y_arr[in_m]))
        dmag = in_med - oot_med  # positive means fainter = dip
        dep = 1.0 - 10.0 ** (-0.4 * dmag)
        sig_mag = 1.4826 * float(np.nanmedian(np.abs(y_arr[oot_m] - oot_med)))
        sig_flux = sig_mag * (0.4 * math.log(10.0))
    else:
        oot_med = float(np.nanmedian(y_arr[oot_m]))
        if oot_med <= 0:
            return n_tot, n_in, None, None, None
        dep = (oot_med - float(np.nanmedian(y_arr[in_m]))) / oot_med
        sig_flux = 1.4826 * float(np.nanmedian(np.abs(y_arr[oot_m] - oot_med))) / oot_med

    err_dep = sig_flux / math.sqrt(n_in) if sig_flux > 0 else 1e-4
    snr = dep / err_dep if err_dep > 0 else 0.0
    return n_tot, n_in, dep * 1e6, err_dep * 1e6, snr


def evaluate_disclosure_verdict(
    mcmc: McmcTransitFitResult,
    gaia_epoch: GaiaEpochValidationResult,
    fpp_val: float,
    nfpp_val: float,
    secondary_snr: float,
    odd_even_sigma: float,
    dia_offset_arcsec: float | None,
) -> tuple[str, list[str]]:
    """Apply strict, transparent Go / No-Go thresholds for RNAAS / CTOI disclosure."""
    reasons: list[str] = []
    hard_fail = False
    cautions: list[str] = []

    if gaia_epoch.has_nss_two_body_orbit:
        hard_fail = True
        reasons.append(f"FAIL: Gaia DR4 nss_two_body_orbit binary present ({gaia_epoch.nss_summary}).")
    if secondary_snr >= 4.0:
        hard_fail = True
        reasons.append(f"FAIL: Significant secondary eclipse detected ({secondary_snr:.1f} sigma >= 4.0).")
    if odd_even_sigma >= 4.0:
        hard_fail = True
        reasons.append(f"FAIL: Significant odd-even depth tension ({odd_even_sigma:.1f} sigma >= 4.0).")
    if mcmc.rp_rjup_p50 > 2.0:
        hard_fail = True
        reasons.append(f"FAIL: Dilution-corrected radius Rp={mcmc.rp_rjup_p50:.2f} R_J > 2.0 R_J (stellar companion).")
    if fpp_val >= 0.50:
        hard_fail = True
        reasons.append(f"FAIL: High False Positive Probability (FPP={fpp_val:.3f} >= 0.50).")
    if nfpp_val >= 0.05:
        hard_fail = True
        reasons.append(f"FAIL: High Nearby False Positive Probability (NFPP={nfpp_val:.4f} >= 0.05).")

    if hard_fail:
        return "REJECT_FALSE_POSITIVE", reasons

    # Strict RNAAS statistical-validation bar
    if fpp_val >= 0.015:
        cautions.append(f"FPP={fpp_val:.4f} >= 0.015 statistical validation threshold.")
    if nfpp_val >= 0.001:
        cautions.append(f"NFPP={nfpp_val:.4f} >= 0.001 nearby blend threshold.")
    if mcmc.rp_rjup_p50 > 1.80:
        cautions.append(f"Inflated/borderline radius Rp={mcmc.rp_rjup_p50:.2f} R_J (> 1.80 R_J; RV mass required).")
    if mcmc.b_p50 > 0.85:
        cautions.append(f"Grazing impact parameter b={mcmc.b_p50:.2f} > 0.85.")
    if gaia_epoch.ruwe is not None and gaia_epoch.ruwe >= 1.4:
        cautions.append(f"Elevated Gaia RUWE={gaia_epoch.ruwe:.2f} >= 1.4.")
    if mcmc.contratio_used > 0.5:
        cautions.append(f"Crowded TESS aperture (contratio={mcmc.contratio_used:.2f} > 0.5; high-res imaging advised).")
    if dia_offset_arcsec is not None and dia_offset_arcsec > 10.5:
        cautions.append(f"TESScut DIA offset={dia_offset_arcsec:.1f}\" > 0.5 px.")

    if not cautions:
        reasons.append(
            f"PASS: Clean on-target transit (Rp={mcmc.rp_rjup_p50:.2f} R_J, b={mcmc.b_p50:.2f}, "
            f"FPP={fpp_val:.4f}, NFPP={nfpp_val:.5f}, NSS-clean)."
        )
        return "PASS_FOR_RNAAS", reasons

    return "CTOI_ONLY_NEEDS_FOLLOWUP", cautions


def compute_periodic_fpp(
    period_days: float,
    observed_depth_ppm: float,
    duration_hours: float,
    impact_parameter_b: float,
    rho_star_cgs: float,
    host_radius_rsun: float,
    target_tmag: float,
    blend_assessments: Sequence[pixel_vet.BlendNeighborAssessment],
    contratio: float,
    secondary_snr: float,
    centroid_offset_sigma: float | None,
    rp_rjup: float,
) -> tuple[float, float, dict[str, float]]:
    """Compute 13-scenario TRICERATOPS-framework FPP and NFPP at a known periodic period."""
    probs = fpp_mod._scenario_probs_for_period(  # pylint: disable=protected-access
        period_days=period_days,
        observed_depth_ppm=observed_depth_ppm,
        duration_hours=duration_hours,
        impact_parameter_b=impact_parameter_b,
        rho_star_cgs=rho_star_cgs,
        host_radius_rsun=host_radius_rsun,
        target_tmag=target_tmag,
        blend_assessments=blend_assessments,
        dilution_factor=1.0 + max(0.0, contratio),
        secondary_snr=secondary_snr,
        secondary_status="FAIL" if secondary_snr >= 4.0 else "PASS",
        v_shaped=impact_parameter_b > 0.85,
        has_high_res_imaging=False,
        contrast_curve_sep_arcsec=None,
        contrast_curve_dmag=None,
        centroid_offset_sigma=centroid_offset_sigma,
        rp_rjup=rp_rjup,
    )
    tp_prob = probs.get("TP", 0.0) + probs.get("PTP", 0.0) + probs.get("DTP", 0.0)
    fpp_val = max(0.0, min(1.0, 1.0 - tp_prob))
    nfpp_val = max(0.0, min(1.0, probs.get("NTP", 0.0) + probs.get("NEB", 0.0)))
    return fpp_val, nfpp_val, probs
