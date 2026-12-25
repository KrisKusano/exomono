"""Publication-grade periodic candidate validation: MCMC transit fit, Gaia DR4 epoch phot, & FPP.

Provides:
1. Dilution-aware, midpoint cadence-supersampled Mandel & Agol (2002) MCMC
   transit fitting via `emcee` (with a built-in Goodman & Weare 2010
   affine-invariant stretch-move fallback when `emcee` is unavailable in minimal
   test sandboxes), including an OOT baseline parameter `f0`, exact log-Jacobian
   for the Gaussian stellar-density prior, stellar R*/M* uncertainty propagation,
   per-sample derived posteriors, and split-chain R-hat / ESS convergence diagnostics.
2. Schema-safe Gaia DR4 host binarity & DataLink `EPOCH_PHOTOMETRY` phase-fold
   validation (note: Gaia resolves astrometric pairs to ~0.1"-0.4", while the
   G-band photometric window for G < 13 is ~0.7" x 2.1", ruling out > 2"
   TESS-aperture BEBs) + TCB->TDB joint Gaia+TESS ephemeris refinement with
   cycle-count aliasing detection.
3. 13-scenario TRICERATOPS-framework indicative Bayesian FPP/NFPP calculation
   against Gaia DR4 neighbors.
4. Strict Go / No-Go disclosure verdict (`PASS_FOR_RNAAS_VALIDATED`,
   `CTOI_ONLY_NEEDS_FOLLOWUP`, or `REJECT_FALSE_POSITIVE`) aligned with
   `exomono.vet.fpp`'s giant-planet/brown-dwarf degeneracy policy.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from pydantic import BaseModel, Field

from exomono.constants import G_SI, HOURS_PER_DAY, R_JUP_M, R_SUN_M, SECONDS_PER_DAY
from exomono.vet import fpp as fpp_mod
from exomono.vet import physics, pixel_vet

# Approximate TCB -> TDB offset (~19-22 s ~ 0.00023 d) combined with
# (2457000.0 - 2455197.5 = 1802.5 d); astropy.time is used when available.
GAIA_TO_BTJD_APPROX_OFFSET = 1802.5 + 0.00023


def gaia_tcb_to_btjd(gaia_tcb_days: float) -> float:
    """Convert Gaia DR4 TCB days (JD - 2455197.5) to TESS BTJD (TDB - 2457000.0)."""
    try:
        from astropy.time import Time  # pylint: disable=import-outside-toplevel

        return float(Time(2455197.5 + float(gaia_tcb_days), format="jd", scale="tcb").tdb.jd - 2457000.0)
    except Exception:  # pylint: disable=broad-except
        return float(gaia_tcb_days) - GAIA_TO_BTJD_APPROX_OFFSET


class McmcTransitFitResult(BaseModel):
    """Posterior summary for a periodic dilution-aware Mandel-Agol MCMC fit."""

    sampler_backend: str
    n_walkers: int
    n_steps: int
    burn_in: int
    acceptance_fraction: float
    max_rhat: float | None = None
    min_ess: float | None = None
    period_days: float
    period_err_days: float | None = None
    period_fitted: bool = False
    t0_p50_btjd: float
    t0_err_days: float
    f0_p50: float = 1.0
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
    """Gaia DR4 source binarity & G-band (~0.7\" x 2.1\" window) epoch photometry check."""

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
    ephemeris_cycle_ambiguous: bool = False


class DeepValidationReport(BaseModel):
    """Complete Go / No-Go publication validation report for a periodic candidate."""

    tic_id: int
    gaia_source_id: int
    ra_deg: float
    dec_deg: float
    tmag: float | None = None
    gmag: float | None = None
    r_star_rsun: float
    r_star_err_rsun: float | None = None
    m_star_msun: float
    m_star_err_msun: float | None = None
    teff_k: float | None = None
    logg: float | None = None
    tic_contratio: float
    effective_contratio: float
    primary_pipeline: str
    pipeline_depths_ppm: dict[str, float] = Field(default_factory=dict)
    mcmc_fit: McmcTransitFitResult
    gaia_epoch: GaiaEpochValidationResult
    fpp_method: str = "FPP_INDICATIVE_HEURISTIC"
    fpp: float
    nfpp: float
    scenario_probs: dict[str, float] = Field(default_factory=dict)
    n_blend_neighbors: int = 0
    strongest_neighbor_summary: str | None = None
    secondary_snr: float = 0.0
    odd_even_sigma: float = 0.0
    dia_offset_arcsec: float | None = None
    dia_offset_sigma: float | None = None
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
    f0: float = 1.0,
    exp_time_days: float = 200.0 / SECONDS_PER_DAY,
    n_supersample: int = 5,
) -> np.ndarray:
    """Evaluate midpoint cadence-supersampled, dilution-aware Mandel-Agol flux."""
    t_arr = np.asarray(time_btjd, dtype=float)
    if a_over_rs <= 1.0 or b >= a_over_rs or k <= 0.0:
        return np.full_like(t_arr, f0)
    cos_i = b / a_over_rs

    if n_supersample > 1 and exp_time_days > 0.0:
        # Kipping (2010) Eq. 38 midpoint quadrature
        offsets = ((np.arange(n_supersample) + 0.5) / n_supersample - 0.5) * exp_time_days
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
    return f0 * (flux_true + c) / (1.0 + c)


def _stellar_density_from_a_over_rs(a_over_rs: np.ndarray | float, period_days: np.ndarray | float) -> np.ndarray | float:
    """Kepler's 3rd law stellar mean density in g/cm^3 from (a/R*, P)."""
    p_sec = period_days * SECONDS_PER_DAY
    rho_si = (3.0 * math.pi / (G_SI * p_sec * p_sec)) * (a_over_rs**3)
    return rho_si * 1e-3  # kg/m^3 -> g/cm^3


def compute_split_rhat_and_ess(chain: np.ndarray) -> tuple[float, float]:
    """Compute split-chain Gelman-Rubin max R-hat and min ESS for shape (steps, walkers, ndim)."""
    n_steps, n_walkers, n_dim = chain.shape
    half = n_steps // 2
    if half < 4 or n_walkers < 2:
        return float("nan"), 0.0
    # Split each walker into first half and second half -> 2*n_walkers chains of length `half`
    c1 = chain[:half]
    c2 = chain[half : 2 * half]
    split = np.concatenate([c1, c2], axis=1)  # (half, 2*n_walkers, n_dim)
    m = split.shape[1]
    n = split.shape[0]

    chain_means = np.mean(split, axis=0)  # (m, n_dim)
    chain_vars = np.var(split, axis=0, ddof=1)  # (m, n_dim)
    w_var = np.mean(chain_vars, axis=0)
    b_var = n * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((n - 1.0) / n) * w_var + (1.0 / n) * b_var
    rhat = np.sqrt(np.where(w_var > 0, var_hat / w_var, 1.0))

    # Lag-1 autocorrelation ESS estimate per parameter across split chains
    ess_list = []
    for d in range(n_dim):
        x = split[:, :, d] - chain_means[None, :, d]
        v = np.mean(x * x)
        if v <= 0:
            ess_list.append(float(m * n))
            continue
        rho1 = float(np.mean(x[:-1] * x[1:]) / v)
        rho1 = max(-0.99, min(0.99, rho1))
        tau = max(1.0, (1.0 + rho1) / max(1.0 - rho1, 1e-3))
        ess_list.append(float(m * n) / tau)

    return float(np.nanmax(rhat)), float(np.nanmin(ess_list))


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
    r_star_err_rsun: float | None = None,
    m_star_err_msun: float | None = None,
    period_prior_err_days: float | None = None,
    fit_period: bool | None = None,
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
    half_win_ph = max(2.5 * (duration_hours_init / HOURS_PER_DAY) / period_days, 0.025)
    mask = np.isfinite(t_all) & np.isfinite(f_all) & (np.abs(phase) <= half_win_ph)
    t_fit = t_all[mask]
    f_fit = f_all[mask]
    baseline_days = float(np.max(t_fit) - np.min(t_fit)) if t_fit.size >= 2 else 0.0

    # Auto-enable free period fitting when TESS data span > 60 days (multi-sector)
    do_fit_period = (baseline_days > 60.0) if fit_period is None else bool(fit_period)
    p_prior_sig = (
        float(period_prior_err_days)
        if (period_prior_err_days is not None and period_prior_err_days > 0)
        else max(1e-3 * period_days, 1e-4)
    )

    if flux_err is not None:
        e_fit = np.asarray(flux_err, dtype=float)[mask]
        med_err = float(np.nanmedian(e_fit[np.isfinite(e_fit) & (e_fit > 0)])) if np.any(e_fit > 0) else 1e-3
        e_fit = np.where(np.isfinite(e_fit) & (e_fit > 0), e_fit, med_err)
    else:
        oot = np.abs(phase[mask]) >= max(0.8 * (duration_hours_init / HOURS_PER_DAY) / period_days, 0.01)
        sig = 1.4826 * float(np.nanmedian(np.abs(f_fit[oot] - np.nanmedian(f_fit[oot])))) if oot.sum() >= 10 else 1e-3
        e_fit = np.full_like(f_fit, max(sig, 1e-4))

    # Propagate stellar R* and M* uncertainties into rho_obs and Rp posteriors
    r_err = float(r_star_err_rsun) if (r_star_err_rsun is not None and r_star_err_rsun > 0) else 0.08 * r_star_rsun
    m_err = float(m_star_err_msun) if (m_star_err_msun is not None and m_star_err_msun > 0) else 0.12 * m_star_msun
    rho_sun_cgs = 1.408
    rho_obs = rho_sun_cgs * m_star_msun / (r_star_rsun**3)
    rel_rho_err = math.hypot(m_err / max(m_star_msun, 1e-3), 3.0 * r_err / max(r_star_rsun, 1e-3))
    rho_err = max(rel_rho_err * rho_obs, 0.05)

    a_rs_init = 4.208 * (m_star_msun ** (1.0 / 3.0) / r_star_rsun) * (period_days ** (2.0 / 3.0))
    in_m = np.abs(phase[mask]) <= 0.4 * (duration_hours_init / HOURS_PER_DAY) / period_days
    dep_init = max(1.0 - float(np.nanmedian(f_fit[in_m])), 2e-4) if in_m.sum() >= 3 else 0.005
    k_init = min(0.35, max(0.02, math.sqrt(dep_init * (1.0 + max(0.0, contratio)))))

    # Parameter vector: [dt0, k, b, log_a_over_rs, q1, q2, f0, log_jit (, dP)]
    base_theta0 = [0.0, k_init, 0.35, math.log(max(a_rs_init, 2.0)), 0.35, 0.35, 1.0, math.log(2e-4)]
    base_scales = [1e-3, 5e-3, 0.05, 0.03, 0.05, 0.05, 2e-4, 0.2]
    if do_fit_period:
        base_theta0.append(0.0)
        base_scales.append(min(1e-4, 0.1 * p_prior_sig))
    theta0 = np.array(base_theta0, dtype=float)
    scales = np.array(base_scales, dtype=float)
    n_dim = theta0.size
    max_dt0 = max(0.5 * (duration_hours_init / HOURS_PER_DAY), 0.05)

    def log_prob(theta: np.ndarray) -> float:
        if do_fit_period:
            dt0, k, b, log_ars, q1, q2, f0, log_jit, dp = theta
            p_cur = period_days + dp
            if abs(dp) > 5.0 * p_prior_sig or p_cur <= 0.1:
                return -np.inf
        else:
            dt0, k, b, log_ars, q1, q2, f0, log_jit = theta
            p_cur = period_days

        if abs(dt0) > max_dt0:
            return -np.inf
        if not (0.005 < k < 0.45):
            return -np.inf
        if not (0.0 <= b < 1.0 + k):
            return -np.inf
        if not (math.log(1.5) < log_ars < math.log(150.0)):
            return -np.inf
        if not (0.0 < q1 < 1.0 and 0.0 < q2 < 1.0):
            return -np.inf
        if not (0.98 < f0 < 1.02):
            return -np.inf
        if not (-14.0 < log_jit < -3.0):
            return -np.inf

        a_rs = math.exp(log_ars)
        if b >= a_rs:
            return -np.inf

        # Gaussian prior on rho_star WITH exact change-of-variables log-Jacobian:
        # rho = C * exp(3 * log_ars) => |d rho / d log_ars| = 3 * rho => log|J| = 3*log_ars + const
        rho_fit = float(_stellar_density_from_a_over_rs(a_rs, p_cur))
        lp = -0.5 * ((rho_fit - rho_obs) / rho_err) ** 2 + 3.0 * log_ars
        if do_fit_period:
            lp += -0.5 * ((p_cur - period_days) / p_prior_sig) ** 2

        u1, u2 = kipping_q_to_u(q1, q2)
        model = periodic_transit_model_flux(
            t_fit,
            t0_btjd=t0_init_btjd + dt0,
            period_days=p_cur,
            k=k,
            b=b,
            a_over_rs=a_rs,
            u1=u1,
            u2=u2,
            contratio=contratio,
            f0=f0,
            exp_time_days=exp_time_days,
            n_supersample=5,
        )
        jit = math.exp(log_jit)
        var = e_fit * e_fit + jit * jit
        resid = f_fit - model
        lp += -0.5 * float(np.sum(resid * resid / var + np.log(2.0 * math.pi * var)))
        return lp

    rng = np.random.default_rng(seed)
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
        chain = sampler.get_chain()
        acc_frac = float(np.mean(sampler.acceptance_fraction))
        backend = f"emcee-{getattr(emcee, '__version__', 'unknown')}"
    except ImportError:
        chain, acc_frac = _run_stretch_move_fallback(log_prob, p0, n_steps=n_steps, seed=seed)
        backend = "numpy-stretch-move"

    post_chain = chain[burn_in:]
    max_rhat, min_ess = compute_split_rhat_and_ess(post_chain)
    flat = post_chain.reshape(-1, n_dim)

    dt0_p16, dt0_p50, dt0_p84 = np.percentile(flat[:, 0], [16, 50, 84])
    k_p16, k_p50, k_p84 = np.percentile(flat[:, 1], [16, 50, 84])
    b_p16, b_p50, b_p84 = np.percentile(flat[:, 2], [16, 50, 84])
    ars_samples = np.exp(flat[:, 3])
    ars_p16, ars_p50, ars_p84 = np.percentile(ars_samples, [16, 50, 84])
    f0_p50 = float(np.median(flat[:, 6]))
    jit_p50 = float(np.median(np.exp(flat[:, 7])))

    if do_fit_period:
        p_samples = period_days + flat[:, 8]
        p_p16, p_p50, p_p84 = np.percentile(p_samples, [16, 50, 84])
        p_out = float(p_p50)
        p_err_out: float | None = 0.5 * float(p_p84 - p_p16)
    else:
        p_samples = np.full(flat.shape[0], period_days, dtype=float)
        p_out = float(period_days)
        p_err_out = None

    # Compute derived quantities PER SAMPLE (never plugging marginal medians into nonlinear formulas)
    sq1_s = np.sqrt(np.clip(flat[:, 4], 0.0, 1.0))
    u1_s = 2.0 * sq1_s * flat[:, 5]
    u2_s = sq1_s * (1.0 - 2.0 * flat[:, 5])
    u1_p50 = float(np.median(u1_s))
    u2_p50 = float(np.median(u2_s))

    rho_fit_s = np.asarray(_stellar_density_from_a_over_rs(ars_samples, p_samples), dtype=float)
    rho_fit_p50 = float(np.median(rho_fit_s))

    rjup_per_rsun = R_SUN_M / R_JUP_M
    r_star_draws = np.clip(rng.normal(r_star_rsun, r_err, size=flat.shape[0]), 0.05, None)
    rp_samples = flat[:, 1] * r_star_draws * rjup_per_rsun
    rp_p16, rp_p50, rp_p84 = np.percentile(rp_samples, [16, 50, 84])

    # Per-sample Winn (2010) Eq. 14 duration T14
    num_s = np.sqrt(np.maximum(0.0, (1.0 + flat[:, 1]) ** 2 - flat[:, 2] ** 2))
    den_s = ars_samples * np.sqrt(np.maximum(1e-8, 1.0 - (flat[:, 2] / ars_samples) ** 2))
    t14_s = (p_samples * HOURS_PER_DAY / math.pi) * np.arcsin(np.minimum(1.0, num_s / den_s))
    t14_h = float(np.median(t14_s))

    best_model = periodic_transit_model_flux(
        t_fit,
        t0_btjd=t0_init_btjd + float(dt0_p50),
        period_days=p_out,
        k=float(k_p50),
        b=float(b_p50),
        a_over_rs=float(ars_p50),
        u1=u1_p50,
        u2=u2_p50,
        contratio=contratio,
        f0=f0_p50,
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
        max_rhat=max_rhat if np.isfinite(max_rhat) else None,
        min_ess=min_ess if np.isfinite(min_ess) else None,
        period_days=p_out,
        period_err_days=p_err_out,
        period_fitted=do_fit_period,
        t0_p50_btjd=t0_init_btjd + float(dt0_p50),
        t0_err_days=0.5 * float(dt0_p84 - dt0_p16),
        f0_p50=f0_p50,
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
    gaia_period_err_days: float | None = None,
) -> tuple[float, float, int, bool]:
    """Refine linear orbital period across Gaia DR4 -> TESS with cycle-count aliasing check.

    Returns (period_joint, period_err, n_cycles, cycle_ambiguous).
    """
    gaia_t0_btjd = gaia_tcb_to_btjd(gaia_tref_tcb)
    n_cycles = int(round((tess_t0_btjd - gaia_t0_btjd) / gaia_period_days))
    if n_cycles == 0:
        return gaia_period_days, gaia_tref_err_days, 0, False

    cycle_ambiguous = False
    if gaia_period_err_days is not None and gaia_period_err_days > 0:
        propagated_err = abs(n_cycles) * gaia_period_err_days
        if propagated_err >= 0.25 * gaia_period_days:
            cycle_ambiguous = True

    p_joint = (tess_t0_btjd - gaia_t0_btjd) / n_cycles
    p_err = math.hypot(tess_t0_err_days, gaia_tref_err_days) / abs(n_cycles)
    return p_joint, p_err, n_cycles, cycle_ambiguous


def phase_fold_gaia_epoch_photometry(
    g_time_tcb: Sequence[float],
    g_flux_or_mag: Sequence[float],
    period_days: float,
    t0_btjd: float,
    duration_hours: float,
    is_mag: bool = True,
    g_flux_err: Sequence[float] | None = None,
) -> tuple[int, int, float | None, float | None, float | None]:
    """Phase-fold Gaia DR4 G-band epoch photometry at (P, T0) and measure depth & SNR."""
    t_arr = np.asarray(g_time_tcb, dtype=float)
    y_arr = np.asarray(g_flux_or_mag, dtype=float)
    if g_flux_err is not None and not is_mag:
        e_arr = np.asarray(g_flux_err, dtype=float)
        good = np.isfinite(t_arr) & np.isfinite(y_arr) & np.isfinite(e_arr) & (e_arr > 0)
        t_arr, y_arr, e_arr = t_arr[good], y_arr[good], e_arr[good]
    else:
        e_arr = None
        good = np.isfinite(t_arr) & np.isfinite(y_arr)
        t_arr, y_arr = t_arr[good], y_arr[good]

    n_tot = int(t_arr.size)
    if n_tot < 10:
        return n_tot, 0, None, None, None

    t_btjd = np.array([gaia_tcb_to_btjd(float(ti)) for ti in t_arr], dtype=float)
    phase = (t_btjd - t0_btjd) / period_days
    phase = phase - np.round(phase)
    half_dur_ph = max(0.5 * (duration_hours / HOURS_PER_DAY) / period_days, 0.002)

    in_m = np.abs(phase) <= 0.7 * half_dur_ph
    oot_m = np.abs(phase) >= 1.5 * half_dur_ph
    n_in = int(in_m.sum())
    n_oot = int(oot_m.sum())
    if n_in < 2 or n_oot < 5:
        return n_tot, n_in, None, None, None

    if e_arr is not None and not is_mag:
        # Inverse-variance weighted mean on flux
        w_in = 1.0 / (e_arr[in_m] ** 2)
        w_oot = 1.0 / (e_arr[oot_m] ** 2)
        in_mean = float(np.sum(w_in * y_arr[in_m]) / np.sum(w_in))
        oot_mean = float(np.sum(w_oot * y_arr[oot_m]) / np.sum(w_oot))
        if oot_mean <= 0:
            return n_tot, n_in, None, None, None
        var_in = 1.0 / float(np.sum(w_in))
        var_oot = 1.0 / float(np.sum(w_oot))
        dep = (oot_mean - in_mean) / oot_mean
        err_dep = math.sqrt(var_in + ((in_mean / oot_mean) ** 2) * var_oot) / oot_mean
    else:
        # Robust median estimator with exact asymptotic sqrt(pi/2) * sqrt(1/n_in + 1/n_oot) SE
        med_scale = math.sqrt(0.5 * math.pi) * math.sqrt(1.0 / n_in + 1.0 / n_oot)
        if is_mag:
            oot_med = float(np.nanmedian(y_arr[oot_m]))
            in_med = float(np.nanmedian(y_arr[in_m]))
            dmag = in_med - oot_med
            dep = 1.0 - 10.0 ** (-0.4 * dmag)
            sig_mag = 1.4826 * float(np.nanmedian(np.abs(y_arr[oot_m] - oot_med)))
            sig_flux = sig_mag * (0.4 * math.log(10.0))
        else:
            oot_med = float(np.nanmedian(y_arr[oot_m]))
            if oot_med <= 0:
                return n_tot, n_in, None, None, None
            dep = (oot_med - float(np.nanmedian(y_arr[in_m]))) / oot_med
            sig_flux = 1.4826 * float(np.nanmedian(np.abs(y_arr[oot_m] - oot_med))) / oot_med
        err_dep = max(sig_flux * med_scale, 1e-5)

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
    has_rv_mass_constraint: bool = False,
    has_high_res_imaging: bool = False,
    fpp_is_formal_triceratops: bool = False,
    tess_depth_ppm: float | None = None,
) -> tuple[str, list[str]]:
    """Apply strict, transparent Go / No-Go thresholds aligned with `exomono.vet.fpp`."""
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

    # Policy gates (aligned with fpp.py)
    if not fpp_is_formal_triceratops:
        cautions.append("FPP is indicative heuristic only (formal TRICERATOPS / light-curve MC validation required).")
    if mcmc.rp_rjup_p50 >= 0.4 and not has_rv_mass_constraint:
        cautions.append(
            f"Giant-planet/BD/M-dwarf radius degeneracy (Rp={mcmc.rp_rjup_p50:.2f} R_J >= 0.4 R_J; RV mass required)."
        )
    if fpp_val >= 0.015:
        cautions.append(f"FPP={fpp_val:.4f} >= 0.015 statistical validation threshold.")
    if nfpp_val >= 0.001:
        cautions.append(f"NFPP={nfpp_val:.4f} >= 0.001 nearby blend threshold.")
    if mcmc.rp_rjup_p50 > 1.80:
        cautions.append(f"Inflated/borderline radius Rp={mcmc.rp_rjup_p50:.2f} R_J (> 1.80 R_J).")
    if mcmc.b_p50 > 0.85:
        cautions.append(f"Grazing impact parameter b={mcmc.b_p50:.2f} > 0.85.")

    # MCMC fit quality & convergence gates
    if mcmc.rho_ratio_fit_to_obs is not None and not (0.3 <= mcmc.rho_ratio_fit_to_obs <= 3.0):
        cautions.append(f"Host density tension (rho_fit/rho_obs={mcmc.rho_ratio_fit_to_obs:.2f} outside [0.3, 3.0]).")
    if mcmc.reduced_chi2 > 2.5:
        cautions.append(f"Poor MCMC transit fit quality (reduced chi2={mcmc.reduced_chi2:.2f} > 2.5).")
    if not (0.10 <= mcmc.acceptance_fraction <= 0.85):
        cautions.append(f"Suboptimal MCMC acceptance fraction ({mcmc.acceptance_fraction:.2f}).")
    if mcmc.max_rhat is not None and mcmc.max_rhat > 1.15:
        cautions.append(f"MCMC chains not fully converged (max R-hat={mcmc.max_rhat:.2f} > 1.15).")

    # Gaia DR4 binarity & chromaticity gates
    if gaia_epoch.ruwe is not None and gaia_epoch.ruwe >= 1.4:
        cautions.append(f"Elevated Gaia RUWE={gaia_epoch.ruwe:.2f} >= 1.4.")
    if gaia_epoch.has_nss_acceleration:
        cautions.append("Gaia DR4 nss_acceleration_astro non-linear proper motion detected.")
    if gaia_epoch.non_single_star is not None and gaia_epoch.non_single_star > 0:
        cautions.append(f"Gaia DR4 non_single_star flag={gaia_epoch.non_single_star} > 0.")
    if gaia_epoch.ipd_frac_multi_peak is not None and gaia_epoch.ipd_frac_multi_peak > 10.0:
        cautions.append(f"Elevated Gaia ipd_frac_multi_peak={gaia_epoch.ipd_frac_multi_peak:.1f}% > 10%.")
    if (
        gaia_epoch.radial_velocity_error_kms is not None
        and gaia_epoch.rv_nb_transits is not None
        and gaia_epoch.rv_nb_transits >= 5
        and gaia_epoch.radial_velocity_error_kms > 5.0
    ):
        cautions.append(
            f"Elevated Gaia RVS scatter (rv_err={gaia_epoch.radial_velocity_error_kms:.1f} km/s over {gaia_epoch.rv_nb_transits} epochs)."
        )
    if gaia_epoch.ephemeris_cycle_ambiguous:
        cautions.append("Gaia->TESS cycle count is ambiguous (>0.25 P uncertainty); verify joint ephemeris.")
    if (
        gaia_epoch.gaia_g_depth_ppm is not None
        and gaia_epoch.gaia_g_depth_err_ppm is not None
        and tess_depth_ppm is not None
        and tess_depth_ppm > 0
    ):
        if gaia_epoch.gaia_g_depth_ppm < 0 or abs(gaia_epoch.gaia_g_depth_ppm - tess_depth_ppm) > max(
            3.5 * gaia_epoch.gaia_g_depth_err_ppm, 0.5 * tess_depth_ppm
        ):
            cautions.append(
                f"Gaia G-band depth ({gaia_epoch.gaia_g_depth_ppm:.0f} +/- {gaia_epoch.gaia_g_depth_err_ppm:.0f} ppm) "
                f"differs from TESS ({tess_depth_ppm:.0f} ppm); check chromaticity/dilution."
            )

    # Pixel / crowding gates
    if mcmc.contratio_used > 0.5 and not has_high_res_imaging:
        cautions.append(f"Crowded TESS aperture (contratio={mcmc.contratio_used:.2f} > 0.5; high-res imaging advised).")
    if dia_offset_arcsec is None:
        cautions.append("Pixel-level DIA centroid check was not provided.")
    elif dia_offset_arcsec > 10.5:
        cautions.append(f"TESScut DIA offset={dia_offset_arcsec:.1f}\" > 0.5 px.")

    if not cautions:
        reasons.append(
            f"PASS: Clean validated transit (Rp={mcmc.rp_rjup_p50:.2f} R_J, b={mcmc.b_p50:.2f}, "
            f"FPP={fpp_val:.4f}, NFPP={nfpp_val:.5f}, NSS-clean)."
        )
        return "PASS_FOR_RNAAS_VALIDATED", reasons

    return "CTOI_ONLY_NEEDS_FOLLOWUP", cautions


def filter_blends_by_gaia_localization(
    blend_assessments: Sequence[pixel_vet.BlendNeighborAssessment],
    gaia_g_transit_snr: float | None,
    min_gaia_snr: float = 5.0,
    gaia_window_arcsec: float = 2.1,
) -> list[pixel_vet.BlendNeighborAssessment]:
    """Exclude resolved >2.1\" neighbors when Gaia DR4 epoch photometry confirms on-target transit."""
    if gaia_g_transit_snr is None or not math.isfinite(gaia_g_transit_snr) or gaia_g_transit_snr < min_gaia_snr:
        return list(blend_assessments)
    return [b for b in blend_assessments if b.separation_arcsec <= gaia_window_arcsec]


def fit_joint_tess_gaia_mcmc(
    tess_time_btjd: np.ndarray,
    tess_flux: np.ndarray,
    tess_flux_err: np.ndarray | None,
    gaia_time_btjd: np.ndarray,
    gaia_flux_rel: np.ndarray,
    gaia_flux_err_rel: np.ndarray,
    period_init_days: float,
    t0_init_btjd: float,
    duration_hours_init: float,
    r_star_rsun: float,
    m_star_msun: float,
    r_star_err_rsun: float | None = None,
    m_star_err_msun: float | None = None,
    tess_exp_time_days: float = 200.0 / SECONDS_PER_DAY,
    tess_contratio_init: float = 0.45,
    gaia_contratio: float = 0.0,
    ld_prior_t: tuple[float, float, float] | None = None,
    ld_prior_g: tuple[float, float, float] | None = None,
    n_walkers: int = 48,
    n_steps: int = 5000,
    burn_in: int = 1800,
    seed: int = 42,
) -> tuple[McmcTransitFitResult, np.ndarray, dict[str, float]]:
    """Joint dilution-aware Mandel-Agol MCMC across TESS + Gaia DR4 G-band epoch photometry.

    Fits shared (T0, P, k, b, ln(a/R*)) with bandpass-specific Kipping (2013) limb darkening
    (q1_T, q2_T) and (q1_G, q2_G), a free TESS aperture contamination ratio D_TESS >= 0
    (with Gaia D_G fixed to `gaia_contratio`), and separate baselines/jitters.
    """
    t_t = np.asarray(tess_time_btjd, dtype=float)
    f_t = np.asarray(tess_flux, dtype=float)
    ph_t = (t_t - t0_init_btjd) / period_init_days
    ph_t = ph_t - np.round(ph_t)
    half_win_ph = max(2.5 * (duration_hours_init / HOURS_PER_DAY) / period_init_days, 0.025)
    m_t = np.isfinite(t_t) & np.isfinite(f_t) & (np.abs(ph_t) <= half_win_ph)
    t_t, f_t = t_t[m_t], f_t[m_t]
    if tess_flux_err is not None:
        e_t = np.asarray(tess_flux_err, dtype=float)[m_t]
        med_e = float(np.nanmedian(e_t[np.isfinite(e_t) & (e_t > 0)])) if np.any(e_t > 0) else 5e-3
        e_t = np.where(np.isfinite(e_t) & (e_t > 0), e_t, med_e)
    else:
        oot_t = np.abs(ph_t[m_t]) >= max(0.8 * (duration_hours_init / HOURS_PER_DAY) / period_init_days, 0.01)
        sig_t = 1.4826 * float(np.nanmedian(np.abs(f_t[oot_t] - np.nanmedian(f_t[oot_t])))) if oot_t.sum() >= 10 else 5e-3
        e_t = np.full_like(f_t, max(sig_t, 1e-4))

    t_g = np.asarray(gaia_time_btjd, dtype=float)
    f_g = np.asarray(gaia_flux_rel, dtype=float)
    e_g = np.asarray(gaia_flux_err_rel, dtype=float)
    m_g = np.isfinite(t_g) & np.isfinite(f_g) & np.isfinite(e_g) & (e_g > 0)
    t_g, f_g, e_g = t_g[m_g], f_g[m_g], e_g[m_g]

    r_err = float(r_star_err_rsun) if (r_star_err_rsun is not None and r_star_err_rsun > 0) else 0.08 * r_star_rsun
    m_err = float(m_star_err_msun) if (m_star_err_msun is not None and m_star_err_msun > 0) else 0.12 * m_star_msun
    rho_sun_cgs = 1.408
    rho_obs = rho_sun_cgs * m_star_msun / (r_star_rsun**3)
    rel_rho_err = math.hypot(m_err / max(m_star_msun, 1e-3), 3.0 * r_err / max(r_star_rsun, 1e-3))
    rho_err = max(rel_rho_err * rho_obs, 0.05)

    a_rs_init = 4.208 * (m_star_msun ** (1.0 / 3.0) / r_star_rsun) * (period_init_days ** (2.0 / 3.0))
    # 13-D parameter vector:
    # [dt0, dp_scaled(1e4*dP), k, b, log_ars, q1_T, q2_T, q1_G, q2_G, d_tess, f0_T, log_jit_T, f0_G, log_jit_G]
    theta0 = np.array([
        0.0, 0.0, 0.092, 0.35, math.log(max(a_rs_init, 2.0)),
        0.30, 0.30, 0.38, 0.35, max(0.05, float(tess_contratio_init)),
        1.0, math.log(5e-4), 1.0, math.log(3e-4),
    ], dtype=float)
    scales = np.array([
        8e-4, 5e-2, 4e-3, 0.05, 0.03,
        0.05, 0.05, 0.05, 0.05, 0.05,
        2e-4, 0.2, 1e-4, 0.2,
    ], dtype=float)
    n_dim = theta0.size
    max_dt0 = max(0.5 * (duration_hours_init / HOURS_PER_DAY), 0.05)

    def log_prob(theta: np.ndarray) -> float:
        dt0, dp_sc, k, b, log_ars, q1t, q2t, q1g, q2g, d_tess, f0t, lj_t, f0g, lj_g = theta
        p_cur = period_init_days + dp_sc * 1e-4
        if abs(dt0) > max_dt0 or abs(dp_sc) > 50.0 or p_cur <= 0.1:
            return -np.inf
        if not (0.01 < k < 0.35):
            return -np.inf
        if not (0.0 <= b < 1.0 + k):
            return -np.inf
        if not (math.log(1.5) < log_ars < math.log(150.0)):
            return -np.inf
        if not (0.0 < q1t < 1.0 and 0.0 < q2t < 1.0 and 0.0 < q1g < 1.0 and 0.0 < q2g < 1.0):
            return -np.inf
        if not (0.0 <= d_tess <= 5.0):
            return -np.inf
        if not (0.99 < f0t < 1.01 and 0.995 < f0g < 1.005):
            return -np.inf
        if not (-14.0 < lj_t < -3.0 and -14.0 < lj_g < -4.0):
            return -np.inf

        a_rs = math.exp(log_ars)
        if b >= a_rs:
            return -np.inf

        rho_fit = float(_stellar_density_from_a_over_rs(a_rs, p_cur))
        lp = -0.5 * ((rho_fit - rho_obs) / rho_err) ** 2 + 3.0 * log_ars

        u1t, u2t = kipping_q_to_u(q1t, q2t)
        if ld_prior_t is not None:
            lp += -0.5 * (((u1t - ld_prior_t[0]) / ld_prior_t[2]) ** 2 + ((u2t - ld_prior_t[1]) / ld_prior_t[2]) ** 2)
        mod_t = periodic_transit_model_flux(
            t_t, t0_btjd=t0_init_btjd + dt0, period_days=p_cur, k=k, b=b,
            a_over_rs=a_rs, u1=u1t, u2=u2t, contratio=d_tess, f0=f0t,
            exp_time_days=tess_exp_time_days, n_supersample=5,
        )
        jt = math.exp(lj_t)
        var_t = e_t * e_t + jt * jt
        res_t = f_t - mod_t
        lp += -0.5 * float(np.sum(res_t * res_t / var_t + np.log(2.0 * math.pi * var_t)))

        u1g, u2g = kipping_q_to_u(q1g, q2g)
        if ld_prior_g is not None:
            lp += -0.5 * (((u1g - ld_prior_g[0]) / ld_prior_g[2]) ** 2 + ((u2g - ld_prior_g[1]) / ld_prior_g[2]) ** 2)
        mod_g = periodic_transit_model_flux(
            t_g, t0_btjd=t0_init_btjd + dt0, period_days=p_cur, k=k, b=b,
            a_over_rs=a_rs, u1=u1g, u2=u2g, contratio=gaia_contratio, f0=f0g,
            exp_time_days=0.0, n_supersample=1,
        )
        jg = math.exp(lj_g)
        var_g = e_g * e_g + jg * jg
        res_g = f_g - mod_g
        lp += -0.5 * float(np.sum(res_g * res_g / var_g + np.log(2.0 * math.pi * var_g)))
        return lp

    rng = np.random.default_rng(seed)
    p0 = np.zeros((n_walkers, n_dim), dtype=float)
    for w in range(n_walkers):
        for _ in range(80):
            cand = theta0 + rng.normal(0.0, scales)
            cand[3] = abs(cand[3])
            cand[5:9] = np.clip(cand[5:9], 0.05, 0.95)
            cand[9] = max(0.01, cand[9])
            if np.isfinite(log_prob(cand)):
                p0[w] = cand
                break
        else:
            p0[w] = theta0

    try:
        import emcee  # type: ignore[import-not-found]

        sampler = emcee.EnsembleSampler(n_walkers, n_dim, log_prob)
        sampler.run_mcmc(p0, n_steps, progress=False)
        chain = sampler.get_chain()
        acc_frac = float(np.mean(sampler.acceptance_fraction))
        backend = f"emcee-{getattr(emcee, '__version__', 'unknown')}"
    except ImportError:
        chain, acc_frac = _run_stretch_move_fallback(log_prob, p0, n_steps=n_steps, seed=seed)
        backend = "numpy-stretch-move"

    post_chain = chain[burn_in:]
    max_rhat, min_ess = compute_split_rhat_and_ess(post_chain)
    flat = post_chain.reshape(-1, n_dim)

    dt0_p16, dt0_p50, dt0_p84 = np.percentile(flat[:, 0], [16, 50, 84])
    p_samples = period_init_days + flat[:, 1] * 1e-4
    p_p16, p_p50, p_p84 = np.percentile(p_samples, [16, 50, 84])
    k_p16, k_p50, k_p84 = np.percentile(flat[:, 2], [16, 50, 84])
    b_p16, b_p50, b_p84 = np.percentile(flat[:, 3], [16, 50, 84])
    ars_samples = np.exp(flat[:, 4])
    ars_p16, ars_p50, ars_p84 = np.percentile(ars_samples, [16, 50, 84])
    dtess_p16, dtess_p50, dtess_p84 = np.percentile(flat[:, 9], [16, 50, 84])
    f0t_p50 = float(np.median(flat[:, 10]))
    jitt_p50 = float(np.median(np.exp(flat[:, 11])))
    f0g_p50 = float(np.median(flat[:, 12]))
    jitg_p50 = float(np.median(np.exp(flat[:, 13])))

    sq1t = np.sqrt(np.clip(flat[:, 5], 0.0, 1.0))
    u1t_p50 = float(np.median(2.0 * sq1t * flat[:, 6]))
    u2t_p50 = float(np.median(sq1t * (1.0 - 2.0 * flat[:, 6])))
    sq1g = np.sqrt(np.clip(flat[:, 7], 0.0, 1.0))
    u1g_p50 = float(np.median(2.0 * sq1g * flat[:, 8]))
    u2g_p50 = float(np.median(sq1g * (1.0 - 2.0 * flat[:, 8])))

    rho_fit_s = np.asarray(_stellar_density_from_a_over_rs(ars_samples, p_samples), dtype=float)
    rho_fit_p50 = float(np.median(rho_fit_s))

    rjup_per_rsun = R_SUN_M / R_JUP_M
    r_star_draws = np.clip(rng.normal(r_star_rsun, r_err, size=flat.shape[0]), 0.05, None)
    rp_samples = flat[:, 2] * r_star_draws * rjup_per_rsun
    rp_p16, rp_p50, rp_p84 = np.percentile(rp_samples, [16, 50, 84])

    num_s = np.sqrt(np.maximum(0.0, (1.0 + flat[:, 2]) ** 2 - flat[:, 3] ** 2))
    den_s = ars_samples * np.sqrt(np.maximum(1e-8, 1.0 - (flat[:, 3] / ars_samples) ** 2))
    t14_s = (p_samples * HOURS_PER_DAY / math.pi) * np.arcsin(np.minimum(1.0, num_s / den_s))
    t14_p16, t14_p50, t14_p84 = np.percentile(t14_s, [16, 50, 84])
    inc_deg_s = np.degrees(np.arccos(np.clip(flat[:, 3] / ars_samples, -1.0, 1.0)))
    inc_p16, inc_p50, inc_p84 = np.percentile(inc_deg_s, [16, 50, 84])

    best_t = periodic_transit_model_flux(
        t_t, t0_btjd=t0_init_btjd + float(dt0_p50), period_days=float(p_p50),
        k=float(k_p50), b=float(b_p50), a_over_rs=float(ars_p50),
        u1=u1t_p50, u2=u2t_p50, contratio=float(dtess_p50), f0=f0t_p50,
        exp_time_days=tess_exp_time_days, n_supersample=5,
    )
    best_g = periodic_transit_model_flux(
        t_g, t0_btjd=t0_init_btjd + float(dt0_p50), period_days=float(p_p50),
        k=float(k_p50), b=float(b_p50), a_over_rs=float(ars_p50),
        u1=u1g_p50, u2=u2g_p50, contratio=gaia_contratio, f0=f0g_p50,
        exp_time_days=0.0, n_supersample=1,
    )
    chi2 = float(
        np.sum(((f_t - best_t) / np.sqrt(e_t * e_t + jitt_p50 * jitt_p50)) ** 2)
        + np.sum(((f_g - best_g) / np.sqrt(e_g * e_g + jitg_p50 * jitg_p50)) ** 2)
    )
    dof = max(len(f_t) + len(f_g) - n_dim, 1)

    res = McmcTransitFitResult(
        sampler_backend=backend,
        n_walkers=n_walkers,
        n_steps=n_steps,
        burn_in=burn_in,
        acceptance_fraction=acc_frac,
        max_rhat=max_rhat if np.isfinite(max_rhat) else None,
        min_ess=min_ess if np.isfinite(min_ess) else None,
        period_days=float(p_p50),
        period_err_days=0.5 * float(p_p84 - p_p16),
        period_fitted=True,
        t0_p50_btjd=t0_init_btjd + float(dt0_p50),
        t0_err_days=0.5 * float(dt0_p84 - dt0_p16),
        f0_p50=f0t_p50,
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
        u1_p50=u1t_p50,
        u2_p50=u2t_p50,
        jitter_ppm_p50=jitt_p50 * 1e6,
        t14_hours_p50=float(t14_p50),
        reduced_chi2=chi2 / dof,
        contratio_used=float(dtess_p50),
    )
    extras = {
        "d_tess_p16": float(dtess_p16),
        "d_tess_p50": float(dtess_p50),
        "d_tess_p84": float(dtess_p84),
        "u1_g_p50": u1g_p50,
        "u2_g_p50": u2g_p50,
        "f0_g_p50": f0g_p50,
        "jitter_g_ppm_p50": jitg_p50 * 1e6,
        "t14_hours_err_minus": float(t14_p50 - t14_p16),
        "t14_hours_err_plus": float(t14_p84 - t14_p50),
        "inc_deg_p50": float(inc_p50),
        "inc_deg_err_minus": float(inc_p50 - inc_p16),
        "inc_deg_err_plus": float(inc_p84 - inc_p50),
        "undiluted_depth_ppm_p50": float((k_p50**2) * 1e6),
        "undiluted_depth_ppm_err": float(2.0 * k_p50 * 0.5 * (k_p84 - k_p16) * 1e6),
        "n_tess_fit_points": float(len(t_t)),
        "n_gaia_fit_points": float(len(t_g)),
    }
    return res, flat, extras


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
    """Compute indicative 13-scenario TRICERATOPS-framework FPP and NFPP at a known period."""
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
