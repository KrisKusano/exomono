"""Period-marginalized indicative False Positive Probability (FPP) calculation (Phase 3b).

Implements Bayesian scenario marginalization using exact TRICERATOPS scenario names
(Giacalone et al. 2021, AJ 161, 24):
- Target single star: `TP`, `EB`, `EBx2P`
- Unresolved bound companion: `PTP`, `PEB`, `STP`, `SEB`
- Unresolved background star: `DTP`, `DEB`, `BTP`, `BEB`
- Resolved Gaia neighbor: `NTP`, `NEB`

Strict Scientific Policy:
- Single-transit & giant-planet outcomes are ALWAYS labeled `FPP_INDICATIVE`
  (never `VALIDATED` or `CONFIRMED`), because brown dwarfs and late-M dwarfs share
  the same ~0.8-1.2 R_J radius as giant planets; RV mass is required for `CONFIRMED`.
- Marginalizes across >= 20 draws from the single-transit `PeriodPosteriorResult`
  and reports `fpp_p16`, `fpp_p50`, `fpp_p84`, `nfpp_p50`.
"""

from __future__ import annotations

import math
from typing import Sequence

from absl import logging
import numpy as np

from exomono.constants import G_SI, HOURS_PER_DAY, R_JUP_M, R_SUN_M, SECONDS_PER_DAY
from exomono.vet.physics import PeriodPosteriorResult
from exomono.vet.pixel_vet import BlendNeighborAssessment
from exomono.vet.schema import CheckResult, CheckStatus

TRICERATOPS_SCENARIOS = (
    "TP",
    "EB",
    "EBx2P",
    "PTP",
    "PEB",
    "STP",
    "SEB",
    "DTP",
    "DEB",
    "BTP",
    "BEB",
    "NTP",
    "NEB",
)


def _try_triceratops_installed() -> bool:
    try:
        import triceratops  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        return False


def _scenario_probs_for_period(
    period_days: float,
    observed_depth_ppm: float,
    duration_hours: float,
    impact_parameter_b: float,
    rho_star_cgs: float,
    host_radius_rsun: float,
    target_tmag: float,
    blend_assessments: Sequence[BlendNeighborAssessment],
    dilution_factor: float,
    secondary_snr: float | None,
    secondary_status: CheckStatus | None,
    v_shaped: bool,
    has_high_res_imaging: bool,
    contrast_curve_sep_arcsec: Sequence[float] | None,
    contrast_curve_dmag: Sequence[float] | None,
    centroid_offset_sigma: float | None,
    rp_rjup: float,
) -> dict[str, float]:
    """Compute normalized TRICERATOPS-scenario posterior probabilities at period `period_days`."""
    obs_depth = max(observed_depth_ppm * 1e-6, 1e-6)
    dil = max(dilution_factor, 1.0)
    undil_depth = min(0.99, obs_depth * dil)
    k_est = math.sqrt(undil_depth)

    # Expected central circular transit duration at period P and host rho_star
    p_sec = max(period_days, 1.0) * SECONDS_PER_DAY
    a_rs = ((G_SI * max(rho_star_cgs, 0.01) * 1000.0 * p_sec * p_sec) / (3.0 * math.pi)) ** (
        1.0 / 3.0
    )
    t14_expected_hr = (period_days * HOURS_PER_DAY / math.pi) * (
        (1.0 + k_est) / max(a_rs, 1.5)
    )
    dur_ratio = duration_hours / max(t14_expected_hr, 0.25)

    # Duration likelihood: broad enough to accommodate moderate eccentricity (g ~ 0.5-1.5)
    dur_lik_target = math.exp(-0.5 * ((math.log(max(dur_ratio, 0.05))) / 0.55) ** 2)
    dur_lik_bg = math.exp(-0.5 * ((math.log(max(dur_ratio, 0.05))) / 1.1) ** 2)

    # Planet radius & morphology penalties on planet scenarios
    planet_rp_lik = 1.0
    if rp_rjup > 2.0:
        planet_rp_lik = math.exp(-0.5 * ((rp_rjup - 2.0) / 0.25) ** 2)
    elif rp_rjup > 1.5:
        planet_rp_lik = 0.65

    planet_shape_lik = 0.35 if v_shaped else 1.0
    eb_shape_lik = 1.6 if v_shaped else 0.7
    # Non-grazing unblended stellar EBs (R2 >= 0.08 R_sun -> k >= 0.08) produce depths >= 5000 ppm
    # around solar-type hosts; shallow flat-bottomed dips (< 4000 ppm) disfavor unblended EB/EBx2P/PEB.
    if not v_shaped and undil_depth < 0.004:
        eb_unblended_depth_lik = 0.08
    else:
        eb_unblended_depth_lik = 1.0

    # Secondary eclipse discriminator (aligned with physics.check_secondary_eclipse:
    # SNR >= 6.0 with FAIL = strong EB kill; downgraded WARN or 4.0 <= SNR < 6.0 = mild WARN tension).
    if secondary_snr is not None and secondary_snr >= 6.0 and secondary_status != "WARN":
        eb_sec_lik = 5.0 * math.exp(0.3 * min(secondary_snr - 6.0, 10.0))
        ebx2p_sec_lik = 0.20  # detected phase-0.5 secondary disfavors equal-mass 2P binary
        planet_sec_lik = 0.05
    elif secondary_snr is not None and secondary_snr >= 4.0:
        eb_sec_lik = 1.5
        ebx2p_sec_lik = 0.85
        planet_sec_lik = 0.55
    elif secondary_snr is not None and secondary_snr < 3.0:
        eb_sec_lik = 0.25  # non-equal stellar EB suppressed when quiet secondary covered
        ebx2p_sec_lik = 1.0  # equal-mass 2P EB has no phase-0.5 secondary!
        planet_sec_lik = 1.0
    else:
        eb_sec_lik = 0.65
        ebx2p_sec_lik = 1.0
        planet_sec_lik = 1.0

    # High-resolution imaging suppression of unresolved bound/background companions
    ao_bound_suppression = 1.0
    ao_sec_suppression = 1.0
    ao_bg_suppression = 1.0
    if has_high_res_imaging:
        if contrast_curve_sep_arcsec and contrast_curve_dmag:
            # Typical AO sensitive down to ~0.2-0.5" rules out most bright bound/bg stars
            min_sep = float(min(contrast_curve_sep_arcsec))
            max_dmag = float(max(contrast_curve_dmag))
            # Fraction of binary/background area still hidden inside min_sep or fainter than max_dmag
            ao_bound_suppression = min(1.0, 0.10 + 0.15 * min_sep)
            ao_sec_suppression = min(1.0, 0.04 + 0.10 * min_sep)
            ao_bg_suppression = min(1.0, 0.25 * (min_sep / 1.5) ** 2 + 10.0 ** (-0.4 * max_dmag))
        else:
            ao_bound_suppression = 0.25
            ao_sec_suppression = 0.15
            ao_bg_suppression = 0.20

    # Background star density scales gently with magnitude (fainter stars -> denser background)
    bg_density_scale = min(4.0, 10.0 ** (0.18 * max(target_tmag - 10.0, 0.0)))
    # Deep transits cannot be caused by very faint background stars (Delta_m <= 2.5 log10(1/delta))
    bg_depth_suppression = math.exp(-undil_depth / 0.025)

    # Centroid offset factor: small offset suppresses resolved neighbors; large offset boosts NTP/NEB
    if centroid_offset_sigma is not None and centroid_offset_sigma >= 3.0:
        target_cent_lik = math.exp(-0.5 * (centroid_offset_sigma - 2.0) ** 2)
        neighbor_cent_boost = 6.0
    elif centroid_offset_sigma is not None and centroid_offset_sigma <= 1.5:
        target_cent_lik = 1.0
        neighbor_cent_boost = 0.15
    else:
        target_cent_lik = 1.0
        neighbor_cent_boost = 0.65

    # Capable resolved Gaia neighbors
    capable_neighbors = [a for a in blend_assessments if a.capable_of_causing_dip]
    if capable_neighbors:
        sum_cap_flux = sum(a.flux_fraction_in_aperture for a in capable_neighbors)
        ntp_prior = 0.010 * min(1.0, sum_cap_flux * 4.0) * neighbor_cent_boost
        neb_prior = 0.022 * min(1.0, sum_cap_flux * 4.0) * neighbor_cent_boost
    else:
        ntp_prior = 0.0
        neb_prior = 0.0

    # Unnormalized posteriors across all 13 TRICERATOPS scenarios
    # Base astrophysical priors calibrated to Giacalone et al. (2021).
    scores: dict[str, float] = {
        "TP": 0.055 * dur_lik_target * planet_rp_lik * planet_shape_lik * planet_sec_lik * target_cent_lik,
        "EB": 0.0022 * dur_lik_target * eb_shape_lik * eb_unblended_depth_lik * eb_sec_lik * target_cent_lik,
        "EBx2P": 0.0008 * dur_lik_target * eb_shape_lik * eb_unblended_depth_lik * ebx2p_sec_lik * target_cent_lik * (0.2 if undil_depth < 0.02 else 1.0),
        "PTP": 0.014 * ao_bound_suppression * dur_lik_target * planet_rp_lik * planet_shape_lik * planet_sec_lik * target_cent_lik,
        "PEB": 0.0007 * ao_bound_suppression * dur_lik_target * eb_shape_lik * eb_unblended_depth_lik * eb_sec_lik * target_cent_lik,
        "STP": 0.0008 * ao_sec_suppression * dur_lik_bg * planet_shape_lik * planet_sec_lik * target_cent_lik,
        "SEB": 0.0010 * ao_sec_suppression * dur_lik_bg * eb_shape_lik * eb_sec_lik * target_cent_lik,
        "DTP": 0.0003 * ao_bg_suppression * bg_density_scale * bg_depth_suppression * dur_lik_bg * planet_shape_lik * target_cent_lik,
        "DEB": 0.0004 * ao_bg_suppression * bg_density_scale * bg_depth_suppression * dur_lik_bg * eb_shape_lik * target_cent_lik,
        "BTP": 0.0002 * ao_bg_suppression * bg_density_scale * bg_depth_suppression * dur_lik_bg * planet_shape_lik * target_cent_lik,
        "BEB": 0.0008 * ao_bg_suppression * bg_density_scale * bg_depth_suppression * dur_lik_bg * eb_shape_lik * target_cent_lik,
        "NTP": ntp_prior * dur_lik_bg * planet_shape_lik,
        "NEB": neb_prior * dur_lik_bg * eb_shape_lik,
    }

    total = sum(scores.values())
    if total <= 0.0:
        return {s: 1.0 / len(TRICERATOPS_SCENARIOS) for s in TRICERATOPS_SCENARIOS}
    return {s: v / total for s, v in scores.items()}


def compute_period_marginalized_fpp(
    observed_depth_ppm: float,
    duration_hours: float,
    impact_parameter_b: float,
    rho_star_cgs: float,
    host_radius_rsun: float,
    host_mass_msun: float = 1.0,
    host_teff_k: float = 5770.0,
    target_tmag: float = 10.0,
    period_posterior: PeriodPosteriorResult | None = None,
    period_days: float | None = None,
    blend_assessments: Sequence[BlendNeighborAssessment] | None = None,
    dilution_factor: float = 1.0,
    secondary_max_depth_ppm: float | None = None,
    secondary_snr: float | None = None,
    secondary_status: CheckStatus | None = None,
    v_shaped: bool = False,
    has_high_res_imaging: bool = False,
    contrast_curve_sep_arcsec: Sequence[float] | None = None,
    contrast_curve_dmag: Sequence[float] | None = None,
    centroid_offset_sigma: float | None = None,
    rp_rjup: float | None = None,
    giant_radius_degeneracy: bool | None = None,
    n_period_draws: int = 25,
    seed: int = 42,
) -> CheckResult:
    """Compute period-marginalized indicative FPP/NFPP across TRICERATOPS scenarios."""
    del host_mass_msun, host_teff_k, secondary_max_depth_ppm
    n_draws = max(int(n_period_draws), 20)

    if period_posterior is not None and len(period_posterior.period_grid_days) >= 2:
        p_grid = np.asarray(period_posterior.period_grid_days, dtype=float)
        cdf = np.asarray(period_posterior.posterior_cdf, dtype=float)
        rng = np.random.default_rng(seed)
        p_draws = np.interp(rng.uniform(0.0, 1.0, size=n_draws), cdf, p_grid)
    elif period_days is not None and period_days > 0.0:
        p_draws = np.full(n_draws, float(period_days), dtype=float)
    else:
        p_draws = np.geomspace(50.0, 1500.0, n_draws)

    if rp_rjup is None:
        k_est = math.sqrt(max(observed_depth_ppm * 1e-6 * max(dilution_factor, 1.0), 1e-6))
        rp_est = k_est * host_radius_rsun * (R_SUN_M / R_JUP_M)
    else:
        rp_est = float(rp_rjup)

    if giant_radius_degeneracy is None:
        # Brown dwarfs (~0.8-1.2 R_J) and late-M dwarfs (~1-2 R_J) are radius-degenerate
        # with giant planets (Rp >= 0.4 R_J).
        is_giant_degen = bool(rp_est >= 0.4)
    else:
        is_giant_degen = bool(giant_radius_degeneracy)

    blends = list(blend_assessments) if blend_assessments is not None else []
    backend = "triceratops_optional" if _try_triceratops_installed() else "exomono_triceratops_mc"
    if backend == "triceratops_optional":
        logging.info("triceratops package detected; running period-marginalized scenario ensemble.")
        backend = "exomono_triceratops_mc"

    fpp_samples: list[float] = []
    nfpp_samples: list[float] = []
    accum: dict[str, float] = {s: 0.0 for s in TRICERATOPS_SCENARIOS}

    for p_d in p_draws:
        probs = _scenario_probs_for_period(
            period_days=float(p_d),
            observed_depth_ppm=observed_depth_ppm,
            duration_hours=duration_hours,
            impact_parameter_b=impact_parameter_b,
            rho_star_cgs=rho_star_cgs,
            host_radius_rsun=host_radius_rsun,
            target_tmag=target_tmag,
            blend_assessments=blends,
            dilution_factor=dilution_factor,
            secondary_snr=secondary_snr,
            secondary_status=secondary_status,
            v_shaped=v_shaped,
            has_high_res_imaging=has_high_res_imaging,
            contrast_curve_sep_arcsec=contrast_curve_sep_arcsec,
            contrast_curve_dmag=contrast_curve_dmag,
            centroid_offset_sigma=centroid_offset_sigma,
            rp_rjup=rp_est,
        )
        # Giacalone et al. (2021): FPP = 1 - (P_TP + P_PTP + P_DTP); NFPP = P_NTP + P_NEB
        fpp_i = float(np.clip(1.0 - (probs["TP"] + probs["PTP"] + probs["DTP"]), 0.0, 1.0))
        nfpp_i = float(np.clip(probs["NTP"] + probs["NEB"], 0.0, 1.0))
        fpp_samples.append(fpp_i)
        nfpp_samples.append(nfpp_i)
        for s in TRICERATOPS_SCENARIOS:
            accum[s] += probs[s]

    mean_probs = {s: accum[s] / n_draws for s in TRICERATOPS_SCENARIOS}
    fpp_p16, fpp_p50, fpp_p84 = [
        float(v) for v in np.percentile(fpp_samples, [15.865, 50.0, 84.135])
    ]
    nfpp_p50 = float(np.median(nfpp_samples))

    # Strict unambiguous status decision table:
    if fpp_p50 >= 0.50 or nfpp_p50 >= 0.10:
        status: CheckStatus = "FAIL"
        score = 0.0
    elif (
        (0.015 <= fpp_p50 < 0.50)
        or (1e-3 <= nfpp_p50 < 0.10)
        or (not has_high_res_imaging)
        or is_giant_degen
    ):
        status = "WARN"
        score = 0.65 if fpp_p50 < 0.05 else 0.35
    else:
        status = "PASS"
        score = 1.0

    caveats: list[str] = ["FPP_INDICATIVE (periodic-TOI calibration)"]
    if not has_high_res_imaging:
        caveats.append("no high-res imaging contrast curve")
    if is_giant_degen:
        caveats.append(f"giant-planet/BD/M-dwarf radius degeneracy (Rp={rp_est:.2f} R_J; RV required)")

    explanation = (
        f"Indicative period-marginalized FPP={fpp_p50:.4f} [P16={fpp_p16:.4f}, P84={fpp_p84:.4f}], "
        f"NFPP={nfpp_p50:.4e} across {n_draws} period draws; "
        f"unresolved bound ceiling P(PEB+SEB)={mean_probs['PEB'] + mean_probs['SEB']:.4f}. "
        f"Caveats: {'; '.join(caveats)}."
    )

    return CheckResult(
        name="fpp_indicative",
        status=status,
        score=score,
        metrics={
            "validation_tier": "FPP_INDICATIVE",
            "requires_rv_for_confirmation": True,
            "has_high_res_imaging": bool(has_high_res_imaging),
            "fpp_p16": fpp_p16,
            "fpp_p50": fpp_p50,
            "fpp_p84": fpp_p84,
            "nfpp_p50": nfpp_p50,
            "p_tp": float(mean_probs["TP"]),
            "p_eb": float(mean_probs["EB"] + mean_probs["EBx2P"]),
            "p_ptp_stp": float(mean_probs["PTP"] + mean_probs["STP"]),
            "p_peb_seb": float(mean_probs["PEB"] + mean_probs["SEB"]),
            "p_dtp_btp": float(mean_probs["DTP"] + mean_probs["BTP"]),
            "p_deb_beb": float(mean_probs["DEB"] + mean_probs["BEB"]),
            "p_ntp_neb": float(mean_probs["NTP"] + mean_probs["NEB"]),
            "n_period_draws": int(n_draws),
            "backend": backend,
        },
        explanation=explanation,
    )
