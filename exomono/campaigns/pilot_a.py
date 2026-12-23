"""Pilot A: Gaia DR4 Astrometric x TESS Targeted Conjunction Sweep (Phase 5)."""

from __future__ import annotations

from concurrent import futures
import datetime
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats

from exomono import config
from exomono.agent.protocol import build_skeptic_packet
from exomono.agent.skeptic import run_skeptic_review
from exomono.campaigns.pipeline_steps import (
    CampaignCheckpoint,
    build_chromaticity_and_packet_summaries,
    extract_other_sector_raw_series,
    gather_candidate_telemetry,
    persist_vetting_results_for_candidate,
    render_candidate_dossier_bundle,
    run_fast_prefilter_checks,
    run_vetting_gauntlet_for_candidate,
)
from exomono.data import gaia_dr4, tess
from exomono.data.archives import ArchiveClient
from exomono.detect import astrometry_predict as ap
from exomono.detect import detrend, duotransit, matched_filter
from exomono.report.dossier import DossierData, build_triage_index_html
from exomono.storage import cache_manager, db
from exomono.vet import gaia_vet, instrumental
from exomono.vet.schema import CheckResult, aggregate_status

# Nominal TESS Sector 1 start epoch (BTJD) and average extended-mission sector cadence.
_TESS_SECTOR1_START_BTJD = 1325.3
_TESS_SECTOR_LEN_DAYS = 27.3

# Empirical TESS Sector 1-109 [start_btjd, end_btjd] intervals measured from TESS data
# (accounts for 55-57 d Sectors 97-98, short Sector 78, and actual orbit boundaries;
# avoids up to 36-day linear drift at Sectors 86-109).
_TESS_SECTOR_BTJD_BOUNDS: dict[int, tuple[float, float]] = {
    1: (1325.33, 1353.16), 2: (1354.12, 1381.49), 3: (1382.04, 1409.39),
    4: (1410.90, 1436.85), 5: (1437.99, 1464.27), 6: (1468.29, 1490.04),
    7: (1491.64, 1516.08), 8: (1517.35, 1542.00), 9: (1543.24, 1568.45),
    10: (1569.45, 1595.66), 11: (1596.78, 1623.90), 12: (1624.97, 1652.87),
    13: (1653.93, 1682.35), 14: (1683.37, 1710.18), 15: (1711.39, 1737.39),
    16: (1738.66, 1763.31), 17: (1764.68, 1789.70), 18: (1790.68, 1815.01),
    19: (1816.10, 1841.14), 20: (1842.51, 1868.81), 21: (1870.45, 1897.76),
    22: (1899.31, 1926.50), 23: (1928.12, 1954.87), 24: (1955.80, 1982.26),
    25: (1983.65, 2009.28), 26: (2010.28, 2035.11), 27: (2036.28, 2060.65),
    28: (2061.86, 2087.10), 29: (2088.24, 2114.43), 30: (2115.88, 2143.22),
    31: (2144.51, 2169.95), 32: (2174.23, 2200.23), 33: (2201.74, 2227.57),
    34: (2228.76, 2254.06), 35: (2254.99, 2279.98), 36: (2280.91, 2305.99),
    37: (2307.24, 2332.58), 38: (2333.85, 2360.56), 39: (2361.78, 2389.72),
    40: (2390.66, 2418.86), 41: (2419.99, 2446.58), 42: (2447.69, 2473.16),
    43: (2474.17, 2498.89), 44: (2500.19, 2524.44), 45: (2525.51, 2550.63),
    46: (2551.57, 2578.70), 47: (2579.81, 2606.94), 48: (2607.93, 2635.99),
    49: (2637.47, 2664.32), 50: (2665.28, 2691.51), 51: (2692.95, 2717.53),
    52: (2718.63, 2743.07), 53: (2743.99, 2768.97), 54: (2769.90, 2796.13),
    55: (2797.10, 2824.26), 56: (2825.26, 2853.14), 57: (2853.35, 2882.12),
    58: (2882.33, 2910.05), 59: (2910.26, 2936.69), 60: (2936.90, 2962.59),
    61: (2962.80, 2988.23), 62: (2988.44, 3014.15), 63: (3014.37, 3040.90),
    64: (3041.11, 3068.03), 65: (3068.74, 3096.59), 66: (3097.68, 3126.43),
    67: (3126.64, 3154.40), 68: (3154.61, 3182.14), 69: (3182.35, 3208.14),
    70: (3208.36, 3233.82), 71: (3234.03, 3259.97), 72: (3260.18, 3285.59),
    73: (3285.80, 3312.65), 74: (3312.86, 3339.56), 75: (3339.78, 3367.48),
    76: (3367.69, 3394.77), 77: (3395.49, 3423.55), 78: (3434.27, 3449.62),
    79: (3452.54, 3479.68), 80: (3479.89, 3506.34), 81: (3506.55, 3533.18),
    82: (3533.39, 3559.25), 83: (3559.43, 3584.38), 84: (3584.59, 3610.34),
    85: (3610.55, 3636.05), 86: (3636.26, 3662.83), 87: (3663.04, 3689.94),
    88: (3690.15, 3717.93), 89: (3718.14, 3746.95), 90: (3747.16, 3775.08),
    91: (3775.29, 3802.76), 92: (3802.97, 3829.65), 93: (3829.86, 3856.05),
    94: (3856.26, 3882.12), 95: (3882.33, 3907.56), 96: (3907.77, 3933.45),
    97: (3933.66, 3988.29), 98: (3988.50, 4045.90), 99: (4046.11, 4073.78),
    100: (4073.99, 4100.47), 101: (4100.68, 4126.81), 102: (4127.02, 4151.77),
    103: (4152.03, 4178.37), 104: (4178.58, 4205.20), 105: (4205.41, 4233.07),
    106: (4233.43, 4261.88), 107: (4262.09, 4290.78), 108: (4290.99, 4318.35),
    109: (4318.55, 4345.28),
}


def tess_sector_btjd_interval(sector: int) -> tuple[float, float]:
    """Return accurate (start_btjd, end_btjd) for a TESS sector."""
    sec = int(sector)
    if sec in _TESS_SECTOR_BTJD_BOUNDS:
        return _TESS_SECTOR_BTJD_BOUNDS[sec]
    if sec > 109:
        last_end = _TESS_SECTOR_BTJD_BOUNDS[109][1]
        start = last_end + (sec - 110) * _TESS_SECTOR_LEN_DAYS
        return (start, start + _TESS_SECTOR_LEN_DAYS)
    start = _TESS_SECTOR1_START_BTJD + (sec - 1) * _TESS_SECTOR_LEN_DAYS
    return (start, start + _TESS_SECTOR_LEN_DAYS)


class ModeACandidateResult(BaseModel):
    """Result record for one Gaia DR4 orbit hitting a TESS window in Pilot A / Mode A v2."""

    candidate_id: str
    source_id: int
    tic_id: int
    sector: int
    mass_tier: str = "unknown"
    companion_mass_mjup: float | None = None
    transit_prob_posterior: float
    tess_coverage_prob: float = 0.0
    window_t_conj_btjd: float
    window_half_width_days: float
    in_tess_years12: bool
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr_red: float
    look_elsewhere_trials: int
    raw_p_value: float
    corrected_p_value: float
    duotransit_aliases_days: list[float] = Field(default_factory=list)
    duotransit_matches_gaia_period: bool = False
    aggregate_vetting_status: str
    skeptic_disposition: str
    dossier_html_path: str | None = None


class PilotAReport(BaseModel):
    """Campaign summary for Pilot A / Mode A v2."""

    created_utc: str
    is_live_gaia_query: bool
    n_orbits_queried: int
    n_tier1_orbits: int = 0
    n_tier2_orbits: int = 0
    n_orbits_passing_prob: int
    n_resolved_tic: int
    n_lightcurves_scanned: int
    n_dip_hits: int
    n_ccd_coincident_filtered: int = 0
    n_duotransit_pairs: int = 0
    n_survivors: int
    warnings: list[str] = Field(default_factory=list)
    hits: list[ModeACandidateResult] = Field(default_factory=list)


def compute_mode_a_look_elsewhere(
    snr_red: float,
    window_width_days: float,
    cfg: config.MatchedFilterConfig | None = None,
) -> tuple[int, float, float]:
    """Compute Mode A look-elsewhere trials N_trials,win and Sidak p-value."""
    mf_cfg = cfg or config.MatchedFilterConfig()
    dt_win = max(float(window_width_days), 0.1)
    n_ing = max(len(mf_cfg.ingress_fractions), 1)
    trials = 0
    for dur_h in mf_cfg.durations_hours:
        d_days = max(float(dur_h) / 24.0, 0.01)
        step = max(mf_cfg.epoch_step_fraction * d_days, 1.0 / 96.0)
        trials += max(1, int(math.ceil(dt_win / step))) * n_ing
    trials = max(trials, 1)

    p_raw = float(stats.norm.sf(max(float(snr_red), 0.0)))
    if p_raw <= 0.0:
        p_corr = 0.0
    elif p_raw * trials < 1e-6:
        p_corr = float(min(1.0, p_raw * trials))
    else:
        p_corr = float(1.0 - ((1.0 - min(p_raw, 1.0 - 1e-16)) ** trials))
    return trials, p_raw, p_corr


def compute_tess_window_coverage_prob(
    vis: Sequence[tess.TessSectorVisibility],
    windows: Sequence[ap.ConjunctionWindow],
) -> float:
    """Compute MC-draw-consistent P(>=1 TESS sector covers predicted +/-3 sigma conjunction window).

    Uses correlated truncated-Gaussian phase draws per orbital branch (avoiding the
    false independence assumption across multiple orbit cycles of the same branch)
    against merged TESS sector BTJD intervals.
    """
    all_secs = sorted({int(v.sector) for v in vis if int(v.sector) > 0})
    if not all_secs or not windows:
        return 0.0

    # Merge contiguous/overlapping TESS sector intervals so probabilities never double-count.
    raw_intervals = [tess_sector_btjd_interval(sec) for sec in all_secs]
    merged: list[tuple[float, float]] = []
    for lo, hi in sorted(raw_intervals):
        if merged and lo <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))

    by_branch: dict[str, list[ap.ConjunctionWindow]] = {}
    for win in windows:
        by_branch.setdefault(win.label, []).append(win)

    if not by_branch:
        return 0.0

    # Equal-probability quantile draws of standard normal truncated to [-3, +3].
    cdf_lo = float(stats.norm.cdf(-3.0))
    cdf_hi = float(stats.norm.cdf(3.0))
    n_q = 201
    u_grid = np.linspace(cdf_lo + (cdf_hi - cdf_lo) / (2.0 * n_q), cdf_hi - (cdf_hi - cdf_lo) / (2.0 * n_q), n_q)
    z_draws = stats.norm.ppf(u_grid)

    branch_covs: list[tuple[float, float]] = []
    for branch_wins in by_branch.values():
        covered = np.zeros(n_q, dtype=bool)
        for win in branch_wins:
            sig = max(float(win.t_conj_err_days), 0.25)
            t_draws = float(win.t_conj_btjd) + sig * z_draws
            for s_lo, s_hi in merged:
                covered |= (t_draws >= s_lo) & (t_draws <= s_hi)
        p_hit_any = float(np.clip(np.mean(covered), 0.0, 1.0))
        w_bp = float(np.mean([max(float(w.branch_transit_prob), 0.0) for w in branch_wins]))
        branch_covs.append((p_hit_any, w_bp))

    total_w = sum(w for _, w in branch_covs)
    if total_w > 0.0:
        return float(np.clip(sum(p * w for p, w in branch_covs) / total_w, 0.0, 1.0))
    return float(np.mean([p for p, _ in branch_covs]))


def match_sectors_to_windows(
    vis: Sequence[tess.TessSectorVisibility],
    windows: Sequence[ap.ConjunctionWindow],
    max_sectors: int | None = None,
    require_window_overlap: bool = True,
) -> list[int]:
    """Intersect predicted conjunction windows against ALL TESS sector epochs, prioritizing Years 1-2.

    When `require_window_overlap=True` (default), returns `[]` if zero TESS sectors
    overlap any predicted conjunction window (never silently falling back to unrelated sectors).
    """
    all_secs = sorted({v.sector for v in vis})
    if not all_secs:
        return []
    matched: list[int] = []
    for sec in all_secs:
        raw_start, raw_end = tess_sector_btjd_interval(sec)
        s_start = raw_start - 10.0
        s_end = raw_end + 10.0
        for win in windows:
            half_w = max(3.0 * win.t_conj_err_days, 1.5)
            w_lo = win.t_conj_btjd - half_w
            w_hi = win.t_conj_btjd + half_w
            if w_hi >= s_start and w_lo <= s_end:
                matched.append(sec)
                break
    if not matched:
        if require_window_overlap:
            return []
        pool = all_secs
    else:
        pool = matched
    y12 = [s for s in pool if s <= 26]
    later = [s for s in pool if s > 26]
    ordered = y12 + later
    if max_sectors is None:
        return ordered
    if len(ordered) < max_sectors and matched and not require_window_overlap:
        y12_all = [s for s in all_secs if s <= 26 and s not in ordered]
        other_all = [s for s in all_secs if s > 26 and s not in ordered]
        ordered.extend(y12_all + other_all)
    return ordered[:max_sectors]


def _opt_finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _estimate_host_radius_rsun(row: dict[str, Any], host_mass_msun: float) -> float:
    """Estimate host stellar radius (R_sun) from row metadata rather than defaulting blindly to 1.0."""
    for key in ("radius_rsun", "rad", "radius_gspphot"):
        r_v = _opt_finite(row.get(key))
        if r_v is not None and 0.08 <= r_v <= 50.0:
            return float(r_v)
    logg = _opt_finite(row.get("logg"))
    if logg is not None and 1.5 <= logg <= 5.5 and host_mass_msun > 0.05:
        # g = G M / R^2 -> R/R_sun = sqrt((M/M_sun) * 10^(4.438 - logg))
        r_est = math.sqrt(float(host_mass_msun) * (10.0 ** (4.438 - float(logg))))
        if math.isfinite(r_est):
            return float(np.clip(r_est, 0.1, 20.0))
    if abs(host_mass_msun - 1.0) > 1e-3 and 0.1 <= host_mass_msun <= 2.5:
        return float(np.clip(host_mass_msun ** 0.8, 0.1, 5.0))
    return 1.0


def row_to_gaia_orbit(row: dict[str, Any]) -> ap.GaiaAstrometricOrbit | None:
    """Convert a live Gaia DR4 TAP row (`gaia_exoplanet_candidates` JOIN `nss_two_body_orbit` + `nss_masses` + validation) into an orbit."""
    if any(row.get(k) is None for k in ("source_id", "ra", "dec", "period", "t_periastron")):
        return None
    try:
        period = float(row["period"])
        ecc_raw = _opt_finite(row.get("eccentricity"))
        ecc = 0.0 if ecc_raw is None else float(ecc_raw)
        if period <= 0.0 or not (0.0 <= ecc < 1.0):
            return None

        sol_type = str(row.get("solution_type") or "Orbital")
        has_ti = all(
            row.get(k) is not None
            for k in ("a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes")
        )
        has_campbell = all(
            row.get(k) is not None
            for k in ("semi_major_axis", "inclination", "arg_periastron", "pos_ascending_node")
        )
        if has_ti:
            a_ti = float(row["a_thiele_innes"])
            b_ti = float(row["b_thiele_innes"])
            f_ti = float(row["f_thiele_innes"])
            g_ti = float(row["g_thiele_innes"])
        elif has_campbell:
            a_ti_arr, b_ti_arr, f_ti_arr, g_ti_arr, _c_arr, _h_arr = ap.campbell_to_thiele_innes(
                float(row["semi_major_axis"]),
                math.radians(float(row["inclination"])),
                math.radians(float(row["arg_periastron"])),
                math.radians(float(row["pos_ascending_node"])),
            )
            a_ti, b_ti, f_ti, g_ti = float(a_ti_arr), float(b_ti_arr), float(f_ti_arr), float(g_ti_arr)
        else:
            return None

        def _clean_err(val: Any) -> float:
            fv = _opt_finite(val)
            if fv is None or abs(fv) >= 1e5:
                return 0.0
            return abs(fv)

        errs = [
            _clean_err(row.get("a_thiele_innes_error")),
            _clean_err(row.get("b_thiele_innes_error")),
            _clean_err(row.get("f_thiele_innes_error")),
            _clean_err(row.get("g_thiele_innes_error")),
            _clean_err(row.get("period_error")),
            _clean_err(row.get("eccentricity_error")),
            _clean_err(row.get("t_periastron_error")),
        ]
        cov_7x7: list[list[float]] | None = None
        if has_ti:
            cov_mat = gaia_dr4.extract_nss_orbit_subcovariance(
                row=row,
                target_params=(
                    "a_thiele_innes",
                    "b_thiele_innes",
                    "f_thiele_innes",
                    "g_thiele_innes",
                    "period",
                    "eccentricity",
                    "t_periastron",
                ),
                param_errors=errs,
            )
            if cov_mat is not None:
                cov_7x7 = cov_mat.tolist()

        # When Thiele-Innes constants are NULL (or carry zero/NULL errors) and Campbell elements
        # are populated (common in live DR4 Orbital / AstroSpectroSB1 / OrbitalPoorlyConstrained
        # rows), propagate Campbell uncertainties directly in MC sampling so inclination & omega
        # errors never collapse to 0.
        campbell_errors: list[float] | None = None
        campbell_cov_7x7: list[list[float]] | None = None
        semi_major_axis_mas = _opt_finite(row.get("semi_major_axis"))
        inclination_deg = _opt_finite(row.get("inclination"))
        arg_periastron_deg = _opt_finite(row.get("arg_periastron"))
        pos_ascending_node_deg = _opt_finite(row.get("pos_ascending_node"))
        raw_campbell_errs = [
            _clean_err(row.get("semi_major_axis_error")),
            _clean_err(row.get("inclination_error")),
            _clean_err(row.get("arg_periastron_error")),
            _clean_err(row.get("pos_ascending_node_error")),
            _clean_err(row.get("period_error")),
            _clean_err(row.get("eccentricity_error")),
            _clean_err(row.get("t_periastron_error")),
        ]
        ti_errs_missing = all(e == 0.0 for e in errs[:4])
        campbell_errs_present = any(e > 0.0 for e in raw_campbell_errs[:4])
        if has_campbell and ((not has_ti) or (ti_errs_missing and campbell_errs_present)):
            campbell_errors = raw_campbell_errs
            ccov_mat = gaia_dr4.extract_nss_orbit_subcovariance(
                row=row,
                target_params=(
                    "semi_major_axis",
                    "inclination",
                    "arg_periastron",
                    "pos_ascending_node",
                    "period",
                    "eccentricity",
                    "t_periastron",
                ),
                param_errors=campbell_errors,
            )
            if ccov_mat is not None:
                campbell_cov_7x7 = ccov_mat.tolist()

        # Resolve inferior vs superior conjunction for AstroSpectroSB1 (which has RV
        # semi_amplitude_primary + arg_periastron breaking the 180-deg astrometric degeneracy
        # even though c_thiele_innes / h_thiele_innes do not exist in Gaia DR4).
        c_ti = _opt_finite(row.get("c_thiele_innes"))
        h_ti = _opt_finite(row.get("h_thiele_innes"))
        k1_rv = _opt_finite(row.get("semi_amplitude_primary"))
        conj_resolved = bool(
            (c_ti is not None and h_ti is not None)
            or (
                sol_type == "AstroSpectroSB1"
                and arg_periastron_deg is not None
                and k1_rv is not None
                and k1_rv > 0.0
            )
        )

        a0_mas = semi_major_axis_mas
        if a0_mas is None:
            a0_inv, _inc, _w, _O = ap.thiele_innes_to_campbell(a_ti, b_ti, f_ti, g_ti)
            a0_mas = float(a0_inv)

        parallax_mas = _opt_finite(row.get("parallax")) or _opt_finite(row.get("gs_parallax"))
        host_mass = (
            _opt_finite(row.get("m1"))
            or _opt_finite(row.get("mass_primary"))
            or _opt_finite(row.get("m1_g_rp_eem"))
            or 1.0
        )
        if host_mass <= 0.05:
            host_mass = 1.0
        host_radius = _estimate_host_radius_rsun(row, host_mass)

        # Units (verified against live DR4 schemas):
        # - `nss_masses.m2` / `mass_secondary`: solMass
        # - `nss_orbital_alternative_validation_criteria_k1_a0.m2_dark`: jupiterMass (DO NOT multiply by 1047.56!)
        nss_m2_msun = _opt_finite(row.get("m2"))
        if nss_m2_msun is None:
            nss_m2_msun = _opt_finite(row.get("mass_secondary"))
        val_m2_dark_mj = _opt_finite(row.get("m2_dark"))

        adopted_mj, _dark_mj = ap.estimate_astrometric_companion_mass_mjup(
            a0_mas=a0_mas,
            parallax_mas=parallax_mas,
            period_days=period,
            host_mass_msun=host_mass,
            nss_mass_secondary_msun=nss_m2_msun,
            val_m2_dark_mjup=val_m2_dark_mj,
        )
        nss_m2_mj = (
            float(nss_m2_msun * (ap.M_SUN_KG / ap.M_JUP_KG))
            if (nss_m2_msun is not None and nss_m2_msun > 0.0)
            else None
        )
        mass_tier = ap.classify_companion_mass_tier(adopted_mj)

        return ap.GaiaAstrometricOrbit(
            source_id=int(row["source_id"]),
            tic_id=int(row["tic_id"]) if row.get("tic_id") is not None else None,
            ra_deg=float(row["ra"]),
            dec_deg=float(row["dec"]),
            solution_type=sol_type,
            a_thiele_mas=a_ti,
            b_thiele_mas=b_ti,
            f_thiele_mas=f_ti,
            g_thiele_mas=g_ti,
            c_thiele_au=c_ti,
            h_thiele_au=h_ti,
            semi_major_axis_mas=semi_major_axis_mas,
            inclination_deg=inclination_deg,
            arg_periastron_deg=arg_periastron_deg,
            pos_ascending_node_deg=pos_ascending_node_deg,
            campbell_errors=campbell_errors,
            campbell_covariance_7x7=campbell_cov_7x7,
            conjunction_resolved=conj_resolved,
            period_days=period,
            eccentricity=ecc,
            t_periastron_tcb_days=float(row["t_periastron"]),
            param_errors=errs,
            covariance_7x7=cov_7x7,
            host_mass_msun=host_mass,
            host_radius_rsun=host_radius,
            significance=_opt_finite(row.get("significance")),
            goodness_of_fit=_opt_finite(row.get("gof")),
            parallax_mas=parallax_mas,
            phot_g_mean_mag=_opt_finite(row.get("phot_g_mean_mag")),
            ruwe=_opt_finite(row.get("ruwe")),
            gaia_candidate_id=(
                str(row["gaia_candidate_id"]).strip()
                if row.get("gaia_candidate_id") not in (None, "")
                else None
            ),
            companion_mass_mjup=adopted_mj,
            nss_mass_secondary_mjup=nss_m2_mj,
            mass_tier=mass_tier,
        )
    except Exception:  # pylint: disable=broad-except
        return None


_SOLUTION_TYPE_PRIORITY: dict[str, int] = {
    "AstroSpectroSB1": 0,
    "Orbital": 1,
    "OrbitalAlternative": 2,
    "OrbitalPoorlyConstrained": 3,
}


def _deduplicate_dr4_candidate_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically pick the single best DR4 orbit+mass row per `source_id`.

    Resolves both multi-solution candidates (`Orbital;OrbitalAlternative`) and
    multi-row `nss_masses` joins without Cartesian fan-out.
    """
    grouped: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        sid_raw = r.get("source_id")
        if sid_raw is None:
            continue
        try:
            sid = int(sid_raw)
        except (TypeError, ValueError):
            continue
        grouped.setdefault(sid, []).append(r)

    def _row_rank(r: dict[str, Any]) -> tuple[int, int, float, float, float]:
        sol = str(r.get("solution_type") or "")
        sol_prio = _SOLUTION_TYPE_PRIORITY.get(sol, 9)
        has_m2 = 0 if (_opt_finite(r.get("m2")) is not None or _opt_finite(r.get("mass_secondary")) is not None) else 1
        hrd_p = _opt_finite(r.get("exoplanet_candidate_hrd_proba"))
        neg_hrd = -hrd_p if hrd_p is not None else 0.0
        fr = _opt_finite(r.get("fluxratio"))
        fr_key = fr if fr is not None else 0.0
        sig = _opt_finite(r.get("significance"))
        neg_sig = -sig if sig is not None else 0.0
        return (sol_prio, has_m2, neg_hrd, fr_key, neg_sig)

    best_rows: list[dict[str, Any]] = []
    for sid in sorted(grouped):
        cands = grouped[sid]
        cands.sort(key=_row_rank)
        best_rows.append(cands[0])
    return best_rows


def fetch_mode_a_orbits(
    gaia_client: gaia_dr4.GaiaDR4Client,
    max_orbits: int | None = None,
    min_period_days: float = 20.0,
    max_period_days: float = 3000.0,
    min_significance: float = 3.0,
    include_tier2_bd: bool = True,
    max_companion_mass_mjup: float = 80.0,
) -> tuple[list[ap.GaiaAstrometricOrbit], list[str]]:
    """Mode A v2 query: ALL unclaimed `gaia_exoplanet_candidates` joined with NSS orbits, masses & validation.

    Replaces the legacy `nss_two_body_orbit ORDER BY significance DESC` fallback
    (which pulled stellar binaries first). Deduplicates multi-solution rows per
    `source_id` using deterministic priority (`AstroSpectroSB1 > Orbital > OrbitalAlternative > OrbitalPoorlyConstrained`),
    splits surviving edge-on candidates into Tier-1 Planets (<13 M_J) and Tier-2 Substellar
    Brown Dwarfs (13-80 M_J), and rejects stellar binaries (>= 80 M_J) and luminous SB2s.
    """
    rows, warnings = gaia_client.fetch_unclaimed_exoplanet_candidates(
        min_period_days=min_period_days,
        max_period_days=max_period_days,
        min_significance=min_significance,
        edge_on_only=True,
        only_unclaimed=True,
        max_rows=20000,
    )

    dedup_rows = _deduplicate_dr4_candidate_rows(rows)
    orbits: list[ap.GaiaAstrometricOrbit] = []
    mass_cap = float(max_companion_mass_mjup) if include_tier2_bd else min(13.0, float(max_companion_mass_mjup))
    for r in dedup_rows:
        orb = row_to_gaia_orbit(r)
        if orb is None:
            continue
        # Companion mass cut: reject stellar binaries (>= 80 M_J) and optionally Tier-2 BDs.
        if orb.companion_mass_mjup is not None and orb.companion_mass_mjup >= mass_cap:
            continue
        orbits.append(orb)

    # Prefer Tier-1 planets ahead of Tier-2 brown dwarfs before TESS coverage ranking.
    tier_order = {"tier1_planet": 0, "unknown": 1, "tier2_brown_dwarf": 2, "stellar": 3}
    orbits.sort(key=lambda o: (tier_order.get(o.mass_tier, 9), o.companion_mass_mjup or 999.0))
    if max_orbits is not None and max_orbits > 0:
        return orbits[:max_orbits], warnings
    return orbits, warnings


_IGNORED_TOI_DISPOSITIONS = frozenset({"FP", "FA", "APC"})


def _fetch_bulk_known_toi_records(
    archive_client: ArchiveClient | None,
) -> tuple[dict[int, list[dict[str, Any]]], list[str]]:
    """Fetch non-FP/FA ExoFOP TOI ephemerides grouped by TIC ID for orbit-aware exclusion.

    Does NOT skip known inner short-period TOI hosts or FP/FA dispositions when searching
    for outer Gaia DR4 astrometric companions.
    """
    warns: list[str] = []
    records: dict[int, list[dict[str, Any]]] = {}
    if archive_client is None:
        return records, warns
    try:
        toi_rows = archive_client.query_nasa_exoplanet_archive(
            "SELECT tid, pl_orbper, pl_tranmid, tfopwg_disp FROM toi WHERE tid IS NOT NULL"
        )
        for tr in toi_rows:
            raw_tid = tr.get("tid")
            if raw_tid in (None, ""):
                continue
            disp = str(tr.get("tfopwg_disp") or "").strip().upper()
            if disp in _IGNORED_TOI_DISPOSITIONS:
                continue
            try:
                tid = int(raw_tid)
            except (TypeError, ValueError):
                continue
            per = _opt_finite(tr.get("pl_orbper"))
            tmid = _opt_finite(tr.get("pl_tranmid"))
            t0_btjd = (tmid - 2457000.0) if (tmid is not None and tmid > 2400000.0) else tmid
            records.setdefault(tid, []).append(
                {"period_days": per, "t0_btjd": t0_btjd, "disp": disp}
            )
    except Exception as exc:  # pylint: disable=broad-except
        warns.append(f"Bulk TOI exclusion fetch failed: {exc}")
    return records, warns


def _orbit_matches_known_toi(
    pred: ap.ModeAPrediction,
    toi_entries: Sequence[dict[str, Any]],
) -> bool:
    """Return True only if a non-FP/FA TOI matches the Gaia DR4 outer orbit's period or conjunction window."""
    if not toi_entries:
        return False
    p_gaia = float(pred.period_days)
    for entry in toi_entries:
        disp = str(entry.get("disp") or entry.get("tfopwg_disp") or "").strip().upper()
        if disp in _IGNORED_TOI_DISPOSITIONS:
            continue
        p_toi = _opt_finite(entry.get("period_days") if entry.get("period_days") is not None else entry.get("period"))
        if p_toi is not None and p_toi > 0.0 and p_gaia > 0.0:
            ratio = p_toi / p_gaia
            # Match fundamental period within 25% or 2x/0.5x harmonic within 10%.
            if 0.75 <= ratio <= 1.25 or 0.45 <= ratio <= 0.55 or 1.80 <= ratio <= 2.20:
                return True
            # Known inner/unrelated period TOI: do NOT exclude the outer Gaia DR4 orbit by t0 coincidence.
            continue
        t0_toi = _opt_finite(entry.get("t0_btjd"))
        if t0_toi is not None:
            for win in pred.windows:
                half_w = max(3.0 * win.t_conj_err_days, 1.5)
                if abs(float(t0_toi) - float(win.t_conj_btjd)) <= half_w:
                    return True
    return False


def _load_db_scanned_tics(store: db.ExoMonoDB) -> set[int]:
    """Return TIC IDs already recorded in `targets` or `candidates` for `--skip_db_targets`."""
    scanned: set[int] = set()
    with store.lock:
        for table in ("targets", "candidates"):
            rows = store.connection.execute(f"SELECT DISTINCT tic_id FROM {table}").fetchall()
            for r in rows:
                if r[0] is not None:
                    scanned.add(int(r[0]))
    return scanned


def run_pilot_a_sweep(
    output_dir: str | Path,
    cfg: config.PipelineConfig | None = None,
    orbits: Sequence[ap.GaiaAstrometricOrbit] | None = None,
    max_targets: int | None = 15,
    n_mc_samples: int = 100_000,
    gaia_client: gaia_dr4.GaiaDR4Client | None = None,
    archive_client: ArchiveClient | None = None,
    tic_resolver: Callable[[int, float, float], int | None] | None = None,
    sector_predictor: Callable[[float, float], list[tess.TessSectorVisibility]] | None = None,
    lc_fetcher: Callable[[int, Sequence[int] | None], list[tess.TessLightCurveData]] | None = None,
    offline: bool = False,
    resume: bool = False,
    fast_prefilter: bool = True,
    max_workers: int = 1,
    include_tier2_bd: bool = True,
    skip_db_targets: bool = False,
    exclude_known_tois: bool = True,
    known_toi_tics: set[int] | None = None,
) -> PilotAReport:
    """Execute Mode A v2 (All-Catalogue Unclaimed Gaia DR4 Planetary/BD Orbits x ALL TESS Sectors)."""
    cfg = cfg or config.PipelineConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dossier_dir = out_dir / "pilot_a_dossiers"
    checkpoint = CampaignCheckpoint(
        out_dir / "pilot_a_checkpoint.json",
        out_dir / "pilot_a_survivor_packets.json",
    )
    if resume:
        checkpoint.load()

    warnings: list[str] = []
    is_live = orbits is None and not offline

    with db.ExoMonoDB(cfg.db_path) as store:
        cache = cache_manager.TieredCacheManager(
            cache_dir=cfg.cache_dir,
            db=store,
            max_bytes=int(cfg.cache_max_gb * 1024**3),
        )
        own_g = gaia_client is None and not offline
        g_cli = gaia_client or (gaia_dr4.GaiaDR4Client(cache=cache, timeout_sec=60.0) if not offline else None)
        own_a = archive_client is None and not offline
        a_cli = archive_client or (ArchiveClient(timeout_sec=30.0) if not offline else None)
        t_cli = tess.TessClient(cache=cache) if lc_fetcher is None else None

        db_scanned_tics: set[int] = _load_db_scanned_tics(store) if skip_db_targets else set()
        excluded_toi_tics: set[int] = set(known_toi_tics) if known_toi_tics is not None else set()
        known_toi_records: dict[int, list[dict[str, Any]]] = {}
        if known_toi_tics is None and exclude_known_tois and not offline and orbits is None:
            known_toi_records, toi_warns = _fetch_bulk_known_toi_records(a_cli)
            warnings.extend(toi_warns)

        try:
            if orbits is not None:
                orbit_list = (
                    list(orbits)[:max_targets]
                    if (max_targets is not None and max_targets >= 0)
                    else list(orbits)
                )
            elif offline:
                orbit_list = []
                warnings.append("Pilot A offline mode with no supplied orbits.")
            else:
                assert g_cli is not None
                orbit_list, q_warns = fetch_mode_a_orbits(
                    g_cli,
                    max_orbits=None,
                    include_tier2_bd=include_tier2_bd,
                )
                warnings.extend(q_warns)

            n_tier1 = sum(1 for o in orbit_list if o.mass_tier == "tier1_planet")
            n_tier2 = sum(1 for o in orbit_list if o.mass_tier == "tier2_brown_dwarf")

            # Pre-filter edge-on orbits (|cos i| < 0.25) before 100k MC draws, then compute
            # MC transit probabilities + exact MC-draw-consistent TESS sector coverage for ranking.
            pred_vis_map: dict[int, list[tess.TessSectorVisibility]] = {}
            vis_failed_sids: set[int] = set()
            predictions: list[ap.ModeAPrediction] = []
            for orb in orbit_list:
                if orb.inclination_deg is not None:
                    inc_deg = float(orb.inclination_deg)
                    inc_rad = math.radians(inc_deg)
                else:
                    _a0, inc_rad_arr, _w, _O = ap.thiele_innes_to_campbell(
                        orb.a_thiele_mas, orb.b_thiele_mas, orb.f_thiele_mas, orb.g_thiele_mas
                    )
                    inc_rad = float(inc_rad_arr)
                    inc_deg = float(math.degrees(inc_rad))
                if abs(math.cos(inc_rad)) >= 0.25 and not (75.0 <= inc_deg <= 105.0):
                    continue
                try:
                    vis_o = (
                        sector_predictor(orb.ra_deg, orb.dec_deg)
                        if sector_predictor is not None
                        else tess.predict_tess_sectors(orb.ra_deg, orb.dec_deg)
                    )
                except Exception as exc:  # pylint: disable=broad-except
                    warnings.append(f"Sector predict failed for source {orb.source_id}: {exc}")
                    vis_o = []
                    vis_failed_sids.add(orb.source_id)
                pred_vis_map[orb.source_id] = vis_o
                sec_intervals = [
                    tess_sector_btjd_interval(s)
                    for s in sorted({int(v.sector) for v in vis_o if int(v.sector) > 0})
                ]
                pred = ap.predict_transit_windows(
                    orb,
                    n_samples=n_mc_samples,
                    tess_sector_intervals=sec_intervals if sec_intervals else None,
                )
                if pred.transit_prob_posterior < cfg.matched_filter.min_transit_prob_mode_a:
                    continue
                p_cov = float(pred.tess_coverage_prob) if sec_intervals else 0.0
                ranked_score = float(pred.transit_prob_posterior * p_cov)
                predictions.append(
                    pred.model_copy(
                        update={
                            "tess_coverage_prob": p_cov,
                            "priority_score": ranked_score,
                        }
                    )
                )

            # Rank strictly by P(transit) * P(>=1 TESS sector covers predicted conjunction),
            # with Tier-1 planets preferred on ties.
            predictions.sort(
                key=lambda p: (
                    p.priority_score,
                    1 if p.mass_tier == "tier1_planet" else 0,
                    p.transit_prob_posterior,
                ),
                reverse=True,
            )

            n_resolved_tic = checkpoint.counters.get("n_resolved_tic", 0) if resume else 0
            n_lcs_scanned = checkpoint.counters.get("n_lcs_scanned", 0) if resume else 0
            n_ccd_coinc_filtered = checkpoint.counters.get("n_ccd_coincident_filtered", 0) if resume else 0
            n_duotransit_pairs = checkpoint.counters.get("n_duotransit_pairs", 0) if resume else 0
            hits: list[ModeACandidateResult] = (
                [ModeACandidateResult.model_validate(h) for h in checkpoint.hits]
                if resume
                else []
            )
            triage_entries: list[tuple[DossierData, str]] = []
            n_prefiltered = 0
            eff_workers = max(1, int(max_workers))

            # Select active target batch respecting max_targets and checkpoint resume.
            # Resolve TIC IDs & apply DB/TOI exclusions BEFORE downloading TESS light curves
            # so Pass 1 never wastes MAST downloads on targets exceeding max_targets.
            todo_preds = [
                p for p in predictions if not (resume and checkpoint.is_done(str(p.source_id)))
            ]
            budget = (
                max(0, int(max_targets) - n_resolved_tic)
                if (orbits is None and max_targets is not None and max_targets >= 0)
                else len(todo_preds)
            )
            eligible_items: list[tuple[ap.ModeAPrediction, int, list[int] | None]] = []
            pre_scan_results: list[dict[str, Any]] = []
            for pred in todo_preds:
                if len(eligible_items) >= budget:
                    break
                if not pred.windows:
                    pre_scan_results.append(
                        {"pred": pred, "mark_done": True, "resolved_tic": False, "n_lcs_scanned": 0, "warnings": [], "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                    )
                    continue
                if pred.source_id in vis_failed_sids:
                    # Sector prediction failed transiently: do NOT mark done in checkpoint.
                    pre_scan_results.append(
                        {"pred": pred, "mark_done": False, "resolved_tic": False, "n_lcs_scanned": 0, "warnings": [], "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                    )
                    continue
                vis = pred_vis_map.get(pred.source_id, [])
                if not vis:
                    pre_scan_results.append(
                        {"pred": pred, "mark_done": True, "resolved_tic": False, "n_lcs_scanned": 0, "warnings": [], "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                    )
                    continue
                vis_sectors = match_sectors_to_windows(
                    vis, pred.windows, max_sectors=None, require_window_overlap=True
                )
                if not vis_sectors:
                    pre_scan_results.append(
                        {"pred": pred, "mark_done": True, "resolved_tic": False, "n_lcs_scanned": 0, "warnings": [], "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                    )
                    continue
                tic_id = pred.tic_id
                tic_failed = False
                tic_warns: list[str] = []
                if tic_id is None:
                    try:
                        if tic_resolver is not None:
                            tic_id = tic_resolver(pred.source_id, pred.ra_deg, pred.dec_deg)
                        elif not offline:
                            tic_id = gaia_dr4.resolve_tic_id(
                                pred.source_id, pred.ra_deg, pred.dec_deg
                            )
                    except Exception as exc:  # pylint: disable=broad-except
                        tic_warns.append(f"TIC resolve failed for {pred.source_id}: {exc}")
                        tic_id = None
                        tic_failed = True
                if tic_id is None:
                    pre_scan_results.append(
                        {"pred": pred, "mark_done": (not tic_failed), "resolved_tic": False, "n_lcs_scanned": 0, "warnings": tic_warns, "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                    )
                    continue
                if skip_db_targets and int(tic_id) in db_scanned_tics:
                    pre_scan_results.append(
                        {"pred": pred, "tic_id": tic_id, "mark_done": True, "resolved_tic": False, "skipped": True, "n_lcs_scanned": 0, "warnings": tic_warns, "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                    )
                    continue
                if (excluded_toi_tics and int(tic_id) in excluded_toi_tics) or (
                    known_toi_records
                    and int(tic_id) in known_toi_records
                    and _orbit_matches_known_toi(pred, known_toi_records[int(tic_id)])
                ):
                    pre_scan_results.append(
                        {"pred": pred, "tic_id": tic_id, "mark_done": True, "resolved_tic": False, "skipped": True, "n_lcs_scanned": 0, "warnings": tic_warns, "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                    )
                    continue
                eligible_items.append((pred, int(tic_id), vis_sectors))

            # ---------------- Pass 1: Fetch ALL overlapping TESS sectors, scan & collect CCD events ----------------
            def _scan_one_prediction(entry: tuple[ap.ModeAPrediction, int, list[int] | None]) -> dict[str, Any]:
                pred, tic_id, vis_sectors = entry
                local_warnings: list[str] = []
                vis = pred_vis_map.get(pred.source_id, [])
                vis_by_sec = {v.sector: v for v in vis}

                lc_fetch_failed = False
                try:
                    if lc_fetcher is not None:
                        lcs = lc_fetcher(tic_id, vis_sectors)
                    elif not offline and t_cli is not None and vis_sectors:
                        # Restore deduplicate_per_sector=True in Pass 1 (avoiding 3-4x redundant
                        # downloads); secondary pipelines are fetched lazily in Pass 2 only for survivors.
                        lcs = t_cli.fetch_lightcurves(
                            tic_id=tic_id,
                            authors=("SPOC", "TESS-SPOC", "QLP", "TGLC"),
                            sectors=vis_sectors,
                            deduplicate_per_sector=True,
                        )
                    else:
                        lcs = []
                except Exception as exc:  # pylint: disable=broad-except
                    local_warnings.append(f"TESS fetch failed for TIC {tic_id}: {exc}")
                    lcs = []
                    lc_fetch_failed = True

                if lc_fetch_failed:
                    return {"pred": pred, "tic_id": tic_id, "mark_done": False, "resolved_tic": False, "n_lcs_scanned": 0, "warnings": local_warnings, "raw_hits": [], "ccd_events": [], "star_obs_times": []}
                if not lcs:
                    return {"pred": pred, "tic_id": tic_id, "mark_done": True, "resolved_tic": True, "n_lcs_scanned": 0, "warnings": local_warnings, "raw_hits": [], "ccd_events": [], "star_obs_times": []}

                # Pick best primary pipeline per sector (preferring 120s over 20s on author ties)
                # AND retain an independent secondary pipeline if custom lc_fetcher supplied multiple.
                auth_rank = {"SPOC": 0, "TESS-SPOC": 1, "QLP": 2, "TGLC": 3}
                lcs_by_sec: dict[int, list[tess.TessLightCurveData]] = {}
                for lc_item in lcs:
                    lcs_by_sec.setdefault(int(lc_item.sector), []).append(lc_item)
                best_by_sec: dict[int, tess.TessLightCurveData] = {}
                secondary_by_sec: dict[int, tess.TessLightCurveData] = {}
                for sec_num, items in lcs_by_sec.items():
                    items.sort(
                        key=lambda x: (
                            auth_rank.get(x.author.upper(), 9),
                            0 if abs(float(x.cadence_sec) - 120.0) < 5.0 else (1 if float(x.cadence_sec) > 0.0 else 2),
                            float(x.cadence_sec) if float(x.cadence_sec) > 0.0 else 1e9,
                        )
                    )
                    best_by_sec[sec_num] = items[0]
                    prim_fam = instrumental._pipeline_family(items[0].author)
                    indep_alt = next(
                        (alt for alt in items[1:] if instrumental._pipeline_family(alt.author) != prim_fam),
                        None,
                    )
                    if indep_alt is not None:
                        secondary_by_sec[sec_num] = indep_alt
                    else:
                        same_alt = next(
                            (alt for alt in items[1:] if alt.author.upper() != items[0].author.upper()),
                            None,
                        )
                        if same_alt is not None:
                            secondary_by_sec[sec_num] = same_alt

                local_lcs_scanned = 0
                raw_hits: list[dict[str, Any]] = []
                local_ccd_events: list[instrumental.CcdEvent] = []
                seen_hit_keys: set[tuple[int, int, float]] = set()
                star_obs_times: list[np.ndarray] = []

                for lc in best_by_sec.values():
                    raw_t = np.asarray(lc.time_btjd, dtype=float)
                    raw_f = np.asarray(lc.flux, dtype=float)
                    raw_fe = np.asarray(lc.flux_err, dtype=float)
                    raw_q = (
                        np.asarray(lc.quality, dtype=np.int64)
                        if len(lc.quality) == len(raw_t)
                        else np.zeros_like(raw_t, dtype=np.int64)
                    )
                    good = (
                        tess.quality_good_mask(raw_q)
                        & np.isfinite(raw_t)
                        & np.isfinite(raw_f)
                        & (raw_f > 0.0)
                    )
                    if int(np.sum(good)) < 20:
                        continue
                    local_lcs_scanned += 1
                    g_idx = np.where(good)[0]
                    g_ord = g_idx[np.argsort(raw_t[g_idx])]
                    t_good = raw_t[g_ord]
                    f_good = raw_f[g_ord]
                    fe_good = raw_fe[g_ord]
                    q_good = raw_q[g_ord]
                    star_obs_times.append(t_good)

                    raw_sap_bkg = np.asarray(lc.sap_bkg, dtype=float) if len(lc.sap_bkg) == len(raw_t) else None
                    raw_pos1 = np.asarray(lc.pos_corr1, dtype=float) if len(lc.pos_corr1) == len(raw_t) else None
                    raw_pos2 = np.asarray(lc.pos_corr2, dtype=float) if len(lc.pos_corr2) == len(raw_t) else None

                    det = detrend.detrend_lightcurve(t_good, f_good, cfg=cfg.detrend)
                    other_secs = extract_other_sector_raw_series(best_by_sec, lc.sector)
                    t_min, t_max = float(det.time_btjd[0]), float(det.time_btjd[-1])
                    vis_sec = vis_by_sec.get(lc.sector)
                    cam_id = vis_sec.camera if vis_sec is not None else 1
                    ccd_id = vis_sec.ccd if vis_sec is not None else 1

                    for win in pred.windows:
                        half_w = max(3.0 * win.t_conj_err_days, 1.5)
                        w_lo = win.t_conj_btjd - half_w
                        w_hi = win.t_conj_btjd + half_w
                        if w_hi < t_min or w_lo > t_max:
                            continue
                        overlap_width_days = max(0.1, min(w_hi, t_max) - max(w_lo, t_min))

                        cands = matched_filter.scan_single_transits(
                            time_btjd=det.time_btjd,
                            detrended_flux=det.detrended_flux,
                            cfg=cfg.matched_filter,
                            tic_id=tic_id,
                            sector=lc.sector,
                            min_snr=cfg.matched_filter.min_snr_targeted,
                            search_window_btjd=(w_lo, w_hi),
                        )
                        for hit in cands[:2]:
                            hkey = (tic_id, lc.sector, round(hit.t0_btjd, 1))
                            if hkey in seen_hit_keys:
                                continue
                            seen_hit_keys.add(hkey)
                            local_ccd_events.append(
                                instrumental.CcdEvent(
                                    tic_id=tic_id,
                                    sector=lc.sector,
                                    camera=cam_id,
                                    ccd=ccd_id,
                                    t0_btjd=hit.t0_btjd,
                                    duration_hours=hit.duration_hours,
                                )
                            )
                            med_f = float(np.nanmedian(f_good))
                            fe_norm = (fe_good / med_f) if med_f > 0 else fe_good
                            raw_hits.append(
                                {
                                    "tic_id": tic_id,
                                    "sector": lc.sector,
                                    "author": lc.author,
                                    "crowdsap": lc.crowdsap,
                                    "secondary_lc": secondary_by_sec.get(lc.sector),
                                    "hit": hit,
                                    "win": win,
                                    "half_w": half_w,
                                    "window_overlap_days": overlap_width_days,
                                    "det": det,
                                    "f_good": f_good,
                                    "fe_norm": fe_norm,
                                    "q_good": q_good,
                                    "raw_t": raw_t,
                                    "raw_f": raw_f,
                                    "raw_q": raw_q,
                                    "raw_sap_bkg": raw_sap_bkg,
                                    "raw_pos1": raw_pos1,
                                    "raw_pos2": raw_pos2,
                                    "other_secs": other_secs,
                                    "cam_id": cam_id,
                                    "ccd_id": ccd_id,
                                }
                            )

                return {
                    "pred": pred,
                    "tic_id": tic_id,
                    "mark_done": True,
                    "resolved_tic": True,
                    "n_lcs_scanned": local_lcs_scanned,
                    "warnings": local_warnings,
                    "raw_hits": raw_hits,
                    "ccd_events": local_ccd_events,
                    "star_obs_times": star_obs_times,
                }

            if eff_workers <= 1 or len(eligible_items) <= 1:
                scanned_eligible = [_scan_one_prediction(it) for it in eligible_items]
            else:
                with futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    scanned_eligible = list(pool.map(_scan_one_prediction, eligible_items))

            active_scans: list[dict[str, Any]] = list(pre_scan_results) + list(scanned_eligible)

            all_ccd_events: list[instrumental.CcdEvent] = []
            for sr in active_scans:
                all_ccd_events.extend(sr.get("ccd_events", []))

            # ---------------- Pass 2: Full Vetting Gauntlet (with batch CCD coincidence + Gaia epoch phot) ----------------
            def _vet_one_scan(scan_res: dict[str, Any]) -> dict[str, Any]:
                pred: ap.ModeAPrediction = scan_res["pred"]
                local_warnings = list(scan_res.get("warnings", []))
                prefiltered_items: list[dict[str, Any]] = []
                vetted_items: list[dict[str, Any]] = []
                local_ccd_killed = 0
                raw_hits = scan_res.get("raw_hits", [])
                star_obs_times: list[np.ndarray] = list(scan_res.get("star_obs_times", []))
                star_cache: dict[int, dict[str, Any]] = {}

                # Apply CCD-wide coincidence check BEFORE truncating to top 4 hits so
                # high-SNR scattered-light glitches never crowd out a real planet transit.
                non_ccd_hits: list[dict[str, Any]] = []
                for item in sorted(raw_hits, key=lambda x: x["hit"].snr_red, reverse=True):
                    hit = item["hit"]
                    tic_id = int(item["tic_id"])
                    sec = int(item["sector"])
                    ccd_chk = instrumental.check_ccd_coincidence(
                        t0_btjd=hit.t0_btjd,
                        sector=sec,
                        camera=item["cam_id"],
                        ccd=item["ccd_id"],
                        batch_events=all_ccd_events,
                        target_tic_id=tic_id,
                    )
                    if ccd_chk.status == "FAIL":
                        local_ccd_killed += 1
                        overlap_w = float(item.get("window_overlap_days", 2.0 * float(item["half_w"])))
                        trials, p_raw, p_corr = compute_mode_a_look_elsewhere(
                            hit.snr_red, window_width_days=overlap_w, cfg=cfg.matched_filter
                        )
                        prefiltered_items.append(
                            {
                                "cand_id": f"modea_tic{tic_id}_s{sec}_t{hit.t0_btjd:.2f}",
                                "tic_id": tic_id,
                                "sector": sec,
                                "hit": hit,
                                "pre_checks": [ccd_chk],
                                "win": item["win"],
                                "half_w": float(item["half_w"]),
                                "trials": trials,
                                "p_raw": p_raw,
                                "p_corr": p_corr,
                                "duotransit_aliases": [],
                                "duotransit_matches_gaia_period": False,
                            }
                        )
                    else:
                        non_ccd_hits.append(item)

                # Keep up to 4 top non-CCD-coincident hits per star (preserving multi-sector duotransit hits).
                raw_hits_sorted = non_ccd_hits[:4]
                for item in raw_hits_sorted:
                    tic_id = int(item["tic_id"])
                    sec = int(item["sector"])
                    hit = item["hit"]
                    win = item["win"]
                    half_w = float(item["half_w"])
                    overlap_w = float(item.get("window_overlap_days", 2.0 * half_w))
                    det = item["det"]
                    trials, p_raw, p_corr = compute_mode_a_look_elsewhere(
                        hit.snr_red,
                        window_width_days=overlap_w,
                        cfg=cfg.matched_filter,
                    )
                    cand_id = f"modea_tic{tic_id}_s{sec}_t{hit.t0_btjd:.2f}"

                    if fast_prefilter:
                        pre_checks, pre_status = run_fast_prefilter_checks(
                            tic_id=tic_id,
                            t0_btjd=hit.t0_btjd,
                            duration_hours=hit.duration_hours,
                            depth_ppm=hit.depth_ppm,
                            sector=sec,
                            time_btjd=det.time_btjd,
                            flux=det.detrended_flux,
                            flux_err=item["fe_norm"],
                            quality=item["q_good"],
                            raw_flux=item["f_good"],
                            raw_time_btjd=item["raw_t"],
                            raw_quality=item["raw_q"],
                            raw_flux_full=item.get("raw_f"),
                            reported_snr_red=hit.snr_red,
                            extra_sectors=item["other_secs"],
                            sap_bkg=item["raw_sap_bkg"],
                            pos_corr1=item["raw_pos1"],
                            pos_corr2=item["raw_pos2"],
                            ccd_events=all_ccd_events,
                            camera=item["cam_id"],
                            ccd=item["ccd_id"],
                            host_radius_rsun=None,
                            cfg=cfg,
                        )
                        if pre_status == "FAIL":
                            prefiltered_items.append(
                                {
                                    "cand_id": cand_id,
                                    "tic_id": tic_id,
                                    "sector": sec,
                                    "hit": hit,
                                    "pre_checks": pre_checks,
                                    "win": win,
                                    "half_w": half_w,
                                    "trials": trials,
                                    "p_raw": p_raw,
                                    "p_corr": p_corr,
                                    "duotransit_aliases": [],
                                    "duotransit_matches_gaia_period": False,
                                }
                            )
                            continue

                    telemetry = gather_candidate_telemetry(
                        tic_id=tic_id,
                        ra_deg=pred.ra_deg,
                        dec_deg=pred.dec_deg,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        sector=sec,
                        gaia_source_id=pred.source_id,
                        gaia_client=g_cli,
                        tess_client=t_cli,
                        cfg=cfg,
                        offline=offline,
                        star_cache=star_cache,
                    )
                    local_warnings.extend(telemetry.warnings)

                    vet_results, post = run_vetting_gauntlet_for_candidate(
                        tic_id=tic_id,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        sector=sec,
                        ra_deg=pred.ra_deg,
                        dec_deg=pred.dec_deg,
                        tmag=telemetry.tmag,
                        host_radius_rsun=telemetry.host_radius_rsun,
                        host_radius_err_rsun=telemetry.host_radius_err_rsun,
                        host_mass_msun=telemetry.host_mass_msun,
                        host_logg=telemetry.host_logg,
                        host_teff_k=telemetry.host_teff_k,
                        rho_star_cgs=telemetry.rho_star_cgs,
                        parallax_mas=telemetry.parallax_mas,
                        ruwe=telemetry.ruwe,
                        grvs_mag=telemetry.grvs_mag,
                        rv_scatter_kms=telemetry.rv_scatter_kms,
                        gaia_source_id=telemetry.gaia_source_id,
                        time_btjd=det.time_btjd,
                        flux=det.detrended_flux,
                        flux_err=item["fe_norm"],
                        quality=item["q_good"],
                        raw_flux=item["f_good"],
                        raw_time_btjd=item["raw_t"],
                        raw_quality=item["raw_q"],
                        raw_flux_full=item.get("raw_f"),
                        reported_snr_red=hit.snr_red,
                        extra_sectors=item["other_secs"],
                        sap_bkg=item["raw_sap_bkg"],
                        pos_corr1=item["raw_pos1"],
                        pos_corr2=item["raw_pos2"],
                        tpf_cube=telemetry.tpf_cube,
                        tpf_time_btjd=telemetry.tpf_time_btjd,
                        tpf_quality=telemetry.tpf_quality,
                        target_col=telemetry.target_col,
                        target_row=telemetry.target_row,
                        ccd_events=all_ccd_events,
                        camera=item["cam_id"],
                        ccd=item["ccd_id"],
                        gaia_neighbors=telemetry.gaia_neighbors,
                        queried_cone_arcsec=telemetry.queried_cone_arcsec,
                        epoch_rv=telemetry.epoch_rv,
                        epoch_astro=telemetry.epoch_astro,
                        epoch_phot=telemetry.epoch_phot,
                        archive_client=a_cli,
                        vizier_rows_by_catalog={} if offline else None,
                        has_high_res_imaging=telemetry.has_high_res_imaging,
                        primary_author=item["author"],
                        secondary_lc=item["secondary_lc"],
                        crowdsap=item.get("crowdsap"),
                        tess_client=t_cli if not offline else None,
                        cfg=cfg,
                    )

                    # Free second-transit check: evaluate Gaia DR4 epoch photometry directly over
                    # the Gaia astrometric orbital period +/- 2*sigma_P!
                    if telemetry.epoch_phot is not None and pred.period_days > 0.0:
                        r_gphot_orb = gaia_vet.check_gaia_epoch_photometry(
                            epoch_phot=telemetry.epoch_phot,
                            t0_btjd=hit.t0_btjd,
                            duration_hours=hit.duration_hours,
                            depth_ppm=hit.depth_ppm,
                            period_days=pred.period_days,
                            period_err_days=(
                                pred.period_error_days if pred.period_error_days > 0.0 else None
                            ),
                        )
                        vet_results.append(
                            CheckResult(
                                name="gaia_epoch_photometry_orbit_phase",
                                status=r_gphot_orb.status,
                                score=r_gphot_orb.score,
                                metrics=r_gphot_orb.metrics,
                                explanation=(
                                    f"[Gaia orbit P={pred.period_days:.2f}+/-{pred.period_error_days:.2f} d] "
                                    f"{r_gphot_orb.explanation}"
                                ),
                            )
                        )

                    vetted_items.append(
                        {
                            "cand_id": cand_id,
                            "tic_id": tic_id,
                            "sector": sec,
                            "hit": hit,
                            "telemetry": telemetry,
                            "vet_results": vet_results,
                            "post": post,
                            "det": det,
                            "f_good": item["f_good"],
                            "fe_norm": item["fe_norm"],
                            "q_good": item["q_good"],
                            "win": win,
                            "half_w": half_w,
                            "trials": trials,
                            "p_raw": p_raw,
                            "p_corr": p_corr,
                            "duotransit_aliases": [],
                            "duotransit_matches_gaia_period": False,
                        }
                    )

                # Run duotransit pairing ONLY on vetted non-FAIL hits and compare aliases against pred.period_days.
                surviving_cands = [
                    vi["hit"] for vi in vetted_items if aggregate_status(vi["vet_results"]) != "FAIL"
                ]
                duo_matches: list[duotransit.DuotransitMatch] = []
                duo_aliases_days: list[float] = []
                duo_matches_gaia = False
                if len(surviving_cands) >= 2 and star_obs_times:
                    obs_all = np.concatenate(star_obs_times)
                    duo_matches = duotransit.match_duotransits(
                        candidates=surviving_cands,
                        observed_time_btjd=obs_all,
                        min_period_days=20.0,
                    )
                    for dm in duo_matches:
                        for al in dm.allowed_aliases:
                            duo_aliases_days.append(float(al.period_days))
                    duo_aliases_days = sorted({round(p, 4) for p in duo_aliases_days})
                    p_tol = max(3.0 * float(pred.period_error_days), 0.05 * float(pred.period_days))
                    duo_matches_gaia = any(
                        abs(al_p - float(pred.period_days)) <= p_tol for al_p in duo_aliases_days
                    )
                    for vi in vetted_items:
                        if aggregate_status(vi["vet_results"]) != "FAIL":
                            vi["duotransit_aliases"] = duo_aliases_days
                            vi["duotransit_matches_gaia_period"] = duo_matches_gaia

                return {
                    "pred": pred,
                    "mark_done": scan_res.get("mark_done", True),
                    "resolved_tic": scan_res.get("resolved_tic", False),
                    "n_lcs_scanned": scan_res.get("n_lcs_scanned", 0),
                    "n_ccd_killed": local_ccd_killed,
                    "n_duotransit_pairs": len(duo_matches),
                    "warnings": local_warnings,
                    "prefiltered_items": prefiltered_items,
                    "vetted_items": vetted_items,
                }

            def _commit_prediction_result(res: dict[str, Any], idx_done: int) -> None:
                nonlocal n_resolved_tic, n_lcs_scanned, n_prefiltered, n_ccd_coinc_filtered, n_duotransit_pairs
                pred: ap.ModeAPrediction = res["pred"]
                warnings.extend(res["warnings"])
                if res["resolved_tic"]:
                    n_resolved_tic += 1
                n_lcs_scanned += int(res["n_lcs_scanned"])
                n_ccd_coinc_filtered += int(res.get("n_ccd_killed", 0))
                n_duotransit_pairs += int(res.get("n_duotransit_pairs", 0))

                for item in res["prefiltered_items"]:
                    n_prefiltered += 1
                    hit = item["hit"]
                    win = item["win"]
                    persist_vetting_results_for_candidate(
                        store=store,
                        candidate_id=item["cand_id"],
                        tic_id=item["tic_id"],
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        sector=item["sector"],
                        results=item["pre_checks"],
                        ra_deg=pred.ra_deg,
                        dec_deg=pred.dec_deg,
                        gaia_source_id=pred.source_id,
                        run_id="pilot_a",
                        discovery_mode="mode_a_v2",
                        config_hash=cfg.config_hash(),
                        snr=hit.snr_red,
                    )
                    fast_hit = ModeACandidateResult(
                        candidate_id=item["cand_id"],
                        source_id=pred.source_id,
                        tic_id=item["tic_id"],
                        sector=item["sector"],
                        mass_tier=pred.mass_tier,
                        companion_mass_mjup=pred.companion_mass_mjup,
                        transit_prob_posterior=pred.transit_prob_posterior,
                        tess_coverage_prob=pred.tess_coverage_prob,
                        window_t_conj_btjd=win.t_conj_btjd,
                        window_half_width_days=item["half_w"],
                        in_tess_years12=win.in_tess_years12,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        snr_red=hit.snr_red,
                        look_elsewhere_trials=item["trials"],
                        raw_p_value=item["p_raw"],
                        corrected_p_value=item["p_corr"],
                        duotransit_aliases_days=item["duotransit_aliases"],
                        aggregate_vetting_status="FAIL",
                        skeptic_disposition="REJECT",
                        dossier_html_path=None,
                    )
                    hits.append(fast_hit)
                    checkpoint.add_hit(fast_hit.model_dump(mode="json"))

                for item in res["vetted_items"]:
                    hit = item["hit"]
                    win = item["win"]
                    telemetry = item["telemetry"]
                    vet_results = item["vet_results"]
                    post = item["post"]
                    det = item["det"]
                    cand_id = item["cand_id"]
                    tic_id = item["tic_id"]
                    sec = item["sector"]

                    agg = persist_vetting_results_for_candidate(
                        store=store,
                        candidate_id=cand_id,
                        tic_id=tic_id,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        sector=sec,
                        results=vet_results,
                        ra_deg=pred.ra_deg,
                        dec_deg=pred.dec_deg,
                        tmag=telemetry.tmag,
                        host_radius_rsun=telemetry.host_radius_rsun,
                        host_mass_msun=telemetry.host_mass_msun,
                        rho_star_cgs=telemetry.rho_star_cgs,
                        gaia_source_id=telemetry.gaia_source_id,
                        run_id="pilot_a",
                        discovery_mode="mode_a_v2",
                        config_hash=cfg.config_hash(),
                        snr=hit.snr_red,
                    )
                    chrom, host_sum, chrom_sum, arch_sum = build_chromaticity_and_packet_summaries(
                        depth_ppm=hit.depth_ppm,
                        host_teff_k=telemetry.host_teff_k,
                        checks=vet_results,
                        telemetry=telemetry,
                    )
                    gaia_orbit_meta: dict[str, Any] = {
                        "gaia_orbit_solution_type": pred.solution_type,
                        "gaia_orbit_period_days": float(pred.period_days),
                        "gaia_orbit_period_err_days": float(pred.period_error_days),
                        "gaia_orbit_eccentricity": float(pred.eccentricity),
                        "gaia_orbit_inclination_deg": float(pred.inclination_deg_median),
                        "gaia_transit_prob_posterior": float(pred.transit_prob_posterior),
                        "gaia_tess_coverage_prob": float(pred.tess_coverage_prob),
                        "gaia_companion_mass_mjup": pred.companion_mass_mjup,
                        "gaia_mass_tier": pred.mass_tier,
                        "duotransit_matches_gaia_period": bool(item.get("duotransit_matches_gaia_period", False)),
                    }
                    host_sum.update(gaia_orbit_meta)
                    pkt = build_skeptic_packet(
                        candidate_id=cand_id,
                        tic_id_for_blinding=tic_id,
                        discovery_mode="mode_a_v2",
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        snr_red=hit.snr_red,
                        host_summary=host_sum,
                        check_results=vet_results,
                        chromaticity_summary=chrom_sum,
                    )
                    verdict = run_skeptic_review(
                        pkt,
                        store=store,
                        tic_id=tic_id,
                        sector=sec,
                        run_id="pilot_a",
                    )
                    if agg != "FAIL":
                        checkpoint.add_survivor_packet(pkt.model_dump(mode="json"))
                    dossier_obj = DossierData(
                        candidate_id=cand_id,
                        tic_id=tic_id,
                        gaia_dr4_source_id=telemetry.gaia_source_id,
                        sector=sec,
                        discovery_mode="mode_a_v2",
                        ra_deg=pred.ra_deg,
                        dec_deg=pred.dec_deg,
                        tmag=telemetry.tmag,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        snr_red=hit.snr_red,
                        host_teff_k=telemetry.host_teff_k,
                        host_logg=telemetry.host_logg,
                        host_radius_rsun=telemetry.host_radius_rsun,
                        host_mass_msun=telemetry.host_mass_msun,
                        parallax_mas=telemetry.parallax_mas,
                        checks=vet_results,
                        aggregate_status=aggregate_status(vet_results),
                        period_p16_days=post.p16_days,
                        period_p50_days=post.p50_days,
                        period_p84_days=post.p84_days,
                        duotransit_aliases_days=item["duotransit_aliases"],
                        predicted_followup_windows=[(hit.t0_btjd + post.p16_days, hit.t0_btjd + post.p84_days)],
                        chromaticity=chrom,
                        archival_summary=arch_sum,
                        gaia_orbit_summary=gaia_orbit_meta,
                        caveats=(
                            [telemetry.datalink_unavailable_reason]
                            if telemetry.datalink_unavailable_reason
                            else []
                        ),
                    )
                    bun = render_candidate_dossier_bundle(
                        dossier_obj,
                        dossier_dir,
                        time_btjd=det.time_btjd,
                        raw_flux=item["f_good"],
                        detrended_flux=det.detrended_flux,
                        flux_err=item["fe_norm"],
                        quality=item["q_good"],
                        diff_image=telemetry.diff_image,
                        target_col=telemetry.target_col,
                        target_row=telemetry.target_row,
                        gaia_neighbors=telemetry.gaia_neighbors,
                        neighbor_pixel_offsets=telemetry.neighbor_pixel_offsets,
                        period_posterior=post,
                    )
                    triage_entries.append((dossier_obj, Path(bun["html_path"]).name))
                    full_hit = ModeACandidateResult(
                        candidate_id=cand_id,
                        source_id=pred.source_id,
                        tic_id=tic_id,
                        sector=sec,
                        mass_tier=pred.mass_tier,
                        companion_mass_mjup=pred.companion_mass_mjup,
                        transit_prob_posterior=pred.transit_prob_posterior,
                        tess_coverage_prob=pred.tess_coverage_prob,
                        window_t_conj_btjd=win.t_conj_btjd,
                        window_half_width_days=item["half_w"],
                        in_tess_years12=win.in_tess_years12,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        snr_red=hit.snr_red,
                        look_elsewhere_trials=item["trials"],
                        raw_p_value=item["p_raw"],
                        corrected_p_value=item["p_corr"],
                        duotransit_aliases_days=item["duotransit_aliases"],
                        duotransit_matches_gaia_period=bool(item.get("duotransit_matches_gaia_period", False)),
                        aggregate_vetting_status=agg,
                        skeptic_disposition=verdict.disposition,
                        dossier_html_path=bun["html_path"],
                    )
                    hits.append(full_hit)
                    checkpoint.add_hit(full_hit.model_dump(mode="json"))

                if res["mark_done"]:
                    checkpoint.mark_done(str(pred.source_id))
                    checkpoint.counters["n_resolved_tic"] = n_resolved_tic
                    checkpoint.counters["n_lcs_scanned"] = n_lcs_scanned
                    checkpoint.counters["n_ccd_coincident_filtered"] = n_ccd_coinc_filtered
                    checkpoint.counters["n_duotransit_pairs"] = n_duotransit_pairs
                    checkpoint.flush()
                if idx_done % 5 == 0 and not offline:
                    print(
                        f"[Mode A v2 {idx_done}/{len(active_scans)}] resolved={n_resolved_tic} "
                        f"lcs={n_lcs_scanned} hits={len(hits)} prefiltered={n_prefiltered} "
                        f"ccd_killed={n_ccd_coinc_filtered} duo={n_duotransit_pairs} "
                        f"non_fail_survivors={len(checkpoint.survivor_packets)}",
                        flush=True,
                    )

            if eff_workers <= 1 or len(active_scans) <= 1:
                for idx_s, scan_res in enumerate(active_scans, 1):
                    vet_res = _vet_one_scan(scan_res)
                    _commit_prediction_result(vet_res, idx_s)
            else:
                with futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    fut_map = [pool.submit(_vet_one_scan, sr) for sr in active_scans]
                    for idx_c, fut in enumerate(futures.as_completed(fut_map), 1):
                        try:
                            vet_res = fut.result()
                        except Exception as exc:  # pylint: disable=broad-except
                            warnings.append(f"Mode A worker exception: {exc}")
                            continue
                        _commit_prediction_result(vet_res, idx_c)

                # Restore deterministic priority order across parallel completions.
                pred_rank = {p.source_id: i for i, p in enumerate(predictions)}
                hits.sort(key=lambda h: (pred_rank.get(h.source_id, 10**9), h.sector, h.t0_btjd))
                triage_entries.sort(
                    key=lambda item: (
                        pred_rank.get(item[0].gaia_dr4_source_id or -1, 10**9),
                        item[0].sector,
                        item[0].t0_btjd,
                    )
                )

            checkpoint.flush()
            if triage_entries:
                build_triage_index_html(triage_entries, dossier_dir / "index.html")
        finally:
            if own_g and g_cli is not None:
                g_cli.close()
            if own_a and a_cli is not None:
                a_cli.close()

    report = PilotAReport(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        is_live_gaia_query=is_live,
        n_orbits_queried=len(orbit_list),
        n_tier1_orbits=n_tier1,
        n_tier2_orbits=n_tier2,
        n_orbits_passing_prob=len(predictions),
        n_resolved_tic=n_resolved_tic,
        n_lightcurves_scanned=n_lcs_scanned,
        n_dip_hits=len(hits),
        n_ccd_coincident_filtered=n_ccd_coinc_filtered,
        n_duotransit_pairs=n_duotransit_pairs,
        n_survivors=sum(1 for h in hits if h.skeptic_disposition != "REJECT"),
        warnings=warnings,
        hits=hits,
    )
    (out_dir / "pilot_a_summary.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md = [
        "# Pilot A / Mode A v2 (Unclaimed Gaia DR4 Astrometry x ALL TESS Sectors) Summary",
        "",
        f"- **Live Gaia DR4 Query:** `{report.is_live_gaia_query}`",
        f"- **Orbits Queried:** {report.n_orbits_queried} (Tier-1 Planets <13 M_J: {report.n_tier1_orbits}, Tier-2 BDs 13-80 M_J: {report.n_tier2_orbits}; `P_tr >= {cfg.matched_filter.min_transit_prob_mode_a}`: {report.n_orbits_passing_prob})",
        f"- **Resolved TICs:** {report.n_resolved_tic} | **TESS Light Curves Scanned:** {report.n_lightcurves_scanned}",
        f"- **Dip Hits:** {report.n_dip_hits} | **CCD Coincident Filtered:** {report.n_ccd_coincident_filtered} | **Duotransit Pairs:** {report.n_duotransit_pairs} | **Non-Rejected Survivors:** {report.n_survivors}",
        "",
    ]
    if hits:
        md.extend(
            [
                "| Candidate | TIC | Tier | M_c (M_J) | Sector | T0 (BTJD) | SNR_red | Corr p-val | Vet Status | Skeptic |",
                "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for h in hits:
            m_txt = f"{h.companion_mass_mjup:.1f}" if h.companion_mass_mjup is not None else "N/A"
            md.append(
                f"| `{h.candidate_id}` | {h.tic_id} | {h.mass_tier} | {m_txt} | {h.sector} | {h.t0_btjd:.3f} | {h.snr_red:.2f} | "
                f"{h.corrected_p_value:.3e} | {h.aggregate_vetting_status} | {h.skeptic_disposition} |"
            )
    if warnings:
        md.extend(["", "## Warnings", ""] + [f"- {w}" for w in warnings[:20]])
    (out_dir / "pilot_a_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
