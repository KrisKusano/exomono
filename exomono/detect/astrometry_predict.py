"""Mode A (Gaia DR4 Astrometry -> TESS) and Mode C (Acceleration-First) predictor.

Key orbital conventions & scientific safeguards:
- Thiele-Innes <-> Campbell inversion follows Halbwachs et al. (2023) and
  Householder & Weiss (2022) in the Gaia photocentre (host-star) frame, where
  +z points away from the observer (positive RV = receding).
- Astrometry-only (A, B, F, G) orbits have an intrinsic 180-degree degeneracy:
  (omega, Omega) <-> (omega + pi, Omega + pi) leave (A, B, F, G) invariant.
  Without RV or astro-spectroscopic (C, H) constants, we MUST predict BOTH
  conjunctions:
    - CONJ_A: nu = pi/2 - omega_star
    - CONJ_B: nu = 3*pi/2 - omega_star
  (Not separated by P/2 when e != 0!)
- Uses vectorized Monte Carlo sampling (default N = 100,000) to compute the
  posterior transit probability P_tr,post = Pr(|b| < 1 + k | data) and
  transit-conditioned conjunction windows p(T_conj | data, |b| < 1 + k).
- Prioritizes conjunctions inside Gaia DR4's 2014-07 to 2020-01 baseline
  (TESS Years 1-2, Sectors 1-26) where timing is an interpolation rather than
  an extrapolation to 2024-2027.
- Explicitly attaches the equal-mass SB2 light-cancellation impostor caveat
  (Marcussen & Albrecht 2023; Stefansson et al. 2025).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from exomono.constants import M_JUP_KG, M_SUN_KG as _M_SUN_KG_CONST
from exomono.data import gaia_dr4

# Physical constants (SI, IAU 2015 nominal solar values).
G_SI = 6.67430e-11
M_SUN_KG = 1.98847e30
R_SUN_M = 6.957e8
SECONDS_PER_DAY = 86400.0
HOURS_PER_DAY = 24.0

# Approximate TESS mission BTJD boundaries:
# - TESS Years 1-2 (Sectors 1-26): 2018-07-25 to 2020-07-04 -> BTJD ~1325 to 2036
# - Gaia DR4 baseline ends 2020-01-20 -> BTJD ~1869
TESS_START_BTJD = 1325.0
GAIA_DR4_END_BTJD = 1869.0
TESS_YEARS12_END_BTJD = 2036.0
TESS_EXTENDED_END_BTJD = 4400.0  # Through ~2027+

SB2_IMPOSTOR_CAVEAT = (
    "Astrometric companion mass assumes a dark companion; near-equal-mass "
    "luminous binaries (SB2s) suffer photocentre light cancellation "
    "(Marcussen & Albrecht 2023; Stefansson et al. 2025). A detected transit "
    "helps constrain companion radius, but RV is required for confirmation."
)


class GaiaAstrometricOrbit(BaseModel):
    """Input Gaia DR4 astrometric (or combined astro-spectroscopic) orbit."""

    source_id: int
    tic_id: int | None = None
    ra_deg: float
    dec_deg: float
    solution_type: str = "Orbital"
    # Thiele-Innes constants (mas) in Gaia photocentre convention.
    a_thiele_mas: float
    b_thiele_mas: float
    f_thiele_mas: float
    g_thiele_mas: float
    # Optional radial Thiele-Innes constants (C, H) from combined astro-RV fits.
    c_thiele_au: float | None = None
    h_thiele_au: float | None = None
    # Optional Campbell elements & uncertainties [a0_mas, inc_deg, omega_deg, Omega_deg, P_d, e, Tp_d]
    # used directly for MC sampling when Thiele-Innes (A, B, F, G) are NULL in Gaia DR4.
    semi_major_axis_mas: float | None = None
    inclination_deg: float | None = None
    arg_periastron_deg: float | None = None
    pos_ascending_node_deg: float | None = None
    campbell_errors: list[float] | None = None
    campbell_covariance_7x7: list[list[float]] | None = None
    # True when RV breaks the 180-deg (omega, Omega) <-> (omega+pi, Omega+pi) degeneracy
    # (e.g., AstroSpectroSB1 with populated semi_amplitude_primary + arg_periastron, or C & H).
    conjunction_resolved: bool = False
    # Keplerian timing & shape.
    period_days: float = Field(gt=0.0)
    eccentricity: float = Field(ge=0.0, lt=1.0)
    t_periastron_tcb_days: float
    ref_epoch_jyear: float = gaia_dr4.GAIA_DR4_REF_EPOCH_JYEAR
    # Uncertainties for [A, B, F, G, P, e, T_p] (in same units) + optional 7x7 cov.
    param_errors: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    covariance_7x7: list[list[float]] | None = None
    # Host-star physical priors for impact parameter b and duration T14.
    host_mass_msun: float = Field(default=1.0, gt=0.05)
    host_radius_rsun: float = Field(default=1.0, gt=0.05)
    assumed_radius_ratio_k: float = Field(default=0.1, gt=0.0, lt=0.5)
    # Gaia quality diagnostics & Track 1 companion-mass metadata.
    significance: float | None = None
    goodness_of_fit: float | None = None
    parallax_mas: float | None = None
    phot_g_mean_mag: float | None = None
    ruwe: float | None = None
    gaia_candidate_id: str | None = None
    companion_mass_mjup: float | None = None
    nss_mass_secondary_mjup: float | None = None
    mass_tier: Literal["tier1_planet", "tier2_brown_dwarf", "stellar", "unknown"] = "unknown"


class ConjunctionWindow(BaseModel):
    """A single predicted conjunction window for a Gaia DR4 astrometric orbit."""

    label: Literal["CONJ_A", "CONJ_B", "INFERIOR_RESOLVED"]
    conjunction_ambiguous: bool
    branch_transit_prob: float
    t_conj_btjd: float
    t_conj_err_days: float
    expected_duration_hours: float
    expected_duration_err_hours: float
    inside_gaia_baseline: bool
    in_tess_years12: bool
    low_transit_draw_count: bool = False


class ModeAPrediction(BaseModel):
    """Transit probability and prioritized conjunction windows for a Gaia DR4 orbit."""

    source_id: int
    tic_id: int | None = None
    ra_deg: float
    dec_deg: float
    solution_type: str = "Orbital"
    period_days: float
    period_error_days: float = 0.0
    eccentricity: float
    inclination_deg_median: float
    inclination_deg_err: float
    transit_prob_posterior: float
    transit_prob_binomial_err: float
    n_mc_samples: int
    n_transiting_draws: int
    windows: list[ConjunctionWindow] = Field(default_factory=list)
    priority_score: float = 0.0
    tess_coverage_prob: float = 0.0
    companion_mass_mjup: float | None = None
    mass_tier: Literal["tier1_planet", "tier2_brown_dwarf", "stellar", "unknown"] = "unknown"
    gaia_candidate_id: str | None = None
    caveat: str = SB2_IMPOSTOR_CAVEAT


class AccelerationCandidate(BaseModel):
    """Mode C target seeded from Gaia DR4 `nss_acceleration_*` or HGCA chi2."""

    source_id: int
    tic_id: int | None = None
    ra_deg: float
    dec_deg: float
    tmag: float | None = None
    ruwe: float | None = None
    accel_significance: float = Field(ge=0.0)
    hgca_chi2: float | None = None
    n_tess_sectors: int = 0
    priority_score: float = 0.0


def campbell_to_thiele_innes(
    a0: np.ndarray | float,
    inc_rad: np.ndarray | float,
    omega_rad: np.ndarray | float,
    big_omega_rad: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward-model Campbell elements (a0, i, omega, Omega) -> Thiele-Innes (A, B, F, G, C, H).

    Follows the standard astronomical / Gaia photocentre convention where +z
    points away from the observer (Halbwachs et al. 2023; Householder & Weiss 2022).
    """
    a0_arr = np.asarray(a0, dtype=float)
    ci = np.cos(inc_rad)
    si = np.sin(inc_rad)
    cw = np.cos(omega_rad)
    sw = np.sin(omega_rad)
    cO = np.cos(big_omega_rad)
    sO = np.sin(big_omega_rad)

    A = a0_arr * (cw * cO - sw * sO * ci)
    B = a0_arr * (cw * sO + sw * cO * ci)
    F = a0_arr * (-sw * cO - cw * sO * ci)
    G = a0_arr * (-sw * sO + cw * cO * ci)
    C = a0_arr * (sw * si)
    H = a0_arr * (cw * si)
    return A, B, F, G, C, H


def thiele_innes_to_campbell(
    A: np.ndarray | float,
    B: np.ndarray | float,
    F: np.ndarray | float,
    G: np.ndarray | float,
    C: np.ndarray | float | None = None,
    H: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized algebraic inversion of Thiele-Innes (A, B, F, G) -> (a0, i, omega, Omega).

    Without (C, H), omega is returned in [0, pi) and Omega in [0, 2*pi),
    representing one of the two degenerate branches: (omega, Omega) and
    (omega + pi, Omega + pi). When (C, H) are supplied, the exact 3D branch
    is resolved so omega spans [0, 2*pi). Because disambiguation uses only the
    sign of `C * sin(omega) + H * cos(omega)`, (C, H) may be in any consistent
    positive linear or angular unit (e.g., AU in Gaia NSS or mas in tests).
    """
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    F_arr = np.asarray(F, dtype=float)
    G_arr = np.asarray(G, dtype=float)

    u = 0.5 * (A_arr**2 + B_arr**2 + F_arr**2 + G_arr**2)
    v = A_arr * G_arr - B_arr * F_arr
    disc = np.maximum(0.0, u**2 - v**2)
    a0_sq = u + np.sqrt(disc)
    a0 = np.sqrt(np.maximum(a0_sq, 0.0))

    ratio = np.divide(v, a0_sq, out=np.zeros_like(v, dtype=float), where=a0_sq > 0.0)
    cos_i = np.clip(ratio, -1.0, 1.0)
    inc_rad = np.arccos(cos_i)

    w_plus_O = np.arctan2(B_arr - F_arr, A_arr + G_arr)
    w_minus_O = np.arctan2(-B_arr - F_arr, A_arr - G_arr)
    omega = 0.5 * (w_plus_O + w_minus_O)
    big_omega = 0.5 * (w_plus_O - w_minus_O)

    # Normalize canonical astrometry-only branch to omega in [0, pi).
    omega = np.mod(omega, 2.0 * np.pi)
    big_omega = np.mod(big_omega, 2.0 * np.pi)
    flip = omega >= np.pi
    omega = np.where(flip, omega - np.pi, omega)
    big_omega = np.where(flip, np.mod(big_omega + np.pi, 2.0 * np.pi), big_omega)

    # Disambiguate (omega, Omega) vs (omega + pi, Omega + pi) if C, H are given.
    if C is not None and H is not None:
        C_arr = np.asarray(C, dtype=float)
        H_arr = np.asarray(H, dtype=float)
        # Check sign alignment against expected (sin(omega), cos(omega)).
        dot = C_arr * np.sin(omega) + H_arr * np.cos(omega)
        need_pi = dot < 0.0
        omega = np.where(need_pi, np.mod(omega + np.pi, 2.0 * np.pi), omega)
        big_omega = np.where(need_pi, np.mod(big_omega + np.pi, 2.0 * np.pi), big_omega)

    return a0, inc_rad, omega, big_omega


def true_anomaly_to_mean_anomaly(
    nu_rad: np.ndarray | float,
    ecc: np.ndarray | float,
) -> np.ndarray:
    """Exact closed-form conversion from true anomaly nu to mean anomaly M in [0, 2*pi)."""
    nu_arr = np.asarray(nu_rad, dtype=float)
    e_arr = np.asarray(ecc, dtype=float)
    half_E = np.arctan2(
        np.sqrt(1.0 - e_arr) * np.sin(0.5 * nu_arr),
        np.sqrt(1.0 + e_arr) * np.cos(0.5 * nu_arr),
    )
    E = 2.0 * half_E
    M = E - e_arr * np.sin(E)
    return np.mod(M, 2.0 * np.pi)


def star_los_z_at_true_anomaly(
    nu_rad: np.ndarray | float,
    inc_rad: np.ndarray | float,
    omega_star_rad: np.ndarray | float,
    ecc: np.ndarray | float,
    a_star: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Host-star line-of-sight coordinate z_star (+z away from observer).

    Because the planet is opposite the star relative to the barycentre,
    planet inferior conjunction (planet in front of star, z_p < 0) occurs when
    z_star > 0, i.e., sin(nu + omega_star) = +1 -> nu = pi/2 - omega_star.
    """
    r_star = a_star * (1.0 - np.asarray(ecc) ** 2) / (
        1.0 + np.asarray(ecc) * np.cos(nu_rad)
    )
    return r_star * np.sin(inc_rad) * np.sin(np.asarray(nu_rad) + omega_star_rad)


def _a_over_rstar(
    period_days: np.ndarray, host_mass_msun: float, host_radius_rsun: float
) -> np.ndarray:
    p_sec = period_days * SECONDS_PER_DAY
    m_kg = host_mass_msun * M_SUN_KG
    r_m = host_radius_rsun * R_SUN_M
    a_m = np.cbrt(G_SI * m_kg * (p_sec**2) / (4.0 * np.pi**2))
    return a_m / r_m


def _transit_duration_hours(
    period_days: np.ndarray,
    a_rs: np.ndarray,
    inc_rad: np.ndarray,
    b_abs: np.ndarray,
    ecc: np.ndarray,
    sin_omega_conj: np.ndarray,
    k: float,
) -> np.ndarray:
    """Eccentric transit duration T14 approximation in hours (Winn 2010, Eq. 16).

    Exact for circular orbits (e = 0) and accurate to < 0.1% for eccentric
    long-period orbits (P >= 50 d; Kipping 2010, MNRAS 407, 301).
    """
    g = np.sqrt(1.0 - ecc**2) / (1.0 + ecc * sin_omega_conj)
    sin_i = np.maximum(np.sin(inc_rad), 1e-6)
    chord = np.sqrt(np.maximum(0.0, (1.0 + k) ** 2 - b_abs**2))
    arg = np.clip((1.0 / a_rs) * (chord / sin_i), 0.0, 1.0)
    t14_days = (period_days / np.pi) * np.arcsin(arg) * g
    return t14_days * HOURS_PER_DAY


def predict_transit_windows(
    orbit: GaiaAstrometricOrbit,
    n_samples: int = 100_000,
    window_start_btjd: float = TESS_START_BTJD,
    window_end_btjd: float = TESS_EXTENDED_END_BTJD,
    seed: int = 42,
    tess_sector_intervals: list[tuple[float, float]] | None = None,
) -> ModeAPrediction:
    """Run vectorized Mode A Monte Carlo prediction for a Gaia DR4 astrometric orbit.

    Supports both Thiele-Innes `(A, B, F, G, P, e, T_p)` sampling and direct Campbell
    `(a0, i, omega, Omega, P, e, T_p)` uncertainty propagation when `a/b/f/g_thiele_innes`
    are NULL in live Gaia DR4 rows. Predicts both CONJ_A (`nu = pi/2 - omega_star`) and
    CONJ_B (`nu = 3*pi/2 - omega_star`) for astrometry-only orbits, or only
    `INFERIOR_RESOLVED` when RV breaks the 180-deg degeneracy (`C, H` or `AstroSpectroSB1`).
    """
    rng = np.random.default_rng(seed)

    use_campbell = (
        orbit.semi_major_axis_mas is not None
        and orbit.inclination_deg is not None
        and orbit.arg_periastron_deg is not None
        and orbit.pos_ascending_node_deg is not None
        and (orbit.campbell_errors is not None or orbit.campbell_covariance_7x7 is not None)
    )
    resolved_branch = bool(
        orbit.conjunction_resolved
        or (orbit.c_thiele_au is not None and orbit.h_thiele_au is not None)
    )

    if use_campbell:
        assert orbit.semi_major_axis_mas is not None
        assert orbit.inclination_deg is not None
        assert orbit.arg_periastron_deg is not None
        assert orbit.pos_ascending_node_deg is not None
        means = np.array(
            [
                float(orbit.semi_major_axis_mas),
                float(orbit.inclination_deg),
                float(orbit.arg_periastron_deg),
                float(orbit.pos_ascending_node_deg),
                float(orbit.period_days),
                float(orbit.eccentricity),
                float(orbit.t_periastron_tcb_days),
            ],
            dtype=float,
        )
        if orbit.campbell_covariance_7x7 is not None:
            cov = np.asarray(orbit.campbell_covariance_7x7, dtype=float)
            period_err_days = float(math.sqrt(max(float(cov[4, 4]), 0.0)))
        else:
            c_errs = np.asarray(orbit.campbell_errors, dtype=float)
            cov = np.diag(c_errs**2)
            period_err_days = float(abs(c_errs[4])) if c_errs.size > 4 else 0.0

        if np.all(cov == 0.0):
            draws = np.broadcast_to(means, (n_samples, 7)).copy()
        else:
            draws = rng.multivariate_normal(means, cov, size=n_samples)
            valid = (
                (draws[:, 0] > 0.0)
                & (draws[:, 4] > 0.0)
                & (draws[:, 5] >= 0.0)
                & (draws[:, 5] < 1.0)
            )
            if not np.all(valid):
                kept = [draws[valid]]
                total_kept = int(np.sum(valid))
                for _ in range(5):
                    if total_kept >= n_samples:
                        break
                    extra = rng.multivariate_normal(means, cov, size=n_samples)
                    ev = (
                        (extra[:, 0] > 0.0)
                        & (extra[:, 4] > 0.0)
                        & (extra[:, 5] >= 0.0)
                        & (extra[:, 5] < 1.0)
                    )
                    kept.append(extra[ev])
                    total_kept += int(np.sum(ev))
                if total_kept > 0:
                    draws = np.concatenate(kept, axis=0)[:n_samples]
                else:
                    draws[:, 0] = np.maximum(draws[:, 0], 1e-6)
                    draws[:, 4] = np.maximum(draws[:, 4], 1.0)
                    draws[:, 5] = np.clip(draws[:, 5], 0.0, 0.99)

        n_eff = int(draws.shape[0])
        inc_deg_s = np.mod(draws[:, 1], 360.0)
        inc_deg_s = np.where(inc_deg_s > 180.0, 360.0 - inc_deg_s, inc_deg_s)
        inc_s = np.radians(inc_deg_s)
        omega_s = np.mod(np.radians(draws[:, 2]), 2.0 * np.pi)
        P_s = draws[:, 4]
        e_s = draws[:, 5]
        Tp_tcb_s = draws[:, 6]
    else:
        means = np.array(
            [
                orbit.a_thiele_mas,
                orbit.b_thiele_mas,
                orbit.f_thiele_mas,
                orbit.g_thiele_mas,
                orbit.period_days,
                orbit.eccentricity,
                orbit.t_periastron_tcb_days,
            ],
            dtype=float,
        )

        if orbit.covariance_7x7 is not None:
            cov = np.asarray(orbit.covariance_7x7, dtype=float)
            period_err_days = float(math.sqrt(max(float(cov[4, 4]), 0.0)))
        else:
            errs = np.asarray(orbit.param_errors, dtype=float)
            cov = np.diag(errs**2)
            period_err_days = float(abs(errs[4])) if errs.size > 4 else 0.0

        if np.all(cov == 0.0):
            draws = np.broadcast_to(means, (n_samples, 7)).copy()
        else:
            # Reject unphysical (P <= 0, e < 0, e >= 1) draws rather than clipping
            # mass onto e = 0.
            draws = rng.multivariate_normal(means, cov, size=n_samples)
            valid = (draws[:, 4] > 0.0) & (draws[:, 5] >= 0.0) & (draws[:, 5] < 1.0)
            if not np.all(valid):
                kept = [draws[valid]]
                total_kept = int(np.sum(valid))
                for _ in range(5):
                    if total_kept >= n_samples:
                        break
                    extra = rng.multivariate_normal(means, cov, size=n_samples)
                    ev = (extra[:, 4] > 0.0) & (extra[:, 5] >= 0.0) & (extra[:, 5] < 1.0)
                    kept.append(extra[ev])
                    total_kept += int(np.sum(ev))
                if total_kept > 0:
                    draws = np.concatenate(kept, axis=0)[:n_samples]
                else:
                    draws[:, 4] = np.maximum(draws[:, 4], 1.0)
                    draws[:, 5] = np.clip(draws[:, 5], 0.0, 0.99)

        n_eff = int(draws.shape[0])
        A_s, B_s, F_s, G_s = draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 3]
        P_s = draws[:, 4]
        e_s = draws[:, 5]
        Tp_tcb_s = draws[:, 6]

        c_hint = orbit.c_thiele_au
        h_hint = orbit.h_thiele_au
        if resolved_branch and (c_hint is None or h_hint is None) and orbit.arg_periastron_deg is not None:
            w_rad = math.radians(float(orbit.arg_periastron_deg))
            c_hint = math.sin(w_rad)
            h_hint = math.cos(w_rad)

        _a0_s, inc_s, omega_s, _big_O_s = thiele_innes_to_campbell(
            A_s,
            B_s,
            F_s,
            G_s,
            C=c_hint if resolved_branch else None,
            H=h_hint if resolved_branch else None,
        )

        # For astrometry-only orbits, align every MC draw's (omega, Omega) vs
        # (omega + pi, Omega + pi) branch to the nominal canonical omega_0 so draws
        # near omega = 0 or pi do not swap CONJ_A <-> CONJ_B mid-ensemble.
        if not resolved_branch:
            _, _, omega_0, _ = thiele_innes_to_campbell(
                orbit.a_thiele_mas,
                orbit.b_thiele_mas,
                orbit.f_thiele_mas,
                orbit.g_thiele_mas,
            )
            flip_branch = np.cos(omega_s - float(omega_0)) < 0.0
            omega_s = np.where(flip_branch, np.mod(omega_s + np.pi, 2.0 * np.pi), omega_s)

    # Convert reference T_p from Gaia TCB to TESS BTJD (linear offset valid over orbit).
    tp_btjd_ref = gaia_dr4.gaia_tcb_days_to_btjd(
        orbit.t_periastron_tcb_days, ref_epoch_jyear=orbit.ref_epoch_jyear
    )
    tp_btjd_s = tp_btjd_ref + (Tp_tcb_s - orbit.t_periastron_tcb_days)

    a_rs_s = _a_over_rstar(P_s, orbit.host_mass_msun, orbit.host_radius_rsun)
    k = orbit.assumed_radius_ratio_k

    # Branch definitions:
    # - CONJ_A: nu = pi/2 - omega_star  -> sin(omega_conj) = +sin(omega_star)
    # - CONJ_B: nu = 3*pi/2 - omega_star -> sin(omega_conj) = -sin(omega_star)
    if resolved_branch:
        branches: list[tuple[Literal["CONJ_A", "CONJ_B", "INFERIOR_RESOLVED"], np.ndarray, np.ndarray]] = [
            ("INFERIOR_RESOLVED", 0.5 * np.pi - omega_s, np.sin(omega_s))
        ]
    else:
        branches = [
            ("CONJ_A", 0.5 * np.pi - omega_s, np.sin(omega_s)),
            ("CONJ_B", 1.5 * np.pi - omega_s, -np.sin(omega_s)),
        ]

    # Pre-merge TESS sector intervals if provided for exact MC-draw-consistent coverage.
    merged_tess: list[tuple[float, float]] = []
    if tess_sector_intervals:
        for lo, hi in sorted((float(a), float(b)) for a, b in tess_sector_intervals if b > a):
            if merged_tess and lo <= merged_tess[-1][1] + 1e-6:
                merged_tess[-1] = (merged_tess[-1][0], max(merged_tess[-1][1], hi))
            else:
                merged_tess.append((lo, hi))

    branch_probs: list[float] = []
    branch_transiting_counts: list[int] = []
    branch_mc_covs: list[tuple[float, float]] = []
    windows: list[ConjunctionWindow] = []

    for label, nu_conj_s, sin_w_conj_s in branches:
        b_abs_s = (
            a_rs_s
            * np.abs(np.cos(inc_s))
            * (1.0 - e_s**2)
            / (1.0 + e_s * sin_w_conj_s)
        )
        tr_mask = b_abs_s < (1.0 + k)
        n_tr = int(np.sum(tr_mask))
        branch_prob = n_tr / float(n_eff)
        branch_transiting_counts.append(n_tr)
        branch_probs.append(branch_prob)

        # Condition timing & duration on transiting draws when well-sampled.
        low_draws = n_tr < 10
        use_mask = tr_mask if not low_draws else np.ones(n_eff, dtype=bool)

        M_conj_raw = true_anomaly_to_mean_anomaly(nu_conj_s[use_mask], e_s[use_mask])
        M_ref = float(
            np.mod(
                np.arctan2(np.mean(np.sin(M_conj_raw)), np.mean(np.cos(M_conj_raw))),
                2.0 * np.pi,
            )
        )
        dM = ((M_conj_raw - M_ref + np.pi) % (2.0 * np.pi)) - np.pi
        M_unwrapped = M_ref + dM
        p_use = P_s[use_mask]
        t0_base_s = tp_btjd_s[use_mask] + (M_unwrapped / (2.0 * np.pi)) * p_use

        b_for_dur = (
            np.zeros_like(b_abs_s[use_mask]) if low_draws else b_abs_s[use_mask]
        )
        dur_hr_s = _transit_duration_hours(
            p_use,
            a_rs_s[use_mask],
            inc_s[use_mask],
            b_for_dur,
            e_s[use_mask],
            sin_w_conj_s[use_mask],
            k,
        )

        # Enumerate integer orbit cycles n falling inside [window_start_btjd, window_end_btjd].
        t0_med = float(np.median(t0_base_s))
        p_med = float(np.median(p_use))
        n_min = math.floor((window_start_btjd - t0_med) / p_med) - 1
        n_max = math.ceil((window_end_btjd - t0_med) / p_med) + 1

        draw_covered = np.zeros(t0_base_s.size, dtype=bool) if merged_tess else None

        for cycle in range(n_min, n_max + 1):
            t_cycle_s = t0_base_s + cycle * p_use
            if draw_covered is not None:
                for s_lo, s_hi in merged_tess:
                    draw_covered |= (t_cycle_s >= s_lo) & (t_cycle_s <= s_hi)
            t_med = float(np.median(t_cycle_s))
            if not (window_start_btjd <= t_med <= window_end_btjd):
                continue
            t_err = float(0.5 * (np.percentile(t_cycle_s, 84.13) - np.percentile(t_cycle_s, 15.87)))
            dur_med = float(np.median(dur_hr_s))
            dur_err = float(0.5 * (np.percentile(dur_hr_s, 84.13) - np.percentile(dur_hr_s, 15.87)))
            windows.append(
                ConjunctionWindow(
                    label=label,
                    conjunction_ambiguous=not resolved_branch,
                    branch_transit_prob=branch_prob,
                    t_conj_btjd=t_med,
                    t_conj_err_days=t_err,
                    expected_duration_hours=dur_med,
                    expected_duration_err_hours=dur_err,
                    inside_gaia_baseline=(t_med <= GAIA_DR4_END_BTJD),
                    in_tess_years12=(TESS_START_BTJD <= t_med <= TESS_YEARS12_END_BTJD),
                    low_transit_draw_count=low_draws,
                )
            )
        if draw_covered is not None:
            branch_mc_covs.append((float(np.mean(draw_covered)), branch_prob))

    p_tr_post = float(np.mean(branch_probs))
    p_tr_err = float(math.sqrt(max(0.0, p_tr_post * (1.0 - p_tr_post) / n_eff)))
    inc_deg = np.degrees(inc_s)
    inc_med = float(np.median(inc_deg))
    inc_err = float(0.5 * (np.percentile(inc_deg, 84.13) - np.percentile(inc_deg, 15.87)))

    tess_cov_prob = 0.0
    if branch_mc_covs:
        total_w = sum(w for _, w in branch_mc_covs)
        if total_w > 0.0:
            tess_cov_prob = float(np.clip(sum(c * w for c, w in branch_mc_covs) / total_w, 0.0, 1.0))
        else:
            tess_cov_prob = float(np.mean([c for c, _ in branch_mc_covs]))

    # Sort windows: prioritize Gaia-baseline interpolations (TESS Years 1-2), then tightest sigma_T.
    windows.sort(key=lambda w: (not w.inside_gaia_baseline, not w.in_tess_years12, w.t_conj_err_days))

    # Composite Mode A priority score: boosts posterior transit probability and Years 1-2 overlap.
    has_y12 = any(w.in_tess_years12 for w in windows)
    tightest_err = min((w.t_conj_err_days for w in windows), default=999.0)
    priority = p_tr_post * (2.0 if has_y12 else 1.0) / (1.0 + tightest_err / 10.0)

    return ModeAPrediction(
        source_id=orbit.source_id,
        tic_id=orbit.tic_id,
        ra_deg=orbit.ra_deg,
        dec_deg=orbit.dec_deg,
        solution_type=orbit.solution_type,
        period_days=orbit.period_days,
        period_error_days=period_err_days,
        eccentricity=orbit.eccentricity,
        inclination_deg_median=inc_med,
        inclination_deg_err=inc_err,
        transit_prob_posterior=p_tr_post,
        transit_prob_binomial_err=p_tr_err,
        n_mc_samples=n_eff,
        n_transiting_draws=int(round(float(np.mean(branch_transiting_counts)))),
        windows=windows,
        priority_score=float(priority),
        tess_coverage_prob=tess_cov_prob,
        companion_mass_mjup=orbit.companion_mass_mjup,
        mass_tier=orbit.mass_tier,
        gaia_candidate_id=orbit.gaia_candidate_id,
    )


def estimate_astrometric_companion_mass_mjup(
    a0_mas: float | None,
    parallax_mas: float | None,
    period_days: float,
    host_mass_msun: float = 1.0,
    nss_mass_secondary_msun: float | None = None,
    val_m2_dark_mjup: float | None = None,
) -> tuple[float | None, float | None]:
    """Compute dark-companion mass M_c (M_Jup) from `(a0, parallax, P, M_star)` and cross-check `nss_masses` / `m2_dark`.

    Unit conventions (verified against live ESA Gaia DR4 schemas):
    - `nss_mass_secondary_msun` (`gaiadr4.nss_masses.m2`): **`solMass`** (converted to `jupiterMass`).
    - `val_m2_dark_mjup` (`gaiadr4.nss_orbital_alternative_validation_criteria_k1_a0.m2_dark`):
      already in **`jupiterMass`** (MUST NOT be multiplied by `M_SUN_KG / M_JUP_KG`!).
    """
    mjup_per_msun = _M_SUN_KG_CONST / M_JUP_KG
    nss_mj: float | None = None
    if (
        nss_mass_secondary_msun is not None
        and math.isfinite(float(nss_mass_secondary_msun))
        and float(nss_mass_secondary_msun) > 0.0
    ):
        nss_mj = float(nss_mass_secondary_msun) * mjup_per_msun

    val_mj: float | None = None
    if (
        val_m2_dark_mjup is not None
        and math.isfinite(float(val_m2_dark_mjup))
        and float(val_m2_dark_mjup) > 0.0
    ):
        val_mj = float(val_m2_dark_mjup)

    dark_mj: float | None = None
    if (
        a0_mas is not None
        and parallax_mas is not None
        and math.isfinite(float(a0_mas))
        and math.isfinite(float(parallax_mas))
        and float(a0_mas) > 0.0
        and float(parallax_mas) > 0.0
        and period_days > 0.0
        and host_mass_msun > 0.0
    ):
        a0_au = float(a0_mas) / float(parallax_mas)
        p_yr = float(period_days) / 365.25
        f_m = (a0_au ** 3) / (p_yr ** 2)  # solar masses
        m_star = float(host_mass_msun)

        def _g(m: float) -> float:
            return (m ** 3) - f_m * ((m_star + m) ** 2)

        def _dg(m: float) -> float:
            return 3.0 * (m ** 2) - 2.0 * f_m * (m_star + m)

        m_min = (f_m + math.sqrt(f_m * f_m + 6.0 * f_m * m_star)) / 3.0
        m_lo = m_min
        m_hi = max(
            m_min * 2.0,
            f_m + math.sqrt(2.0 * f_m * m_star) + (f_m * (m_star ** 2)) ** (1.0 / 3.0),
            1e-9,
        )
        while _g(m_hi) <= 0.0:
            m_lo = m_hi
            m_hi *= 2.0

        m_c = m_hi
        for _ in range(60):
            g_val = _g(m_c)
            if g_val == 0.0:
                break
            if g_val < 0.0:
                m_lo = m_c
            else:
                m_hi = m_c
            dg = _dg(m_c)
            if dg > 0.0:
                m_newton = m_c - (g_val / dg)
            else:
                m_newton = -1.0
            if m_lo < m_newton < m_hi:
                m_next = m_newton
            else:
                m_next = 0.5 * (m_lo + m_hi)
            if abs(m_next - m_c) <= 1e-12 * max(m_next, 1e-12):
                m_c = m_next
                break
            m_c = m_next
        dark_mj = float(m_c * mjup_per_msun)

    adopted = nss_mj if nss_mj is not None else (val_mj if val_mj is not None else dark_mj)
    return adopted, dark_mj


def classify_companion_mass_tier(
    companion_mass_mjup: float | None,
    planet_limit_mjup: float = 13.0,
    bd_limit_mjup: float = 80.0,
) -> Literal["tier1_planet", "tier2_brown_dwarf", "stellar", "unknown"]:
    """Split Gaia DR4 companions into Tier-1 Planets (<13 M_J), Tier-2 BDs (13-80 M_J), and Stellar (>=80 M_J)."""
    if companion_mass_mjup is None or not math.isfinite(float(companion_mass_mjup)):
        return "unknown"
    m = float(companion_mass_mjup)
    if m < planet_limit_mjup:
        return "tier1_planet"
    if m < bd_limit_mjup:
        return "tier2_brown_dwarf"
    return "stellar"


def rank_acceleration_candidates(
    candidates: list[AccelerationCandidate],
    max_tmag_rv_friendly: float = 11.0,
) -> list[AccelerationCandidate]:
    """Mode C ranker: prioritize planetary-regime Gaia DR4 / HGCA accelerators.

    Favors bright (T < 11, RV-feasible) stars with multi-sector TESS coverage,
    moderate planetary-regime acceleration significance (`~5-50`), and low RUWE
    (`< 4.0`), down-weighting extreme stellar-binary significances (`> 100`) and
    high-RUWE binaries (`RUWE >= 4.0`).
    """
    ranked: list[AccelerationCandidate] = []
    for cand in candidates:
        sig = max(0.0, float(cand.accel_significance))
        # Reward significance up to the planetary/substellar regime (~50), then
        # softly penalize runaway binary-dominated significances (> 100).
        sig_capped = min(sig, 50.0)
        sig_term = math.log1p(sig_capped)
        if sig > 100.0:
            sig_term *= 1.0 / (1.0 + math.log10(sig / 100.0))
        ruwe_mult = 1.0
        if cand.ruwe is not None and math.isfinite(float(cand.ruwe)):
            if float(cand.ruwe) >= 4.0:
                ruwe_mult = 0.25
            elif float(cand.ruwe) >= 2.5:
                ruwe_mult = 0.70
        hgca_boost = 1.5 if (cand.hgca_chi2 is not None and cand.hgca_chi2 >= 11.8) else 1.0
        bright_boost = (
            1.5 if (cand.tmag is not None and cand.tmag <= max_tmag_rv_friendly) else 0.7
        )
        sector_term = math.log1p(max(0, cand.n_tess_sectors))
        score = sig_term * ruwe_mult * hgca_boost * bright_boost * (0.5 + sector_term)
        ranked.append(cand.model_copy(update={"priority_score": float(score)}))
    ranked.sort(key=lambda c: c.priority_score, reverse=True)
    return ranked
