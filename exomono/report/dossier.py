"""Visual 4-panel diagnostic figures, chromaticity predictions, HTML/MD dossiers, and triage index."""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import Any, Sequence

import jinja2
import matplotlib

matplotlib.use("Agg", force=True)
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from exomono.constants import FLAG_DESAT, M_JUP_KG, M_SUN_KG, TESS_PIXEL_SCALE_ARCSEC
from exomono.data.gaia_dr4 import GaiaNeighbor, adaptive_blend_delta_mag
from exomono.detect.duotransit import PeriodAlias
from exomono.vet.physics import PeriodPosteriorResult, mandel_agol_quad_flux
from exomono.vet.schema import CheckResult, CheckStatus, aggregate_status

# Physical constants for Planck blackbody bandpass chromaticity (SI)
_PLANCK_H = 6.62607015e-34
_PLANCK_C = 2.99792458e8
_PLANCK_K = 1.380649e-23

# Effective wavelengths (nm) for Sloan g', r', i', z' and TESS T
BANDPASS_EFFECTIVE_NM: dict[str, float] = {
    "g'": 477.0,
    "r'": 623.0,
    "i'": 762.0,
    "z'": 913.0,
    "T": 786.5,
}


class ChromaticityPrediction(BaseModel):
    """Pre-registered multi-band depth expectation for planet vs blended EB."""

    band_name: str
    effective_wavelength_nm: float
    planet_depth_ppm: float
    eb_depth_ppm: float
    planet_rel_change_pct: float
    eb_rel_change_pct: float
    delta_depth_over_depth: float


class MassLimitCurve(BaseModel):
    """Companion mass upper-limit curve across candidate periods."""

    period_grid_days: list[float]
    rv_m_max_mjup: list[float]
    astro_m_max_mjup: list[float]
    combined_m_max_mjup: list[float]
    archival_summary: str = ""


class DossierData(BaseModel):
    """Complete structured data backing a 1-page candidate dossier & templates."""

    candidate_id: str
    tic_id: int
    gaia_dr4_source_id: int | None = None
    sector: int = 0
    discovery_mode: str = "mode_b_blind"
    ra_deg: float = 0.0
    dec_deg: float = 0.0
    tmag: float | None = None

    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr_red: float | None = None

    host_teff_k: float = 5778.0
    host_logg: float = 4.44
    host_radius_rsun: float = 1.0
    host_mass_msun: float = 1.0
    parallax_mas: float = 10.0

    checks: list[CheckResult] = Field(default_factory=list)
    aggregate_status: CheckStatus = "PASS"

    period_p16_days: float | None = None
    period_p50_days: float | None = None
    period_p84_days: float | None = None
    period_map_days: float | None = None
    duotransit_aliases_days: list[float] = Field(default_factory=list)
    predicted_followup_windows: list[tuple[float, float]] = Field(default_factory=list)

    chromaticity: list[ChromaticityPrediction] = Field(default_factory=list)
    archival_summary: str = ""
    gaia_orbit_summary: dict[str, Any] = Field(default_factory=dict)
    caveats: list[str] = Field(default_factory=list)
    four_panel_png_path: str | None = None

    config_hash: str = ""
    git_commit: str = ""
    created_utc: str = ""


class DossierRenderResult(BaseModel):
    """Paths written by `build_candidate_dossier`."""

    html_path: str
    markdown_path: str
    png_path: str | None = None


def _planck_b_lambda(wavelength_nm: float, teff_k: float) -> float:
    lam_m = max(float(wavelength_nm), 100.0) * 1e-9
    t = max(float(teff_k), 500.0)
    x = (_PLANCK_H * _PLANCK_C) / (lam_m * _PLANCK_K * t)
    x = min(x, 500.0)
    denom = math.expm1(x)
    if denom <= 0.0:
        return 0.0
    return float((2.0 * _PLANCK_H * _PLANCK_C**2) / (lam_m**5 * denom))


def _quad_ld_band_coeffs(wavelength_nm: float, teff_k: float) -> tuple[float, float]:
    """Approximate quadratic limb-darkening (u1, u2) scaling monotonically with 1/lambda."""
    # Solar reference at ~600 nm: u1~0.42, u2~0.24; bluer -> stronger LD, redder -> weaker
    lam_ratio = 786.5 / max(float(wavelength_nm), 250.0)
    t_scale = max(0.7, min(1.4, 5778.0 / max(float(teff_k), 2800.0)))
    u1 = max(0.08, min(0.85, 0.34 * (lam_ratio**0.85) * (t_scale**0.25)))
    u2 = max(0.05, min(0.45, 0.25 * (lam_ratio**0.25)))
    if u1 + u2 >= 0.98:
        scale = 0.95 / (u1 + u2)
        u1 *= scale
        u2 *= scale
    return float(u1), float(u2)


def compute_chromaticity_predictions(
    depth_ppm: float,
    host_teff_k: float = 5778.0,
    companion_teff_k: float = 3600.0,
    blend_flux_fraction_tess: float = 0.25,
    impact_parameter_b: float = 0.3,
    bands: Sequence[str] = ("g'", "r'", "i'", "z'", "T"),
) -> list[ChromaticityPrediction]:
    """Predict Sloan g', r', i', z' + TESS T transit depths for planet vs blended EB.

    Under hypothesis (a) achromatic planetary transit, chromatic depth changes
    via wavelength-dependent quadratic limb darkening evaluated directly with
    `mandel_agol_quad_flux(b, k, u1, u2)` (making low-b central transits slightly
    deeper in bluer bands like g' and shallower in z').
    Under hypothesis (b) a blended/cooler stellar EB (`companion_teff_k`) whose
    flux contributes `blend_flux_fraction_tess` in the TESS bandpass, the
    contaminating flux ratio varies strongly with wavelength via Planck ratios
    B_lambda(T_c)/B_lambda(T_*), yielding a sharp delta_depth / depth
    discriminator between g' and z'.
    """
    d_tess = max(float(depth_ppm), 1.0)
    f_c_tess = max(1e-4, min(0.95, float(blend_flux_fraction_tess)))
    # Flux ratio F_c / F_host in TESS band corresponding to blend_flux_fraction_tess = F_c / (F_host + F_c)
    ratio_tess = f_c_tess / (1.0 - f_c_tess)
    b_ratio_tess = max(
        1e-9,
        _planck_b_lambda(BANDPASS_EFFECTIVE_NM["T"], companion_teff_k)
        / max(_planck_b_lambda(BANDPASS_EFFECTIVE_NM["T"], host_teff_k), 1e-30),
    )

    k_ref = math.sqrt(max(d_tess * 1e-6, 1e-7))
    b_ref = min(max(abs(float(impact_parameter_b)), 0.0), 0.90)
    b_arr = np.array([b_ref], dtype=float)
    u1_t, u2_t = _quad_ld_band_coeffs(BANDPASS_EFFECTIVE_NM["T"], host_teff_k)
    ld_depth_tess = 1.0 - float(mandel_agol_quad_flux(b_arr, k=k_ref, u1=u1_t, u2=u2_t)[0])

    preds: list[ChromaticityPrediction] = []
    for band in bands:
        lam_nm = BANDPASS_EFFECTIVE_NM.get(band, 700.0)
        u1, u2 = _quad_ld_band_coeffs(lam_nm, host_teff_k)
        ld_depth_band = 1.0 - float(mandel_agol_quad_flux(b_arr, k=k_ref, u1=u1, u2=u2)[0])
        # Planet depth normalized to match observed depth_ppm in TESS T
        d_planet = d_tess * (ld_depth_band / max(ld_depth_tess, 1e-12))

        # Blended cooler EB flux ratio F_c(lambda) / F_host(lambda)
        b_ratio = _planck_b_lambda(lam_nm, companion_teff_k) / max(
            _planck_b_lambda(lam_nm, host_teff_k), 1e-30
        )
        flux_ratio_band = ratio_tess * (b_ratio / b_ratio_tess)
        f_blend_band = flux_ratio_band / (1.0 + flux_ratio_band)
        d_eb = d_tess * (f_blend_band / f_c_tess)

        preds.append(
            ChromaticityPrediction(
                band_name=band,
                effective_wavelength_nm=float(lam_nm),
                planet_depth_ppm=float(d_planet),
                eb_depth_ppm=float(d_eb),
                planet_rel_change_pct=float(100.0 * (d_planet - d_tess) / d_tess),
                eb_rel_change_pct=float(100.0 * (d_eb - d_tess) / d_tess),
                delta_depth_over_depth=float((d_eb - d_planet) / d_tess),
            )
        )
    return preds


def compute_companion_mass_limit_curve(
    p_min_days: float = 10.0,
    p_max_days: float = 3000.0,
    n_grid: int = 80,
    host_mass_msun: float = 1.0,
    parallax_mas: float = 10.0,
    rv_upper_semi_amp_ms: float = 200.0,
    astro_upper_a0_mas: float = 0.25,
    gaia_baseline_days: float = 2000.0,
    archival_summary: str = "",
) -> MassLimitCurve:
    """Compute M_max(P) upper limits from Gaia epoch-RV & epoch-astrometry/HGCA."""
    grid = np.geomspace(max(p_min_days, 1.0), max(p_max_days, 20.0), n_grid)
    m_star = max(float(host_mass_msun), 0.1)
    plx = max(float(parallax_mas), 0.1)

    # K = 28.4329 m/s * (Mp/Mj) * (P/yr)^(-1/3) * (M*/Msun)^(-2/3)
    rv_limits = (
        (max(float(rv_upper_semi_amp_ms), 1.0) / 28.4329)
        * ((grid / 365.25) ** (1.0 / 3.0))
        * (m_star ** (2.0 / 3.0))
    )

    # Astrometric photocentre a0 ~ plx * (Mc/M*) * (M* * P_yr^2)^(1/3)
    # Sensitivity degrades roughly as (P / baseline)^1.5 for P > gaia_baseline_days
    p_yr = grid / 365.25
    degradation = np.where(grid > gaia_baseline_days, (grid / gaia_baseline_days) ** 1.5, 1.0)
    a0_eff = max(float(astro_upper_a0_mas), 0.01) * degradation
    mc_msun = (a0_eff / plx) * (m_star ** (2.0 / 3.0)) / (p_yr ** (2.0 / 3.0))
    astro_limits = mc_msun * (M_SUN_KG / M_JUP_KG)

    combined = np.minimum(rv_limits, astro_limits)
    return MassLimitCurve(
        period_grid_days=[float(x) for x in grid],
        rv_m_max_mjup=[float(x) for x in rv_limits],
        astro_m_max_mjup=[float(x) for x in astro_limits],
        combined_m_max_mjup=[float(x) for x in combined],
        archival_summary=archival_summary,
    )


def render_four_panel_png(
    output_path: str | Path,
    candidate_id: str,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    # Panel 1: Light curve + Mandel-Agol + residuals + quality markers
    time_btjd: Sequence[float] | np.ndarray | None = None,
    raw_flux: Sequence[float] | np.ndarray | None = None,
    detrended_flux: Sequence[float] | np.ndarray | None = None,
    flux_err: Sequence[float] | np.ndarray | None = None,
    model_flux: Sequence[float] | np.ndarray | None = None,
    quality: Sequence[int] | np.ndarray | None = None,
    momentum_dump_times: Sequence[float] | None = None,
    # Panel 2: Difference image + PRF centroid + ellipses + Gaia neighbors
    diff_image: np.ndarray | None = None,
    target_col: float = 5.0,
    target_row: float = 5.0,
    centroid_col: float | None = None,
    centroid_row: float | None = None,
    centroid_err_col: float = 0.05,
    centroid_err_row: float = 0.05,
    gaia_neighbors: Sequence[GaiaNeighbor] = (),
    neighbor_pixel_offsets: Sequence[tuple[float, float]] | None = None,
    # Panel 3: Period posterior
    period_posterior: PeriodPosteriorResult | None = None,
    p_circular_days: float | None = None,
    duotransit_aliases: Sequence[PeriodAlias] | Sequence[float] = (),
    # Panel 4: Companion mass limits
    mass_limit_curve: MassLimitCurve | None = None,
    title_override: str | None = None,
    dpi: int = 150,
) -> Path:
    """Render 4-panel headless Matplotlib `Agg` diagnostic PNG for human triage."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.0, 10.0), dpi=dpi)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.25)

    # ---- Panel 1: Light curve + Mandel-Agol fit + residuals (nested GridSpec) ----
    gs_lc = gs[0, 0].subgridspec(2, 1, height_ratios=[3.0, 1.1], hspace=0.06)
    ax_lc = fig.add_subplot(gs_lc[0])
    ax_res = fig.add_subplot(gs_lc[1], sharex=ax_lc)

    dur_days = max(float(duration_hours) / 24.0, 0.5 / 24.0)
    if time_btjd is not None and detrended_flux is not None and len(time_btjd) >= 5:
        t_arr = np.asarray(time_btjd, dtype=float)
        f_det = np.asarray(detrended_flux, dtype=float)
        win = max(2.5 * dur_days, 1.5)
        m = np.isfinite(t_arr) & np.isfinite(f_det) & (np.abs(t_arr - t0_btjd) <= win)
        if int(np.sum(m)) < 5:
            m = np.isfinite(t_arr) & np.isfinite(f_det)
        t_w = t_arr[m] - t0_btjd
        f_w = f_det[m]

        if raw_flux is not None and len(raw_flux) == len(t_arr):
            f_raw = np.asarray(raw_flux, dtype=float)[m]
            med = float(np.nanmedian(f_raw))
            if med > 0:
                f_raw = f_raw / med
            ax_lc.scatter(t_w, f_raw, s=8, alpha=0.35, color="#7f8c8d", label="Raw (norm)")

        if flux_err is not None and len(flux_err) == len(t_arr):
            fe_w = np.asarray(flux_err, dtype=float)[m]
            ax_lc.errorbar(
                t_w,
                f_w,
                yerr=fe_w,
                fmt="o",
                ms=3.0,
                color="#1f4e79",
                alpha=0.8,
                elinewidth=0.7,
                label="Detrended",
            )
        else:
            ax_lc.scatter(t_w, f_w, s=12, color="#1f4e79", alpha=0.85, label="Detrended")

        if model_flux is not None and len(model_flux) == len(t_arr):
            m_w = np.asarray(model_flux, dtype=float)[m]
            order = np.argsort(t_w)
            ax_lc.plot(t_w[order], m_w[order], color="#d62728", lw=2.0, label="Mandel-Agol")
            res = f_w - m_w
        else:
            # Analytic Mandel-Agol fallback curve for display (z = 1 + k at +/- 0.5*T14)
            k_approx = math.sqrt(max(float(depth_ppm) * 1e-6, 1e-7))
            z_grid = (1.0 + k_approx) * np.abs(t_arr[m] - t0_btjd) / (0.5 * dur_days)
            m_w = mandel_agol_quad_flux(z_grid, k=k_approx, u1=0.35, u2=0.25)
            order = np.argsort(t_w)
            ax_lc.plot(t_w[order], m_w[order], color="#d62728", lw=2.0, label="Mandel-Agol")
            res = f_w - m_w

        ax_res.axhline(0.0, color="#666666", lw=0.9, ls="--")
        ax_res.scatter(t_w, res * 1e3, s=9, color="#1f4e79", alpha=0.75)

        desat_dts: list[float] = []
        if quality is not None and len(quality) == len(t_arr):
            q_w = np.asarray(quality, dtype=np.int64)[m]
            is_desat = (q_w & FLAG_DESAT) != 0
            for dt_d in t_w[is_desat]:
                desat_dts.append(float(dt_d))
            other_bad = (q_w != 0) & (~is_desat)
            if np.any(other_bad):
                plotted_q = False
                for t_q in t_w[other_bad]:
                    ax_lc.axvline(
                        float(t_q),
                        color="#95a5a6",
                        alpha=0.35,
                        lw=1.0,
                        label="Quality Flag" if not plotted_q else None,
                    )
                    plotted_q = True
        if momentum_dump_times:
            for t_d in momentum_dump_times:
                dt = float(t_d) - t0_btjd
                if abs(dt) <= win:
                    desat_dts.append(dt)
        # Deduplicate Desat timestamps within 0.005 days
        unique_desat: list[float] = []
        for dt in sorted(desat_dts):
            if not unique_desat or abs(dt - unique_desat[-1]) > 0.005:
                unique_desat.append(dt)
        for idx_d, dt in enumerate(unique_desat):
            ax_lc.axvline(
                dt,
                color="#e67e22",
                ls=":",
                lw=1.5,
                label="Desat (Bit 6)" if idx_d == 0 else None,
            )
    else:
        t_w = np.linspace(-1.5 * dur_days, 1.5 * dur_days, 200)
        k_approx = math.sqrt(max(float(depth_ppm) * 1e-6, 1e-7))
        z_grid = (1.0 + k_approx) * np.abs(t_w) / (0.5 * dur_days)
        m_w = mandel_agol_quad_flux(z_grid, k=k_approx, u1=0.35, u2=0.25)
        ax_lc.plot(t_w, m_w, color="#d62728", lw=2.0, label="Analytic Transit")
        ax_lc.text(
            0.03,
            0.08,
            "Photometry not supplied (analytic preview)",
            transform=ax_lc.transAxes,
            fontsize=8,
            color="#555555",
        )
        ax_res.axhline(0.0, color="#666666", lw=0.9, ls="--")

    ax_lc.set_title(
        f"1. Transit Fit: T0={t0_btjd:.4f} BTJD, T14={duration_hours:.1f} h, "
        f"depth={depth_ppm:.0f} ppm",
        fontsize=10,
        fontweight="bold",
    )
    ax_lc.set_ylabel("Rel. Flux")
    ax_lc.legend(loc="lower right", fontsize=7.5, framealpha=0.85)
    plt.setp(ax_lc.get_xticklabels(), visible=False)
    ax_res.set_ylabel("Res (ppt)", fontsize=8.5)
    ax_res.set_xlabel(f"Time - {t0_btjd:.2f} [days]")

    # ---- Panel 2: TESS Difference Image (OOT - IN) + PRF centroid + Gaia neighbors ----
    ax_img = fig.add_subplot(gs[0, 1])
    if diff_image is not None and diff_image.ndim == 2:
        im = ax_img.imshow(diff_image, origin="lower", cmap="viridis", aspect="equal")
        fig.colorbar(im, ax=ax_img, fraction=0.046, pad=0.04, label="OOT - IN (e-/s)")
    else:
        ax_img.set_facecolor("#f5f7fa")
        ax_img.set_xlim(-0.5, 10.5)
        ax_img.set_ylim(-0.5, 10.5)
        ax_img.set_aspect("equal")
        ax_img.text(
            0.5,
            0.08,
            "TPF difference image unavailable",
            transform=ax_img.transAxes,
            ha="center",
            fontsize=8,
            color="#555555",
        )

    ax_img.plot(
        target_col,
        target_row,
        marker="+",
        ms=13,
        mew=2.0,
        color="#ffffff" if diff_image is not None else "#111111",
        label="Target WCS",
    )
    if centroid_col is not None and centroid_row is not None:
        ax_img.plot(
            centroid_col,
            centroid_row,
            marker="x",
            ms=9,
            mew=2.0,
            color="#ff3333",
            label="PRF Centroid",
        )
        for n_sig, ls in [(1.0, "-"), (3.0, "--")]:
            ell = Ellipse(
                xy=(centroid_col, centroid_row),
                width=2.0 * n_sig * max(centroid_err_col, 0.02),
                height=2.0 * n_sig * max(centroid_err_row, 0.02),
                fill=False,
                edgecolor="#ff3333",
                linestyle=ls,
                linewidth=1.3,
                label=f"{int(n_sig)}sigma" if n_sig in (1.0, 3.0) else None,
            )
            ax_img.add_patch(ell)

    delta_limit = adaptive_blend_delta_mag(depth_ppm)
    for idx, nb in enumerate(gaia_neighbors[:10]):
        if neighbor_pixel_offsets is not None and idx < len(neighbor_pixel_offsets):
            nb_col = target_col + neighbor_pixel_offsets[idx][0]
            nb_row = target_row + neighbor_pixel_offsets[idx][1]
        else:
            # Spread cleanly along radial separation if exact PA not provided
            ang = idx * 0.9
            rad_pix = nb.separation_arcsec / TESS_PIXEL_SCALE_ARCSEC
            nb_col = target_col + rad_pix * math.cos(ang)
            nb_row = target_row + rad_pix * math.sin(ang)
        capable = nb.delta_g_mag is not None and nb.delta_g_mag <= delta_limit
        marker_col = "#ffd700" if capable else "#7f8c8d"
        ax_img.scatter([nb_col], [nb_row], s=42, color=marker_col, edgecolors="k", zorder=5)
        dg_label = f"dG={nb.delta_g_mag:.1f}" if nb.delta_g_mag is not None else "dG=?"
        ax_img.annotate(
            dg_label + ("*" if capable else ""),
            (nb_col, nb_row),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            color="#ffffff" if diff_image is not None else "#111111",
        )

    ax_img.set_title("2. Difference Image (OOT - IN) & Gaia DR4 Blends", fontsize=10, fontweight="bold")
    ax_img.set_xlabel("Detector Col (px)")
    ax_img.set_ylabel("Detector Row (px)")
    ax_img.legend(loc="lower right", fontsize=7.0, framealpha=0.82)

    # ---- Panel 3: Single-transit period posterior p(P|D) ----
    ax_per = fig.add_subplot(gs[1, 0])
    if period_posterior is not None and len(period_posterior.period_grid_days) >= 2:
        p_grid = np.asarray(period_posterior.period_grid_days, dtype=float)
        pdf = np.asarray(period_posterior.posterior_pdf, dtype=float)
        ax_per.plot(p_grid, pdf, color="#1b7837", lw=2.0, label="p(P | D) + Window")
        in_ci = (p_grid >= period_posterior.p16_days) & (p_grid <= period_posterior.p84_days)
        ax_per.fill_between(p_grid, 0.0, pdf, where=in_ci, color="#1b7837", alpha=0.22, label="16-84% CI")
        ax_per.axvline(
            period_posterior.p50_days,
            color="#00441b",
            lw=1.6,
            ls="-",
            label=f"P50={period_posterior.p50_days:.1f} d",
        )
        if p_circular_days is not None and p_circular_days > 0:
            ax_per.axvline(
                p_circular_days,
                color="#762a83",
                lw=1.4,
                ls="--",
                label=f"P_circ={p_circular_days:.1f} d",
            )
    else:
        ax_per.text(
            0.5,
            0.5,
            "Period posterior unavailable",
            transform=ax_per.transAxes,
            ha="center",
            fontsize=9,
        )

    for idx, alias in enumerate(duotransit_aliases):
        p_al = alias.period_days if isinstance(alias, PeriodAlias) else float(alias)
        ax_per.axvline(
            p_al,
            color="#d95f02",
            ls=":",
            lw=1.2,
            label="Duotransit aliases" if idx == 0 else None,
        )

    ax_per.set_xscale("log")
    ax_per.set_ylim(bottom=0.0)
    ax_per.set_title("3. Single-Transit Period Posterior p(P | D)", fontsize=10, fontweight="bold")
    ax_per.set_xlabel("Orbital Period P [days]")
    ax_per.set_ylabel("Posterior Density [1/d]")
    if ax_per.get_legend_handles_labels()[0]:
        ax_per.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    # ---- Panel 4: Companion mass upper limits M_max(P) ----
    ax_mass = fig.add_subplot(gs[1, 1])
    curve = mass_limit_curve or compute_companion_mass_limit_curve()
    p_m = np.asarray(curve.period_grid_days, dtype=float)
    ax_mass.plot(
        p_m,
        curve.rv_m_max_mjup,
        color="#2b8cbe",
        lw=2.0,
        label="Gaia DR4 Epoch-RV M_max",
    )
    ax_mass.plot(
        p_m,
        curve.astro_m_max_mjup,
        color="#8856a7",
        lw=2.0,
        ls="-.",
        label="Gaia Astrometry / HGCA M_max",
    )
    ax_mass.axhline(13.0, color="#e67e22", ls="--", lw=1.3, label="13 M_J (BD limit)")
    ax_mass.axhline(80.0, color="#d62728", ls="--", lw=1.3, label="80 M_J (Stellar limit)")
    if curve.archival_summary:
        ax_mass.text(
            0.03,
            0.05,
            curve.archival_summary,
            transform=ax_mass.transAxes,
            fontsize=7.5,
            bbox={"boxstyle": "round", "facecolor": "#ffffff", "alpha": 0.85},
        )
    ax_mass.set_xscale("log")
    ax_mass.set_yscale("log")
    ax_mass.set_ylim(0.5, 500.0)
    ax_mass.set_title("4. Companion Mass Limits & Archival Exclusions", fontsize=10, fontweight="bold")
    ax_mass.set_xlabel("Orbital Period P [days]")
    ax_mass.set_ylabel("Upper Limit M_max [M_Jup]")
    ax_mass.legend(loc="upper left", fontsize=7.3, framealpha=0.85)

    fig.suptitle(
        title_override if title_override is not None else f"ExoMono Candidate Diagnostic Dossier: {candidate_id}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


_HTML_ENV = jinja2.Environment(autoescape=True)


_DOSSIER_HTML_TEMPLATE = _HTML_ENV.from_string(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ExoMono Dossier — {{ d.candidate_id }}</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 20px auto; max-width: 1180px; color: #1b2430; background: #f8fafc; line-height: 1.45; }
    .header { display: flex; justify-content: space-between; align-items: center; background: #ffffff; border: 1px solid #dbe2ea; border-radius: 8px; padding: 14px 20px; margin-bottom: 16px; }
    .badge { padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 0.9rem; color: #fff; }
    .badge-PASS { background: #198754; }
    .badge-WARN { background: #d97706; }
    .badge-FAIL { background: #dc2626; }
    .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
    .card { background: #fff; border: 1px solid #dbe2ea; border-radius: 8px; padding: 10px 14px; }
    .card h4 { margin: 0 0 4px 0; font-size: 0.78rem; text-transform: uppercase; color: #5b6978; }
    .card p { margin: 0; font-weight: 600; font-size: 1.02rem; }
    .panel-box { background: #fff; border: 1px solid #dbe2ea; border-radius: 8px; padding: 12px; margin-bottom: 16px; text-align: center; }
    .panel-box img { max-width: 100%; height: auto; border-radius: 4px; }
    table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #dbe2ea; margin-bottom: 18px; font-size: 0.88rem; }
    th, td { border-bottom: 1px solid #e5eaf0; padding: 7px 10px; text-align: left; vertical-align: top; }
    th { background: #f1f5f9; font-weight: 600; }
    code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }
    .caveats { background: #fffbeb; border: 1px solid #fcd34d; border-radius: 8px; padding: 12px 16px; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1 style="margin:0;font-size:1.35rem;">{{ d.candidate_id }} (TIC {{ d.tic_id }})</h1>
      <div style="font-size:0.86rem;color:#52606d;">
        Mode: <code>{{ d.discovery_mode }}</code> | Sector {{ d.sector }} | Gaia DR4: <code>{{ d.gaia_dr4_source_id if d.gaia_dr4_source_id else "N/A" }}</code> | RA/Dec: {{ "%.5f"|format(d.ra_deg) }}, {{ "%.5f"|format(d.dec_deg) }}
      </div>
    </div>
    <span class="badge badge-{{ d.aggregate_status }}">{{ d.aggregate_status }}</span>
  </div>

  <div class="grid">
    <div class="card"><h4>Transit Ephemeris</h4><p>T0={{ "%.4f"|format(d.t0_btjd) }} BTJD</p><small>T14={{ "%.2f"|format(d.duration_hours) }} h, Depth={{ "%.0f"|format(d.depth_ppm) }} ppm</small></div>
    <div class="card"><h4>Period Posterior</h4><p>{% if d.period_p50_days %}{{ "%.1f"|format(d.period_p50_days) }} d{% else %}N/A{% endif %}</p><small>{% if d.period_p16_days and d.period_p84_days %}[{{ "%.1f"|format(d.period_p16_days) }}, {{ "%.1f"|format(d.period_p84_days) }}] d{% else %}Single-transit prior{% endif %}</small></div>
    <div class="card"><h4>Host Star</h4><p>Teff={{ "%.0f"|format(d.host_teff_k) }} K</p><small>logg={{ "%.2f"|format(d.host_logg) }}, R={{ "%.2f"|format(d.host_radius_rsun) }} Rsun, M={{ "%.2f"|format(d.host_mass_msun) }} Msun</small></div>
    <div class="card"><h4>Follow-up Windows</h4><p>{{ d.predicted_followup_windows|length }} window(s)</p><small>{% if d.predicted_followup_windows %}[{{ "%.2f"|format(d.predicted_followup_windows[0][0]) }}, {{ "%.2f"|format(d.predicted_followup_windows[0][1]) }}]{% else %}See period posterior{% endif %}</small></div>
  </div>

  {% if png_rel_path %}
  <div class="panel-box">
    <img src="{{ png_rel_path }}" alt="4-Panel Diagnostic Figure for {{ d.candidate_id }}" />
  </div>
  {% endif %}

  <h2>Vetting Gauntlet Results (Exact Metric Citations)</h2>
  <table>
    <thead><tr><th>Check Name</th><th>Status</th><th>Score</th><th>Flat Metrics (<code>metrics.&lt;check_name&gt;.&lt;key&gt;</code>)</th><th>Explanation</th></tr></thead>
    <tbody>
      {% for chk in d.checks %}
      <tr>
        <td><code>{{ chk.name }}</code></td>
        <td><span class="badge badge-{{ chk.status }}">{{ chk.status }}</span></td>
        <td>{{ "%.3f"|format(chk.score) }}</td>
        <td>
          {% for k, v in chk.metrics.items() %}
          <div><code>metrics.{{ chk.name }}.{{ k }}</code> = <code>{{ v }}</code></div>
          {% endfor %}
        </td>
        <td>{{ chk.explanation }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Pre-Registered Chromaticity Predictions (Sloan g', r', i', z' vs TESS T)</h2>
  <table>
    <thead><tr><th>Band</th><th>lambda_eff (nm)</th><th>Planet Depth (ppm)</th><th>Blended EB Depth (ppm)</th><th>Planet dD/D (%)</th><th>EB dD/D (%)</th><th>Discriminator (dEB - dPl)/DT</th></tr></thead>
    <tbody>
      {% for c in d.chromaticity %}
      <tr>
        <td><strong>{{ c.band_name }}</strong></td>
        <td>{{ "%.1f"|format(c.effective_wavelength_nm) }}</td>
        <td>{{ "%.1f"|format(c.planet_depth_ppm) }}</td>
        <td>{{ "%.1f"|format(c.eb_depth_ppm) }}</td>
        <td>{{ "%+.2f"|format(c.planet_rel_change_pct) }}%</td>
        <td>{{ "%+.2f"|format(c.eb_rel_change_pct) }}%</td>
        <td>{{ "%+.3f"|format(c.delta_depth_over_depth) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <div class="caveats">
    <h3 style="margin-top:0;">Scientific Integrity Caveats</h3>
    <ul>
      {% for cav in d.caveats %}
      <li>{{ cav }}</li>
      {% endfor %}
    </ul>
  </div>
</body>
</html>
"""
)


def _default_caveats(dossier: DossierData) -> list[str]:
    base = [
        (
            "Validation Tier FPP_INDICATIVE: Statistical FPP alone never establishes "
            "planetary confirmation for giant candidates (Rp >= 0.4 R_Jup), because brown "
            "dwarfs and late-M dwarfs share the ~1 R_Jup radius plateau; RV mass measurement "
            "is required for CONFIRMED status."
        ),
        (
            "SB2 Light-Cancellation Caveat: Low Gaia RUWE or small photocentre "
            "amplitude Delta_alpha ~ a * (q/(1+q) - beta) with beta = L2/(L1+L2) cannot "
            "independently exclude a near-equal-mass luminous spectroscopic binary (SB2) "
            "without RVS/RV follow-up."
        ),
    ]
    merged = list(dossier.caveats)
    for item in base:
        if item not in merged:
            merged.append(item)
    return merged


def build_candidate_dossier(
    dossier: DossierData,
    output_dir: str | Path,
    png_filename: str | None = None,
) -> DossierRenderResult:
    """Render 1-page HTML (Jinja2) + Markdown candidate dossier pairing the 4-panel PNG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checks = dossier.checks
    agg = aggregate_status(checks) if checks else dossier.aggregate_status
    chrom = dossier.chromaticity or compute_chromaticity_predictions(
        depth_ppm=dossier.depth_ppm,
        host_teff_k=dossier.host_teff_k,
    )
    enriched = dossier.model_copy(
        update={
            "aggregate_status": agg,
            "chromaticity": chrom,
            "caveats": _default_caveats(dossier),
            "created_utc": dossier.created_utc
            or datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
    )

    png_rel: str | None = png_filename or enriched.four_panel_png_path
    if png_rel and Path(png_rel).is_absolute():
        try:
            png_rel = Path(png_rel).relative_to(out_dir).as_posix()
        except ValueError:
            png_rel = Path(png_rel).name

    html_path = out_dir / f"{enriched.candidate_id}_dossier.html"
    md_path = out_dir / f"{enriched.candidate_id}_dossier.md"

    html_content = _DOSSIER_HTML_TEMPLATE.render(d=enriched, png_rel_path=png_rel)
    html_path.write_text(html_content, encoding="utf-8")

    md_lines = [
        f"# ExoMono Dossier: {enriched.candidate_id} (TIC {enriched.tic_id}) — **{enriched.aggregate_status}**",
        "",
        f"- **Discovery Mode:** `{enriched.discovery_mode}` | **Sector:** {enriched.sector} | **Gaia DR4:** `{enriched.gaia_dr4_source_id}`",
        f"- **Ephemeris:** `T0 = {enriched.t0_btjd:.5f}` BTJD, `T14 = {enriched.duration_hours:.2f}` h, `depth = {enriched.depth_ppm:.1f}` ppm",
        (
            f"- **Period Posterior:** `{enriched.period_p50_days:.1f}` d "
            f"[`{enriched.period_p16_days:.1f}`, `{enriched.period_p84_days:.1f}`] d"
            if enriched.period_p50_days and enriched.period_p16_days and enriched.period_p84_days
            else "- **Period Posterior:** N/A"
        ),
        (
            f"- **4-Panel Diagnostic Figure:** `{png_rel}`"
            if png_rel
            else "- **4-Panel Diagnostic Figure:** N/A"
        ),
        "",
        "## Vetting Gauntlet Results",
        "",
        "| Check Name | Status | Score | Metrics (`metrics.<check_name>.<key>`) | Explanation |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    if enriched.gaia_orbit_summary:
        orb_str = ", ".join(f"`{k}={v}`" for k, v in enriched.gaia_orbit_summary.items() if v is not None)
        if orb_str:
            md_lines.insert(4, f"- **Gaia DR4 Orbit Metadata:** {orb_str}")

    for chk in enriched.checks:
        m_str = "; ".join(f"`metrics.{chk.name}.{k}={v}`" for k, v in chk.metrics.items())
        md_lines.append(
            f"| `{chk.name}` | **{chk.status}** | {chk.score:.3f} | {m_str} | {chk.explanation} |"
        )

    md_lines.extend(
        [
            "",
            "## Chromaticity Predictions (Sloan g', r', i', z' & TESS T)",
            "",
            "| Band | lambda_eff (nm) | Planet Depth (ppm) | Blended EB Depth (ppm) | Discriminator (dEB - dPl)/DT |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in enriched.chromaticity:
        md_lines.append(
            f"| **{c.band_name}** | {c.effective_wavelength_nm:.1f} | {c.planet_depth_ppm:.1f} | "
            f"{c.eb_depth_ppm:.1f} | {c.delta_depth_over_depth:+.3f} |"
        )

    md_lines.extend(["", "## Scientific Integrity Caveats", ""])
    for cav in enriched.caveats:
        md_lines.append(f"- {cav}")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return DossierRenderResult(
        html_path=str(html_path),
        markdown_path=str(md_path),
        png_path=str(out_dir / png_rel) if png_rel else None,
    )


_TRIAGE_INDEX_TEMPLATE = _HTML_ENV.from_string(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ExoMono Batch Triage Index</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 20px auto; max-width: 1200px; color: #1b2430; background: #f8fafc; }
    table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #dbe2ea; font-size: 0.9rem; }
    th, td { border-bottom: 1px solid #e5eaf0; padding: 8px 10px; text-align: left; }
    th { background: #f1f5f9; }
    .badge { padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; color: #fff; }
    .badge-PASS { background: #198754; }
    .badge-WARN { background: #d97706; }
    .badge-FAIL { background: #dc2626; }
  </style>
</head>
<body>
  <h1>ExoMono Batch Triage Index ({{ rows|length }} candidates)</h1>
  <table>
    <thead>
      <tr>
        <th>Rank</th>
        <th>Candidate</th>
        <th>TIC ID</th>
        <th>Status</th>
        <th>T0 (BTJD)</th>
        <th>T14 (h)</th>
        <th>Depth (ppm)</th>
        <th>SNR_red</th>
        <th>P50 (d)</th>
        <th>FPP_P50</th>
        <th>Dossier</th>
      </tr>
    </thead>
    <tbody>
      {% for row in rows %}
      <tr>
        <td>{{ loop.index }}</td>
        <td><strong>{{ row.candidate_id }}</strong></td>
        <td>{{ row.tic_id }}</td>
        <td><span class="badge badge-{{ row.status }}">{{ row.status }}</span></td>
        <td>{{ "%.4f"|format(row.t0_btjd) }}</td>
        <td>{{ "%.2f"|format(row.duration_hours) }}</td>
        <td>{{ "%.0f"|format(row.depth_ppm) }}</td>
        <td>{{ "%.2f"|format(row.snr_red) if row.snr_red is not none else "N/A" }}</td>
        <td>{{ "%.1f"|format(row.period_p50_days) if row.period_p50_days is not none else "N/A" }}</td>
        <td>{{ "%.4f"|format(row.fpp_p50) if row.fpp_p50 is not none else "N/A" }}</td>
        <td><a href="{{ row.dossier_rel_path }}">Open 1-page dossier</a></td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>
"""
)


def build_triage_index_html(
    entries: Sequence[tuple[DossierData, str]],
    output_path: str | Path,
) -> Path:
    """Rank candidates (`PASS` -> `WARN` -> `FAIL`, then `snr_red` desc) into `index.html`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    status_rank = {"PASS": 0, "WARN": 1, "FAIL": 2}

    rows: list[dict[str, Any]] = []
    for d, rel_href in entries:
        fpp_val: float | None = None
        for chk in d.checks:
            if chk.name == "fpp_indicative" and "fpp_p50" in chk.metrics:
                val = chk.metrics["fpp_p50"]
                if isinstance(val, (int, float)):
                    fpp_val = float(val)
        rows.append(
            {
                "candidate_id": d.candidate_id,
                "tic_id": d.tic_id,
                "status": d.aggregate_status,
                "status_rank": status_rank.get(d.aggregate_status, 3),
                "t0_btjd": d.t0_btjd,
                "duration_hours": d.duration_hours,
                "depth_ppm": d.depth_ppm,
                "snr_red": d.snr_red,
                "period_p50_days": d.period_p50_days,
                "fpp_p50": fpp_val,
                "dossier_rel_path": rel_href,
            }
        )

    rows.sort(
        key=lambda r: (
            r["status_rank"],
            -(r["snr_red"] if r["snr_red"] is not None else -1.0),
            r["fpp_p50"] if r["fpp_p50"] is not None else 1.0,
            r["candidate_id"],
        )
    )
    out.write_text(_TRIAGE_INDEX_TEMPLATE.render(rows=rows), encoding="utf-8")
    return out
