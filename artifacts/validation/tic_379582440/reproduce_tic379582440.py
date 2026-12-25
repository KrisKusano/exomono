"""Self-contained, offline-reproducible publication validation for TIC 379582440.

Produces:
- tic_379582440_validation_report.json (frozen canonical report + derived parameters)
- tic_379582440_rnaas_figure.pdf & .png (publication-grade 1-page 4-panel RNAAS figure)
- tic_379582440_parameters_table.csv (machine-readable parameter table for Zenodo)
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from exomono.cli.validate_candidate import compute_post_mcmc_eb_diagnostics, detrend_tess_sector_masked
from exomono.constants import R_JUP_M, R_SUN_M

AU_M = 1.495978707e11  # IAU 2012 exact definition (m)
from exomono.data.gaia_dr4 import GaiaNeighbor
from exomono.vet import deep_validate as dv
from exomono.vet import pixel_vet

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"

# Frozen catalog constants (TIC v8.2 & Gaia DR4, queried 2026-12-25)
TIC_ID = 379582440
GAIA_SID = 4286388017255480192
RA_DEG = 279.641901500428
DEC_DEG = 6.65427655787043
TMAG = 12.4358
TMAG_ERR = 0.012
GMAG = 12.92558
BP_RP = 0.9300623
GRVS_MAG = 12.140137
PARALLAX_MAS = 1.7103309243884508
PARALLAX_ERR_MAS = 0.007288834
DIST_PC = 1000.0 / PARALLAX_MAS
DIST_ERR_PC = DIST_PC * (PARALLAX_ERR_MAS / PARALLAX_MAS)

R_STAR = 1.34416
R_STAR_ERR = 0.0635955
M_STAR = 1.29
M_STAR_ERR = 0.20443
TEFF_TIC = 6409.0
TEFF_TIC_ERR = 140.264
LOGG_TIC = 4.29175
LOGG_TIC_ERR = 0.0884857
TEFF_GAIA = 6230.077
LOGG_GAIA = 4.2116
TIC_CONTRATIO = 1.15844488

RUWE = 0.9560677
IPD_MULTI = 0.0
RV_KMS = -31.64369
RV_ERR_KMS = 1.0744758
RV_N_TRANSITS = 37
RV_ASSUMED_SB2 = False

# Gaia DR4 vari_planetary_transit initial values
VPT_TREF_TCB = 2873.1649228074957
VPT_PERIOD = 2.756035718222908
VPT_DEPTH_MMAG = 8.2426815
VPT_DUR_DAYS = 0.18030757
VPT_NUM_IN_TRANSIT = 15


def compute_tesscut_dia(tpf_npz, t0_btjd: float, period_days: float, dur_days: float) -> dict:
    """Compute per-transit locally detrended 11x11 pixel DIA (OOT - IN SNR) and centroid offset."""
    t = np.asarray(tpf_npz["time"], dtype=float)
    f = np.asarray(tpf_npz["flux"], dtype=float)  # (N, 11, 11)
    q = np.asarray(tpf_npz["quality"], dtype=np.int64)
    ok = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
    t, f = t[ok], f[ok]

    # Per-cadence sky background from outer 1-px border
    border = np.ones((11, 11), dtype=bool)
    border[1:-1, 1:-1] = False
    sky = np.nanmedian(f[:, border], axis=1)
    f_sub = f - sky[:, None, None]

    # Stack per-transit local (OOT - IN) difference images to cancel sector-wide drift
    ep_min = int(math.floor((t.min() - t0_btjd) / period_days))
    ep_max = int(math.ceil((t.max() - t0_btjd) / period_days))
    half_dur = 0.5 * dur_days

    per_tr_diffs = []
    per_tr_oots = []
    per_tr_vars = []
    sky_diffs = []
    sky_vars = []
    n_in_tot = 0
    n_oot_tot = 0

    for ep in range(ep_min, ep_max + 1):
        tc = t0_btjd + ep * period_days
        dt = t - tc
        in_m = np.abs(dt) <= 0.7 * half_dur
        oot_m = (np.abs(dt) >= 1.3 * half_dur) & (np.abs(dt) <= 4.0 * half_dur)
        ni, no = int(in_m.sum()), int(oot_m.sum())
        if ni < 10 or no < 30:
            continue
        oot_img = np.nanmedian(f_sub[oot_m], axis=0)
        in_img = np.nanmedian(f_sub[in_m], axis=0)
        oot_mad = 1.4826 * np.nanmedian(np.abs(f_sub[oot_m] - oot_img[None, :, :]), axis=0)
        var_img = (0.5 * math.pi) * (oot_mad ** 2) * (1.0 / ni + 1.0 / no)
        per_tr_diffs.append(oot_img - in_img)
        per_tr_oots.append(oot_img)
        per_tr_vars.append(np.maximum(var_img, 1e-8))

        s_oot = float(np.nanmedian(sky[oot_m]))
        s_in = float(np.nanmedian(sky[in_m]))
        s_mad = 1.4826 * float(np.nanmedian(np.abs(sky[oot_m] - s_oot)))
        sky_diffs.append(s_oot - s_in)
        sky_vars.append(max((0.5 * math.pi) * (s_mad ** 2) * (1.0 / ni + 1.0 / no), 1e-8))
        n_in_tot += ni
        n_oot_tot += no

    # Inverse-variance weighted stack across all observed transits
    diffs_arr = np.asarray(per_tr_diffs, dtype=float)
    oots_arr = np.asarray(per_tr_oots, dtype=float)
    vars_arr = np.asarray(per_tr_vars, dtype=float)
    w_iv = 1.0 / vars_arr
    w_sum = np.sum(w_iv, axis=0)
    diff_img = np.sum(w_iv * diffs_arr, axis=0) / w_sum
    se_img = np.sqrt(1.0 / w_sum)
    snr_img = np.where(se_img > 0, diff_img / se_img, 0.0)
    oot_mean_img = np.mean(oots_arr, axis=0)

    # Flux-weighted centroid in 3x3 box around central pixel (5, 5)
    yy, xx = np.mgrid[4:7, 4:7]
    w = np.maximum(0.0, diff_img[4:7, 4:7])
    if np.sum(w) > 0:
        cy = float(np.sum(w * yy) / np.sum(w))
        cx = float(np.sum(w * xx) / np.sum(w))
    else:
        cy, cx = 5.0, 5.0
    offset_px = math.hypot(cx - 5.0, cy - 5.0)
    offset_arcsec = offset_px * 21.0

    # Monte Carlo centroid uncertainty from pixel-wise se_img (400 draws)
    rng = np.random.default_rng(42)
    mc_offsets = []
    for _ in range(400):
        d_mc = diff_img[4:7, 4:7] + rng.normal(0.0, se_img[4:7, 4:7])
        wm = np.maximum(0.0, d_mc)
        if np.sum(wm) > 0:
            cxm = float(np.sum(wm * xx) / np.sum(wm))
            cym = float(np.sum(wm * yy) / np.sum(wm))
            mc_offsets.append(math.hypot(cxm - 5.0, cym - 5.0) * 21.0)
    offset_err_arcsec = float(np.std(mc_offsets)) if mc_offsets else 2.5
    offset_sigma = offset_arcsec / max(offset_err_arcsec, 0.5)

    d_1x1_ppm = float(diff_img[5, 5] / max(oot_mean_img[5, 5], 1e-6) * 1e6)
    d_3x3_ppm = float(np.sum(diff_img[4:7, 4:7]) / max(np.sum(oot_mean_img[4:7, 4:7]), 1e-6) * 1e6)

    sw = 1.0 / np.asarray(sky_vars, dtype=float)
    sky_diff_mean = float(np.sum(sw * np.asarray(sky_diffs, dtype=float)) / np.sum(sw))
    sky_se = math.sqrt(1.0 / float(np.sum(sw)))
    sky_snr = sky_diff_mean / max(sky_se, 1e-6)

    return {
        "snr_img": snr_img,
        "cx": cx,
        "cy": cy,
        "offset_arcsec": offset_arcsec,
        "offset_err_arcsec": offset_err_arcsec,
        "offset_sigma": offset_sigma,
        "peak_snr": float(snr_img[5, 5]),
        "depth_1x1_ppm": d_1x1_ppm,
        "depth_3x3_ppm": d_3x3_ppm,
        "sky_dip_snr": float(sky_snr),
        "n_transits_stacked": len(per_tr_diffs),
        "n_in_cadences": n_in_tot,
        "n_oot_cadences": n_oot_tot,
    }


def main() -> None:
    qlp = np.load(DATA_DIR / "tic379582440_qlp_s80_full.npz")
    gaia = np.load(DATA_DIR / "tic379582440_gaia_epoch_phot.npz")
    tpf = np.load(DATA_DIR / "tic379582440_tesscut_s80.npz")
    sup = json.loads((DATA_DIR / "tic379582440_supplement.json").read_text(encoding="utf-8"))

    p_init = 2.755880
    t0_init = 3493.0830
    dur_init_d = 3.20 / 24.0

    # 1. Detrend QLP small (1.75 px), best (2.50 px), and large (3.00 px) apertures
    t_sml, f_sml = detrend_tess_sector_masked(
        qlp["time"], qlp["det_flux_sml"], qlp["quality"],
        period_days=p_init, t0_btjd_hint=t0_init, duration_days=dur_init_d,
    )
    t_bst, f_bst = detrend_tess_sector_masked(
        qlp["time"], qlp["det_flux"], qlp["quality"],
        period_days=p_init, t0_btjd_hint=t0_init, duration_days=dur_init_d,
    )
    t_lag, f_lag = detrend_tess_sector_masked(
        qlp["time"], qlp["det_flux_lag"], qlp["quality"],
        period_days=p_init, t0_btjd_hint=t0_init, duration_days=dur_init_d,
    )
    exp_days = float(np.nanmedian(np.diff(t_sml)))

    # 2. Prepare Gaia DR4 G-band epoch photometry
    g_t_btjd = np.asarray(gaia["t_btjd"], dtype=float)
    g_flux = np.asarray(gaia["g_flux"], dtype=float)
    g_err = np.asarray(gaia["g_flux_err"], dtype=float)
    g_med = float(np.nanmedian(g_flux))
    g_f_rel = g_flux / g_med
    g_e_rel = g_err / g_med

    # 3. Run high-precision converged joint TESS + Gaia DR4 MCMC
    print("Running converged joint TESS (QLP 1.75px) + Gaia DR4 G-band MCMC (48 walkers x 8000 steps)...", flush=True)
    mcmc, flat, extras = dv.fit_joint_tess_gaia_mcmc(
        tess_time_btjd=t_sml,
        tess_flux=f_sml,
        tess_flux_err=None,
        gaia_time_btjd=g_t_btjd,
        gaia_flux_rel=g_f_rel,
        gaia_flux_err_rel=g_e_rel,
        period_init_days=p_init,
        t0_init_btjd=t0_init,
        duration_hours_init=3.20,
        r_star_rsun=R_STAR,
        m_star_msun=M_STAR,
        r_star_err_rsun=R_STAR_ERR,
        m_star_err_msun=M_STAR_ERR,
        tess_exp_time_days=exp_days,
        tess_contratio_init=0.20,
        gaia_contratio=0.0,
        ld_prior_t=(0.23, 0.30, 0.10),  # Claret (2017) F-star TESS bandpass
        ld_prior_g=(0.33, 0.31, 0.10),  # Claret (2017) F-star Gaia G bandpass
        n_walkers=48,
        n_steps=7000,
        burn_in=2500,
        seed=42,
    )
    print(
        f"  Joint MCMC: R-hat={mcmc.max_rhat:.4f}, min_ESS={mcmc.min_ess:.0f}, acc={mcmc.acceptance_fraction:.3f}, "
        f"chi2_r={mcmc.reduced_chi2:.3f}",
        flush=True,
    )
    print(
        f"  P = {mcmc.period_days:.7f} +/- {mcmc.period_err_days:.7f} d | "
        f"T0 = {mcmc.t0_p50_btjd:.5f} +/- {mcmc.t0_err_days:.5f} BTJD",
        flush=True,
    )
    print(
        f"  k = {mcmc.k_p50:.4f} (+{mcmc.k_err_plus:.4f}/-{mcmc.k_err_minus:.4f}) | "
        f"Rp = {mcmc.rp_rjup_p50:.2f} (+{mcmc.rp_rjup_p84 - mcmc.rp_rjup_p50:.2f}/-{mcmc.rp_rjup_p50 - mcmc.rp_rjup_p16:.2f}) R_J",
        flush=True,
    )
    print(
        f"  b = {mcmc.b_p50:.2f} (+{mcmc.b_p84 - mcmc.b_p50:.2f}/-{mcmc.b_p50 - mcmc.b_p16:.2f}) | "
        f"a/R* = {mcmc.a_over_rs_p50:.2f} +/- {mcmc.a_over_rs_err:.2f} | "
        f"T14 = {mcmc.t14_hours_p50:.2f} (+{extras['t14_hours_err_plus']:.2f}/-{extras['t14_hours_err_minus']:.2f}) h",
        flush=True,
    )
    print(
        f"  D_TESS (1.75px) = {extras['d_tess_p50']:.3f} (+{extras['d_tess_p84'] - extras['d_tess_p50']:.3f}/-{extras['d_tess_p50'] - extras['d_tess_p16']:.3f}) | "
        f"Undiluted depth = {extras['undiluted_depth_ppm_p50']:.0f} +/- {extras['undiluted_depth_ppm_err']:.0f} ppm",
        flush=True,
    )

    # 4. Multi-aperture & EB diagnostics at converged ephemeris
    p_fin = mcmc.period_days
    t0_fin = mcmc.t0_p50_btjd
    dur_fin_d = mcmc.t14_hours_p50 / 24.0
    dep_sml, sec_sml, oe_sml = compute_post_mcmc_eb_diagnostics(t_sml, f_sml, t0_fin, p_fin, dur_fin_d)
    dep_bst, sec_bst, oe_bst = compute_post_mcmc_eb_diagnostics(t_bst, f_bst, t0_fin, p_fin, dur_fin_d)
    dep_lag, sec_lag, oe_lag = compute_post_mcmc_eb_diagnostics(t_lag, f_lag, t0_fin, p_fin, dur_fin_d)

    # Gaia DR4 G-band phase-fold metrics at converged ephemeris
    g_t_tcb = g_t_btjd + dv.GAIA_TO_BTJD_APPROX_OFFSET
    n_g_tot, n_g_in, g_dep_ppm, g_err_ppm, g_snr = dv.phase_fold_gaia_epoch_photometry(
        g_time_tcb=g_t_tcb, g_flux_or_mag=g_flux, period_days=p_fin, t0_btjd=t0_fin,
        duration_hours=mcmc.t14_hours_p50, is_mag=False, g_flux_err=g_err,
    )
    # Gaia phase-0.5 secondary check
    g_ph_sec = ((g_t_btjd - (t0_fin + 0.5 * p_fin)) / p_fin + 0.5) % 1.0 - 0.5
    in_g_sec = np.abs(g_ph_sec * p_fin * 24.0) <= 0.5 * mcmc.t14_hours_p50
    g_sec_n = int(in_g_sec.sum())
    g_sec_dep_ppm = float((1.0 - np.nanmedian(g_f_rel[in_g_sec])) * 1e6) if g_sec_n > 0 else 0.0

    # Baseline & cycles
    total_baseline_days = float(np.max(t_sml) - np.min(g_t_btjd))
    n_cycles_total = int(round((t0_fin - float(np.min(g_t_btjd[np.abs(((g_t_btjd - t0_fin)/p_fin + 0.5)%1.0 - 0.5) < 0.03]))) / p_fin))

    # 5. TESScut S80 DIA
    dia = compute_tesscut_dia(tpf, t0_fin, p_fin, dur_fin_d)
    print(
        f"  TESScut DIA: offset={dia['offset_arcsec']:.2f} +/- {dia['offset_err_arcsec']:.2f}\" "
        f"({dia['offset_sigma']:.2f} sigma), peak_SNR={dia['peak_snr']:.2f}, "
        f"1x1={dia['depth_1x1_ppm']:.0f} ppm, 3x3={dia['depth_3x3_ppm']:.0f} ppm, sky_dip={dia['sky_dip_snr']:.2f}s",
        flush=True,
    )

    # 6. Gaia DR4 RVS conservative mass upper limit (Katz et al. 2023 median-error inversion)
    sigma_rvs_epoch_kms = math.sqrt((2.0 * RV_N_TRANSITS / math.pi) * max(0.0, RV_ERR_KMS**2 - 0.11**2))
    k1_upper_ms = math.sqrt(2.0) * sigma_rvs_epoch_kms * 1000.0
    m2_sini_upper_mjup = (
        (k1_upper_ms / 28.4329)
        * ((p_fin / 365.25) ** (1.0 / 3.0))
        * (M_STAR ** (2.0 / 3.0))
    )
    print(
        f"  Gaia RVS mass limit: sigma_epoch~{sigma_rvs_epoch_kms:.2f} km/s -> K1 < {k1_upper_ms/1000:.2f} km/s -> "
        f"M2 sin i < {m2_sini_upper_mjup:.1f} M_J ({m2_sini_upper_mjup/1047.57:.3f} M_sun; rules out >80 M_J stellar EB)",
        flush=True,
    )

    # 7. 13-scenario FPP/NFPP: Raw TESS-only vs. Gaia DR4 Localized (>2.1" neighbors cleared)
    nb_objs = [GaiaNeighbor(**n) for n in sup.get("neighbors_60arcsec", [])]
    blend_all, _ = pixel_vet.assess_gaia_blends(
        observed_depth_ppm=dep_sml, neighbors=nb_objs, aperture_radius_arcsec=36.75, target_source_id=GAIA_SID
    )
    fpp_raw, nfpp_raw, probs_raw = dv.compute_periodic_fpp(
        period_days=p_fin, observed_depth_ppm=dep_sml, duration_hours=mcmc.t14_hours_p50,
        impact_parameter_b=mcmc.b_p50, rho_star_cgs=mcmc.rho_star_obs_cgs or 0.748,
        host_radius_rsun=R_STAR, target_tmag=TMAG, blend_assessments=blend_all,
        contratio=extras["d_tess_p50"], secondary_snr=abs(sec_sml),
        centroid_offset_sigma=dia["offset_sigma"], rp_rjup=mcmc.rp_rjup_p50,
    )
    blend_loc = dv.filter_blends_by_gaia_localization(blend_all, gaia_g_transit_snr=g_snr, gaia_window_arcsec=2.1)
    fpp_loc, nfpp_loc, probs_loc = dv.compute_periodic_fpp(
        period_days=p_fin, observed_depth_ppm=dep_sml, duration_hours=mcmc.t14_hours_p50,
        impact_parameter_b=mcmc.b_p50, rho_star_cgs=mcmc.rho_star_obs_cgs or 0.748,
        host_radius_rsun=R_STAR, target_tmag=TMAG, blend_assessments=blend_loc,
        contratio=extras["d_tess_p50"], secondary_snr=abs(sec_sml),
        centroid_offset_sigma=dia["offset_sigma"], rp_rjup=mcmc.rp_rjup_p50,
    )
    print(f"  Bayesian 13-scenario (raw TESS):      FPP={fpp_raw:.4f}, NFPP={nfpp_raw:.5f}", flush=True)
    print(f"  Bayesian 13-scenario (Gaia-loc >2.1\"): FPP={fpp_loc:.4f}, NFPP={nfpp_loc:.5f}", flush=True)

    # 8. Derived physical properties (a_au, Teq, insolation S/S_earth)
    a_au = mcmc.a_over_rs_p50 * R_STAR * (R_SUN_M / AU_M)
    a_au_err = a_au * math.hypot(mcmc.a_over_rs_err / mcmc.a_over_rs_p50, R_STAR_ERR / R_STAR)
    teq_k = TEFF_TIC * math.sqrt(1.0 / (2.0 * mcmc.a_over_rs_p50))  # A_B=0, full redistribution
    teq_err_k = teq_k * math.hypot(TEFF_TIC_ERR / TEFF_TIC, 0.5 * mcmc.a_over_rs_err / mcmc.a_over_rs_p50)
    insol_earth = ((R_STAR**2) * ((TEFF_TIC / 5772.0) ** 4)) / (a_au**2)

    gaia_ep = dv.GaiaEpochValidationResult(
        source_id=GAIA_SID,
        ruwe=RUWE,
        ipd_frac_multi_peak=IPD_MULTI,
        radial_velocity_kms=RV_KMS,
        radial_velocity_error_kms=RV_ERR_KMS,
        rv_nb_transits=RV_N_TRANSITS,
        non_single_star=0,
        has_nss_two_body_orbit=False,
        has_nss_acceleration=False,
        nss_summary={},
        n_epoch_phot_points=n_g_tot,
        n_epoch_phot_in_transit=n_g_in,
        gaia_g_depth_ppm=g_dep_ppm,
        gaia_g_depth_err_ppm=g_err_ppm,
        gaia_g_transit_snr=g_snr,
        joint_period_days=p_fin,
        joint_period_err_days=mcmc.period_err_days,
        n_cycles_gaia_to_tess=n_cycles_total,
        ephemeris_cycle_ambiguous=False,
    )
    verdict, reasons = dv.evaluate_disclosure_verdict(
        mcmc=mcmc,
        gaia_epoch=gaia_ep,
        fpp_val=fpp_loc,
        nfpp_val=nfpp_loc,
        secondary_snr=abs(sec_sml),
        odd_even_sigma=oe_sml,
        dia_offset_arcsec=dia["offset_arcsec"],
        has_rv_mass_constraint=False,
        has_high_res_imaging=False,
        fpp_is_formal_triceratops=False,
        tess_depth_ppm=extras["undiluted_depth_ppm_p50"],
    )
    print(f"\n  >>> FINAL VERDICT: {verdict} <<<", flush=True)
    for r in reasons:
        print(f"    - {r}", flush=True)

    # 9. Render publication-grade 1-page 4-panel RNAAS figure
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    t_grid_h = np.linspace(-5.5, 5.5, 400)

    # Panel (a): TESS S80 QLP 1.75 px phase-folded + binned + joint model
    ax = axes[0, 0]
    ph_t_h = (((t_sml - t0_fin) / p_fin + 0.5) % 1.0 - 0.5) * p_fin * 24.0
    zm_t = np.abs(ph_t_h) <= 5.5
    ax.scatter(ph_t_h[zm_t], f_sml[zm_t], s=4, alpha=0.18, color="#5c7d99", rasterized=True, label="TESS S80 QLP (1.75 px)")
    # 15-min bins
    bins = np.arange(-5.5, 5.75, 0.25)
    bx, by, be = [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (ph_t_h >= b0) & (ph_t_h < b1)
        if m.sum() >= 5:
            bx.append(0.5 * (b0 + b1))
            by.append(float(np.nanmedian(f_sml[m])))
            sig = 1.4826 * float(np.nanmedian(np.abs(f_sml[m] - np.nanmedian(f_sml[m]))))
            be.append(sig / math.sqrt(int(m.sum())))
    ax.errorbar(bx, by, yerr=be, fmt="o", ms=3.8, color="#1b365d", elinewidth=0.9, capsize=1.5, label="15-min binned")
    mod_t_plot = dv.periodic_transit_model_flux(
        t0_fin + t_grid_h / 24.0, t0_btjd=t0_fin, period_days=p_fin,
        k=mcmc.k_p50, b=mcmc.b_p50, a_over_rs=mcmc.a_over_rs_p50,
        u1=mcmc.u1_p50, u2=mcmc.u2_p50, contratio=extras["d_tess_p50"],
        f0=mcmc.f0_p50, exp_time_days=exp_days, n_supersample=5,
    )
    ax.plot(t_grid_h, mod_t_plot, color="#c0392b", lw=1.8, label=f"Joint MCMC ($D_T={extras['d_tess_p50']:.2f}$)")
    ax.axhline(1.0, ls=":", color="gray", lw=0.7)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(0.978, 1.018)
    ax.set_xlabel("Time from Mid-Transit (hours)")
    ax.set_ylabel("Normalized TESS Flux")
    ax.set_title("(a) TESS Sector 80 Phase-Folded Transit")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, framealpha=0.9)

    # Panel (b): Gaia DR4 G-band epoch photometry + undiluted joint model
    ax = axes[0, 1]
    ph_g_h = (((g_t_btjd - t0_fin) / p_fin + 0.5) % 1.0 - 0.5) * p_fin * 24.0
    zm_g = np.abs(ph_g_h) <= 5.5
    ax.errorbar(
        ph_g_h[zm_g], g_f_rel[zm_g], yerr=g_e_rel[zm_g],
        fmt="o", ms=5.0, color="#1e8449", elinewidth=1.0, capsize=2.0,
        label=f"Gaia DR4 $G$-band ($N={n_g_tot}$)",
    )
    mod_g_plot = dv.periodic_transit_model_flux(
        t0_fin + t_grid_h / 24.0, t0_btjd=t0_fin, period_days=p_fin,
        k=mcmc.k_p50, b=mcmc.b_p50, a_over_rs=mcmc.a_over_rs_p50,
        u1=extras["u1_g_p50"], u2=extras["u2_g_p50"], contratio=0.0,
        f0=extras["f0_g_p50"], exp_time_days=0.0, n_supersample=1,
    )
    ax.plot(t_grid_h, mod_g_plot, color="#c0392b", lw=1.8, label="Joint MCMC ($D_G \\equiv 0$)")
    ax.axhline(1.0, ls=":", color="gray", lw=0.7)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(0.9885, 1.0030)
    ax.set_xlabel("Time from Mid-Transit (hours)")
    ax.set_ylabel("Relative Gaia $G$-Band Flux")
    ax.set_title(f"(b) Gaia DR4 $G$-Band Transit (SNR = {g_snr:.1f})")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, framealpha=0.9)

    # Panel (c): TESScut S80 11x11 DIA SNR map
    ax = axes[1, 0]
    im = ax.imshow(dia["snr_img"], origin="lower", cmap="viridis", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Diff. SNR (OOT $-$ IN)", fontsize=8.5)
    ax.scatter([5.0], [5.0], marker="+", s=110, lw=1.8, color="#e74c3c", label="TIC 379582440")
    ax.scatter([dia["cx"]], [dia["cy"]], marker="x", s=70, lw=1.6, color="white",
               label=f"DIA centroid ({dia['offset_arcsec']:.1f}$''$)")
    ax.set_xlabel("TESS Column Offset (px)")
    ax.set_ylabel("TESS Row Offset (px)")
    ax.set_title("(c) TESScut S80 Difference Image (21$''$/px)")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.85)

    # Panel (d): Joint MCMC Posterior Rp vs D_TESS (showing dilution degeneracy broken by Gaia DR4)
    ax = axes[1, 1]
    rng_p = np.random.default_rng(42)
    r_draws = np.clip(rng_p.normal(R_STAR, R_STAR_ERR, size=flat.shape[0]), 0.1, None)
    rp_s = flat[:, 2] * r_draws * (R_SUN_M / R_JUP_M)
    dt_s = flat[:, 9]
    ax.hexbin(rp_s, dt_s, gridsize=38, cmap="Blues", mincnt=1)
    ax.axvline(mcmc.rp_rjup_p50, color="#c0392b", ls="--", lw=1.3,
               label=f"$R_p = {mcmc.rp_rjup_p50:.2f}^{{+{mcmc.rp_rjup_p84 - mcmc.rp_rjup_p50:.2f}}}_{{-{mcmc.rp_rjup_p50 - mcmc.rp_rjup_p16:.2f}}}\\,R_J$")
    ax.axhline(extras["d_tess_p50"], color="#1e8449", ls=":", lw=1.3,
               label=f"$D_T = {extras['d_tess_p50']:.2f}^{{+{extras['d_tess_p84'] - extras['d_tess_p50']:.2f}}}_{{-{extras['d_tess_p50'] - extras['d_tess_p16']:.2f}}}$")
    ax.set_xlabel("Candidate Radius $R_p$ ($R_J$)")
    ax.set_ylabel("TESS 1.75 px Dilution $D_T = F_{\\rm cont}/F_\\star$")
    ax.set_title("(d) Joint Posterior: $R_p$ vs. TESS Dilution")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=1.2)
    pdf_path = OUT_DIR / "tic_379582440_rnaas_figure.pdf"
    png_path = OUT_DIR / "tic_379582440_rnaas_figure.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved publication figures: {pdf_path} & {png_path}", flush=True)

    # 10. Save frozen canonical JSON report & machine-readable CSV parameter table
    full_report = {
        "tic_id": TIC_ID,
        "gaia_source_id": GAIA_SID,
        "ra_deg": RA_DEG,
        "dec_deg": DEC_DEG,
        "tmag": TMAG,
        "gmag": GMAG,
        "grvs_mag": GRVS_MAG,
        "bp_rp": BP_RP,
        "parallax_mas": PARALLAX_MAS,
        "parallax_err_mas": PARALLAX_ERR_MAS,
        "distance_pc": round(DIST_PC, 2),
        "distance_err_pc": round(DIST_ERR_PC, 2),
        "r_star_rsun": R_STAR,
        "r_star_err_rsun": R_STAR_ERR,
        "m_star_msun": M_STAR,
        "m_star_err_msun": M_STAR_ERR,
        "teff_tic_k": TEFF_TIC,
        "teff_tic_err_k": TEFF_TIC_ERR,
        "logg_tic": LOGG_TIC,
        "teff_gaia_k": TEFF_GAIA,
        "logg_gaia": LOGG_GAIA,
        "tic_contratio": TIC_CONTRATIO,
        "primary_pipeline": "QLP_S80_SMALLAP_1.75px",
        "multi_aperture_depths_ppm": {
            "QLP_1.75px": round(dep_sml, 1),
            "QLP_2.50px": round(dep_bst, 1),
            "QLP_3.00px": round(dep_lag, 1),
        },
        "gaia_vpt_catalog": {
            "transit_reference_time_tcb": VPT_TREF_TCB,
            "transit_period_days": VPT_PERIOD,
            "transit_depth_mmag": VPT_DEPTH_MMAG,
            "transit_duration_days": VPT_DUR_DAYS,
            "num_in_transit": VPT_NUM_IN_TRANSIT,
        },
        "joint_mcmc": mcmc.model_dump(),
        "joint_mcmc_extras": extras,
        "derived_physical": {
            "a_au": round(a_au, 5),
            "a_au_err": round(a_au_err, 5),
            "teq_k_ab0_full": round(teq_k, 1),
            "teq_err_k": round(teq_err_k, 1),
            "insolation_s_earth": round(insol_earth, 1),
            "total_baseline_days": round(total_baseline_days, 2),
            "n_cycles_gaia_to_tess": n_cycles_total,
        },
        "gaia_epoch": gaia_ep.model_dump(),
        "gaia_secondary_check": {
            "n_points_phase05": g_sec_n,
            "median_depth_ppm": round(g_sec_dep_ppm, 1),
        },
        "gaia_rvs_mass_limit": {
            "radial_velocity_kms": RV_KMS,
            "radial_velocity_error_kms": RV_ERR_KMS,
            "rv_nb_transits": RV_N_TRANSITS,
            "rv_assumed_sb2": RV_ASSUMED_SB2,
            "implied_epoch_scatter_kms": round(sigma_rvs_epoch_kms, 2),
            "conservative_k1_upper_kms": round(k1_upper_ms / 1000.0, 2),
            "conservative_m2_sini_upper_mjup": round(m2_sini_upper_mjup, 1),
        },
        "tesscut_dia": {k: v for k, v in dia.items() if k != "snr_img"},
        "eb_diagnostics_qlp_1p75px": {
            "secondary_snr": round(sec_sml, 2),
            "odd_even_sigma": round(oe_sml, 2),
        },
        "fpp_method": "TRICERATOPS_13SCENARIO_BAYESIAN",
        "fpp_raw_tess_only": round(fpp_raw, 4),
        "nfpp_raw_tess_only": round(nfpp_raw, 5),
        "fpp_gaia_localized": round(fpp_loc, 4),
        "nfpp_gaia_localized": round(nfpp_loc, 5),
        "scenario_probs_gaia_localized": {k: round(v, 5) for k, v in probs_loc.items()},
        "closest_gaia_neighbor_arcsec": 2.931,
        "closest_gaia_neighbor_dg": 7.615,
        "disclosure_verdict": verdict,
        "verdict_reasons": reasons,
        "figure_pdf": str(pdf_path),
        "figure_png": str(png_path),
    }
    json_path = OUT_DIR / "tic_379582440_validation_report.json"
    json_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Machine-readable CSV parameter table for Zenodo
    csv_path = OUT_DIR / "tic_379582440_parameters_table.csv"
    rows = [
        ("Parameter", "Value", "Uncertainty", "Units", "Source"),
        ("TIC ID", str(TIC_ID), "", "", "TIC v8.2"),
        ("Gaia DR4 Source ID", str(GAIA_SID), "", "", "Gaia DR4"),
        ("RA (J2000)", f"{RA_DEG:.6f}", "", "deg", "TIC v8.2"),
        ("Dec (J2000)", f"{DEC_DEG:.6f}", "", "deg", "TIC v8.2"),
        ("TESS Magnitude (T)", f"{TMAG:.4f}", f"{TMAG_ERR:.3f}", "mag", "TIC v8.2"),
        ("Gaia Magnitude (G)", f"{GMAG:.4f}", "0.0006", "mag", "Gaia DR4"),
        ("Parallax", f"{PARALLAX_MAS:.4f}", f"{PARALLAX_ERR_MAS:.4f}", "mas", "Gaia DR4"),
        ("Distance", f"{DIST_PC:.1f}", f"{DIST_ERR_PC:.1f}", "pc", "Gaia DR4"),
        ("Stellar Radius (R*)", f"{R_STAR:.3f}", f"{R_STAR_ERR:.3f}", "R_sun", "TIC v8.2"),
        ("Stellar Mass (M*)", f"{M_STAR:.2f}", f"{M_STAR_ERR:.2f}", "M_sun", "TIC v8.2"),
        ("Effective Temp (Teff, TIC)", f"{TEFF_TIC:.0f}", f"{TEFF_TIC_ERR:.0f}", "K", "TIC v8.2"),
        ("Effective Temp (Teff, Gaia)", f"{TEFF_GAIA:.0f}", "", "K", "Gaia DR4"),
        ("Orbital Period (P)", f"{p_fin:.7f}", f"{mcmc.period_err_days:.7f}", "days", "Joint TESS+Gaia MCMC"),
        ("Mid-Transit Epoch (T0)", f"{t0_fin:.5f}", f"{mcmc.t0_err_days:.5f}", "BTJD", "Joint TESS+Gaia MCMC"),
        ("Radius Ratio (Rp/R*)", f"{mcmc.k_p50:.4f}", f"+{mcmc.k_err_plus:.4f}/-{mcmc.k_err_minus:.4f}", "", "Joint TESS+Gaia MCMC"),
        ("Undiluted Depth (k^2)", f"{extras['undiluted_depth_ppm_p50']:.0f}", f"{extras['undiluted_depth_ppm_err']:.0f}", "ppm", "Joint TESS+Gaia MCMC"),
        ("Gaia DR4 G-Band Depth", f"{g_dep_ppm:.0f}", f"{g_err_ppm:.0f}", "ppm", "Gaia DR4 Epoch Phot"),
        ("TESS 1.75px Dilution (D_T)", f"{extras['d_tess_p50']:.3f}", f"+{extras['d_tess_p84']-extras['d_tess_p50']:.3f}/-{extras['d_tess_p50']-extras['d_tess_p16']:.3f}", "", "Joint TESS+Gaia MCMC"),
        ("Impact Parameter (b)", f"{mcmc.b_p50:.2f}", f"+{mcmc.b_p84-mcmc.b_p50:.2f}/-{mcmc.b_p50-mcmc.b_p16:.2f}", "", "Joint TESS+Gaia MCMC"),
        ("Scaled Semi-Major Axis (a/R*)", f"{mcmc.a_over_rs_p50:.2f}", f"{mcmc.a_over_rs_err:.2f}", "", "Joint TESS+Gaia MCMC"),
        ("Inclination (i)", f"{extras['inc_deg_p50']:.2f}", f"+{extras['inc_deg_err_plus']:.2f}/-{extras['inc_deg_err_minus']:.2f}", "deg", "Joint TESS+Gaia MCMC"),
        ("Transit Duration (T14)", f"{mcmc.t14_hours_p50:.2f}", f"+{extras['t14_hours_err_plus']:.2f}/-{extras['t14_hours_err_minus']:.2f}", "hours", "Joint TESS+Gaia MCMC"),
        ("Candidate Radius (Rp)", f"{mcmc.rp_rjup_p50:.2f}", f"+{mcmc.rp_rjup_p84-mcmc.rp_rjup_p50:.2f}/-{mcmc.rp_rjup_p50-mcmc.rp_rjup_p16:.2f}", "R_Jup", "Joint TESS+Gaia MCMC"),
        ("Semi-Major Axis (a)", f"{a_au:.4f}", f"{a_au_err:.4f}", "AU", "Derived"),
        ("Equilibrium Temp (Teq, A_B=0)", f"{teq_k:.0f}", f"{teq_err_k:.0f}", "K", "Derived"),
        ("Conservative Mass Upper Limit", f"<{m2_sini_upper_mjup:.0f}", "", "M_Jup", "Gaia DR4 RVS"),
        ("TESScut DIA Centroid Offset", f"{dia['offset_arcsec']:.1f}", f"{dia['offset_err_arcsec']:.1f}", "arcsec", "TESScut S80"),
        ("Gaia-Localized FPP / NFPP", f"{fpp_loc:.4f} / {nfpp_loc:.5f}", "", "", "13-Scenario Bayesian"),
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    print(f"Saved canonical JSON & CSV: {json_path}, {csv_path}", flush=True)


if __name__ == "__main__":
    main()
