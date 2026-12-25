"""CLI to run publication-grade validation (Gaia DR4 epoch phot, MCMC, FPP) on a periodic candidate."""

from __future__ import annotations

import json
import math
from pathlib import Path

from absl import app
from absl import flags
import httpx
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter

from exomono.data import gaia_dr4
from exomono.vet import deep_validate as dv
from exomono.vet import pixel_vet

_TIC_ID = flags.DEFINE_integer("tic_id", None, "Target TIC ID.", required=True)
_GAIA_ID = flags.DEFINE_integer("gaia_source_id", None, "Target Gaia DR4 source_id.", required=True)
_PERIOD = flags.DEFINE_float("period_days", None, "Orbital period in days.", required=True)
_T0_GAIA = flags.DEFINE_float(
    "gaia_tref_tcb",
    None,
    "Gaia DR4 transit_reference_time (JD - 2455197.5). Auto-queried from vari_planetary_transit if omitted.",
)
_DUR_H = flags.DEFINE_float("duration_hours", 3.5, "Initial transit duration in hours.")
_DIA_ARCSEC = flags.DEFINE_float("dia_offset_arcsec", None, "Optional precomputed TESScut DIA offset (arcsec).")
_OUTPUT_DIR = flags.DEFINE_string("output_dir", "artifacts/validation", "Output directory.")
_MCMC_STEPS = flags.DEFINE_integer("mcmc_steps", 800, "Number of MCMC steps per walker.")


def main(_argv) -> None:
    tic = int(_TIC_ID.value)
    sid = int(_GAIA_ID.value)
    period = float(_PERIOD.value)
    dur_h = float(_DUR_H.value)
    dur_d = dur_h / 24.0
    out_dir = Path(_OUTPUT_DIR.value) / f"tic_{tic}"
    out_dir.mkdir(parents=True, exist_ok=True)

    gc = gaia_dr4.GaiaDR4Client()
    http = httpx.Client(timeout=30.0)

    if _T0_GAIA.value is not None:
        gaia_tref = float(_T0_GAIA.value)
    else:
        vpt_rows = gc.query_adql(
            f"SELECT transit_reference_time, transit_period, transit_duration FROM gaiadr4.vari_planetary_transit WHERE source_id = {sid}"
        )
        gaia_tref = float(vpt_rows[0]["transit_reference_time"]) if vpt_rows else 2700.0
        if vpt_rows and vpt_rows[0].get("transit_duration"):
            dur_d = float(vpt_rows[0]["transit_duration"])
            dur_h = dur_d * 24.0

    print(f"=== DEEP VALIDATION: TIC {tic} (Gaia DR4 {sid}) ===", flush=True)

    # 1. MAST TIC v8.2 parameters
    r_tic = http.post(
        "https://mast.stsci.edu/api/v0/invoke",
        data={"request": json.dumps({
            "service": "Mast.Catalogs.Filtered.Tic",
            "format": "json",
            "params": {
                "columns": "ID,ra,dec,Tmag,GAIAmag,rad,e_rad,mass,e_mass,Teff,logg,rho,contratio,d",
                "filters": [{"paramName": "ID", "values": [str(tic)]}],
            },
        })},
    ).json()
    tic_row = (r_tic.get("data") or [{}])[0]
    ra = float(tic_row["ra"])
    dec = float(tic_row["dec"])
    tmag = float(tic_row["Tmag"]) if tic_row.get("Tmag") is not None else 12.5
    gmag = float(tic_row["GAIAmag"]) if tic_row.get("GAIAmag") is not None else 12.9
    r_star = float(tic_row["rad"]) if tic_row.get("rad") else 1.2
    m_star = float(tic_row["mass"]) if tic_row.get("mass") else 1.1
    teff = float(tic_row["Teff"]) if tic_row.get("Teff") else None
    logg = float(tic_row["logg"]) if tic_row.get("logg") else None
    contratio = float(tic_row["contratio"]) if tic_row.get("contratio") is not None else 0.0
    print(f"  TIC v8.2: T={tmag:.2f}, G={gmag:.2f}, R*={r_star:.3f}, M*={m_star:.3f}, contratio={contratio:.4f}", flush=True)

    # 2. Schema-safe Gaia DR4 gaia_source + NSS + neighbors + EPOCH_PHOTOMETRY
    schema = gc.introspect_table_schema("gaiadr4.gaia_source")
    avail_cols = {c.column_name for c in schema.columns}
    want = [
        "source_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "bp_rp",
        "ruwe", "ipd_frac_multi_peak", "radial_velocity", "radial_velocity_error",
        "rv_nb_transits", "non_single_star",
    ]
    sel = [c for c in want if c in avail_cols]
    gs_rows = gc.query_adql(f"SELECT {', '.join(sel)} FROM gaiadr4.gaia_source WHERE source_id = {sid}")
    gs = gs_rows[0] if gs_rows else {}
    print(f"  Gaia DR4 gaia_source: ruwe={gs.get('ruwe')}, ipd_multi={gs.get('ipd_frac_multi_peak')}, "
          f"rv_err={gs.get('radial_velocity_error')}, rv_n={gs.get('rv_nb_transits')}, nss={gs.get('non_single_star')}", flush=True)

    nss_orb = []
    try:
        nss_orb = gc.query_adql(
            f"SELECT solution_type, period, semi_amplitude_primary, eccentricity FROM gaiadr4.nss_two_body_orbit WHERE source_id = {sid}"
        )
    except Exception as exc:
        print(f"  Gaia NSS two_body query warning: {exc}", flush=True)
    nss_acc = []
    try:
        nss_acc = gc.query_adql(f"SELECT source_id FROM gaiadr4.nss_acceleration_astro WHERE source_id = {sid}")
    except Exception as exc:
        print(f"  Gaia NSS accel query warning: {exc}", flush=True)
    print(f"  Gaia DR4 NSS: two_body={len(nss_orb)}, accel={len(nss_acc)}", flush=True)

    # Neighbors within 60"
    nb_rows = []
    try:
        nb_rows = gc.query_neighbors(ra_deg=ra, dec_deg=dec, radius_arcsec=60.0, target_gmag=gmag)
    except Exception as exc:
        print(f"  Gaia neighbors query warning: {exc}", flush=True)
    blend_assessments, _dil = pixel_vet.assess_gaia_blends(
        observed_depth_ppm=8000.0,
        neighbors=nb_rows,
        aperture_radius_arcsec=42.0,
        target_source_id=sid,
    )
    capable_blends = [b for b in blend_assessments if b.capable_of_causing_dip]
    print(f"  Gaia DR4 neighbors within 60\": {len(nb_rows)} total, {len(capable_blends)} blend-capable", flush=True)

    # 3. Fetch ALL available TESS pipelines (SPOC, TESS-SPOC, QLP, TGLC)
    import lightkurve as lk

    sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS")
    print(f"  MAST TESS products found: {len(sr)}", flush=True)
    pipe_series: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for auth in ("SPOC", "TESS-SPOC", "QLP", "TGLC"):
        ts_a, fs_a, exps_a = [], [], []
        for k in range(len(sr)):
            if str(sr.author[k]) != auth:
                continue
            try:
                lc = sr[k].download()
                if lc is None:
                    continue
                t_a = np.asarray(lc.time.value, dtype=float)
                f_a = np.asarray(lc.flux.value, dtype=float)
                q_a = np.asarray(lc["quality"].value, dtype=np.int64) if "quality" in lc.colnames else np.zeros_like(t_a, dtype=np.int64)
                good = np.isfinite(t_a) & np.isfinite(f_a) & (f_a > 0) & (q_a == 0)
                if good.sum() < 100:
                    continue
                t_a, f_a = t_a[good], f_a[good]
                f_a = f_a / np.nanmedian(f_a)
                ok = (f_a > 0.7) & (f_a < 1.05)
                t_a, f_a = t_a[ok], f_a[ok]
                dt_med = float(np.nanmedian(np.diff(t_a)))
                win = max(15, min(int(round(max(5.0 * dur_d, 1.0) / dt_med)) | 1, len(t_a) // 3 | 1))
                f_a = f_a / median_filter(f_a, size=win, mode="nearest")
                ts_a.append(t_a)
                fs_a.append(f_a)
                exps_a.append(dt_med)
            except Exception:
                continue
        if ts_a:
            pipe_series[auth] = (np.concatenate(ts_a), np.concatenate(fs_a), float(np.median(exps_a)))

    # Pick highest-priority pipeline for MCMC
    primary_auth = next(a for a in ("SPOC", "TESS-SPOC", "QLP", "TGLC") if a in pipe_series)
    t_pri, f_pri, exp_pri = pipe_series[primary_auth]
    print(f"  Pipelines loaded: {list(pipe_series.keys())} (primary={primary_auth}, n={t_pri.size}, dt={exp_pri*86400:.0f}s)", flush=True)

    # Locate refined T0 across full phase
    t0_gaia_btjd = gaia_tref - dv.GAIA_TO_BTJD_OFFSET
    ph_raw = ((t_pri - t0_gaia_btjd) / period + 0.5) % 1.0 - 0.5
    half_dur_ph = max(0.5 * dur_d / period, 0.002)
    sig_pt = 1.4826 * float(np.nanmedian(np.abs(f_pri - np.nanmedian(f_pri))))
    best_snr, best_ph = -999.0, 0.0
    for ph0 in np.linspace(-0.5, 0.5, 1000, endpoint=False):
        dph = ((ph_raw - ph0 + 0.5) % 1.0) - 0.5
        in_m = np.abs(dph) <= 0.6 * half_dur_ph
        if in_m.sum() < 4:
            continue
        snr = (1.0 - float(np.nanmedian(f_pri[in_m]))) / (sig_pt / math.sqrt(int(in_m.sum())))
        if snr > best_snr:
            best_snr, best_ph = snr, float(ph0)
    # Shift T0 to the median epoch of the TESS data
    t0_ref_init = t0_gaia_btjd + best_ph * period
    n_shift = int(round((float(np.median(t_pri)) - t0_ref_init) / period))
    t0_tess_init = t0_ref_init + n_shift * period

    # Measure multi-pipeline depths, secondary eclipse, odd-even
    pipe_depths: dict[str, float] = {}
    for auth, (ta, fa, _) in pipe_series.items():
        ph_a = ((ta - t0_tess_init) / period + 0.5) % 1.0 - 0.5
        in_a = np.abs(ph_a) <= 0.5 * half_dur_ph
        oot_a = np.abs(ph_a) >= 1.5 * half_dur_ph
        if in_a.sum() >= 3 and oot_a.sum() >= 20:
            pipe_depths[auth] = (float(np.nanmedian(fa[oot_a])) - float(np.nanmedian(fa[in_a]))) * 1e6
    print(f"  Multi-pipeline depths (ppm): { {k: round(v, 0) for k, v in pipe_depths.items()} }", flush=True)

    ph_pri = ((t_pri - t0_tess_init) / period + 0.5) % 1.0 - 0.5
    in_p = np.abs(ph_pri) <= 0.6 * half_dur_ph
    in_s = np.abs(((ph_pri - 0.5 + 0.5) % 1.0) - 0.5) <= 0.6 * half_dur_ph
    oot_p = (np.abs(ph_pri) >= 1.5 * half_dur_ph) & (np.abs(((ph_pri - 0.5 + 0.5) % 1.0) - 0.5) >= 1.5 * half_dur_ph)
    oot_med = float(np.nanmedian(f_pri[oot_p]))
    sec_snr = (oot_med - float(np.nanmedian(f_pri[in_s]))) / (sig_pt / math.sqrt(max(int(in_s.sum()), 1))) if in_s.sum() >= 3 else 0.0
    ep = np.round((t_pri - t0_tess_init) / period).astype(int)
    odd_m, even_m = in_p & ((ep % 2) != 0), in_p & ((ep % 2) == 0)
    oe_sig = 0.0
    if odd_m.sum() >= 2 and even_m.sum() >= 2:
        oe_sig = abs(float(np.nanmedian(f_pri[odd_m])) - float(np.nanmedian(f_pri[even_m]))) / (
            sig_pt * math.sqrt(1.0 / odd_m.sum() + 1.0 / even_m.sum())
        )

    # 4. Run MCMC Mandel-Agol fit
    print(f"  Running MCMC Mandel-Agol fit ({_MCMC_STEPS.value} steps, contratio={contratio:.3f})...", flush=True)
    mcmc, flat = dv.fit_periodic_transit_mcmc(
        time_btjd=t_pri,
        flux=f_pri,
        flux_err=None,
        period_days=period,
        t0_init_btjd=t0_tess_init,
        duration_hours_init=dur_h,
        r_star_rsun=r_star,
        m_star_msun=m_star,
        contratio=contratio,
        exp_time_days=exp_pri,
        n_walkers=24,
        n_steps=int(_MCMC_STEPS.value),
        burn_in=int(_MCMC_STEPS.value) // 3,
    )
    print(
        f"  MCMC ({mcmc.sampler_backend}, acc={mcmc.acceptance_fraction:.2f}, chi2_red={mcmc.reduced_chi2:.2f}): "
        f"Rp={mcmc.rp_rjup_p50:.2f} (+{mcmc.rp_rjup_p84-mcmc.rp_rjup_p50:.2f}/-{mcmc.rp_rjup_p50-mcmc.rp_rjup_p16:.2f}) R_J, "
        f"b={mcmc.b_p50:.2f}, a/R*={mcmc.a_over_rs_p50:.2f}, T14={mcmc.t14_hours_p50:.2f} h, "
        f"rho_fit/rho_obs={mcmc.rho_ratio_fit_to_obs:.2f}",
        flush=True,
    )

    # 5. Joint Gaia + TESS ephemeris & Gaia DR4 EPOCH_PHOTOMETRY
    p_joint, p_joint_err, n_cyc = dv.compute_joint_ephemeris(
        gaia_tref_tcb=gaia_tref,
        tess_t0_btjd=mcmc.t0_p50_btjd,
        tess_t0_err_days=max(mcmc.t0_err_days, 1e-4),
        gaia_period_days=period,
    )
    g_times_tcb, g_mags = [], []
    try:
        ep_phot = gc.fetch_epoch_product(source_id=sid, product_type="epoch_photometry")
        if ep_phot is not None and ep_phot.t_btjd and ep_phot.g_mag:
            g_times_tcb = [t + dv.GAIA_TO_BTJD_OFFSET for t in ep_phot.t_btjd]
            g_mags = list(ep_phot.g_mag)
    except Exception as exc:
        print(f"  Gaia EPOCH_PHOTOMETRY fetch warning: {exc}", flush=True)

    n_g_tot, n_g_in, g_dep_ppm, g_err_ppm, g_snr = dv.phase_fold_gaia_epoch_photometry(
        g_time_tcb=g_times_tcb,
        g_flux_or_mag=g_mags,
        period_days=p_joint,
        t0_btjd=mcmc.t0_p50_btjd,
        duration_hours=mcmc.t14_hours_p50,
        is_mag=True,
    )
    print(f"  Gaia DR4 EPOCH_PHOTOMETRY: n_G={n_g_tot}, n_in={n_g_in}, depth={g_dep_ppm} +/- {g_err_ppm} ppm (SNR={g_snr})", flush=True)
    print(f"  Joint ~10-yr Ephemeris ({n_cyc} cycles): P = {p_joint:.7f} +/- {p_joint_err:.7f} d", flush=True)

    gaia_ep = dv.GaiaEpochValidationResult(
        source_id=sid,
        ruwe=float(gs["ruwe"]) if gs.get("ruwe") is not None else None,
        ipd_frac_multi_peak=float(gs["ipd_frac_multi_peak"]) if gs.get("ipd_frac_multi_peak") is not None else None,
        radial_velocity_kms=float(gs["radial_velocity"]) if gs.get("radial_velocity") is not None else None,
        radial_velocity_error_kms=float(gs["radial_velocity_error"]) if gs.get("radial_velocity_error") is not None else None,
        rv_nb_transits=int(gs["rv_nb_transits"]) if gs.get("rv_nb_transits") is not None else None,
        non_single_star=int(gs["non_single_star"]) if gs.get("non_single_star") is not None else None,
        has_nss_two_body_orbit=bool(nss_orb),
        has_nss_acceleration=bool(nss_acc),
        nss_summary=nss_orb[0] if nss_orb else {},
        n_epoch_phot_points=n_g_tot,
        n_epoch_phot_in_transit=n_g_in,
        gaia_g_depth_ppm=g_dep_ppm,
        gaia_g_depth_err_ppm=g_err_ppm,
        gaia_g_transit_snr=g_snr,
        joint_period_days=p_joint,
        joint_period_err_days=p_joint_err,
        n_cycles_gaia_to_tess=n_cyc,
    )

    # 6. 13-Scenario TRICERATOPS-framework FPP & NFPP
    obs_depth_ppm = pipe_depths.get(primary_auth, (mcmc.k_p50**2 / (1.0 + contratio)) * 1e6)
    fpp_val, nfpp_val, scen_probs = dv.compute_periodic_fpp(
        period_days=p_joint,
        observed_depth_ppm=obs_depth_ppm,
        duration_hours=mcmc.t14_hours_p50,
        impact_parameter_b=mcmc.b_p50,
        rho_star_cgs=mcmc.rho_star_obs_cgs or 0.7,
        host_radius_rsun=r_star,
        target_tmag=tmag,
        blend_assessments=blend_assessments,
        contratio=contratio,
        secondary_snr=sec_snr,
        centroid_offset_sigma=(float(_DIA_ARCSEC.value) / 3.0) if _DIA_ARCSEC.value is not None else None,
        rp_rjup=mcmc.rp_rjup_p50,
    )
    print(f"  Bayesian FPP={fpp_val:.4f}, NFPP={nfpp_val:.5f} | Top scenarios: "
          f"{sorted(scen_probs.items(), key=lambda kv: -kv[1])[:5]}", flush=True)

    verdict, reasons = dv.evaluate_disclosure_verdict(
        mcmc=mcmc,
        gaia_epoch=gaia_ep,
        fpp_val=fpp_val,
        nfpp_val=nfpp_val,
        secondary_snr=sec_snr,
        odd_even_sigma=oe_sig,
        dia_offset_arcsec=_DIA_ARCSEC.value,
    )
    print(f"\n  >>> DISCLOSURE VERDICT: {verdict} <<<", flush=True)
    for rsn in reasons:
        print(f"    - {rsn}", flush=True)

    # 7. Render 4-panel publication validation figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        f"Deep Validation: TIC {tic} (Gaia DR4 {sid}) — {verdict}\n"
        f"P_joint={p_joint:.6f} d, Rp={mcmc.rp_rjup_p50:.2f} R_J (dil-corr), b={mcmc.b_p50:.2f}, FPP={fpp_val:.4f}, NFPP={nfpp_val:.5f}",
        fontsize=11.5, fontweight="bold",
    )

    # Panel 1: Phase-folded TESS + MCMC Mandel-Agol best fit
    ax = axes[0, 0]
    ph_h = (((t_pri - mcmc.t0_p50_btjd) / p_joint + 0.5) % 1.0 - 0.5) * p_joint * 24.0
    zoom = np.abs(ph_h) <= max(2.2 * mcmc.t14_hours_p50, 5.0)
    ax.scatter(ph_h[zoom], f_pri[zoom], s=4, alpha=0.25, color="#3b6e8c", label=f"TESS {primary_auth}")
    t_grid_h = np.linspace(-max(2.2 * mcmc.t14_hours_p50, 5.0), max(2.2 * mcmc.t14_hours_p50, 5.0), 300)
    f_mod = dv.periodic_transit_model_flux(
        mcmc.t0_p50_btjd + t_grid_h / 24.0,
        t0_btjd=mcmc.t0_p50_btjd, period_days=p_joint, k=mcmc.k_p50, b=mcmc.b_p50,
        a_over_rs=mcmc.a_over_rs_p50, u1=mcmc.u1_p50, u2=mcmc.u2_p50,
        contratio=contratio, exp_time_days=exp_pri,
    )
    ax.plot(t_grid_h, f_mod, color="#d62728", lw=2.0, label="MCMC Mandel-Agol")
    ax.set_title(f"1. TESS {primary_auth} Phase-Folded MCMC Fit (chi2_r={mcmc.reduced_chi2:.2f})")
    ax.set_xlabel("Hours from Mid-Transit"); ax.set_ylabel("Normalized Flux"); ax.legend(fontsize=8)

    # Panel 2: Gaia DR4 G-band EPOCH_PHOTOMETRY phase-fold
    ax = axes[0, 1]
    if g_times_tcb:
        g_t_btjd = np.asarray(g_times_tcb) - dv.GAIA_TO_BTJD_OFFSET
        g_ph_h = (((g_t_btjd - mcmc.t0_p50_btjd) / p_joint + 0.5) % 1.0 - 0.5) * p_joint * 24.0
        g_zm = np.abs(g_ph_h) <= max(3.5 * mcmc.t14_hours_p50, 8.0)
        g_med = float(np.nanmedian(g_mags))
        g_flux = 10.0 ** (-0.4 * (np.asarray(g_mags) - g_med))
        ax.scatter(g_ph_h[g_zm], g_flux[g_zm], s=28, color="#2ca02c", alpha=0.8, label=f"Gaia G (n_in={n_g_in})")
        ax.axhline(1.0, ls="--", color="gray", lw=0.8)
        ax.set_title(f"2. Gaia DR4 0.1\" G-Band Epoch Phot (SNR={g_snr:.1f})" if g_snr is not None else "2. Gaia DR4 Epoch Phot")
    else:
        ax.text(0.5, 0.5, "Gaia DR4 EPOCH_PHOTOMETRY unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("2. Gaia DR4 G-Band Epoch Photometry")
    ax.set_xlabel("Hours from Mid-Transit"); ax.set_ylabel("Relative G-Band Flux"); ax.legend(fontsize=8)

    # Panel 3: MCMC Posterior (Rp vs b)
    ax = axes[1, 0]
    rp_s = flat[:, 1] * r_star * (dv.R_SUN_M / dv.R_JUP_M)
    ax.scatter(rp_s[::3], flat[::3, 2], s=4, alpha=0.25, color="#1f77b4")
    ax.axvline(mcmc.rp_rjup_p50, color="#d62728", ls="--", lw=1.2, label=f"Rp={mcmc.rp_rjup_p50:.2f} R_J")
    ax.axvline(1.80, color="orange", ls=":", lw=1.2, label="1.80 R_J inflated limit")
    ax.set_title("3. MCMC Joint Posterior: Dilution-Corrected Rp vs b")
    ax.set_xlabel("Planet Radius Rp (R_Jup)"); ax.set_ylabel("Impact Parameter b"); ax.legend(fontsize=8)

    # Panel 4: TRICERATOPS 13-Scenario FPP Breakdown
    ax = axes[1, 1]
    top_s = sorted(scen_probs.items(), key=lambda kv: -kv[1])[:8]
    ax.barh([x[0] for x in top_s][::-1], [x[1] for x in top_s][::-1], color="#4c72b0")
    ax.set_title(f"4. Bayesian Scenario Probabilities (FPP={fpp_val:.4f}, NFPP={nfpp_val:.5f})")
    ax.set_xlabel("Posterior Probability")

    plt.tight_layout()
    fig_path = out_dir / f"tic_{tic}_deep_validation.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    strongest = None
    if blend_assessments:
        b0 = blend_assessments[0]
        strongest = f"DR4 {b0.source_id} sep={b0.separation_arcsec:.1f}\" dG={b0.delta_mag:+.2f} max_dep={b0.max_apparent_depth_ppm:.0f} ppm"

    report = dv.DeepValidationReport(
        tic_id=tic,
        gaia_source_id=sid,
        ra_deg=ra,
        dec_deg=dec,
        tmag=tmag,
        gmag=gmag,
        r_star_rsun=r_star,
        m_star_msun=m_star,
        teff_k=teff,
        logg=logg,
        contratio=contratio,
        pipeline_depths_ppm=pipe_depths,
        mcmc_fit=mcmc,
        gaia_epoch=gaia_ep,
        fpp=fpp_val,
        nfpp=nfpp_val,
        scenario_probs=scen_probs,
        n_blend_neighbors=len(blend_assessments),
        strongest_neighbor_summary=strongest,
        secondary_snr=sec_snr,
        odd_even_sigma=oe_sig,
        dia_offset_arcsec=_DIA_ARCSEC.value,
        disclosure_verdict=verdict,
        verdict_reasons=reasons,
        figure_path=str(fig_path),
    )
    json_path = out_dir / f"tic_{tic}_validation_report.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(f"  Saved report: {json_path}", flush=True)
    print(f"  Saved figure: {fig_path}", flush=True)


if __name__ == "__main__":
    app.run(main)
