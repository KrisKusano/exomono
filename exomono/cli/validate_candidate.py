"""CLI to run publication-grade validation (Gaia DR4 epoch phot, MCMC, FPP) on a periodic candidate."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from absl import app
from absl import flags
from absl import logging
import httpx
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from exomono.data import gaia_dr4, tess
from exomono.vet import deep_validate as dv
from exomono.vet import pixel_vet

_TIC_ID = flags.DEFINE_integer("tic_id", None, "Target TIC ID.")
_GAIA_ID = flags.DEFINE_integer("gaia_source_id", None, "Target Gaia DR4 source_id.")
_PERIOD = flags.DEFINE_float("period_days", None, "Orbital period in days.")
_PERIOD_ERR = flags.DEFINE_float("period_err_days", None, "Optional 1-sigma Gaia period uncertainty (days).")
_T0_GAIA = flags.DEFINE_float(
    "gaia_tref_tcb",
    None,
    "Gaia DR4 transit_reference_time (JD - 2455197.5). Auto-queried from vari_planetary_transit if omitted.",
)
_DUR_H = flags.DEFINE_float("duration_hours", 3.5, "Initial transit duration in hours.")
_DIA_ARCSEC = flags.DEFINE_float("dia_offset_arcsec", None, "Optional precomputed TESScut DIA offset (arcsec).")
_DIA_SIGMA = flags.DEFINE_float("dia_offset_sigma", None, "Optional precomputed TESScut DIA centroid offset (sigma).")
_OUTPUT_DIR = flags.DEFINE_string("output_dir", "artifacts/validation", "Output directory.")
_MCMC_STEPS = flags.DEFINE_integer("mcmc_steps", 800, "Number of MCMC steps per walker.")


def effective_contratio_for_pipeline(
    author: str,
    tic_contratio: float,
    crowdsap: float | None = None,
    flux_column: str = "default",
) -> float:
    """Return the residual aperture contamination ratio (F_cont / F_target) for a TESS pipeline.

    - SPOC / TESS-SPOC default (`PDCSAP_FLUX`) is already crowding-corrected via CROWDSAP -> 0.0.
    - TGLC default (PSF-deblended) is already corrected for Gaia neighbors -> 0.0.
    - QLP (`KSPSAP_FLUX`) is aperture photometry and requires TIC `contratio`.
    - Explicit `SAP_FLUX` uses `(1 - CROWDSAP) / CROWDSAP` when available, else `tic_contratio`.
    """
    auth = author.strip().upper()
    col = flux_column.strip().upper()
    if col == "SAP_FLUX":
        if crowdsap is not None and 0.0 < crowdsap <= 1.0:
            return max(0.0, (1.0 - crowdsap) / crowdsap)
        return max(0.0, float(tic_contratio))
    if auth in ("SPOC", "TESS-SPOC", "TGLC"):
        return 0.0
    return max(0.0, float(tic_contratio))


def detrend_tess_sector_masked(
    time_btjd: np.ndarray,
    flux: np.ndarray,
    quality: np.ndarray | None,
    period_days: float,
    t0_btjd_hint: float | None,
    duration_days: float,
    gap_split_days: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort, quality-mask, gap-split, and transit-masked time-space detrend a TESS sector."""
    t_a = np.asarray(time_btjd, dtype=float)
    f_a = np.asarray(flux, dtype=float)
    if quality is not None and len(quality) == len(t_a):
        q_ok = tess.quality_good_mask(np.asarray(quality, dtype=np.int64))
    else:
        q_ok = np.ones_like(t_a, dtype=bool)

    good = np.isfinite(t_a) & np.isfinite(f_a) & (f_a > 0.0) & q_ok
    if int(good.sum()) < 50:
        return np.array([], dtype=float), np.array([], dtype=float)

    t_a = t_a[good]
    f_a = f_a[good]
    order = np.argsort(t_a)
    t_a = t_a[order]
    f_a = f_a[order]

    # Split into continuous orbit segments at gaps > gap_split_days
    dt = np.diff(t_a)
    split_idx = np.where(dt > gap_split_days)[0] + 1
    seg_starts = np.concatenate([[0], split_idx])
    seg_ends = np.concatenate([split_idx, [t_a.size]])

    win_half_days = 0.5 * max(5.0 * duration_days, 1.0)
    half_mask_ph = max(0.75 * duration_days / period_days, 0.004)

    out_t, out_f = [], []
    for s0, s1 in zip(seg_starts, seg_ends):
        ts = t_a[s0:s1]
        fs = f_a[s0:s1]
        if ts.size < 20:
            continue
        med_seg = float(np.nanmedian(fs))
        if not np.isfinite(med_seg) or med_seg <= 0.0:
            continue
        fs = fs / med_seg

        # Mask known periodic transits when building the baseline
        if t0_btjd_hint is not None:
            ph = (ts - t0_btjd_hint) / period_days
            ph = ph - np.round(ph)
            oot_mask = np.abs(ph) > half_mask_ph
        else:
            oot_mask = np.ones(ts.size, dtype=bool)

        # Upward-only OOT 5-sigma flare/outlier clipping (never clips real deep transits!)
        if int(oot_mask.sum()) >= 15:
            oot_med = float(np.nanmedian(fs[oot_mask]))
            oot_sig = 1.4826 * float(np.nanmedian(np.abs(fs[oot_mask] - oot_med)))
            if oot_sig > 0.0:
                flare_ok = fs <= (oot_med + 5.0 * oot_sig)
                ts = ts[flare_ok]
                fs = fs[flare_ok]
                oot_mask = oot_mask[flare_ok]

        if ts.size < 20:
            continue

        # Time-space rolling OOT median evaluated on a coarse anchor grid & interpolated across transits
        t_oot = ts[oot_mask]
        f_oot = fs[oot_mask]
        if t_oot.size < 10:
            t_oot, f_oot = ts, fs

        step_days = max(0.25 * duration_days, 0.05)
        n_anc = max(3, min(400, int(math.ceil((t_oot[-1] - t_oot[0]) / step_days)) + 1))
        anc_t = np.linspace(t_oot[0], t_oot[-1], n_anc)
        anc_f = np.empty(n_anc, dtype=float)
        for i, ti in enumerate(anc_t):
            lo = int(np.searchsorted(t_oot, ti - win_half_days, side="left"))
            hi = int(np.searchsorted(t_oot, ti + win_half_days, side="right"))
            if hi - lo >= 5:
                anc_f[i] = float(np.nanmedian(f_oot[lo:hi]))
            else:
                anc_f[i] = 1.0
        trend = np.interp(ts, anc_t, anc_f)
        trend = np.where(np.isfinite(trend) & (trend > 0.0), trend, 1.0)
        out_t.append(ts)
        out_f.append(fs / trend)

    if not out_t:
        return np.array([], dtype=float), np.array([], dtype=float)
    return np.concatenate(out_t), np.concatenate(out_f)


def compute_post_mcmc_eb_diagnostics(
    time_btjd: np.ndarray,
    flux: np.ndarray,
    t0_btjd: float,
    period_days: float,
    duration_days: float,
) -> tuple[float, float, float]:
    """Compute OOT-calibrated (obs_depth_ppm, secondary_snr, odd_even_sigma) at refined (T0, P)."""
    ph = ((time_btjd - t0_btjd) / period_days + 0.5) % 1.0 - 0.5
    half_dur_ph = max(0.5 * duration_days / period_days, 0.002)
    in_p = np.abs(ph) <= 0.6 * half_dur_ph
    in_s = np.abs(((ph - 0.5 + 0.5) % 1.0) - 0.5) <= 0.6 * half_dur_ph
    oot = (np.abs(ph) >= 1.5 * half_dur_ph) & (np.abs(((ph - 0.5 + 0.5) % 1.0) - 0.5) >= 1.5 * half_dur_ph)
    n_oot = int(oot.sum())
    if n_oot < 10 or int(in_p.sum()) < 3:
        return 0.0, 0.0, 0.0

    oot_med = float(np.nanmedian(flux[oot]))
    sig_oot = 1.4826 * float(np.nanmedian(np.abs(flux[oot] - oot_med)))
    if not np.isfinite(sig_oot) or sig_oot <= 0.0:
        return 0.0, 0.0, 0.0

    obs_depth_ppm = max(0.0, (oot_med - float(np.nanmedian(flux[in_p]))) * 1e6)

    # Exact median SE: sqrt(pi/2) * sig_oot * sqrt(1/n_1 + 1/n_2)
    med_factor = math.sqrt(0.5 * math.pi)
    n_s = int(in_s.sum())
    if n_s >= 3:
        sec_err = med_factor * sig_oot * math.sqrt(1.0 / n_s + 1.0 / n_oot)
        sec_snr = (oot_med - float(np.nanmedian(flux[in_s]))) / sec_err if sec_err > 0 else 0.0
    else:
        sec_snr = 0.0

    ep = np.round((time_btjd - t0_btjd) / period_days).astype(int)
    odd_m = in_p & ((ep % 2) != 0)
    even_m = in_p & ((ep % 2) == 0)
    n_odd, n_even = int(odd_m.sum()), int(even_m.sum())
    if n_odd >= 2 and n_even >= 2:
        oe_err = med_factor * sig_oot * math.sqrt(1.0 / n_odd + 1.0 / n_even)
        oe_sig = abs(float(np.nanmedian(flux[odd_m])) - float(np.nanmedian(flux[even_m]))) / oe_err if oe_err > 0 else 0.0
    else:
        oe_sig = 0.0

    return obs_depth_ppm, sec_snr, oe_sig


def main(_argv) -> None:
    if _TIC_ID.value is None or _GAIA_ID.value is None or _PERIOD.value is None:
        raise app.UsageError("--tic_id, --gaia_source_id, and --period_days are required.")
    tic = int(_TIC_ID.value)
    sid = int(_GAIA_ID.value)
    period = float(_PERIOD.value)
    period_err_in = float(_PERIOD_ERR.value) if _PERIOD_ERR.value is not None else None
    dur_h = float(_DUR_H.value)
    dur_d = dur_h / 24.0
    out_dir = Path(_OUTPUT_DIR.value) / f"tic_{tic}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with gaia_dr4.GaiaDR4Client(
        datalink_timeout_sec=15.0, datalink_download_timeout_sec=45.0
    ) as gc, httpx.Client(timeout=30.0) as http:
        gaia_tref: float | None = float(_T0_GAIA.value) if _T0_GAIA.value is not None else None
        if gaia_tref is None:
            try:
                vpt_rows = gc.query_adql(
                    f"SELECT transit_reference_time, transit_period, transit_duration "
                    f"FROM gaiadr4.vari_planetary_transit WHERE source_id = {sid}"
                )
                if vpt_rows and vpt_rows[0].get("transit_reference_time") is not None:
                    gaia_tref = float(vpt_rows[0]["transit_reference_time"])
                    if vpt_rows[0].get("transit_duration") is not None:
                        dur_d = float(vpt_rows[0]["transit_duration"])
                        dur_h = dur_d * 24.0
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning("Gaia vari_planetary_transit lookup failed: %s", exc)

        print(f"=== DEEP VALIDATION: TIC {tic} (Gaia DR4 {sid}) ===", flush=True)

        # 1. MAST TIC v8.2 parameters (strict status & missing-row handling)
        r_tic_resp = http.post(
            "https://mast.stsci.edu/api/v0/invoke",
            data={"request": json.dumps({
                "service": "Mast.Catalogs.Filtered.Tic",
                "format": "json",
                "params": {
                    "columns": "ID,ra,dec,Tmag,GAIAmag,rad,e_rad,mass,e_mass,Teff,logg,rho,contratio,d",
                    "filters": [{"paramName": "ID", "values": [str(tic)]}],
                },
            })},
        )
        r_tic_resp.raise_for_status()
        tic_data = r_tic_resp.json().get("data") or []
        if not tic_data:
            raise RuntimeError(f"TIC {tic} not found in MAST TIC v8.2 catalog.")
        tic_row = tic_data[0]
        ra = float(tic_row["ra"])
        dec = float(tic_row["dec"])
        tmag = float(tic_row["Tmag"]) if tic_row.get("Tmag") is not None else 12.5
        gmag = float(tic_row["GAIAmag"]) if tic_row.get("GAIAmag") is not None else 12.9
        if tic_row.get("rad") is None or tic_row.get("mass") is None:
            logging.warning("TIC %d missing rad/mass in TIC v8.2; falling back to solar-like defaults.", tic)
        r_star = float(tic_row["rad"]) if tic_row.get("rad") else 1.0
        r_star_err = float(tic_row["e_rad"]) if tic_row.get("e_rad") else None
        m_star = float(tic_row["mass"]) if tic_row.get("mass") else 1.0
        m_star_err = float(tic_row["e_mass"]) if tic_row.get("e_mass") else None
        teff = float(tic_row["Teff"]) if tic_row.get("Teff") else None
        logg = float(tic_row["logg"]) if tic_row.get("logg") else None
        tic_contratio = float(tic_row["contratio"]) if tic_row.get("contratio") is not None else 0.0
        print(
            f"  TIC v8.2: T={tmag:.2f}, G={gmag:.2f}, R*={r_star:.3f}+/-{r_star_err}, "
            f"M*={m_star:.3f}+/-{m_star_err}, contratio={tic_contratio:.4f}",
            flush=True,
        )

        # 2. Schema-safe Gaia DR4 gaia_source + NSS
        gs: dict = {}
        try:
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
        except Exception as exc:  # pylint: disable=broad-except
            print(f"  Gaia DR4 gaia_source warning: {exc}", flush=True)
        print(
            f"  Gaia DR4 gaia_source: ruwe={gs.get('ruwe')}, ipd_multi={gs.get('ipd_frac_multi_peak')}, "
            f"rv_err={gs.get('radial_velocity_error')}, rv_n={gs.get('rv_nb_transits')}, nss={gs.get('non_single_star')}",
            flush=True,
        )

        nss_orb = []
        try:
            nss_orb = gc.query_adql(
                f"SELECT solution_type, period, semi_amplitude_primary, eccentricity "
                f"FROM gaiadr4.nss_two_body_orbit WHERE source_id = {sid}"
            )
        except Exception as exc:  # pylint: disable=broad-except
            print(f"  Gaia NSS two_body query warning: {exc}", flush=True)
        nss_acc = []
        try:
            nss_acc = gc.query_adql(f"SELECT source_id FROM gaiadr4.nss_acceleration_astro WHERE source_id = {sid}")
        except Exception as exc:  # pylint: disable=broad-except
            print(f"  Gaia NSS accel query warning: {exc}", flush=True)
        print(f"  Gaia DR4 NSS: two_body={len(nss_orb)}, accel={len(nss_acc)}", flush=True)

        # 3. Fetch ALL available TESS pipelines (SPOC, TESS-SPOC, QLP, TGLC)
        import lightkurve as lk  # pylint: disable=import-outside-toplevel

        t0_hint_btjd = dv.gaia_tcb_to_btjd(gaia_tref) if gaia_tref is not None else None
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
                    q_a = np.asarray(lc["quality"], dtype=np.int64) if "quality" in lc.colnames else None
                    td, fd = detrend_tess_sector_masked(
                        time_btjd=t_a,
                        flux=f_a,
                        quality=q_a,
                        period_days=period,
                        t0_btjd_hint=t0_hint_btjd,
                        duration_days=dur_d,
                    )
                    if td.size < 50:
                        continue
                    ts_a.append(td)
                    fs_a.append(fd)
                    exps_a.append(float(np.nanmedian(np.diff(td))))
                except Exception:  # pylint: disable=broad-except
                    continue
            if ts_a:
                pipe_series[auth] = (np.concatenate(ts_a), np.concatenate(fs_a), float(np.median(exps_a)))

        if not pipe_series:
            raise RuntimeError(f"No valid TESS light curves downloaded for TIC {tic}.")

        primary_auth = next(a for a in ("SPOC", "TESS-SPOC", "QLP", "TGLC") if a in pipe_series)
        eff_contratio = effective_contratio_for_pipeline(primary_auth, tic_contratio)
        t_pri, f_pri, exp_pri = pipe_series[primary_auth]
        print(
            f"  Pipelines loaded: {list(pipe_series.keys())} (primary={primary_auth}, "
            f"eff_contratio={eff_contratio:.4f}, n={t_pri.size}, dt={exp_pri*86400:.0f}s)",
            flush=True,
        )

        # Adaptive full-phase T0 search (step <= 0.2 * dur_d / period)
        t0_anchor = t0_hint_btjd if t0_hint_btjd is not None else float(np.median(t_pri))
        ph_raw = ((t_pri - t0_anchor) / period + 0.5) % 1.0 - 0.5
        half_dur_ph = max(0.5 * dur_d / period, 0.001)
        n_grid = int(min(20000, max(1000, math.ceil(1.0 / max(0.2 * (dur_d / period), 5e-5)))))
        sig_init = 1.4826 * float(np.nanmedian(np.abs(f_pri - np.nanmedian(f_pri))))
        best_snr, best_ph = -999.0, 0.0
        for ph0 in np.linspace(-0.5, 0.5, n_grid, endpoint=False):
            dph = ((ph_raw - ph0 + 0.5) % 1.0) - 0.5
            in_m = np.abs(dph) <= 0.6 * half_dur_ph
            n_in = int(in_m.sum())
            if n_in < 4:
                continue
            snr = (1.0 - float(np.nanmedian(f_pri[in_m]))) / (sig_init / math.sqrt(n_in))
            if snr > best_snr:
                best_snr, best_ph = snr, float(ph0)

        t0_ref_init = t0_anchor + best_ph * period
        n_shift = int(round((float(np.median(t_pri)) - t0_ref_init) / period))
        t0_tess_init = t0_ref_init + n_shift * period

        # Re-detrend primary pipeline with the refined T0 hint if it drifted significantly from Gaia
        if t0_hint_btjd is None or abs(best_ph) > 0.02:
            ts_re, fs_re = [], []
            for k in range(len(sr)):
                if str(sr.author[k]) != primary_auth:
                    continue
                try:
                    lc = sr[k].download()
                    if lc is None:
                        continue
                    q_a = np.asarray(lc["quality"], dtype=np.int64) if "quality" in lc.colnames else None
                    td, fd = detrend_tess_sector_masked(
                        np.asarray(lc.time.value, dtype=float),
                        np.asarray(lc.flux.value, dtype=float),
                        q_a,
                        period_days=period,
                        t0_btjd_hint=t0_tess_init,
                        duration_days=dur_d,
                    )
                    if td.size >= 50:
                        ts_re.append(td)
                        fs_re.append(fd)
                except Exception:  # pylint: disable=broad-except
                    continue
            if ts_re:
                t_pri, f_pri = np.concatenate(ts_re), np.concatenate(fs_re)

        # 4. Run MCMC Mandel-Agol fit (using pipeline-appropriate eff_contratio & TIC R*/M* errors!)
        print(
            f"  Running MCMC Mandel-Agol fit ({_MCMC_STEPS.value} steps, eff_contratio={eff_contratio:.4f})...",
            flush=True,
        )
        mcmc, flat = dv.fit_periodic_transit_mcmc(
            time_btjd=t_pri,
            flux=f_pri,
            flux_err=None,
            period_days=period,
            t0_init_btjd=t0_tess_init,
            duration_hours_init=dur_h,
            r_star_rsun=r_star,
            m_star_msun=m_star,
            r_star_err_rsun=r_star_err,
            m_star_err_msun=m_star_err,
            period_prior_err_days=period_err_in,
            contratio=eff_contratio,
            exp_time_days=exp_pri,
            n_walkers=24,
            n_steps=int(_MCMC_STEPS.value),
            burn_in=int(_MCMC_STEPS.value) // 3,
        )
        rho_str = f"{mcmc.rho_ratio_fit_to_obs:.2f}" if mcmc.rho_ratio_fit_to_obs is not None else "N/A"
        rhat_str = f"{mcmc.max_rhat:.3f}" if mcmc.max_rhat is not None else "N/A"
        print(
            f"  MCMC ({mcmc.sampler_backend}, acc={mcmc.acceptance_fraction:.2f}, Rhat={rhat_str}, "
            f"chi2_red={mcmc.reduced_chi2:.2f}): "
            f"Rp={mcmc.rp_rjup_p50:.2f} (+{mcmc.rp_rjup_p84-mcmc.rp_rjup_p50:.2f}/-{mcmc.rp_rjup_p50-mcmc.rp_rjup_p16:.2f}) R_J, "
            f"b={mcmc.b_p50:.2f}, a/R*={mcmc.a_over_rs_p50:.2f}, T14={mcmc.t14_hours_p50:.2f} h, rho_fit/rho_obs={rho_str}",
            flush=True,
        )

        # 5. Joint Gaia + TESS ephemeris (only when Gaia tref exists!) & post-MCMC EB diagnostics
        if gaia_tref is not None:
            p_joint, p_joint_err, n_cyc, cyc_ambig = dv.compute_joint_ephemeris(
                gaia_tref_tcb=gaia_tref,
                tess_t0_btjd=mcmc.t0_p50_btjd,
                tess_t0_err_days=max(mcmc.t0_err_days, 1e-4),
                gaia_period_days=mcmc.period_days,
                gaia_period_err_days=period_err_in,
            )
            p_use = p_joint if not cyc_ambig else mcmc.period_days
        else:
            p_joint, p_joint_err, n_cyc, cyc_ambig = None, None, None, False
            p_use = mcmc.period_days

        obs_depth_ppm, sec_snr, oe_sig = compute_post_mcmc_eb_diagnostics(
            time_btjd=t_pri,
            flux=f_pri,
            t0_btjd=mcmc.t0_p50_btjd,
            period_days=p_use,
            duration_days=mcmc.t14_hours_p50 / 24.0,
        )
        pipe_depths: dict[str, float] = {}
        for auth, (ta, fa, _) in pipe_series.items():
            d_a, _, _ = compute_post_mcmc_eb_diagnostics(
                ta, fa, mcmc.t0_p50_btjd, p_use, mcmc.t14_hours_p50 / 24.0
            )
            if d_a > 0:
                pipe_depths[auth] = d_a
        if obs_depth_ppm <= 0:
            obs_depth_ppm = (mcmc.k_p50**2 / (1.0 + eff_contratio)) * 1e6
        print(f"  Multi-pipeline depths (ppm): { {k: round(v, 0) for k, v in pipe_depths.items()} }", flush=True)
        print(f"  Post-MCMC EB checks: depth={obs_depth_ppm:.0f} ppm, sec_SNR={sec_snr:.2f}, odd_even={oe_sig:.2f} sigma", flush=True)

        # 6. Gaia DR4 neighbor blend budget AFTER measuring actual TESS depth, with 150"/210" cone!
        cone_arcsec = 210.0 if tmag < 8.0 else 150.0
        nb_rows = []
        try:
            nb_rows = gc.query_neighbors(ra_deg=ra, dec_deg=dec, radius_arcsec=cone_arcsec, target_gmag=gmag)
        except Exception as exc:  # pylint: disable=broad-except
            print(f"  Gaia neighbors query warning: {exc}", flush=True)
        blend_assessments, _dil = pixel_vet.assess_gaia_blends(
            observed_depth_ppm=obs_depth_ppm,
            neighbors=nb_rows,
            aperture_radius_arcsec=42.0,
            target_source_id=sid,
        )
        capable_blends = [b for b in blend_assessments if b.capable_of_causing_dip]
        print(
            f"  Gaia DR4 neighbors within {cone_arcsec:.0f}\": {len(nb_rows)} total, {len(capable_blends)} blend-capable "
            f"(for depth={obs_depth_ppm:.0f} ppm)",
            flush=True,
        )

        # 7. Gaia DR4 EPOCH_PHOTOMETRY phase-fold (preferring flux + flux_err when available!)
        g_times_tcb: list[float] = []
        g_vals: list[float] = []
        g_errs: list[float] | None = None
        use_mag = True
        try:
            ep_phot = gc.fetch_epoch_product(source_id=sid, product_type="epoch_photometry")
            if ep_phot is not None and ep_phot.t_btjd:
                if ep_phot.g_flux and ep_phot.g_flux_err and len(ep_phot.g_flux) == len(ep_phot.t_btjd):
                    g_times_tcb = [t + dv.GAIA_TO_BTJD_APPROX_OFFSET for t in ep_phot.t_btjd]
                    g_vals = list(ep_phot.g_flux)
                    g_errs = list(ep_phot.g_flux_err)
                    use_mag = False
                elif ep_phot.g_mag:
                    g_times_tcb = [t + dv.GAIA_TO_BTJD_APPROX_OFFSET for t in ep_phot.t_btjd]
                    g_vals = list(ep_phot.g_mag)
                    use_mag = True
        except Exception as exc:  # pylint: disable=broad-except
            print(f"  Gaia EPOCH_PHOTOMETRY fetch warning: {exc}", flush=True)

        n_g_tot, n_g_in, g_dep_ppm, g_err_ppm, g_snr = dv.phase_fold_gaia_epoch_photometry(
            g_time_tcb=g_times_tcb,
            g_flux_or_mag=g_vals,
            period_days=p_use,
            t0_btjd=mcmc.t0_p50_btjd,
            duration_hours=mcmc.t14_hours_p50,
            is_mag=use_mag,
            g_flux_err=g_errs,
        )
        print(f"  Gaia DR4 EPOCH_PHOTOMETRY: n_G={n_g_tot}, n_in={n_g_in}, depth={g_dep_ppm} +/- {g_err_ppm} ppm (SNR={g_snr})", flush=True)
        if p_joint is not None:
            print(f"  Joint Ephemeris ({n_cyc} cycles, ambig={cyc_ambig}): P = {p_joint:.7f} +/- {p_joint_err:.7f} d", flush=True)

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
            ephemeris_cycle_ambiguous=cyc_ambig,
        )

        # 8. Indicative 13-Scenario TRICERATOPS-framework FPP & NFPP
        fpp_val, nfpp_val, scen_probs = dv.compute_periodic_fpp(
            period_days=p_use,
            observed_depth_ppm=obs_depth_ppm,
            duration_hours=mcmc.t14_hours_p50,
            impact_parameter_b=mcmc.b_p50,
            rho_star_cgs=mcmc.rho_star_obs_cgs or 0.7,
            host_radius_rsun=r_star,
            target_tmag=tmag,
            blend_assessments=blend_assessments,
            contratio=eff_contratio,
            secondary_snr=sec_snr,
            centroid_offset_sigma=_DIA_SIGMA.value,
            rp_rjup=mcmc.rp_rjup_p50,
        )
        print(
            f"  Indicative FPP={fpp_val:.4f}, NFPP={nfpp_val:.5f} | Top scenarios: "
            f"{sorted(scen_probs.items(), key=lambda kv: -kv[1])[:5]}",
            flush=True,
        )

        verdict, reasons = dv.evaluate_disclosure_verdict(
            mcmc=mcmc,
            gaia_epoch=gaia_ep,
            fpp_val=fpp_val,
            nfpp_val=nfpp_val,
            secondary_snr=sec_snr,
            odd_even_sigma=oe_sig,
            dia_offset_arcsec=_DIA_ARCSEC.value,
            tess_depth_ppm=obs_depth_ppm,
        )
        print(f"\n  >>> DISCLOSURE VERDICT: {verdict} <<<", flush=True)
        for rsn in reasons:
            print(f"    - {rsn}", flush=True)

        # 9. Render 4-panel publication validation figure
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
        fig.suptitle(
            f"Deep Validation: TIC {tic} (Gaia DR4 {sid}) — {verdict}\n"
            f"P={p_use:.6f} d, Rp={mcmc.rp_rjup_p50:.2f} R_J (eff_cont={eff_contratio:.2f}), "
            f"b={mcmc.b_p50:.2f}, FPP_ind={fpp_val:.4f}, NFPP={nfpp_val:.5f}",
            fontsize=11.5, fontweight="bold",
        )

        ax = axes[0, 0]
        ph_h = (((t_pri - mcmc.t0_p50_btjd) / p_use + 0.5) % 1.0 - 0.5) * p_use * 24.0
        zoom = np.abs(ph_h) <= max(2.2 * mcmc.t14_hours_p50, 5.0)
        ax.scatter(ph_h[zoom], f_pri[zoom], s=4, alpha=0.25, color="#3b6e8c", label=f"TESS {primary_auth}")
        t_grid_h = np.linspace(-max(2.2 * mcmc.t14_hours_p50, 5.0), max(2.2 * mcmc.t14_hours_p50, 5.0), 300)
        f_mod = dv.periodic_transit_model_flux(
            mcmc.t0_p50_btjd + t_grid_h / 24.0,
            t0_btjd=mcmc.t0_p50_btjd, period_days=p_use, k=mcmc.k_p50, b=mcmc.b_p50,
            a_over_rs=mcmc.a_over_rs_p50, u1=mcmc.u1_p50, u2=mcmc.u2_p50,
            contratio=eff_contratio, f0=mcmc.f0_p50, exp_time_days=exp_pri,
        )
        ax.plot(t_grid_h, f_mod, color="#d62728", lw=2.0, label="MCMC Mandel-Agol")
        ax.set_title(f"1. TESS {primary_auth} Phase-Folded MCMC Fit (chi2_r={mcmc.reduced_chi2:.2f})")
        ax.set_xlabel("Hours from Mid-Transit"); ax.set_ylabel("Normalized Flux"); ax.legend(fontsize=8)

        ax = axes[0, 1]
        if g_times_tcb:
            g_t_btjd = np.array([dv.gaia_tcb_to_btjd(ti) for ti in g_times_tcb])
            g_ph_h = (((g_t_btjd - mcmc.t0_p50_btjd) / p_use + 0.5) % 1.0 - 0.5) * p_use * 24.0
            g_zm = np.abs(g_ph_h) <= max(3.5 * mcmc.t14_hours_p50, 8.0)
            g_arr = np.asarray(g_vals, dtype=float)
            if use_mag:
                g_flux = 10.0 ** (-0.4 * (g_arr - float(np.nanmedian(g_arr))))
                g_ferr = None
            else:
                g_med_f = float(np.nanmedian(g_arr))
                g_flux = g_arr / g_med_f
                g_ferr = (np.asarray(g_errs, dtype=float) / g_med_f) if g_errs is not None else None
            if g_ferr is not None:
                ax.errorbar(
                    g_ph_h[g_zm], g_flux[g_zm], yerr=g_ferr[g_zm],
                    fmt="o", ms=5, color="#2ca02c", alpha=0.85, elinewidth=1.0, capsize=2,
                    label=f"Gaia G (n={n_g_tot}, n_in={n_g_in})",
                )
            else:
                ax.scatter(
                    g_ph_h[g_zm], g_flux[g_zm], s=28, color="#2ca02c", alpha=0.85,
                    label=f"Gaia G (n={n_g_tot}, n_in={n_g_in})",
                )
            # Overlay undiluted Mandel-Agol model for comparison with Gaia's ~0.7"x2.1" window
            f_mod_g = dv.periodic_transit_model_flux(
                mcmc.t0_p50_btjd + t_grid_h / 24.0,
                t0_btjd=mcmc.t0_p50_btjd, period_days=p_use, k=mcmc.k_p50, b=mcmc.b_p50,
                a_over_rs=mcmc.a_over_rs_p50, u1=mcmc.u1_p50, u2=mcmc.u2_p50,
                contratio=0.0, f0=1.0, exp_time_days=0.0, n_supersample=1,
            )
            ax.plot(t_grid_h, f_mod_g, color="#d62728", ls="--", lw=1.4, label="Undiluted MCMC model")
            ax.axhline(1.0, ls=":", color="gray", lw=0.8)
            ax.set_title(
                f"2. Gaia DR4 G-Band Epoch Phot ({g_dep_ppm:.0f}±{g_err_ppm:.0f} ppm, SNR={g_snr:.1f})"
                if (g_snr is not None and g_dep_ppm is not None and g_err_ppm is not None)
                else "2. Gaia DR4 G-Band Epoch Phot"
            )
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "Gaia DR4 EPOCH_PHOTOMETRY unavailable", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("2. Gaia DR4 G-Band Epoch Photometry")
        ax.set_xlabel("Hours from Mid-Transit"); ax.set_ylabel("Relative G-Band Flux")

        ax = axes[1, 0]
        rp_s = flat[:, 1] * r_star * (dv.R_SUN_M / dv.R_JUP_M)
        ax.scatter(rp_s[::3], flat[::3, 2], s=4, alpha=0.25, color="#1f77b4")
        ax.axvline(mcmc.rp_rjup_p50, color="#d62728", ls="--", lw=1.2, label=f"Rp={mcmc.rp_rjup_p50:.2f} R_J")
        ax.axvline(1.80, color="orange", ls=":", lw=1.2, label="1.80 R_J inflated limit")
        ax.set_title("3. MCMC Joint Posterior: Rp vs b")
        ax.set_xlabel("Planet Radius Rp (R_Jup)"); ax.set_ylabel("Impact Parameter b"); ax.legend(fontsize=8)

        ax = axes[1, 1]
        top_s = sorted(scen_probs.items(), key=lambda kv: -kv[1])[:8]
        ax.barh([x[0] for x in top_s][::-1], [x[1] for x in top_s][::-1], color="#4c72b0")
        ax.set_title(f"4. Indicative Scenario Probs (FPP={fpp_val:.4f}, NFPP={nfpp_val:.5f})")
        ax.set_xlabel("Posterior Probability")

        plt.tight_layout()
        fig_path = out_dir / f"tic_{tic}_deep_validation.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)

        strongest = None
        if capable_blends:
            b0 = capable_blends[0]
            strongest = f"DR4 {b0.source_id} sep={b0.separation_arcsec:.1f}\" dG={b0.delta_mag:+.2f} max_dep={b0.max_apparent_depth_ppm:.0f} ppm"

        report = dv.DeepValidationReport(
            tic_id=tic,
            gaia_source_id=sid,
            ra_deg=ra,
            dec_deg=dec,
            tmag=tmag,
            gmag=gmag,
            r_star_rsun=r_star,
            r_star_err_rsun=r_star_err,
            m_star_msun=m_star,
            m_star_err_msun=m_star_err,
            teff_k=teff,
            logg=logg,
            tic_contratio=tic_contratio,
            effective_contratio=eff_contratio,
            primary_pipeline=primary_auth,
            pipeline_depths_ppm=pipe_depths,
            mcmc_fit=mcmc,
            gaia_epoch=gaia_ep,
            fpp=fpp_val,
            nfpp=nfpp_val,
            scenario_probs=scen_probs,
            n_blend_neighbors=len(capable_blends),
            strongest_neighbor_summary=strongest,
            secondary_snr=sec_snr,
            odd_even_sigma=oe_sig,
            dia_offset_arcsec=_DIA_ARCSEC.value,
            dia_offset_sigma=_DIA_SIGMA.value,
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
