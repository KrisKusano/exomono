"""Pilot B: Mode B Target Selection, 4-48h Engineering Pilot, Empirical FAR & FFI Sweep."""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from exomono import config
from exomono.agent.protocol import build_skeptic_packet
from exomono.agent.skeptic import run_skeptic_review
from exomono.campaigns.pipeline_steps import (
    persist_vetting_results_for_candidate,
    render_candidate_dossier_bundle,
    run_vetting_gauntlet_for_candidate,
)
from exomono.data import gaia_dr4, tess
from exomono.data.archives import ArchiveClient
from exomono.detect import detrend, matched_filter
from exomono.report.dossier import DossierData, build_triage_index_html
from exomono.storage import cache_manager, db
from exomono.vet import instrumental
from exomono.vet.schema import aggregate_status

MODE_B_SELECTION_BIAS_NOTE = (
    "Mode B target selection enforces logg >= 3.5 (excluding RGB and red-clump giants "
    "to suppress granulation/asteroseismic false single events), T <= 11.0 mag (RV follow-up "
    "feasibility bias toward bright hosts), n_sectors >= 3 (favoring ecliptic poles / CVZ), "
    "and exclusion of previously vetted ExoFOP TOIs/CTOIs."
)

MODE_B_EXPECTED_YIELD_NOTE = (
    "Calibration pilot expectation at N = 2,000 dwarfs/subgiants: ~0.1 expected real "
    "transiting long-period giant planets (P > 50 d; geometric P_tr ~ 0.5-1%, cold-giant "
    "occurrence ~1-2%, multi-sector duty-cycle ~50%). This sweep primarily measures "
    "completeness across 4-48 h and empirical FAR < 1e-3/star."
)


class ModeBTarget(BaseModel):
    """Prioritized target star for Mode B blind sweep."""

    tic_id: int
    ra_deg: float
    dec_deg: float
    tmag: float
    logg: float
    radius_rsun: float = 1.0
    mass_msun: float = 1.0
    teff_k: float = 5778.0
    n_sectors: int = 0
    sectors: list[int] = Field(default_factory=list)


class CompletenessCell(BaseModel):
    """Injection-recovery result for one (duration_hours, depth_ppm) bin."""

    duration_hours: float
    depth_ppm: float
    n_trials: int
    n_recovered: int
    completeness: float
    median_snr_red: float


class PilotBEngineeringReport(BaseModel):
    """Output of the 4-48 h identical-pipeline injection-recovery & FAR audit."""

    created_utc: str
    selection_bias_note: str = MODE_B_SELECTION_BIAS_NOTE
    expected_yield_note: str = MODE_B_EXPECTED_YIELD_NOTE
    detrend_max_duration_hours: float
    detrend_window_days: float
    matched_filter_durations_hours: list[float]
    max_duration_ratio_r: float
    n_lightcurves_audited: int
    n_completeness_trials_per_cell: int
    completeness_grid: list[CompletenessCell]
    n_inverted_hits: int
    n_scrambled_hits: int
    empirical_far_inverted_per_star: float
    empirical_far_scrambled_per_star: float
    calibrated_min_snr_blind: float
    completeness_png_path: str | None = None


class PilotBSweepCandidate(BaseModel):
    """Candidate hit detected and vetted during the scaled FFI sweep."""

    candidate_id: str
    tic_id: int
    sector: int
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr_red: float
    ccd_coincident: bool
    aggregate_vetting_status: str
    skeptic_disposition: str
    dossier_html_path: str | None = None


class PilotBSweepReport(BaseModel):
    """Summary of scaled QLP/TGLC FFI sweep."""

    created_utc: str
    selection_bias_note: str = MODE_B_SELECTION_BIAS_NOTE
    n_targets: int
    n_lightcurves_scanned: int
    n_raw_dip_events: int
    n_ccd_coincident_filtered: int
    n_survivors: int
    warnings: list[str] = Field(default_factory=list)
    candidates: list[PilotBSweepCandidate] = Field(default_factory=list)


def pilot_b_extended_configs() -> tuple[config.DetrendConfig, config.MatchedFilterConfig]:
    """Return Pilot B extended DetrendConfig (48 h, W=6.0 d) & MatchedFilterConfig (r <= 1.25)."""
    det_cfg = config.DetrendConfig(
        max_duration_hours=48.0,
        window_to_max_duration_ratio=3.0,
    )
    durations = [
        1.5, 1.85, 2.3, 2.85, 3.55, 4.4, 5.5, 6.85,
        8.5, 10.6, 13.2, 16.5, 20.6, 25.7, 32.0, 39.5, 48.0,
    ]
    mf_cfg = config.MatchedFilterConfig(durations_hours=durations)
    return det_cfg, mf_cfg


def select_mode_b_targets(
    max_targets: int = 25,
    max_tmag: float = 11.0,
    min_logg: float = 3.5,
    min_sectors: int = 3,
    supplied_rows: Sequence[dict[str, Any]] | None = None,
    known_toi_tics: set[int] | None = None,
    archive_client: ArchiveClient | None = None,
    sector_predictor: Callable[[float, float], list[tess.TessSectorVisibility]] | None = None,
    http_client: httpx.Client | None = None,
    offline: bool = False,
) -> tuple[list[ModeBTarget], list[str]]:
    """Prioritize bright (T<=11), dwarf/subgiant (logg>=3.5), multi-sector, non-TOI/CTOI targets."""
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    if supplied_rows is not None:
        rows = list(supplied_rows)
    elif not offline:
        # Query bright dwarfs (logg >= min_logg, G <= max_tmag) in TESS Northern CVZ via Gaia DR4
        try:
            with gaia_dr4.GaiaDR4Client(http_client=http_client, timeout_sec=15.0) as g_cli:
                g_rows = g_cli.query_adql(
                    f"SELECT TOP {max(20, max_targets * 3)} source_id, ra, dec, "
                    f"phot_g_mean_mag, logg, teff "
                    f"FROM gaiadr4.gaia_source "
                    f"WHERE ra BETWEEN 255.0 AND 285.0 AND dec BETWEEN 58.0 AND 74.0 "
                    f"AND phot_g_mean_mag BETWEEN 6.0 AND {float(max_tmag)} "
                    f"AND logg >= {float(min_logg)}"
                )
            for gr in g_rows:
                if len(rows) >= max_targets * 2:
                    break
                tid = gaia_dr4.resolve_tic_id(
                    source_id=int(gr["source_id"]),
                    ra_deg=float(gr["ra"]),
                    dec_deg=float(gr["dec"]),
                    http_client=http_client,
                )
                if tid is not None:
                    rows.append(
                        {
                            "ID": tid,
                            "ra": float(gr["ra"]),
                            "dec": float(gr["dec"]),
                            "Tmag": float(gr["phot_g_mean_mag"]),
                            "logg": float(gr["logg"]),
                            "Teff": float(gr.get("teff") or 5778.0),
                            "objType": "STAR",
                        }
                    )
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Gaia DR4 CVZ Mode B target query failed: {exc}")

    selected: list[ModeBTarget] = []
    seen_tics: set[int] = set()
    pred_fn = sector_predictor or tess.predict_tess_sectors
    own_a = archive_client is None and not offline and known_toi_tics is None
    a_cli = archive_client or (ArchiveClient(timeout_sec=12.0) if own_a else None)

    try:
        for r in rows:
            if len(selected) >= max_targets:
                break
            try:
                tic = int(r.get("ID") or r.get("tic_id") or 0)
                tmag = float(r["Tmag"]) if r.get("Tmag") is not None else float(r.get("tmag") or 99.0)
                logg = float(r["logg"]) if r.get("logg") is not None else float(r.get("host_logg") or 0.0)
                ra = float(r.get("ra") if r.get("ra") is not None else r.get("ra_deg"))
                dec = float(r.get("dec") if r.get("dec") is not None else r.get("dec_deg"))
            except (TypeError, ValueError):
                continue

            if tic <= 0 or tic in seen_tics:
                continue
            obj_type = str(r.get("objType") or "STAR").upper()
            if obj_type != "STAR":
                continue
            if tmag > max_tmag or logg < min_logg:
                continue

            try:
                vis = pred_fn(ra, dec)
            except Exception:  # pylint: disable=broad-except
                vis = []
            secs = sorted({v.sector for v in vis}) if vis else [int(s) for s in r.get("sectors", [])]
            if len(secs) < min_sectors:
                continue

            if known_toi_tics is not None and tic in known_toi_tics:
                continue
            if a_cli is not None:
                try:
                    if a_cli.query_tois_by_tic(tic) or a_cli.query_exofop_ctois(tic):
                        continue
                except Exception as exc:  # pylint: disable=broad-except
                    warnings.append(f"TOI/CTOI exclusion check warning for TIC {tic}: {exc}")

            seen_tics.add(tic)
            selected.append(
                ModeBTarget(
                    tic_id=tic,
                    ra_deg=ra,
                    dec_deg=dec,
                    tmag=tmag,
                    logg=logg,
                    radius_rsun=float(r.get("rad") or r.get("radius_rsun") or 1.0),
                    mass_msun=float(r.get("mass") or r.get("mass_msun") or 1.0),
                    teff_k=float(r.get("Teff") or r.get("teff_k") or 5778.0),
                    n_sectors=len(secs),
                    sectors=secs,
                )
            )
    finally:
        if own_a and a_cli is not None:
            a_cli.close()

    return selected, warnings


def _render_completeness_png(
    cells: Sequence[CompletenessCell],
    durations: Sequence[float],
    depths: Sequence[float],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    d_arr = sorted(set(float(x) for x in durations))
    z_arr = sorted(set(float(x) for x in depths))
    grid = np.zeros((len(z_arr), len(d_arr)), dtype=float)
    lookup = {(c.duration_hours, c.depth_ppm): c.completeness for c in cells}
    for i, dep in enumerate(z_arr):
        for j, dur in enumerate(d_arr):
            grid[i, j] = lookup.get((dur, dep), 0.0)

    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    im = ax.imshow(grid, origin="lower", cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    fig.colorbar(im, ax=ax, label="Injection-Recovery Completeness")
    ax.set_xticks(range(len(d_arr)))
    ax.set_xticklabels([f"{d:g}h" for d in d_arr])
    ax.set_yticks(range(len(z_arr)))
    ax.set_yticklabels([f"{z:.0f}" for z in z_arr])
    ax.set_xlabel("Transit Duration T14 [hours]")
    ax.set_ylabel("Injected Depth [ppm]")
    ax.set_title("Pilot B Identical-Pipeline Completeness (4-48 h, W=6.0 d)")
    for i in range(len(z_arr)):
        for j in range(len(d_arr)):
            val = grid[i, j]
            ax.text(
                j,
                i,
                f"{100.0 * val:.0f}%",
                ha="center",
                va="center",
                color="#ffffff" if val > 0.55 else "#111111",
                fontsize=8.5,
                fontweight="bold",
            )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_engineering_pilot(
    lightcurves: Sequence[tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
    durations_grid_hours: Sequence[float] = (4.0, 8.0, 16.0, 24.0, 36.0, 48.0),
    depths_grid_ppm: Sequence[float] = (500.0, 1500.0, 4000.0, 10000.0, 15000.0),
    n_trials_per_cell: int = 3,
    target_far_per_star: float = 1e-3,
    seed: int = 42,
) -> PilotBEngineeringReport:
    """Run identical-pipeline completeness (4-48 h) + inverted/scrambled empirical FAR audit."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    det_cfg, mf_cfg = pilot_b_extended_configs()
    rng = np.random.default_rng(seed)

    ratios = [
        mf_cfg.durations_hours[i + 1] / mf_cfg.durations_hours[i]
        for i in range(len(mf_cfg.durations_hours) - 1)
    ]
    max_ratio = max(ratios) if ratios else 1.0

    # Prepare clean baseline curves for injection & FAR audit
    clean_lcs: list[tuple[np.ndarray, np.ndarray]] = []
    for raw_t, raw_f in lightcurves:
        t = np.asarray(raw_t, dtype=float)
        f = np.asarray(raw_f, dtype=float)
        ok = np.isfinite(t) & np.isfinite(f)
        if int(np.sum(ok)) < 50:
            continue
        t, f = t[ok], f[ok]
        order = np.argsort(t)
        clean_lcs.append((t[order], f[order]))

    if not clean_lcs:
        raise ValueError("Need at least one valid light curve with >= 50 cadences.")

    # 1. Empirical FAR audit: inverted-flux AND time-scrambled light curves
    detrended_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    n_inv_hits = 0
    n_scr_hits = 0
    for t, f in clean_lcs:
        det = detrend.detrend_lightcurve(t, f, cfg=det_cfg)
        detrended_pairs.append((det.time_btjd, det.detrended_flux))
        inv_hits = matched_filter.scan_single_transits(
            det.time_btjd,
            2.0 - det.detrended_flux,
            cfg=mf_cfg,
            min_snr=mf_cfg.min_snr_blind,
        )
        n_inv_hits += len(inv_hits)

        scrambled_flux = det.detrended_flux[rng.permutation(det.detrended_flux.size)]
        scr_hits = matched_filter.scan_single_transits(
            det.time_btjd,
            scrambled_flux,
            cfg=mf_cfg,
            min_snr=mf_cfg.min_snr_blind,
        )
        n_scr_hits += len(scr_hits)

    cal_snr = matched_filter.calibrate_empirical_threshold(
        detrended_pairs,
        cfg=mf_cfg,
        target_far_per_star=target_far_per_star,
        min_floor_snr=mf_cfg.min_snr_blind,
    )

    # 2. Identical-pipeline injection-recovery across duration (4-48 h) x depth (500-15000 ppm)
    cells: list[CompletenessCell] = []
    for dur_h in durations_grid_hours:
        dur_d = float(dur_h) / 24.0
        for dep_ppm in depths_grid_ppm:
            recovered = 0
            snrs: list[float] = []
            for trial in range(n_trials_per_cell):
                base_t, base_f = clean_lcs[trial % len(clean_lcs)]
                span = float(base_t[-1] - base_t[0])
                margin = max(0.5 * dur_d + 1.0, 0.15 * span)
                if base_t[-1] - margin <= base_t[0] + margin:
                    t0_inj = float(0.5 * (base_t[0] + base_t[-1]))
                else:
                    t0_inj = float(rng.uniform(base_t[0] + margin, base_t[-1] - margin))
                inj_f = matched_filter.inject_trapezoid_transit(
                    base_t,
                    base_f,
                    t0_btjd=t0_inj,
                    duration_hours=float(dur_h),
                    depth_ppm=float(dep_ppm),
                    ingress_fraction=0.15,
                )
                det_inj = detrend.detrend_lightcurve(base_t, inj_f, cfg=det_cfg)
                hits = matched_filter.scan_single_transits(
                    det_inj.time_btjd,
                    det_inj.detrended_flux,
                    cfg=mf_cfg,
                    min_snr=mf_cfg.min_snr_blind,
                )
                matched = [
                    h for h in hits if abs(h.t0_btjd - t0_inj) <= max(0.5 * dur_d, 0.25)
                ]
                if matched:
                    recovered += 1
                    snrs.append(matched[0].snr_red)
                else:
                    snrs.append(hits[0].snr_red if hits else 0.0)

            cells.append(
                CompletenessCell(
                    duration_hours=float(dur_h),
                    depth_ppm=float(dep_ppm),
                    n_trials=n_trials_per_cell,
                    n_recovered=recovered,
                    completeness=float(recovered / max(n_trials_per_cell, 1)),
                    median_snr_red=float(np.median(snrs)) if snrs else 0.0,
                )
            )

    png_path = _render_completeness_png(
        cells,
        durations_grid_hours,
        depths_grid_ppm,
        out_dir / "pilot_b_completeness.png",
    )
    n_lcs = len(clean_lcs)
    report = PilotBEngineeringReport(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        detrend_max_duration_hours=det_cfg.max_duration_hours,
        detrend_window_days=det_cfg.window_length_days,
        matched_filter_durations_hours=list(mf_cfg.durations_hours),
        max_duration_ratio_r=float(max_ratio),
        n_lightcurves_audited=n_lcs,
        n_completeness_trials_per_cell=n_trials_per_cell,
        completeness_grid=cells,
        n_inverted_hits=n_inv_hits,
        n_scrambled_hits=n_scr_hits,
        empirical_far_inverted_per_star=float(n_inv_hits / n_lcs),
        empirical_far_scrambled_per_star=float(n_scr_hits / n_lcs),
        calibrated_min_snr_blind=float(cal_snr),
        completeness_png_path=str(png_path),
    )

    (out_dir / "pilot_b_engineering.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_lines = [
        "# Pilot B Engineering & Calibration Report",
        "",
        f"- **Selection Bias:** {report.selection_bias_note}",
        f"- **Expected Real Giant Yield:** {report.expected_yield_note}",
        f"- **Pipeline Config:** `DetrendConfig(max_duration_hours={report.detrend_max_duration_hours}, W={report.detrend_window_days:.1f} d)`, max bank ratio `r={report.max_duration_ratio_r:.3f}`",
        f"- **Empirical FAR (Inverted / Scrambled):** `{report.empirical_far_inverted_per_star:.4e}` / `{report.empirical_far_scrambled_per_star:.4e}` per star (`calibrated_min_snr={report.calibrated_min_snr_blind:.2f}`)",
        "",
        "| Duration (h) | Depth (ppm) | Recovered / Trials | Completeness | Median SNR_red |",
        "| ---: | ---: | :---: | ---: | ---: |",
    ]
    for c in cells:
        md_lines.append(
            f"| {c.duration_hours:g} | {c.depth_ppm:.0f} | {c.n_recovered}/{c.n_trials} | {100.0 * c.completeness:.1f}% | {c.median_snr_red:.2f} |"
        )
    (out_dir / "pilot_b_engineering.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def stream_tess_s3_lightcurve(
    s3_uri: str,
    tic_id: int,
    sector: int = 0,
) -> tess.TessLightCurveData:
    """Optional `s3fs` stream helper for `s3://stsci-tess` CSV/Parquet light curves."""
    import pandas as pd
    import s3fs

    fs = s3fs.S3FileSystem(anon=True)
    with fs.open(s3_uri, "rb") as fh:
        if s3_uri.endswith(".parquet"):
            df = pd.read_parquet(fh)
        else:
            df = pd.read_csv(fh)
    return tess.TessLightCurveData(
        tic_id=tic_id,
        sector=sector,
        author="S3_FFI",
        cadence_sec=float(df["cadence_sec"].iloc[0]) if "cadence_sec" in df.columns else 1800.0,
        time_btjd=[float(x) for x in df["time_btjd"].to_numpy()],
        flux=[float(x) for x in df["flux"].to_numpy()],
        flux_err=[float(x) for x in df["flux_err"].to_numpy()] if "flux_err" in df.columns else [1e-3] * len(df),
        quality=[int(x) for x in df["quality"].to_numpy()] if "quality" in df.columns else [0] * len(df),
    )


def run_scaled_ffi_sweep(
    targets: Sequence[ModeBTarget],
    output_dir: str | Path,
    cfg: config.PipelineConfig | None = None,
    lc_fetcher: Callable[[ModeBTarget], list[tess.TessLightCurveData]] | None = None,
    archive_client: ArchiveClient | None = None,
    offline: bool = False,
) -> PilotBSweepReport:
    """Stream QLP/TGLC light curves, apply batch CCD coincidence check, vet, & build dossiers."""
    cfg = cfg or config.PipelineConfig()
    det_cfg, mf_cfg = pilot_b_extended_configs()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dossier_dir = out_dir / "pilot_b_dossiers"
    warnings: list[str] = []

    raw_detections: list[tuple[ModeBTarget, tess.TessLightCurveData, detrend.DetrendResult, matched_filter.SingleTransitCandidate, np.ndarray, np.ndarray]] = []
    ccd_events: list[instrumental.CcdEvent] = []
    n_lcs_scanned = 0

    with db.ExoMonoDB(cfg.db_path) as store:
        cache = cache_manager.TieredCacheManager(
            cache_dir=cfg.cache_dir,
            db=store,
            max_bytes=int(cfg.cache_max_gb * 1024**3),
        )
        t_cli = tess.TessClient(cache=cache) if lc_fetcher is None else None
        own_a = archive_client is None and not offline
        a_cli = archive_client or (ArchiveClient(timeout_sec=12.0) if own_a else None)

        try:
            for tgt in targets:
                try:
                    if lc_fetcher is not None:
                        lcs = lc_fetcher(tgt)
                    elif not offline and t_cli is not None:
                        lcs = t_cli.fetch_lightcurves(
                            tic_id=tgt.tic_id,
                            authors=("QLP", "TGLC", "TESS-SPOC", "SPOC"),
                            sectors=tgt.sectors[:4] if tgt.sectors else None,
                        )
                    else:
                        lcs = []
                except Exception as exc:  # pylint: disable=broad-except
                    warnings.append(f"FFI fetch failed for TIC {tgt.tic_id}: {exc}")
                    continue

                for lc in lcs:
                    raw_t = np.asarray(lc.time_btjd, dtype=float)
                    raw_f = np.asarray(lc.flux, dtype=float)
                    raw_fe = np.asarray(lc.flux_err, dtype=float)
                    raw_q = (
                        np.asarray(lc.quality, dtype=np.int64)
                        if len(lc.quality) == len(raw_t)
                        else np.zeros_like(raw_t, dtype=np.int64)
                    )
                    good = tess.quality_good_mask(raw_q) & np.isfinite(raw_t) & np.isfinite(raw_f)
                    if int(np.sum(good)) < 30:
                        continue
                    n_lcs_scanned += 1
                    det = detrend.detrend_lightcurve(raw_t[good], raw_f[good], cfg=det_cfg)
                    hits = matched_filter.scan_single_transits(
                        det.time_btjd,
                        det.detrended_flux,
                        cfg=mf_cfg,
                        tic_id=tgt.tic_id,
                        sector=lc.sector,
                        min_snr=mf_cfg.min_snr_blind,
                    )
                    for hit in hits[:2]:
                        ccd_events.append(
                            instrumental.CcdEvent(
                                tic_id=tgt.tic_id,
                                sector=lc.sector,
                                camera=1,
                                ccd=1,
                                t0_btjd=hit.t0_btjd,
                                duration_hours=hit.duration_hours,
                            )
                        )
                        raw_detections.append((tgt, lc, det, hit, raw_fe[good], raw_q[good]))

            cand_out: list[PilotBSweepCandidate] = []
            triage_entries: list[tuple[DossierData, str]] = []
            n_ccd_filtered = 0

            for tgt, lc, det, hit, raw_fe_g, raw_q_g in raw_detections:
                ccd_chk = instrumental.check_ccd_coincidence(
                    t0_btjd=hit.t0_btjd,
                    sector=lc.sector,
                    camera=1,
                    ccd=1,
                    batch_events=ccd_events,
                    target_tic_id=tgt.tic_id,
                )
                is_ccd_coincident = ccd_chk.status == "FAIL"
                if is_ccd_coincident:
                    n_ccd_filtered += 1

                cand_id = f"modeb_tic{tgt.tic_id}_s{lc.sector}_t{hit.t0_btjd:.2f}"
                med_f = float(np.nanmedian(det.raw_flux))
                fe_norm = (raw_fe_g / med_f) if med_f > 0 else raw_fe_g
                vet_results, post = run_vetting_gauntlet_for_candidate(
                    tic_id=tgt.tic_id,
                    t0_btjd=hit.t0_btjd,
                    duration_hours=hit.duration_hours,
                    depth_ppm=hit.depth_ppm,
                    sector=lc.sector,
                    ra_deg=tgt.ra_deg,
                    dec_deg=tgt.dec_deg,
                    tmag=tgt.tmag,
                    host_radius_rsun=tgt.radius_rsun,
                    host_mass_msun=tgt.mass_msun,
                    host_logg=tgt.logg,
                    time_btjd=det.time_btjd,
                    flux=det.detrended_flux,
                    flux_err=fe_norm,
                    quality=raw_q_g,
                    ccd_events=ccd_events,
                    camera=1,
                    ccd=1,
                    archive_client=a_cli,
                    vizier_rows_by_catalog={} if offline else None,
                    cfg=cfg,
                )
                agg = persist_vetting_results_for_candidate(
                    store=store,
                    candidate_id=cand_id,
                    tic_id=tgt.tic_id,
                    t0_btjd=hit.t0_btjd,
                    duration_hours=hit.duration_hours,
                    depth_ppm=hit.depth_ppm,
                    sector=lc.sector,
                    results=vet_results,
                    ra_deg=tgt.ra_deg,
                    dec_deg=tgt.dec_deg,
                    tmag=tgt.tmag,
                    host_radius_rsun=tgt.radius_rsun,
                    host_mass_msun=tgt.mass_msun,
                    run_id="pilot_b",
                    discovery_mode="mode_b_blind",
                    config_hash=cfg.config_hash(),
                )
                pkt = build_skeptic_packet(
                    candidate_id=cand_id,
                    tic_id_for_blinding=tgt.tic_id,
                    discovery_mode="mode_b_blind",
                    t0_btjd=hit.t0_btjd,
                    duration_hours=hit.duration_hours,
                    depth_ppm=hit.depth_ppm,
                    snr_red=hit.snr_red,
                    check_results=vet_results,
                )
                verdict = run_skeptic_review(
                    pkt,
                    store=store,
                    tic_id=tgt.tic_id,
                    sector=lc.sector,
                    run_id="pilot_b",
                )
                dossier_obj = DossierData(
                    candidate_id=cand_id,
                    tic_id=tgt.tic_id,
                    sector=lc.sector,
                    discovery_mode="mode_b_blind",
                    ra_deg=tgt.ra_deg,
                    dec_deg=tgt.dec_deg,
                    tmag=tgt.tmag,
                    t0_btjd=hit.t0_btjd,
                    duration_hours=hit.duration_hours,
                    depth_ppm=hit.depth_ppm,
                    snr_red=hit.snr_red,
                    host_teff_k=tgt.teff_k,
                    host_logg=tgt.logg,
                    host_radius_rsun=tgt.radius_rsun,
                    host_mass_msun=tgt.mass_msun,
                    checks=vet_results,
                    aggregate_status=aggregate_status(vet_results),
                    period_p16_days=post.p16_days,
                    period_p50_days=post.p50_days,
                    period_p84_days=post.p84_days,
                )
                bun = render_candidate_dossier_bundle(dossier_obj, dossier_dir)
                triage_entries.append((dossier_obj, Path(bun["html_path"]).name))
                cand_out.append(
                    PilotBSweepCandidate(
                        candidate_id=cand_id,
                        tic_id=tgt.tic_id,
                        sector=lc.sector,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        snr_red=hit.snr_red,
                        ccd_coincident=is_ccd_coincident,
                        aggregate_vetting_status=agg,
                        skeptic_disposition=verdict.disposition,
                        dossier_html_path=bun["html_path"],
                    )
                )

            if triage_entries:
                build_triage_index_html(triage_entries, dossier_dir / "index.html")
        finally:
            if own_a and a_cli is not None:
                a_cli.close()

    report = PilotBSweepReport(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        n_targets=len(targets),
        n_lightcurves_scanned=n_lcs_scanned,
        n_raw_dip_events=len(raw_detections),
        n_ccd_coincident_filtered=n_ccd_filtered,
        n_survivors=sum(1 for c in cand_out if c.skeptic_disposition != "REJECT"),
        warnings=warnings,
        candidates=cand_out,
    )
    (out_dir / "pilot_b_sweep_summary.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md = [
        "# Pilot B Scaled FFI Sweep Summary",
        "",
        f"- **Selection Bias:** {report.selection_bias_note}",
        f"- **Targets Scanned:** {report.n_targets} | **Light Curves:** {report.n_lightcurves_scanned}",
        f"- **Raw Dip Events:** {report.n_raw_dip_events} | **CCD-Coincident Filtered:** {report.n_ccd_coincident_filtered} | **Non-Rejected Survivors:** {report.n_survivors}",
        "",
    ]
    (out_dir / "pilot_b_sweep_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
