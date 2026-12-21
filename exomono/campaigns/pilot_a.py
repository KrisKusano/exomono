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
from exomono.detect import detrend, matched_filter
from exomono.report.dossier import DossierData, build_triage_index_html
from exomono.storage import cache_manager, db
from exomono.vet.schema import aggregate_status

# Nominal TESS Sector 1 start epoch (BTJD) and average sector cadence (~27.4 days)
_TESS_SECTOR1_START_BTJD = 1325.3
_TESS_SECTOR_LEN_DAYS = 27.4


class ModeACandidateResult(BaseModel):
    """Result record for one Gaia DR4 orbit hitting a TESS window in Pilot A."""

    candidate_id: str
    source_id: int
    tic_id: int
    sector: int
    transit_prob_posterior: float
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
    aggregate_vetting_status: str
    skeptic_disposition: str
    dossier_html_path: str | None = None


class PilotAReport(BaseModel):
    """Campaign summary for Pilot A."""

    created_utc: str
    is_live_gaia_query: bool
    n_orbits_queried: int
    n_orbits_passing_prob: int
    n_resolved_tic: int
    n_lightcurves_scanned: int
    n_dip_hits: int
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


def match_sectors_to_windows(
    vis: Sequence[tess.TessSectorVisibility],
    windows: Sequence[ap.ConjunctionWindow],
    max_sectors: int = 6,
) -> list[int]:
    """Intersect predicted conjunction windows against TESS sector epochs, prioritizing Years 1-2."""
    all_secs = sorted({v.sector for v in vis})
    if not all_secs:
        return []
    matched: list[int] = []
    for sec in all_secs:
        s_start = _TESS_SECTOR1_START_BTJD + (sec - 1) * _TESS_SECTOR_LEN_DAYS - 20.0
        s_end = _TESS_SECTOR1_START_BTJD + sec * _TESS_SECTOR_LEN_DAYS + 20.0
        for win in windows:
            half_w = max(3.0 * win.t_conj_err_days, 1.5)
            w_lo = win.t_conj_btjd - half_w
            w_hi = win.t_conj_btjd + half_w
            if w_hi >= s_start and w_lo <= s_end:
                matched.append(sec)
                break
    # Prioritize matched Years 1-2 (<= 26), then other matched sectors; fall back to visible sectors
    pool = matched if matched else all_secs
    y12 = [s for s in pool if s <= 26]
    later = [s for s in pool if s > 26]
    ordered = y12 + later
    if len(ordered) < max_sectors and matched:
        y12_all = [s for s in all_secs if s <= 26 and s not in ordered]
        other_all = [s for s in all_secs if s > 26 and s not in ordered]
        ordered.extend(y12_all + other_all)
    return ordered[:max_sectors]


def row_to_gaia_orbit(row: dict[str, Any]) -> ap.GaiaAstrometricOrbit | None:
    """Convert a live Gaia DR4 TAP row (`gaiadr4.nss_two_body_orbit`) into an orbit."""
    required = (
        "source_id",
        "ra",
        "dec",
        "a_thiele_innes",
        "b_thiele_innes",
        "f_thiele_innes",
        "g_thiele_innes",
        "period",
        "eccentricity",
        "t_periastron",
    )
    if any(row.get(k) is None for k in required):
        return None
    try:
        period = float(row["period"])
        ecc = float(row["eccentricity"])
        if period <= 0.0 or not (0.0 <= ecc < 1.0):
            return None
        errs = [
            float(row.get("a_thiele_innes_error") or 0.0),
            float(row.get("b_thiele_innes_error") or 0.0),
            float(row.get("f_thiele_innes_error") or 0.0),
            float(row.get("g_thiele_innes_error") or 0.0),
            float(row.get("period_error") or 0.0),
            float(row.get("eccentricity_error") or 0.0),
            float(row.get("t_periastron_error") or 0.0),
        ]
        errs = [0.0 if (not math.isfinite(e) or abs(e) >= 1e5) else abs(e) for e in errs]
        cov_7x7: list[list[float]] | None = None
        corr_vec = row.get("correlations") or row.get("corr_vec")
        if corr_vec is not None and len(corr_vec) == 21:
            try:
                cov_mat = gaia_dr4.unpack_gaia_corr_matrix(
                    np.asarray(errs, dtype=float),
                    np.asarray(corr_vec, dtype=float),
                )
                cov_7x7 = cov_mat.tolist()
            except Exception:  # pylint: disable=broad-except
                cov_7x7 = None

        return ap.GaiaAstrometricOrbit(
            source_id=int(row["source_id"]),
            tic_id=int(row["tic_id"]) if row.get("tic_id") is not None else None,
            ra_deg=float(row["ra"]),
            dec_deg=float(row["dec"]),
            solution_type=str(row.get("solution_type") or "Orbital"),
            a_thiele_mas=float(row["a_thiele_innes"]),
            b_thiele_mas=float(row["b_thiele_innes"]),
            f_thiele_mas=float(row["f_thiele_innes"]),
            g_thiele_mas=float(row["g_thiele_innes"]),
            c_thiele_au=float(row["c_thiele_innes"]) if row.get("c_thiele_innes") is not None else None,
            h_thiele_au=float(row["h_thiele_innes"]) if row.get("h_thiele_innes") is not None else None,
            period_days=period,
            eccentricity=ecc,
            t_periastron_tcb_days=float(row["t_periastron"]),
            param_errors=errs,
            covariance_7x7=cov_7x7,
            significance=float(row["significance"]) if row.get("significance") is not None else None,
            goodness_of_fit=float(row["gof"]) if row.get("gof") is not None else None,
        )
    except Exception:  # pylint: disable=broad-except
        return None


def fetch_mode_a_orbits(
    gaia_client: gaia_dr4.GaiaDR4Client,
    max_orbits: int = 50,
    min_period_days: float = 40.0,
    max_period_days: float = 2500.0,
    min_significance: float = 5.0,
) -> tuple[list[ap.GaiaAstrometricOrbit], list[str]]:
    """Schema-aware live query across `gaia_exoplanet_candidates` and `nss_two_body_orbit`."""
    warnings: list[str] = []
    avail_tables = set(gaia_client.list_dr4_tables())

    orb_tbl = "gaiadr4.nss_two_body_orbit"
    cand_tbl = "gaiadr4.gaia_exoplanet_candidates"
    orb_schema = gaia_client.introspect_table_schema(orb_tbl)

    want_cols = [
        "source_id",
        "ra",
        "dec",
        "solution_type",
        "a_thiele_innes",
        "a_thiele_innes_error",
        "b_thiele_innes",
        "b_thiele_innes_error",
        "f_thiele_innes",
        "f_thiele_innes_error",
        "g_thiele_innes",
        "g_thiele_innes_error",
        "period",
        "period_error",
        "eccentricity",
        "eccentricity_error",
        "t_periastron",
        "t_periastron_error",
        "significance",
        "gof",
        "correlations",
    ]
    sel_cols = [f"o.{c}" for c in want_cols if orb_schema.has_column(c)]
    col_sql = ", ".join(sel_cols)

    rows: list[dict[str, Any]] = []
    if cand_tbl in avail_tables or "gaia_exoplanet_candidates" in avail_tables:
        try:
            _ = gaia_client.introspect_table_schema(cand_tbl)
            edge_on_pred = (
                "AND ABS(o.a_thiele_innes * o.g_thiele_innes - o.b_thiele_innes * o.f_thiele_innes) "
                "< 0.20 * (o.a_thiele_innes * o.a_thiele_innes + o.b_thiele_innes * o.b_thiele_innes "
                "+ o.f_thiele_innes * o.f_thiele_innes + o.g_thiele_innes * o.g_thiele_innes) "
            )
            join_sql = (
                f"SELECT TOP {int(max_orbits)} {col_sql} "
                f"FROM {cand_tbl} AS c "
                f"JOIN {orb_tbl} AS o ON c.source_id = o.source_id "
                f"WHERE o.a_thiele_innes IS NOT NULL "
                f"AND o.period BETWEEN {float(min_period_days)} AND {float(max_period_days)} "
                f"AND o.eccentricity < 0.95 "
                f"AND o.significance >= {float(min_significance)} "
                f"{edge_on_pred}"
                f"ORDER BY o.significance DESC"
            )
            rows.extend(gaia_client.query_adql(join_sql))
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Join query on {cand_tbl} failed: {exc}")

    if len(rows) < max_orbits:
        rem = int(max_orbits) - len(rows)
        try:
            orb_sql = (
                f"SELECT TOP {rem} {col_sql} "
                f"FROM {orb_tbl} AS o "
                f"WHERE o.a_thiele_innes IS NOT NULL "
                f"AND o.period BETWEEN {float(min_period_days)} AND {float(max_period_days)} "
                f"AND o.eccentricity < 0.95 "
                f"AND o.significance >= {float(min_significance)} "
                f"ORDER BY o.significance DESC"
            )
            rows.extend(gaia_client.query_adql(orb_sql))
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Orbit query on {orb_tbl} failed: {exc}")

    orbits: list[ap.GaiaAstrometricOrbit] = []
    seen_ids: set[int] = set()
    for r in rows:
        sid = int(r["source_id"]) if r.get("source_id") is not None else -1
        if sid in seen_ids:
            continue
        orb = row_to_gaia_orbit(r)
        if orb is not None:
            seen_ids.add(sid)
            orbits.append(orb)
    return orbits[:max_orbits], warnings


def run_pilot_a_sweep(
    output_dir: str | Path,
    cfg: config.PipelineConfig | None = None,
    orbits: Sequence[ap.GaiaAstrometricOrbit] | None = None,
    max_targets: int = 15,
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
) -> PilotAReport:
    """Execute Mode A (Gaia DR4 Astrometric x TESS Targeted Conjunction Sweep)."""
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
        g_cli = gaia_client or (gaia_dr4.GaiaDR4Client(cache=cache, timeout_sec=12.0) if not offline else None)
        own_a = archive_client is None and not offline
        a_cli = archive_client or (ArchiveClient(timeout_sec=15.0) if not offline else None)
        t_cli = tess.TessClient(cache=cache) if lc_fetcher is None else None

        try:
            if orbits is not None:
                orbit_list = list(orbits)[:max_targets]
            elif offline:
                orbit_list = []
                warnings.append("Pilot A offline mode with no supplied orbits.")
            else:
                assert g_cli is not None
                orbit_list, q_warns = fetch_mode_a_orbits(g_cli, max_orbits=max(max_targets * 3, 60))
                warnings.extend(q_warns)

            predictions: list[ap.ModeAPrediction] = []
            for orb in orbit_list:
                pred = ap.predict_transit_windows(orb, n_samples=n_mc_samples)
                if pred.transit_prob_posterior >= cfg.matched_filter.min_transit_prob_mode_a:
                    predictions.append(pred)
            predictions.sort(key=lambda p: p.priority_score, reverse=True)

            n_resolved_tic = checkpoint.counters.get("n_resolved_tic", 0) if resume else 0
            n_lcs_scanned = checkpoint.counters.get("n_lcs_scanned", 0) if resume else 0
            hits: list[ModeACandidateResult] = (
                [ModeACandidateResult.model_validate(h) for h in checkpoint.hits]
                if resume
                else []
            )
            triage_entries: list[tuple[DossierData, str]] = []

            n_prefiltered = 0
            eff_workers = max(1, int(max_workers))

            def _process_one_prediction(pred: ap.ModeAPrediction) -> dict[str, Any]:
                local_warnings: list[str] = []
                local_lcs_scanned = 0
                prefiltered_items: list[dict[str, Any]] = []
                vetted_items: list[dict[str, Any]] = []

                if not pred.windows:
                    return {
                        "pred": pred,
                        "mark_done": True,
                        "resolved_tic": False,
                        "n_lcs_scanned": 0,
                        "warnings": local_warnings,
                        "prefiltered_items": prefiltered_items,
                        "vetted_items": vetted_items,
                    }

                vis_failed = False
                try:
                    vis = (
                        sector_predictor(pred.ra_deg, pred.dec_deg)
                        if sector_predictor is not None
                        else tess.predict_tess_sectors(pred.ra_deg, pred.dec_deg)
                    )
                except Exception as exc:  # pylint: disable=broad-except
                    local_warnings.append(f"Sector predict failed for source {pred.source_id}: {exc}")
                    vis = []
                    vis_failed = True

                vis_by_sec = {v.sector: v for v in vis}
                vis_sectors = match_sectors_to_windows(vis, pred.windows, max_sectors=6) if vis else None
                if vis is not None and len(vis) > 0 and not vis_sectors:
                    return {
                        "pred": pred,
                        "mark_done": True,
                        "resolved_tic": False,
                        "n_lcs_scanned": 0,
                        "warnings": local_warnings,
                        "prefiltered_items": prefiltered_items,
                        "vetted_items": vetted_items,
                    }

                tic_id = pred.tic_id
                tic_failed = False
                if tic_id is None:
                    try:
                        if tic_resolver is not None:
                            tic_id = tic_resolver(pred.source_id, pred.ra_deg, pred.dec_deg)
                        elif not offline:
                            tic_id = gaia_dr4.resolve_tic_id(
                                pred.source_id, pred.ra_deg, pred.dec_deg
                            )
                    except Exception as exc:  # pylint: disable=broad-except
                        local_warnings.append(f"TIC resolve failed for {pred.source_id}: {exc}")
                        tic_id = None
                        tic_failed = True
                if tic_id is None:
                    return {
                        "pred": pred,
                        "mark_done": (not tic_failed and not vis_failed),
                        "resolved_tic": False,
                        "n_lcs_scanned": 0,
                        "warnings": local_warnings,
                        "prefiltered_items": prefiltered_items,
                        "vetted_items": vetted_items,
                    }

                # Fetch TESS light curves (SPOC > TESS-SPOC > QLP > TGLC)
                lc_fetch_failed = False
                try:
                    if lc_fetcher is not None:
                        lcs = lc_fetcher(tic_id, vis_sectors)
                    elif not offline and t_cli is not None and vis_sectors:
                        lcs = t_cli.fetch_lightcurves(
                            tic_id=tic_id,
                            authors=("SPOC", "TESS-SPOC", "QLP", "TGLC"),
                            sectors=vis_sectors,
                        )
                    else:
                        lcs = []
                except Exception as exc:  # pylint: disable=broad-except
                    local_warnings.append(f"TESS fetch failed for TIC {tic_id}: {exc}")
                    lcs = []
                    lc_fetch_failed = True

                if lc_fetch_failed:
                    return {
                        "pred": pred,
                        "mark_done": False,
                        "resolved_tic": True,
                        "n_lcs_scanned": 0,
                        "warnings": local_warnings,
                        "prefiltered_items": prefiltered_items,
                        "vetted_items": vetted_items,
                    }
                if not lcs:
                    return {
                        "pred": pred,
                        "mark_done": True,
                        "resolved_tic": True,
                        "n_lcs_scanned": 0,
                        "warnings": local_warnings,
                        "prefiltered_items": prefiltered_items,
                        "vetted_items": vetted_items,
                    }

                best_by_sec: dict[int, tess.TessLightCurveData] = {}
                auth_rank = {"SPOC": 0, "TESS-SPOC": 1, "QLP": 2, "TGLC": 3}
                for lc_item in lcs:
                    prev = best_by_sec.get(lc_item.sector)
                    if prev is None or auth_rank.get(lc_item.author.upper(), 9) < auth_rank.get(prev.author.upper(), 9):
                        best_by_sec[lc_item.sector] = lc_item

                seen_hit_keys: set[tuple[int, int, float]] = set()
                target_hits_vetted = 0
                star_cache: dict[int, dict[str, Any]] = {}

                for lc in best_by_sec.values():
                    if target_hits_vetted >= 2:
                        break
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
                    raw_sap_bkg = np.asarray(lc.sap_bkg, dtype=float) if len(lc.sap_bkg) == len(raw_t) else None
                    raw_pos1 = np.asarray(lc.pos_corr1, dtype=float) if len(lc.pos_corr1) == len(raw_t) else None
                    raw_pos2 = np.asarray(lc.pos_corr2, dtype=float) if len(lc.pos_corr2) == len(raw_t) else None
                    sap_bkg_g = raw_sap_bkg[g_ord] if raw_sap_bkg is not None else None
                    pos1_g = raw_pos1[g_ord] if raw_pos1 is not None else None
                    pos2_g = raw_pos2[g_ord] if raw_pos2 is not None else None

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

                        cands = matched_filter.scan_single_transits(
                            time_btjd=det.time_btjd,
                            detrended_flux=det.detrended_flux,
                            cfg=cfg.matched_filter,
                            tic_id=tic_id,
                            sector=lc.sector,
                            min_snr=cfg.matched_filter.min_snr_targeted,
                            search_window_btjd=(w_lo, w_hi),
                        )
                        for hit in cands:
                            if target_hits_vetted >= 2:
                                break
                            hkey = (tic_id, lc.sector, round(hit.t0_btjd, 1))
                            if hkey in seen_hit_keys:
                                continue
                            seen_hit_keys.add(hkey)
                            target_hits_vetted += 1
                            trials, p_raw, p_corr = compute_mode_a_look_elsewhere(
                                hit.snr_red,
                                window_width_days=2.0 * half_w,
                                cfg=cfg.matched_filter,
                            )
                            cand_id = f"modea_tic{tic_id}_s{lc.sector}_t{hit.t0_btjd:.2f}"
                            med_f = float(np.nanmedian(f_good))
                            fe_norm = (fe_good / med_f) if med_f > 0 else fe_good

                            if fast_prefilter:
                                pre_checks, pre_status = run_fast_prefilter_checks(
                                    tic_id=tic_id,
                                    t0_btjd=hit.t0_btjd,
                                    duration_hours=hit.duration_hours,
                                    depth_ppm=hit.depth_ppm,
                                    sector=lc.sector,
                                    time_btjd=det.time_btjd,
                                    flux=det.detrended_flux,
                                    flux_err=fe_norm,
                                    quality=q_good,
                                    raw_flux=f_good,
                                    raw_time_btjd=raw_t,
                                    raw_quality=raw_q,
                                    reported_snr_red=hit.snr_red,
                                    extra_sectors=other_secs,
                                    sap_bkg=raw_sap_bkg,
                                    pos_corr1=raw_pos1,
                                    pos_corr2=raw_pos2,
                                    camera=cam_id,
                                    ccd=ccd_id,
                                    host_radius_rsun=None,
                                    cfg=cfg,
                                )
                                if pre_status == "FAIL":
                                    prefiltered_items.append(
                                        {
                                            "cand_id": cand_id,
                                            "tic_id": tic_id,
                                            "sector": lc.sector,
                                            "hit": hit,
                                            "pre_checks": pre_checks,
                                            "win": win,
                                            "half_w": half_w,
                                            "trials": trials,
                                            "p_raw": p_raw,
                                            "p_corr": p_corr,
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
                                sector=lc.sector,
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
                                sector=lc.sector,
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
                                flux_err=fe_norm,
                                quality=q_good,
                                raw_flux=f_good,
                                raw_time_btjd=raw_t,
                                raw_quality=raw_q,
                                reported_snr_red=hit.snr_red,
                                extra_sectors=other_secs,
                                sap_bkg=sap_bkg_g,
                                pos_corr1=pos1_g,
                                pos_corr2=pos2_g,
                                tpf_cube=telemetry.tpf_cube,
                                tpf_time_btjd=telemetry.tpf_time_btjd,
                                tpf_quality=telemetry.tpf_quality,
                                target_col=telemetry.target_col,
                                target_row=telemetry.target_row,
                                camera=cam_id,
                                ccd=ccd_id,
                                gaia_neighbors=telemetry.gaia_neighbors,
                                queried_cone_arcsec=telemetry.queried_cone_arcsec,
                                epoch_rv=telemetry.epoch_rv,
                                epoch_astro=telemetry.epoch_astro,
                                epoch_phot=telemetry.epoch_phot,
                                archive_client=a_cli,
                                vizier_rows_by_catalog={} if offline else None,
                                has_high_res_imaging=telemetry.has_high_res_imaging,
                                cfg=cfg,
                            )
                            vetted_items.append(
                                {
                                    "cand_id": cand_id,
                                    "tic_id": tic_id,
                                    "sector": lc.sector,
                                    "hit": hit,
                                    "telemetry": telemetry,
                                    "vet_results": vet_results,
                                    "post": post,
                                    "det": det,
                                    "f_good": f_good,
                                    "fe_norm": fe_norm,
                                    "q_good": q_good,
                                    "win": win,
                                    "half_w": half_w,
                                    "trials": trials,
                                    "p_raw": p_raw,
                                    "p_corr": p_corr,
                                }
                            )

                return {
                    "pred": pred,
                    "mark_done": True,
                    "resolved_tic": True,
                    "n_lcs_scanned": local_lcs_scanned,
                    "warnings": local_warnings,
                    "prefiltered_items": prefiltered_items,
                    "vetted_items": vetted_items,
                }

            def _commit_prediction_result(res: dict[str, Any], idx_done: int) -> None:
                nonlocal n_resolved_tic, n_lcs_scanned, n_prefiltered
                pred = res["pred"]
                if orbits is None and res["resolved_tic"] and n_resolved_tic >= max_targets:
                    return
                warnings.extend(res["warnings"])
                if res["resolved_tic"]:
                    n_resolved_tic += 1
                n_lcs_scanned += int(res["n_lcs_scanned"])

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
                        discovery_mode="mode_a_gaia",
                        config_hash=cfg.config_hash(),
                        snr=hit.snr_red,
                    )
                    fast_hit = ModeACandidateResult(
                        candidate_id=item["cand_id"],
                        source_id=pred.source_id,
                        tic_id=item["tic_id"],
                        sector=item["sector"],
                        transit_prob_posterior=pred.transit_prob_posterior,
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
                        discovery_mode="mode_a_gaia",
                        config_hash=cfg.config_hash(),
                        snr=hit.snr_red,
                    )
                    chrom, host_sum, chrom_sum, arch_sum = build_chromaticity_and_packet_summaries(
                        depth_ppm=hit.depth_ppm,
                        host_teff_k=telemetry.host_teff_k,
                        checks=vet_results,
                        telemetry=telemetry,
                    )
                    pkt = build_skeptic_packet(
                        candidate_id=cand_id,
                        tic_id_for_blinding=tic_id,
                        discovery_mode="mode_a_gaia",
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
                        discovery_mode="mode_a_gaia",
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
                        predicted_followup_windows=[(hit.t0_btjd + post.p16_days, hit.t0_btjd + post.p84_days)],
                        chromaticity=chrom,
                        archival_summary=arch_sum,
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
                        transit_prob_posterior=pred.transit_prob_posterior,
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
                    checkpoint.flush()
                if idx_done % 5 == 0 and not offline:
                    print(
                        f"[Mode A {idx_done}/{len(predictions)}] resolved={n_resolved_tic} "
                        f"lcs={n_lcs_scanned} hits={len(hits)} prefiltered={n_prefiltered} "
                        f"non_fail_survivors={len(checkpoint.survivor_packets)}",
                        flush=True,
                    )

            todo_preds = [
                p for p in predictions if not (resume and checkpoint.is_done(str(p.source_id)))
            ]
            if eff_workers <= 1 or len(todo_preds) <= 1:
                for idx_p, pred in enumerate(todo_preds, 1):
                    if n_resolved_tic >= max_targets and orbits is None:
                        break
                    res = _process_one_prediction(pred)
                    _commit_prediction_result(res, idx_p)
            else:
                pred_iter = iter(todo_preds)
                pending: set[futures.Future[dict[str, Any]]] = set()
                completed_count = 0
                with futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    while True:
                        remaining_slots = (
                            eff_workers
                            if orbits is not None
                            else max(0, min(eff_workers, max_targets - n_resolved_tic))
                        )
                        while len(pending) < remaining_slots:
                            nxt = next(pred_iter, None)
                            if nxt is None:
                                break
                            pending.add(pool.submit(_process_one_prediction, nxt))
                        if not pending:
                            break
                        done_set, pending = futures.wait(
                            pending, return_when=futures.FIRST_COMPLETED
                        )
                        for fut in done_set:
                            completed_count += 1
                            try:
                                res = fut.result()
                            except Exception as exc:  # pylint: disable=broad-except
                                warnings.append(f"Mode A worker exception: {exc}")
                                continue
                            _commit_prediction_result(res, completed_count)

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
        n_orbits_passing_prob=len(predictions),
        n_resolved_tic=n_resolved_tic,
        n_lightcurves_scanned=n_lcs_scanned,
        n_dip_hits=len(hits),
        n_survivors=sum(1 for h in hits if h.skeptic_disposition != "REJECT"),
        warnings=warnings,
        hits=hits,
    )
    (out_dir / "pilot_a_summary.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md = [
        "# Pilot A (Mode A: Gaia DR4 Astrometry x TESS) Summary",
        "",
        f"- **Live Gaia DR4 Query:** `{report.is_live_gaia_query}`",
        f"- **Orbits Queried:** {report.n_orbits_queried} (`P_tr >= {cfg.matched_filter.min_transit_prob_mode_a}`: {report.n_orbits_passing_prob})",
        f"- **Resolved TICs:** {report.n_resolved_tic} | **TESS Light Curves Scanned:** {report.n_lightcurves_scanned}",
        f"- **Dip Hits:** {report.n_dip_hits} | **Non-Rejected Survivors:** {report.n_survivors}",
        "",
    ]
    if hits:
        md.extend(
            [
                "| Candidate | TIC | Sector | T0 (BTJD) | SNR_red | Trials | Corr p-val | Vet Status | Skeptic |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for h in hits:
            md.append(
                f"| `{h.candidate_id}` | {h.tic_id} | {h.sector} | {h.t0_btjd:.3f} | {h.snr_red:.2f} | "
                f"{h.look_elsewhere_trials} | {h.corrected_p_value:.3e} | {h.aggregate_vetting_status} | {h.skeptic_disposition} |"
            )
    if warnings:
        md.extend(["", "## Warnings", ""] + [f"- {w}" for w in warnings[:20]])
    (out_dir / "pilot_a_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
