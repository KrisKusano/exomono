"""Pilot C: Gaia DR4 Astrometric Acceleration & HGCA Multi-Sector TESS Sweep (Phase 5)."""

from __future__ import annotations

from concurrent import futures
import datetime
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import numpy as np
from pydantic import BaseModel, Field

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


class PilotCHitResult(BaseModel):
    """Candidate hit from a Gaia DR4 / HGCA accelerating host star."""

    candidate_id: str
    source_id: int
    tic_id: int
    sector: int
    accel_significance: float
    hgca_chi2: float | None = None
    priority_score: float
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr_red: float
    aggregate_vetting_status: str
    skeptic_disposition: str
    dossier_html_path: str | None = None


class PilotCReport(BaseModel):
    """Campaign summary for Pilot C."""

    created_utc: str
    discovered_accel_tables: list[str] = Field(default_factory=list)
    n_accel_candidates_ranked: int
    n_resolved_tic: int
    n_lightcurves_scanned: int
    n_dip_hits: int
    n_survivors: int
    warnings: list[str] = Field(default_factory=list)
    ranked_top_candidates: list[ap.AccelerationCandidate] = Field(default_factory=list)
    hits: list[PilotCHitResult] = Field(default_factory=list)


def discover_gaia_acceleration_tables(
    gaia_client: gaia_dr4.GaiaDR4Client,
) -> list[str]:
    """Dynamically discover `gaiadr4.nss_acceleration*` tables via TAP schema."""
    tables = gaia_client.list_dr4_tables()
    accel_tables = [
        t if t.startswith("gaiadr4.") else f"gaiadr4.{t}"
        for t in tables
        if "nss_acceleration" in t
    ]
    return sorted(accel_tables)


def fetch_hgca_accelerators(
    archive_client: ArchiveClient | None = None,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_arcsec: float = 1800.0,
    min_chi2: float = 11.8,
    max_rows: int = 20,
) -> list[ap.AccelerationCandidate]:
    """Query VizieR HGCA (`J/ApJS/254/42`) for proper-motion anomaly stars."""
    rows: list[dict[str, Any]] = []
    if ra_deg is not None and dec_deg is not None and archive_client is not None:
        rows = archive_client.query_vizier_cone(
            "J/ApJS/254/42",
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            radius_arcsec=radius_arcsec,
        )
    else:
        resp = httpx.get(
            "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
            params={
                "-source": "J/ApJS/254/42",
                "-out.max": str(int(max_rows * 2)),
                "-sort": "-chi2",
                "-out": "Gaia,RA_ICRS,DE_ICRS,chi2",
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        data_lines = [
            l for l in resp.text.splitlines() if l.strip() and not l.startswith("#")
        ]
        if len(data_lines) >= 3:
            headers = [h.strip() for h in data_lines[0].split("\t")]
            for row_line in data_lines[2:]:
                if row_line.startswith("---"):
                    continue
                vals = [v.strip() for v in row_line.split("\t")]
                if len(vals) == len(headers):
                    rows.append(dict(zip(headers, vals)))

    cands: list[ap.AccelerationCandidate] = []
    for r in rows:
        try:
            sid_raw = r.get("Gaia") or r.get("source_id")
            ra_v = float(r.get("RA_ICRS") or r.get("RAJ2000") or r.get("ra"))
            dec_v = float(r.get("DE_ICRS") or r.get("DEJ2000") or r.get("dec"))
            chi2_v = float(r.get("chi2") or r.get("chisq") or 0.0)
            if not sid_raw or chi2_v < min_chi2:
                continue
            cands.append(
                ap.AccelerationCandidate(
                    source_id=int(sid_raw),
                    ra_deg=ra_v,
                    dec_deg=dec_v,
                    accel_significance=float(np.sqrt(max(chi2_v, 0.0))),
                    hgca_chi2=chi2_v,
                )
            )
        except (TypeError, ValueError):
            continue
    return cands[:max_rows]


def fetch_mode_c_accelerators(
    gaia_client: gaia_dr4.GaiaDR4Client,
    archive_client: ArchiveClient | None = None,
    max_candidates: int = 20,
    min_significance: float = 5.0,
) -> tuple[list[ap.AccelerationCandidate], list[str], list[str]]:
    """Query Gaia DR4 `nss_acceleration*` + VizieR HGCA (`J/ApJS/254/42`)."""
    warnings: list[str] = []
    discovered = discover_gaia_acceleration_tables(gaia_client)
    raw_cands: list[ap.AccelerationCandidate] = []

    if discovered:
        tbl = discovered[0]
        try:
            schema = gaia_client.introspect_table_schema(tbl)
            cols = [
                c
                for c in ("source_id", "ra", "dec", "significance", "gof", "ruwe")
                if schema.has_column(c)
            ]
            where_clause = (
                f" WHERE significance >= {float(min_significance)}"
                if schema.has_column("significance")
                else ""
            )
            order_clause = (
                " ORDER BY significance DESC"
                if schema.has_column("significance")
                else ""
            )
            sql = f"SELECT TOP {int(max_candidates)} {', '.join(cols)} FROM {tbl}{where_clause}{order_clause}"
            for r in gaia_client.query_adql(sql):
                if r.get("source_id") is None or r.get("ra") is None or r.get("dec") is None:
                    continue
                raw_cands.append(
                    ap.AccelerationCandidate(
                        source_id=int(r["source_id"]),
                        ra_deg=float(r["ra"]),
                        dec_deg=float(r["dec"]),
                        accel_significance=float(r.get("significance") or 0.0),
                    )
                )
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Gaia acceleration query failed on {tbl}: {exc}")

    try:
        hgca = fetch_hgca_accelerators(archive_client=archive_client, max_rows=max(5, max_candidates // 2))
        seen = {c.source_id for c in raw_cands}
        for hc in hgca:
            if hc.source_id not in seen:
                raw_cands.append(hc)
                seen.add(hc.source_id)
    except Exception as exc:  # pylint: disable=broad-except
        warnings.append(f"HGCA query failed: {exc}")

    return raw_cands, discovered, warnings


def run_pilot_c_sweep(
    output_dir: str | Path,
    cfg: config.PipelineConfig | None = None,
    candidates: Sequence[ap.AccelerationCandidate] | None = None,
    max_targets: int = 15,
    gaia_client: gaia_dr4.GaiaDR4Client | None = None,
    archive_client: ArchiveClient | None = None,
    tic_resolver: Callable[[int, float, float], int | None] | None = None,
    sector_predictor: Callable[[float, float], list[tess.TessSectorVisibility]] | None = None,
    lc_fetcher: Callable[[int, Sequence[int] | None], list[tess.TessLightCurveData]] | None = None,
    offline: bool = False,
    resume: bool = False,
    fast_prefilter: bool = True,
    max_workers: int = 1,
) -> PilotCReport:
    """Execute Mode C (Gaia DR4 Acceleration / HGCA) multi-sector TESS sweep."""
    cfg = cfg or config.PipelineConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dossier_dir = out_dir / "pilot_c_dossiers"
    checkpoint = CampaignCheckpoint(
        out_dir / "pilot_c_checkpoint.json",
        out_dir / "pilot_c_survivor_packets.json",
    )
    if resume:
        checkpoint.load()
    warnings: list[str] = []
    discovered: list[str] = []

    with db.ExoMonoDB(cfg.db_path) as store:
        cache = cache_manager.TieredCacheManager(
            cache_dir=cfg.cache_dir,
            db=store,
            max_bytes=int(cfg.cache_max_gb * 1024**3),
        )
        own_g = gaia_client is None and not offline
        g_cli = gaia_client or (gaia_dr4.GaiaDR4Client(cache=cache, timeout_sec=12.0) if not offline else None)
        own_a = archive_client is None and not offline
        a_cli = archive_client or (ArchiveClient(timeout_sec=15.0) if own_a else None)
        t_cli = tess.TessClient(cache=cache) if lc_fetcher is None else None

        try:
            if candidates is not None:
                raw_cands = list(candidates)[:max_targets]
            elif offline:
                raw_cands = []
                warnings.append("Pilot C offline mode with no supplied acceleration candidates.")
            else:
                assert g_cli is not None
                raw_cands, discovered, c_warns = fetch_mode_c_accelerators(
                    g_cli,
                    archive_client=a_cli,
                    max_candidates=max_targets,
                )
                warnings.extend(c_warns)

            pred_fn = sector_predictor or tess.predict_tess_sectors
            eff_workers = max(1, int(max_workers))
            enriched_cands: list[ap.AccelerationCandidate] = []
            vis_by_source: dict[int, list[tess.TessSectorVisibility]] = {}

            def _enrich_one(
                cand: ap.AccelerationCandidate,
            ) -> tuple[ap.AccelerationCandidate, list[tess.TessSectorVisibility], list[str]]:
                if resume and checkpoint.is_done(str(cand.source_id)):
                    return cand, [], []
                local_w: list[str] = []
                tic_id = cand.tic_id
                if tic_id is None:
                    try:
                        if tic_resolver is not None:
                            tic_id = tic_resolver(cand.source_id, cand.ra_deg, cand.dec_deg)
                        elif not offline:
                            tic_id = gaia_dr4.resolve_tic_id(
                                cand.source_id, cand.ra_deg, cand.dec_deg
                            )
                    except Exception as exc:  # pylint: disable=broad-except
                        local_w.append(f"TIC resolve failed for {cand.source_id}: {exc}")
                        tic_id = None
                try:
                    vis = pred_fn(cand.ra_deg, cand.dec_deg)
                except Exception:  # pylint: disable=broad-except
                    vis = []
                n_sec = max(cand.n_tess_sectors, len({v.sector for v in vis}))
                return cand.model_copy(update={"tic_id": tic_id, "n_tess_sectors": n_sec}), vis, local_w

            if eff_workers > 1 and len(raw_cands) > 1:
                with futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    enriched_results = list(pool.map(_enrich_one, raw_cands))
            else:
                enriched_results = [_enrich_one(c) for c in raw_cands]

            for e_cand, vis, e_warns in enriched_results:
                warnings.extend(e_warns)
                if vis:
                    vis_by_source[e_cand.source_id] = vis
                enriched_cands.append(e_cand)

            ranked = ap.rank_acceleration_candidates(enriched_cands)[:max_targets]
            n_resolved_tic = sum(1 for c in ranked if c.tic_id is not None)

            n_lcs_scanned = checkpoint.counters.get("n_lcs_scanned", 0) if resume else 0
            hits: list[PilotCHitResult] = (
                [PilotCHitResult.model_validate(h) for h in checkpoint.hits]
                if resume
                else []
            )
            triage_entries: list[tuple[DossierData, str]] = []

            n_prefiltered = 0

            def _process_one_candidate(cand: ap.AccelerationCandidate) -> dict[str, Any]:
                local_warnings: list[str] = []
                local_lcs_scanned = 0
                prefiltered_items: list[dict[str, Any]] = []
                vetted_items: list[dict[str, Any]] = []

                if cand.tic_id is None:
                    return {
                        "cand": cand,
                        "mark_done": False,
                        "n_lcs_scanned": 0,
                        "warnings": local_warnings,
                        "prefiltered_items": prefiltered_items,
                        "vetted_items": vetted_items,
                    }
                vis_c = vis_by_source.get(cand.source_id, [])
                vis_by_sec = {v.sector: v for v in vis_c}
                all_secs = sorted({v.sector for v in vis_c})
                y12 = [s for s in all_secs if s <= 26]
                later = [s for s in all_secs if s > 26]
                vis_secs = (y12 + later)[:6]
                lc_fetch_failed = False
                try:
                    if lc_fetcher is not None:
                        lcs = lc_fetcher(cand.tic_id, vis_secs or None)
                    elif not offline and t_cli is not None and vis_secs:
                        lcs = t_cli.fetch_lightcurves(
                            tic_id=cand.tic_id,
                            authors=("SPOC", "TESS-SPOC", "QLP", "TGLC"),
                            sectors=vis_secs,
                        )
                    else:
                        lcs = []
                except Exception as exc:  # pylint: disable=broad-except
                    local_warnings.append(f"TESS fetch failed for TIC {cand.tic_id}: {exc}")
                    lcs = []
                    lc_fetch_failed = True

                if lc_fetch_failed:
                    return {
                        "cand": cand,
                        "mark_done": False,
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
                    if int(np.sum(good)) < 25:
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
                    cands_found = matched_filter.scan_single_transits(
                        det.time_btjd,
                        det.detrended_flux,
                        cfg=cfg.matched_filter,
                        tic_id=cand.tic_id,
                        sector=lc.sector,
                        min_snr=cfg.matched_filter.min_snr_blind,
                    )
                    vis_sec = vis_by_sec.get(lc.sector)
                    cam_id = vis_sec.camera if vis_sec is not None else 1
                    ccd_id = vis_sec.ccd if vis_sec is not None else 1

                    for hit in cands_found[:2]:
                        if target_hits_vetted >= 2:
                            break
                        target_hits_vetted += 1
                        cid = f"modec_tic{cand.tic_id}_s{lc.sector}_t{hit.t0_btjd:.2f}"
                        med_f = float(np.nanmedian(f_good))
                        fe_norm = (fe_good / med_f) if med_f > 0 else fe_good

                        if fast_prefilter:
                            pre_checks, pre_status = run_fast_prefilter_checks(
                                tic_id=cand.tic_id,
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
                                        "cid": cid,
                                        "sector": lc.sector,
                                        "hit": hit,
                                        "pre_checks": pre_checks,
                                    }
                                )
                                continue

                        telemetry = gather_candidate_telemetry(
                            tic_id=cand.tic_id,
                            ra_deg=cand.ra_deg,
                            dec_deg=cand.dec_deg,
                            t0_btjd=hit.t0_btjd,
                            duration_hours=hit.duration_hours,
                            depth_ppm=hit.depth_ppm,
                            sector=lc.sector,
                            gaia_source_id=cand.source_id,
                            tmag=cand.tmag or 10.0,
                            gaia_client=g_cli,
                            tess_client=t_cli,
                            cfg=cfg,
                            offline=offline,
                            star_cache=star_cache,
                        )
                        local_warnings.extend(telemetry.warnings)
                        vet_results, post = run_vetting_gauntlet_for_candidate(
                            tic_id=cand.tic_id,
                            t0_btjd=hit.t0_btjd,
                            duration_hours=hit.duration_hours,
                            depth_ppm=hit.depth_ppm,
                            sector=lc.sector,
                            ra_deg=cand.ra_deg,
                            dec_deg=cand.dec_deg,
                            tmag=telemetry.tmag,
                            host_radius_rsun=telemetry.host_radius_rsun,
                            host_radius_err_rsun=telemetry.host_radius_err_rsun,
                            host_mass_msun=telemetry.host_mass_msun,
                            host_logg=telemetry.host_logg,
                            host_teff_k=telemetry.host_teff_k,
                            rho_star_cgs=telemetry.rho_star_cgs,
                            parallax_mas=telemetry.parallax_mas,
                            ruwe=telemetry.ruwe,
                            hgca_chi2=cand.hgca_chi2,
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
                                "cid": cid,
                                "sector": lc.sector,
                                "hit": hit,
                                "telemetry": telemetry,
                                "vet_results": vet_results,
                                "post": post,
                                "det": det,
                                "f_good": f_good,
                                "fe_norm": fe_norm,
                                "q_good": q_good,
                            }
                        )

                return {
                    "cand": cand,
                    "mark_done": True,
                    "n_lcs_scanned": local_lcs_scanned,
                    "warnings": local_warnings,
                    "prefiltered_items": prefiltered_items,
                    "vetted_items": vetted_items,
                }

            def _commit_candidate_result(res: dict[str, Any], idx_done: int) -> None:
                nonlocal n_lcs_scanned, n_prefiltered
                cand = res["cand"]
                warnings.extend(res["warnings"])
                n_lcs_scanned += int(res["n_lcs_scanned"])

                for item in res["prefiltered_items"]:
                    n_prefiltered += 1
                    hit = item["hit"]
                    cid = item["cid"]
                    sec = item["sector"]
                    persist_vetting_results_for_candidate(
                        store=store,
                        candidate_id=cid,
                        tic_id=cand.tic_id,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        sector=sec,
                        results=item["pre_checks"],
                        ra_deg=cand.ra_deg,
                        dec_deg=cand.dec_deg,
                        gaia_source_id=cand.source_id,
                        run_id="pilot_c",
                        discovery_mode="mode_c_accel",
                        config_hash=cfg.config_hash(),
                        snr=hit.snr_red,
                    )
                    fast_hit = PilotCHitResult(
                        candidate_id=cid,
                        source_id=cand.source_id,
                        tic_id=cand.tic_id,
                        sector=sec,
                        accel_significance=cand.accel_significance,
                        hgca_chi2=cand.hgca_chi2,
                        priority_score=cand.priority_score,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        snr_red=hit.snr_red,
                        aggregate_vetting_status="FAIL",
                        skeptic_disposition="REJECT",
                        dossier_html_path=None,
                    )
                    hits.append(fast_hit)
                    checkpoint.add_hit(fast_hit.model_dump(mode="json"))

                for item in res["vetted_items"]:
                    hit = item["hit"]
                    cid = item["cid"]
                    sec = item["sector"]
                    telemetry = item["telemetry"]
                    vet_results = item["vet_results"]
                    post = item["post"]
                    det = item["det"]

                    agg = persist_vetting_results_for_candidate(
                        store=store,
                        candidate_id=cid,
                        tic_id=cand.tic_id,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        sector=sec,
                        results=vet_results,
                        ra_deg=cand.ra_deg,
                        dec_deg=cand.dec_deg,
                        tmag=telemetry.tmag,
                        host_radius_rsun=telemetry.host_radius_rsun,
                        host_mass_msun=telemetry.host_mass_msun,
                        rho_star_cgs=telemetry.rho_star_cgs,
                        gaia_source_id=telemetry.gaia_source_id,
                        run_id="pilot_c",
                        discovery_mode="mode_c_accel",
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
                        candidate_id=cid,
                        tic_id_for_blinding=cand.tic_id,
                        discovery_mode="mode_c_accel",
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
                        tic_id=cand.tic_id,
                        sector=sec,
                        run_id="pilot_c",
                    )
                    if agg != "FAIL":
                        checkpoint.add_survivor_packet(pkt.model_dump(mode="json"))
                    dossier_obj = DossierData(
                        candidate_id=cid,
                        tic_id=cand.tic_id,
                        gaia_dr4_source_id=telemetry.gaia_source_id,
                        sector=sec,
                        discovery_mode="mode_c_accel",
                        ra_deg=cand.ra_deg,
                        dec_deg=cand.dec_deg,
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
                    full_hit = PilotCHitResult(
                        candidate_id=cid,
                        source_id=cand.source_id,
                        tic_id=cand.tic_id,
                        sector=sec,
                        accel_significance=cand.accel_significance,
                        hgca_chi2=cand.hgca_chi2,
                        priority_score=cand.priority_score,
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
                        snr_red=hit.snr_red,
                        aggregate_vetting_status=agg,
                        skeptic_disposition=verdict.disposition,
                        dossier_html_path=bun["html_path"],
                    )
                    hits.append(full_hit)
                    checkpoint.add_hit(full_hit.model_dump(mode="json"))

                if res["mark_done"]:
                    checkpoint.mark_done(str(cand.source_id))
                    checkpoint.counters["n_lcs_scanned"] = n_lcs_scanned
                    checkpoint.flush()
                if idx_done % 5 == 0 and not offline:
                    print(
                        f"[Mode C {idx_done}/{len(ranked)}] lcs={n_lcs_scanned} "
                        f"hits={len(hits)} prefiltered={n_prefiltered} "
                        f"non_fail_survivors={len(checkpoint.survivor_packets)}",
                        flush=True,
                    )

            todo_cands = [
                c for c in ranked if not (resume and checkpoint.is_done(str(c.source_id))) and c.tic_id is not None
            ]
            if eff_workers <= 1 or len(todo_cands) <= 1:
                for idx_c, cand in enumerate(todo_cands, 1):
                    res = _process_one_candidate(cand)
                    _commit_candidate_result(res, idx_c)
            else:
                cand_iter = iter(todo_cands)
                pending: set[futures.Future[dict[str, Any]]] = set()
                completed_count = 0
                with futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    while True:
                        while len(pending) < eff_workers:
                            nxt = next(cand_iter, None)
                            if nxt is None:
                                break
                            pending.add(pool.submit(_process_one_candidate, nxt))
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
                                warnings.append(f"Mode C worker exception: {exc}")
                                continue
                            _commit_candidate_result(res, completed_count)

                # Restore deterministic priority order across parallel completions.
                cand_rank = {c.source_id: i for i, c in enumerate(ranked)}
                hits.sort(key=lambda h: (cand_rank.get(h.source_id, 10**9), h.sector, h.t0_btjd))
                triage_entries.sort(
                    key=lambda item: (
                        cand_rank.get(item[0].gaia_dr4_source_id or -1, 10**9),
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

    report = PilotCReport(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        discovered_accel_tables=discovered,
        n_accel_candidates_ranked=len(ranked),
        n_resolved_tic=n_resolved_tic,
        n_lightcurves_scanned=n_lcs_scanned,
        n_dip_hits=len(hits),
        n_survivors=sum(1 for h in hits if h.skeptic_disposition != "REJECT"),
        warnings=warnings,
        ranked_top_candidates=ranked,
        hits=hits,
    )
    (out_dir / "pilot_c_summary.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md = [
        "# Pilot C (Mode C: Gaia DR4 Acceleration / HGCA) Summary",
        "",
        f"- **Discovered Gaia DR4 Acceleration Tables:** `{discovered}`",
        f"- **Ranked Accelerators:** {report.n_accel_candidates_ranked} | **Resolved TICs:** {report.n_resolved_tic} | **Light Curves Scanned:** {report.n_lightcurves_scanned}",
        f"- **Dip Hits:** {report.n_dip_hits} | **Non-Rejected Survivors:** {report.n_survivors}",
        "",
    ]
    if ranked:
        md.extend(
            [
                "| Source ID | TIC | Accel Sig | HGCA chi2 | TESS Sectors | Priority Score |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rc in ranked[:15]:
            md.append(
                f"| {rc.source_id} | {rc.tic_id or 'N/A'} | {rc.accel_significance:.2f} | "
                f"{f'{rc.hgca_chi2:.1f}' if rc.hgca_chi2 is not None else 'N/A'} | "
                f"{rc.n_tess_sectors} | {rc.priority_score:.3f} |"
            )
    (out_dir / "pilot_c_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
