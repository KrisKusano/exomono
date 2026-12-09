"""CLI & reusable library entrypoint: Run Phase 3a + 3b vetting gauntlet on a candidate."""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

from absl import app
from absl import flags
from absl import logging
import numpy as np

from exomono import config
from exomono.constants import R_JUP_M, R_SUN_M, RHO_SUN_CGS
from exomono.data.archives import ArchiveClient
from exomono.data.gaia_dr4 import (
    GaiaDR4Client,
    GaiaEpochAstrometry,
    GaiaEpochPhotometry,
    GaiaEpochRV,
    GaiaNeighbor,
    adaptive_blend_delta_mag,
)
from exomono.storage import cache_manager
from exomono.storage import db
from exomono.vet import fpp
from exomono.vet import gaia_vet
from exomono.vet import instrumental
from exomono.vet import novelty
from exomono.vet import physics
from exomono.vet import pixel_vet
from exomono.vet.schema import CheckResult, CheckStatus, aggregate_status

_TIC_ID = flags.DEFINE_integer("tic_id", None, "Target TIC ID.")
_T0_BTJD = flags.DEFINE_float("t0_btjd", None, "Candidate mid-transit time (BTJD).")
_DURATION_HOURS = flags.DEFINE_float("duration_hours", None, "Candidate transit duration (hours).")
_DEPTH_PPM = flags.DEFINE_float("depth_ppm", None, "Candidate observed transit depth (ppm).")
_SECTOR = flags.DEFINE_integer("sector", 0, "Primary TESS sector of the transit event.")
_CANDIDATE_ID = flags.DEFINE_string(
    "candidate_id",
    "",
    "Optional candidate_id in ExoMonoDB (defaults to tic<id>_s<sector>_t<t0>).",
)
_ALLOW_EVOLVED = flags.DEFINE_boolean(
    "allow_evolved",
    False,
    "Downgrade evolved host (log g < 3.5) from FAIL to WARN.",
)
_RA_DEG = flags.DEFINE_float("ra_deg", 0.0, "Target RA in degrees (ICRS).")
_DEC_DEG = flags.DEFINE_float("dec_deg", 0.0, "Target Dec in degrees (ICRS).")
_TMAG = flags.DEFINE_float("tmag", 10.0, "Target TESS magnitude.")
_HOST_RADIUS_RSUN = flags.DEFINE_float("host_radius_rsun", 1.0, "Host star radius (R_sun).")
_HOST_MASS_MSUN = flags.DEFINE_float("host_mass_msun", 1.0, "Host star mass (M_sun).")
_HOST_LOGG = flags.DEFINE_float("host_logg", 4.4, "Host star surface gravity log g (cgs).")
_RHO_STAR_CGS = flags.DEFINE_float(
    "rho_star_cgs", RHO_SUN_CGS, "Host star mean density (g/cm^3)."
)
_GAIA_SOURCE_ID = flags.DEFINE_integer(
    "gaia_source_id", None, "Optional Gaia DR4 source_id."
)
_OFFLINE = flags.DEFINE_boolean(
    "offline",
    False,
    "Skip live network queries (MAST/Gaia/SkyBoT/ExoFOP/VizieR); rely on cached/supplied inputs.",
)


def ensure_candidate_parent_rows(
    store: db.ExoMonoDB,
    candidate_id: str,
    tic_id: int,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    sector: int,
    ra_deg: float = 0.0,
    dec_deg: float = 0.0,
    tmag: float | None = None,
    host_radius_rsun: float | None = None,
    host_mass_msun: float | None = None,
    rho_star_cgs: float | None = None,
    gaia_source_id: int | None = None,
    run_id: str = "vet_cli",
    discovery_mode: str = "mode_b_blind",
    config_hash: str = "cli",
    snr: float = 10.0,
) -> None:
    """Idempotently ensure TargetRecord, run, and CandidateRecord exist (FK safety)."""
    existing_target = store.get_target(tic_id)
    if existing_target is None:
        store.upsert_target(
            db.TargetRecord(
                tic_id=tic_id,
                gaia_dr4_source_id=gaia_source_id,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                tmag=tmag,
                radius_rsun=host_radius_rsun,
                mass_msun=host_mass_msun,
                rho_star_cgs=rho_star_cgs,
                sectors_observed=[sector] if sector > 0 else [],
            )
        )

    run_exists = store.connection.execute(
        "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    if run_exists is None:
        store.create_run(run_id=run_id, mode=discovery_mode, config_hash=config_hash)

    cand_exists = store.connection.execute(
        "SELECT 1 FROM candidates WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    if cand_exists is None:
        store.insert_candidate(
            db.CandidateRecord(
                candidate_id=candidate_id,
                run_id=run_id,
                tic_id=tic_id,
                discovery_mode=discovery_mode,
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                depth_ppm=depth_ppm,
                snr=snr,
                sector=sector,
                status="NEW",
            )
        )


def persist_vetting_results(
    store: db.ExoMonoDB,
    candidate_id: str,
    tic_id: int,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    sector: int,
    results: Sequence[CheckResult],
    ra_deg: float = 0.0,
    dec_deg: float = 0.0,
    tmag: float | None = None,
    host_radius_rsun: float | None = None,
    host_mass_msun: float | None = None,
    rho_star_cgs: float | None = None,
    gaia_source_id: int | None = None,
    config_hash: str = "cli",
) -> CheckStatus:
    """Persist all `CheckResult` rows to `ExoMonoDB` with full FK parent safety."""
    ensure_candidate_parent_rows(
        store=store,
        candidate_id=candidate_id,
        tic_id=tic_id,
        t0_btjd=t0_btjd,
        duration_hours=duration_hours,
        depth_ppm=depth_ppm,
        sector=sector,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        tmag=tmag,
        host_radius_rsun=host_radius_rsun,
        host_mass_msun=host_mass_msun,
        rho_star_cgs=rho_star_cgs,
        gaia_source_id=gaia_source_id,
        config_hash=config_hash,
    )
    for res in results:
        store.record_vetting_result(
            db.VettingResultRecord(
                candidate_id=candidate_id,
                check_name=res.name,
                status=res.status,
                score=res.score,
                metrics=res.metrics,
                explanation=res.explanation,
            )
        )
    agg = aggregate_status(results)
    new_status = "REJECTED" if agg == "FAIL" else "VETTED"
    store.connection.execute(
        "UPDATE candidates SET status = ? WHERE candidate_id = ?",
        (new_status, candidate_id),
    )
    store.connection.commit()
    return agg


def run_vetting_gauntlet(
    tic_id: int,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    sector: int = 0,
    ra_deg: float = 0.0,
    dec_deg: float = 0.0,
    tmag: float = 10.0,
    host_radius_rsun: float = 1.0,
    host_radius_err_rsun: float = 0.05,
    host_mass_msun: float = 1.0,
    host_logg: float = 4.4,
    host_teff_k: float = 5770.0,
    rho_star_cgs: float = RHO_SUN_CGS,
    rho_star_err_cgs: float | None = None,
    parallax_mas: float = 10.0,
    ruwe: float | None = None,
    gaia_source_id: int | None = None,
    time_btjd: Sequence[float] | np.ndarray | None = None,
    flux: Sequence[float] | np.ndarray | None = None,
    flux_err: Sequence[float] | np.ndarray | None = None,
    quality: Sequence[int] | np.ndarray | None = None,
    sap_bkg: Sequence[float] | np.ndarray | None = None,
    pos_corr1: Sequence[float] | np.ndarray | None = None,
    pos_corr2: Sequence[float] | np.ndarray | None = None,
    tpf_cube: np.ndarray | None = None,
    tpf_time_btjd: Sequence[float] | np.ndarray | None = None,
    target_col: float = 5.0,
    target_row: float = 5.0,
    gaia_neighbors: Sequence[GaiaNeighbor] | None = None,
    epoch_rv: GaiaEpochRV | None = None,
    epoch_astro: GaiaEpochAstrometry | None = None,
    epoch_phot: GaiaEpochPhotometry | None = None,
    archive_client: ArchiveClient | None = None,
    vizier_rows_by_catalog: dict[str, list[dict[str, Any]]] | None = None,
    allow_evolved: bool = False,
    has_high_res_imaging: bool = False,
    cfg: config.PipelineConfig | None = None,
) -> tuple[list[CheckResult], physics.PeriodPosteriorResult]:
    """Execute the deterministic Phase 3a + Phase 3b adversarial vetting gauntlet."""
    cfg = cfg or config.PipelineConfig()
    vet_cfg = cfg.vetting

    has_photometry = time_btjd is not None and flux is not None
    if not has_photometry:
        # Construct minimal local cadence grid for quality/period-window checks when photometry is absent.
        t_arr = np.arange(t0_btjd - 5.0, t0_btjd + 5.0, 0.5 / 24.0)
        f_arr = np.ones_like(t_arr)
        fe_arr = np.full_like(t_arr, 5e-4)
        q_arr = np.zeros(t_arr.size, dtype=np.int64)
    else:
        t_arr = np.asarray(time_btjd, dtype=float)
        f_arr = np.asarray(flux, dtype=float)
        fe_arr = (
            np.asarray(flux_err, dtype=float)
            if flux_err is not None
            else np.full_like(t_arr, 5e-4)
        )
        q_arr = (
            np.asarray(quality, dtype=np.int64)
            if quality is not None
            else np.zeros(t_arr.size, dtype=np.int64)
        )

    results: list[CheckResult] = []

    # --- Phase 3a: Instrumental & Pixel Vetting ---
    r_qual = instrumental.check_quality_and_pointing(
        time_btjd=t_arr,
        t0_btjd=t0_btjd,
        duration_hours=duration_hours,
        quality=q_arr,
        sap_bkg=sap_bkg,
        pos_corr1=pos_corr1,
        pos_corr2=pos_corr2,
        cfg=vet_cfg,
    )
    results.append(r_qual)

    r_sat = instrumental.check_saturated_star_guard(tmag=tmag)
    results.append(r_sat)
    is_sat = bool(r_sat.metrics.get("is_saturated", False))

    r_ast = instrumental.check_asteroid_crossing(
        t0_btjd=t0_btjd,
        target_tmag=tmag,
        matches=[] if archive_client is None else None,
        archive_client=archive_client,
        ra_deg=ra_deg if archive_client is not None else None,
        dec_deg=dec_deg if archive_client is not None else None,
        duration_hours=duration_hours,
    )
    results.append(r_ast)

    neighbors_list = list(gaia_neighbors) if gaia_neighbors is not None else []
    r_blend = pixel_vet.check_gaia_blend_budget(
        target_tmag=tmag,
        observed_depth_ppm=depth_ppm,
        neighbors=neighbors_list,
        target_source_id=gaia_source_id,
        cfg=vet_cfg,
    )
    results.append(r_blend)
    dilution_factor = float(r_blend.metrics.get("dilution_factor") or 1.0)
    blend_assessments, _ = pixel_vet.assess_gaia_blends(
        observed_depth_ppm=depth_ppm,
        neighbors=neighbors_list,
        target_source_id=gaia_source_id,
    )

    centroid_sigma: float | None = None
    if tpf_cube is not None and tpf_time_btjd is not None:
        r_dia = pixel_vet.compute_difference_image_centroid(
            flux_cube=tpf_cube,
            time_btjd=tpf_time_btjd,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            target_col=target_col,
            target_row=target_row,
            is_saturated=is_sat,
            cfg=vet_cfg,
        )
        results.append(r_dia)
        cs = r_dia.metrics.get("centroid_offset_sigma")
        centroid_sigma = float(cs) if cs is not None else None

    # --- Phase 3b: Physics, Gaia Vet, FPP, Novelty ---
    if has_photometry:
        r_morph = physics.fit_transit_morphology(
            time_btjd=t_arr,
            flux=f_arr,
            flux_err=fe_arr,
            t0_init=t0_btjd,
            duration_init_hr=duration_hours,
            depth_init_ppm=depth_ppm,
            host_radius_rsun=host_radius_rsun,
            host_radius_err_rsun=host_radius_err_rsun,
            dilution_factor=dilution_factor,
            is_monotransit=True,
            cfg=vet_cfg,
        )
        results.append(r_morph)
        k_fit = float(r_morph.metrics.get("k_ratio") or math.sqrt(max(depth_ppm * 1e-6 * dilution_factor, 1e-6)))
        b_fit = float(r_morph.metrics.get("impact_parameter_b") or 0.2)
        t14_fit = float(r_morph.metrics.get("duration_hours") or duration_hours)
        rp_fit = float(r_morph.metrics.get("rp_rjup") or 1.0)
        v_shaped = bool(r_morph.metrics.get("v_shaped", False))
    else:
        k_fit = math.sqrt(max(depth_ppm * 1e-6 * dilution_factor, 1e-6))
        b_fit = 0.2
        t14_fit = float(duration_hours)
        rp_fit = float(k_fit * host_radius_rsun * (R_SUN_M / R_JUP_M))
        rp_err_est = float(rp_fit * (max(host_radius_err_rsun, 0.0) / max(host_radius_rsun, 1e-6)))
        v_shaped = False
        r_morph = CheckResult(
            name="transit_fit_morphology",
            status="WARN",
            score=0.5,
            metrics={
                "t0_btjd": float(t0_btjd),
                "duration_hours": t14_fit,
                "depth_ppm": float(depth_ppm),
                "k_ratio": k_fit,
                "impact_parameter_b": b_fit,
                "rp_rjup": rp_fit,
                "rp_err_rjup": rp_err_est,
                "dilution_factor": float(dilution_factor),
                "v_shaped": False,
                "asymmetry_sigma": 0.0,
                "chi2_reduced": None,
            },
            explanation=(
                "Photometry array not supplied; skipped Mandel-Agol fit and estimated "
                f"Rp={rp_fit:.2f} R_J analytically from depth_ppm={depth_ppm:.0f}."
            ),
        )
        results.append(r_morph)

    period_post, r_period = physics.compute_period_posterior(
        t14_hours=t14_fit,
        t14_err_hours=max(0.5, 0.05 * t14_fit),
        depth_ppm=depth_ppm,
        k=k_fit,
        b_est=b_fit,
        rho_star_cgs=rho_star_cgs,
        rho_star_err_cgs=(
            float(rho_star_err_cgs) if rho_star_err_cgs is not None else 0.1 * float(rho_star_cgs)
        ),
        observed_times_btjd=t_arr,
        quality=q_arr,
        t0_btjd=t0_btjd,
        gaia_epoch_photometry=epoch_phot,
    )
    results.append(r_period)

    rho_circ = physics.rho_star_from_circular_transit(
        t14_hours=t14_fit,
        period_days=period_post.p50_days,
        k=k_fit,
        b=b_fit,
    )
    results.append(
        physics.check_rho_star_consistency(
            rho_star_transit_circ_cgs=rho_circ,
            rho_star_stellar_cgs=rho_star_cgs,
            rho_star_stellar_err_cgs=(
                float(rho_star_err_cgs) if rho_star_err_cgs is not None else 0.1 * float(rho_star_cgs)
            ),
        )
    )

    r_sec = physics.check_secondary_eclipse(
        time_btjd=t_arr,
        flux=f_arr,
        t0_btjd=t0_btjd,
        t14_hours=t14_fit,
        primary_depth_ppm=depth_ppm,
        period_posterior=period_post,
        flux_err=fe_arr,
    )
    results.append(r_sec)

    results.append(
        physics.check_host_classification(
            logg=host_logg,
            teff_k=host_teff_k,
            allow_evolved=allow_evolved,
        )
    )

    r_grv = gaia_vet.check_gaia_epoch_rv(
        epoch_rv=epoch_rv,
        period_posterior=period_post,
        host_mass_msun=host_mass_msun,
    )
    results.append(r_grv)

    rv_ok = r_grv.status == "PASS"
    results.append(
        gaia_vet.check_gaia_epoch_astrometry(
            epoch_astro=epoch_astro,
            period_posterior=period_post,
            parallax_mas=parallax_mas,
            host_mass_msun=host_mass_msun,
            ruwe=ruwe,
            rv_rules_out_sb2=rv_ok,
        )
    )

    if epoch_phot is not None:
        results.append(
            gaia_vet.check_gaia_epoch_photometry(
                epoch_phot=epoch_phot,
                t0_btjd=t0_btjd,
                duration_hours=t14_fit,
                depth_ppm=depth_ppm,
                period_posterior=period_post,
            )
        )

    sec_snr = r_sec.metrics.get("max_secondary_snr")
    results.append(
        fpp.compute_period_marginalized_fpp(
            observed_depth_ppm=depth_ppm,
            duration_hours=t14_fit,
            impact_parameter_b=b_fit,
            rho_star_cgs=rho_star_cgs,
            host_radius_rsun=host_radius_rsun,
            host_mass_msun=host_mass_msun,
            host_teff_k=host_teff_k,
            target_tmag=tmag,
            period_posterior=period_post,
            blend_assessments=blend_assessments,
            dilution_factor=dilution_factor,
            secondary_snr=float(sec_snr) if sec_snr is not None else None,
            v_shaped=v_shaped,
            has_high_res_imaging=has_high_res_imaging,
            centroid_offset_sigma=centroid_sigma,
            rp_rjup=rp_fit,
        )
    )

    results.append(
        novelty.check_novelty_extended(
            tic_id=tic_id,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            t0_btjd=t0_btjd,
            archive_client=archive_client,
            vizier_rows_by_catalog=vizier_rows_by_catalog,
            source_id=gaia_source_id,
        )
    )

    return results, period_post


def main(argv: Sequence[str]) -> None:
    if len(argv) > 1:
        raise app.UsageError("Too many command-line arguments.")
    if _TIC_ID.value is None or _T0_BTJD.value is None or _DURATION_HOURS.value is None or _DEPTH_PPM.value is None:
        raise app.UsageError(
            "Required flags: --tic_id, --t0_btjd, --duration_hours, --depth_ppm."
        )

    cfg = config.load_config_from_flags()
    tic_id = int(_TIC_ID.value)
    t0_btjd = float(_T0_BTJD.value)
    duration_hours = float(_DURATION_HOURS.value)
    depth_ppm = float(_DEPTH_PPM.value)
    sector = int(_SECTOR.value)
    cand_id = _CANDIDATE_ID.value or f"tic{tic_id}_s{sector}_t{t0_btjd:.2f}"

    time_btjd = flux = flux_err = quality = sap_bkg = pos1 = pos2 = None
    neighbors: list[GaiaNeighbor] = []
    epoch_rv = epoch_astro = epoch_phot = None

    with db.ExoMonoDB(cfg.db_path) as store:
        cache = cache_manager.TieredCacheManager(
            cache_dir=cfg.cache_dir,
            db=store,
            max_bytes=int(cfg.cache_max_gb * 1024**3),
        )
        if not _OFFLINE.value:
            try:
                from exomono.data import tess
                from exomono.detect import detrend

                t_client = tess.TessClient(cache=cache)
                lcs = t_client.fetch_lightcurves(
                    tic_id=tic_id,
                    sectors=[sector] if sector > 0 else None,
                )
                if lcs:
                    lc = lcs[0]
                    raw_t = np.asarray(lc.time_btjd, dtype=float)
                    raw_f = np.asarray(lc.flux, dtype=float)
                    raw_fe = np.asarray(lc.flux_err, dtype=float)
                    raw_q = np.asarray(lc.quality, dtype=np.int64)
                    good = tess.quality_good_mask(raw_q) & np.isfinite(raw_t) & np.isfinite(raw_f)
                    if int(np.sum(good)) >= 20:
                        det = detrend.detrend_lightcurve(raw_t[good], raw_f[good], cfg=cfg.detrend)
                        time_btjd = det.time_btjd
                        flux = det.detrended_flux
                        med_raw = float(np.median(raw_f[good]))
                        flux_err = (raw_fe[good] / med_raw) if med_raw > 0 else raw_fe[good]
                        quality = raw_q[good]
                    else:
                        time_btjd, flux, flux_err, quality = raw_t, raw_f, raw_fe, raw_q
                    if lc.sap_bkg and len(lc.sap_bkg) == len(raw_t):
                        sap_bkg = np.asarray(lc.sap_bkg, dtype=float)[good] if int(np.sum(good)) >= 20 else np.asarray(lc.sap_bkg, dtype=float)
                    if lc.pos_corr1 and lc.pos_corr2 and len(lc.pos_corr1) == len(raw_t):
                        pos1 = np.asarray(lc.pos_corr1, dtype=float)[good] if int(np.sum(good)) >= 20 else np.asarray(lc.pos_corr1, dtype=float)
                        pos2 = np.asarray(lc.pos_corr2, dtype=float)[good] if int(np.sum(good)) >= 20 else np.asarray(lc.pos_corr2, dtype=float)
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning("TESS fetch failed for TIC %d: %s", tic_id, exc)

            if _RA_DEG.value != 0.0 or _DEC_DEG.value != 0.0:
                try:
                    with GaiaDR4Client(cache=cache) as g_client:
                        cone = (
                            cfg.vetting.gaia_neighbor_search_bright_arcsec
                            if _TMAG.value < 8.0
                            else cfg.vetting.gaia_neighbor_search_arcsec
                        )
                        neighbors = g_client.query_neighbors(
                            ra_deg=_RA_DEG.value,
                            dec_deg=_DEC_DEG.value,
                            radius_arcsec=cone,
                            target_gmag=_TMAG.value,
                            max_delta_mag=adaptive_blend_delta_mag(depth_ppm),
                        )
                        if _GAIA_SOURCE_ID.value is not None:
                            epoch_rv = g_client.fetch_epoch_product(  # type: ignore[assignment]
                                _GAIA_SOURCE_ID.value, "epoch_rv"
                            )
                            epoch_astro = g_client.fetch_epoch_product(  # type: ignore[assignment]
                                _GAIA_SOURCE_ID.value, "epoch_astrometry"
                            )
                            epoch_phot = g_client.fetch_epoch_product(  # type: ignore[assignment]
                                _GAIA_SOURCE_ID.value, "epoch_photometry"
                            )
                except Exception as exc:  # pylint: disable=broad-except
                    logging.warning("Gaia DR4 fetch failed: %s", exc)

        arch_client = None if _OFFLINE.value else ArchiveClient(scix_api_token=config.SCIX_API_TOKEN.value)
        try:
            results, period_post = run_vetting_gauntlet(
                tic_id=tic_id,
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                depth_ppm=depth_ppm,
                sector=sector,
                ra_deg=_RA_DEG.value,
                dec_deg=_DEC_DEG.value,
                tmag=_TMAG.value,
                host_radius_rsun=_HOST_RADIUS_RSUN.value,
                host_mass_msun=_HOST_MASS_MSUN.value,
                host_logg=_HOST_LOGG.value,
                rho_star_cgs=_RHO_STAR_CGS.value,
                gaia_source_id=_GAIA_SOURCE_ID.value,
                time_btjd=time_btjd,
                flux=flux,
                flux_err=flux_err,
                quality=quality,
                sap_bkg=sap_bkg,
                pos_corr1=pos1,
                pos_corr2=pos2,
                gaia_neighbors=neighbors,
                epoch_rv=epoch_rv,
                epoch_astro=epoch_astro,
                epoch_phot=epoch_phot,
                archive_client=arch_client,
                vizier_rows_by_catalog={} if _OFFLINE.value else None,
                allow_evolved=_ALLOW_EVOLVED.value,
                cfg=cfg,
            )
        finally:
            if arch_client is not None:
                arch_client.close()

        agg = persist_vetting_results(
            store=store,
            candidate_id=cand_id,
            tic_id=tic_id,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            depth_ppm=depth_ppm,
            sector=sector,
            results=results,
            ra_deg=_RA_DEG.value,
            dec_deg=_DEC_DEG.value,
            tmag=_TMAG.value,
            host_radius_rsun=_HOST_RADIUS_RSUN.value,
            host_mass_msun=_HOST_MASS_MSUN.value,
            rho_star_cgs=_RHO_STAR_CGS.value,
            gaia_source_id=_GAIA_SOURCE_ID.value,
            config_hash=cfg.config_hash(),
        )

    payload = {
        "candidate_id": cand_id,
        "tic_id": tic_id,
        "sector": sector,
        "aggregate_status": agg,
        "period_p16_days": period_post.p16_days,
        "period_p50_days": period_post.p50_days,
        "period_p84_days": period_post.p84_days,
        "checks": [r.model_dump(mode="json") for r in results],
    }

    if cfg.output_format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print(f"# Vetting Report: {cand_id} (TIC {tic_id}) — **{agg}**")
        print(
            f"- Period posterior: {period_post.p50_days:.1f} d "
            f"[{period_post.p16_days:.1f}, {period_post.p84_days:.1f}] d"
        )
        for r in results:
            print(f"- **{r.name}** [`{r.status}`, score={r.score:.2f}]: {r.explanation}")


if __name__ == "__main__":
    app.run(main)
