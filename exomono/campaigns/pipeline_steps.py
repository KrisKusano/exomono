"""Shared campaign execution helpers calling `vet`, `report`, and `storage` directly."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from exomono import config
from exomono.constants import R_JUP_M, R_SUN_M, RHO_SUN_CGS
from exomono.data.archives import ArchiveClient
from exomono.data.gaia_dr4 import (
    GaiaEpochAstrometry,
    GaiaEpochPhotometry,
    GaiaEpochRV,
    GaiaNeighbor,
)
from exomono.report import dossier as dossier_mod
from exomono.report import templates
from exomono.storage import db
from exomono.vet import fpp, gaia_vet, instrumental, novelty, physics, pixel_vet
from exomono.vet.schema import CheckResult, CheckStatus, aggregate_status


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
    run_id: str = "campaign",
    discovery_mode: str = "mode_b_blind",
    config_hash: str = "campaign",
    snr: float = 10.0,
) -> None:
    """Idempotently ensure `TargetRecord`, `run`, and `CandidateRecord` exist (FK safety)."""
    if store.get_target(tic_id) is None:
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

    if store.connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
        store.create_run(run_id=run_id, mode=discovery_mode, config_hash=config_hash)

    if store.connection.execute("SELECT 1 FROM candidates WHERE candidate_id = ?", (candidate_id,)).fetchone() is None:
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


def persist_vetting_results_for_candidate(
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
    run_id: str = "campaign",
    discovery_mode: str = "mode_b_blind",
    config_hash: str = "campaign",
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
        run_id=run_id,
        discovery_mode=discovery_mode,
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


def run_vetting_gauntlet_for_candidate(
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
    parallax_mas: float = 10.0,
    ruwe: float | None = None,
    hgca_chi2: float | None = None,
    gaia_source_id: int | None = None,
    time_btjd: Sequence[float] | np.ndarray | None = None,
    flux: Sequence[float] | np.ndarray | None = None,
    flux_err: Sequence[float] | np.ndarray | None = None,
    quality: Sequence[int] | np.ndarray | None = None,
    ccd_events: Sequence[instrumental.CcdEvent] | None = None,
    camera: int = 1,
    ccd: int = 1,
    gaia_neighbors: Sequence[GaiaNeighbor] | None = None,
    epoch_rv: GaiaEpochRV | None = None,
    epoch_astro: GaiaEpochAstrometry | None = None,
    epoch_phot: GaiaEpochPhotometry | None = None,
    archive_client: ArchiveClient | None = None,
    vizier_rows_by_catalog: dict[str, list[dict[str, Any]]] | None = None,
    allow_evolved: bool = False,
    cfg: config.PipelineConfig | None = None,
) -> tuple[list[CheckResult], physics.PeriodPosteriorResult]:
    """Execute deterministic Phase 3a + Phase 3b vetting checks."""
    cfg = cfg or config.PipelineConfig()
    vet_cfg = cfg.vetting
    has_photometry = time_btjd is not None and flux is not None
    if not has_photometry:
        t_arr = np.arange(t0_btjd - 5.0, t0_btjd + 5.0, 0.5 / 24.0)
        f_arr = np.ones_like(t_arr)
        fe_arr = np.full_like(t_arr, 5e-4)
        q_arr = np.zeros(t_arr.size, dtype=np.int64)
    else:
        t_arr = np.asarray(time_btjd, dtype=float)
        f_arr = np.asarray(flux, dtype=float)
        fe_arr = np.asarray(flux_err, dtype=float) if flux_err is not None else np.full_like(t_arr, 5e-4)
        q_arr = np.asarray(quality, dtype=np.int64) if quality is not None else np.zeros(t_arr.size, dtype=np.int64)

    results: list[CheckResult] = [
        instrumental.check_quality_and_pointing(
            time_btjd=t_arr,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            quality=q_arr,
            cfg=vet_cfg,
        ),
        instrumental.check_saturated_star_guard(tmag=tmag),
        instrumental.check_asteroid_crossing(
            t0_btjd=t0_btjd,
            target_tmag=tmag,
            matches=[] if archive_client is None else None,
            archive_client=archive_client,
            ra_deg=ra_deg if archive_client is not None else None,
            dec_deg=dec_deg if archive_client is not None else None,
            duration_hours=duration_hours,
        ),
    ]
    if ccd_events is not None:
        results.append(
            instrumental.check_ccd_coincidence(
                t0_btjd=t0_btjd,
                sector=sector,
                camera=camera,
                ccd=ccd,
                batch_events=ccd_events,
                target_tic_id=tic_id,
            )
        )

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
        v_shaped = False
        r_morph = CheckResult(
            name="transit_fit_morphology",
            status="WARN",
            score=0.5,
            metrics={"t0_btjd": float(t0_btjd), "duration_hours": t14_fit, "depth_ppm": float(depth_ppm), "rp_rjup": rp_fit, "chi2_reduced": None},
            explanation="Photometry absent; analytical radius estimate.",
        )
    results.append(r_morph)

    period_post, r_period = physics.compute_period_posterior(
        t14_hours=t14_fit,
        t14_err_hours=max(0.5, 0.05 * t14_fit),
        depth_ppm=depth_ppm,
        k=k_fit,
        b_est=b_fit,
        rho_star_cgs=rho_star_cgs,
        rho_star_err_cgs=0.1 * float(rho_star_cgs),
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
            rho_star_stellar_err_cgs=0.1 * float(rho_star_cgs),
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
    results.append(
        gaia_vet.check_gaia_epoch_astrometry(
            epoch_astro=epoch_astro,
            period_posterior=period_post,
            parallax_mas=parallax_mas,
            host_mass_msun=host_mass_msun,
            ruwe=ruwe,
            hgca_chi2=hgca_chi2,
            rv_rules_out_sb2=(r_grv.status == "PASS"),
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


def render_candidate_dossier_bundle(
    dossier: dossier_mod.DossierData,
    output_dir: str | Path,
) -> dict[str, str]:
    """Render 4-panel PNG, HTML/MD dossier, and ExoFOP/RNAAS exports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_name = f"{dossier.candidate_id}_4panel.png"
    png_path = dossier_mod.render_four_panel_png(
        output_path=out_dir / png_name,
        candidate_id=dossier.candidate_id,
        t0_btjd=dossier.t0_btjd,
        duration_hours=dossier.duration_hours,
        depth_ppm=dossier.depth_ppm,
        mass_limit_curve=dossier_mod.compute_companion_mass_limit_curve(
            host_mass_msun=dossier.host_mass_msun,
            parallax_mas=dossier.parallax_mas,
            archival_summary=dossier.archival_summary,
        ),
    )
    chrom = dossier.chromaticity or dossier_mod.compute_chromaticity_predictions(
        depth_ppm=dossier.depth_ppm,
        host_teff_k=dossier.host_teff_k,
    )
    enriched = dossier.model_copy(update={"four_panel_png_path": png_name, "chromaticity": chrom})
    rendered = dossier_mod.build_candidate_dossier(enriched, out_dir, png_filename=png_name)
    exofop_path = out_dir / f"{enriched.candidate_id}_exofop.txt"
    exofop_path.write_text(templates.render_exofop_submission(enriched), encoding="utf-8")
    rnaas_path = out_dir / f"{enriched.candidate_id}_rnaas.tex"
    rnaas_path.write_text(templates.render_rnaas_note(enriched), encoding="utf-8")
    return {
        "png_path": str(png_path),
        "html_path": rendered.html_path,
        "markdown_path": rendered.markdown_path,
        "exofop_path": str(exofop_path),
        "rnaas_path": str(rnaas_path),
    }
