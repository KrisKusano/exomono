"""Shared campaign execution helpers calling `vet`, `report`, and `storage` directly."""

from __future__ import annotations

from concurrent import futures
import datetime
import json
import math
from pathlib import Path
from typing import Any, Sequence

from absl import logging
import httpx
import numpy as np
from pydantic import BaseModel, Field

from exomono import config
from exomono.constants import (
    FLAG_DESAT,
    FLAG_QLP_LOW_PRECISION,
    FLAG_STRAYLIGHT,
    R_JUP_M,
    R_SUN_M,
    RHO_SUN_CGS,
    TESS_PIXEL_SCALE_ARCSEC,
)
from exomono.data.archives import ArchiveClient, recommended_archives_for_target
from exomono.data.gaia_dr4 import (
    MAST_INVOKE_URL,
    GaiaDR4Client,
    GaiaEpochAstrometry,
    GaiaEpochPhotometry,
    GaiaEpochRV,
    GaiaNeighbor,
    adaptive_blend_delta_mag,
)
from exomono.data.tess import TessClient
from exomono.report import dossier as dossier_mod
from exomono.report import templates
from exomono.storage import db
from exomono.vet import fpp, gaia_vet, instrumental, novelty, physics, pixel_vet
from exomono.vet.schema import CheckResult, CheckStatus, MetricValue, aggregate_status


class CandidateTelemetry(BaseModel):
    """Multi-modal host, Gaia DR4, neighbor, and TPF telemetry for one candidate."""

    tic_id: int
    ra_deg: float = 0.0
    dec_deg: float = 0.0
    gaia_source_id: int | None = None
    tmag: float = 10.0
    host_radius_rsun: float = 1.0
    host_radius_err_rsun: float = 0.05
    host_mass_msun: float = 1.0
    host_logg: float = 4.4
    host_teff_k: float = 5770.0
    rho_star_cgs: float = RHO_SUN_CGS
    parallax_mas: float = 10.0
    ruwe: float | None = None
    grvs_mag: float | None = None
    rv_scatter_kms: float | None = None
    gaia_neighbors: list[GaiaNeighbor] = Field(default_factory=list)
    queried_cone_arcsec: float | None = None
    epoch_rv: GaiaEpochRV | None = None
    epoch_astro: GaiaEpochAstrometry | None = None
    epoch_phot: GaiaEpochPhotometry | None = None
    has_high_res_imaging: bool = False
    target_col: float = 5.0
    target_row: float = 5.0
    tpf_cube: Any = None
    tpf_time_btjd: Any = None
    tpf_quality: Any = None
    diff_image: Any = None
    neighbor_pixel_offsets: list[tuple[float, float]] | None = None
    host_summary: dict[str, MetricValue] = Field(default_factory=dict)
    datalink_unavailable_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)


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
    with store.lock:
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
                    snr=float(snr),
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
    snr: float = 10.0,
) -> CheckStatus:
    """Persist all `CheckResult` rows to `ExoMonoDB` with full FK parent safety."""
    with store.lock:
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
            snr=snr,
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


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def fetch_host_stellar_params(
    tic_id: int,
    ra_deg: float,
    dec_deg: float,
    gaia_source_id: int | None = None,
    default_tmag: float = 10.0,
    default_radius_rsun: float = 1.0,
    default_radius_err_rsun: float = 0.05,
    default_mass_msun: float = 1.0,
    default_logg: float = 4.4,
    default_teff_k: float = 5770.0,
    default_rho_star_cgs: float | None = None,
    default_parallax_mas: float = 10.0,
    gaia_client: GaiaDR4Client | None = None,
    http_client: httpx.Client | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Query MAST TIC (`Mast.Catalogs.Tic.Cone`) + `gaiadr4.gaia_source` for host stellar parameters."""
    warnings: list[str] = []
    out: dict[str, Any] = {
        "tic_id": int(tic_id),
        "ra_deg": float(ra_deg),
        "dec_deg": float(dec_deg),
        "gaia_source_id": gaia_source_id,
        "tmag": float(default_tmag),
        "host_radius_rsun": float(default_radius_rsun),
        "host_radius_err_rsun": float(default_radius_err_rsun),
        "host_mass_msun": float(default_mass_msun),
        "host_logg": float(default_logg),
        "host_teff_k": float(default_teff_k),
        "rho_star_cgs": float(default_rho_star_cgs) if default_rho_star_cgs is not None else float(RHO_SUN_CGS),
        "parallax_mas": float(default_parallax_mas),
        "ruwe": None,
        "grvs_mag": None,
        "rv_scatter_kms": None,
    }

    owns_http = http_client is None
    h_cli = http_client or httpx.Client(timeout=12.0)
    missing_coords = abs(float(ra_deg)) < 1e-6 and abs(float(dec_deg)) < 1e-6
    try:
        if missing_coords:
            req = {
                "service": "Mast.Catalogs.Filtered.Tic",
                "params": {
                    "columns": "*",
                    "filters": [{"paramName": "ID", "values": [str(int(tic_id))]}],
                },
                "format": "json",
                "pagesize": 5,
                "page": 1,
            }
        else:
            req = {
                "service": "Mast.Catalogs.Tic.Cone",
                "params": {"ra": float(ra_deg), "dec": float(dec_deg), "radius": 10.0 / 3600.0},
                "format": "json",
                "pagesize": 15,
                "page": 1,
            }
        resp = h_cli.post(MAST_INVOKE_URL, data={"request": json.dumps(req)})
        resp.raise_for_status()
        rows = resp.json().get("data", [])
        match = next((r for r in rows if str(r.get("ID")) == str(tic_id)), rows[0] if rows else None)
        if match is not None:
            if missing_coords:
                if (v := _opt_float(match.get("ra"))) is not None:
                    out["ra_deg"] = v
                if (v := _opt_float(match.get("dec"))) is not None:
                    out["dec_deg"] = v
            if (v := _opt_float(match.get("Tmag"))) is not None:
                out["tmag"] = v
            if (v := _opt_float(match.get("rad"))) is not None and v > 0.0:
                out["host_radius_rsun"] = v
            if (v := _opt_float(match.get("e_rad"))) is not None and v > 0.0:
                out["host_radius_err_rsun"] = v
            if (v := _opt_float(match.get("mass"))) is not None and v > 0.0:
                out["host_mass_msun"] = v
            if (v := _opt_float(match.get("logg"))) is not None:
                out["host_logg"] = v
            if (v := _opt_float(match.get("Teff"))) is not None and v > 500.0:
                out["host_teff_k"] = v
            if (v := _opt_float(match.get("plx"))) is not None and v > 0.0:
                out["parallax_mas"] = v
            if (v := _opt_float(match.get("rho"))) is not None and v > 0.0:
                out["rho_star_cgs"] = v * RHO_SUN_CGS
            elif out["host_radius_rsun"] > 0.0 and out["host_mass_msun"] > 0.0:
                out["rho_star_cgs"] = (
                    out["host_mass_msun"] / (out["host_radius_rsun"] ** 3)
                ) * RHO_SUN_CGS
            if out["gaia_source_id"] is None and match.get("GAIA"):
                try:
                    out["gaia_source_id"] = int(str(match["GAIA"]).strip())
                except (TypeError, ValueError):
                    pass
    except Exception as exc:  # pylint: disable=broad-except
        warnings.append(f"MAST TIC host query failed for TIC {tic_id}: {exc}")
    finally:
        if owns_http:
            h_cli.close()

    if gaia_client is not None:
        try:
            g_cols = (
                "source_id, parallax, ruwe, grvs_mag, teff, logg, "
                "radial_velocity_error, rv_nb_transits"
            )
            if out["gaia_source_id"] is not None:
                adql = (
                    f"SELECT TOP 1 {g_cols} FROM gaiadr4.gaia_source "
                    f"WHERE source_id = {int(out['gaia_source_id'])}"
                )
            else:
                rad_deg = 4.0 / 3600.0
                q_ra = float(out["ra_deg"])
                q_dec = float(out["dec_deg"])
                adql = (
                    f"SELECT TOP 1 {g_cols} FROM gaiadr4.gaia_source "
                    f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
                    f"CIRCLE('ICRS', {q_ra:.7f}, {q_dec:.7f}, {rad_deg:.6f}))"
                )
            g_rows = gaia_client.query_adql(adql)
            if g_rows:
                gr = g_rows[0]
                if out["gaia_source_id"] is None and gr.get("source_id") is not None:
                    out["gaia_source_id"] = int(gr["source_id"])
                if (v := _opt_float(gr.get("parallax"))) is not None and v > 0.0:
                    out["parallax_mas"] = v
                if (v := _opt_float(gr.get("ruwe"))) is not None and v > 0.0:
                    out["ruwe"] = v
                if (v := _opt_float(gr.get("grvs_mag"))) is not None:
                    out["grvs_mag"] = v
                if (v := _opt_float(gr.get("teff"))) is not None and v > 500.0 and default_teff_k == out["host_teff_k"]:
                    out["host_teff_k"] = v
                if (v := _opt_float(gr.get("logg"))) is not None and default_logg == out["host_logg"]:
                    out["host_logg"] = v
                # Approximate RVS scatter if DR4 scalar RV uncertainty & transit count exist
                rv_err = _opt_float(gr.get("radial_velocity_error"))
                rv_n = _opt_float(gr.get("rv_nb_transits"))
                if rv_err is not None and rv_err > 0.0 and rv_n is not None and rv_n >= 4:
                    out["rv_scatter_kms"] = rv_err * math.sqrt(rv_n)
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Gaia DR4 host telemetry query failed for TIC {tic_id}: {exc}")

    return out, warnings


def compute_tpf_diff_image(
    flux_cube: np.ndarray,
    time_btjd: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    quality: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute the 2D out-of-transit minus in-transit difference image matching DIA cadences."""
    cube = np.asarray(flux_cube, dtype=float)
    t = np.asarray(time_btjd, dtype=float)
    if cube.ndim != 3 or cube.shape[0] != t.size:
        return None
    good_t = np.isfinite(t)
    if quality is not None and len(quality) == t.size:
        q = np.asarray(quality, dtype=np.int64)
        good_t &= q == 0
    dur_days = max(float(duration_hours) / 24.0, 0.5 / 24.0)
    in_mask = good_t & (np.abs(t - t0_btjd) <= 0.45 * dur_days)
    if int(np.sum(in_mask)) < 3:
        in_mask = good_t & (np.abs(t - t0_btjd) <= 0.50 * dur_days)
    oot_mask = (
        good_t
        & (np.abs(t - t0_btjd) >= 0.65 * dur_days)
        & (np.abs(t - t0_btjd) <= max(2.5 * dur_days, 1.5))
    )
    if int(np.sum(oot_mask)) < 10:
        oot_mask = good_t & (np.abs(t - t0_btjd) >= 0.65 * dur_days)
    if int(np.sum(in_mask)) < 2 or int(np.sum(oot_mask)) < 5:
        return None
    return np.nanmean(cube[oot_mask], axis=0) - np.nanmean(cube[in_mask], axis=0)


def read_tpf_cube_and_wcs(
    tpf_path: Path,
    ra_deg: float,
    dec_deg: float,
    neighbors: Sequence[GaiaNeighbor] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, list[tuple[float, float]] | None]:
    """Read a cached TPF FITS cutout into 3D flux cube, timestamps, quality, WCS target & offsets."""
    import lightkurve as lk

    tpf = lk.read(str(tpf_path))
    cube = np.asarray(tpf.flux.value, dtype=float)
    time_arr = np.asarray(tpf.time.value, dtype=float)
    qual_arr = (
        np.asarray(tpf.quality, dtype=np.int64)
        if hasattr(tpf, "quality") and tpf.quality is not None
        else np.zeros(time_arr.size, dtype=np.int64)
    )
    n_rows, n_cols = cube.shape[1], cube.shape[2]
    t_col = 0.5 * (n_cols - 1)
    t_row = 0.5 * (n_rows - 1)
    nb_offsets: list[tuple[float, float]] | None = None

    wcs_obj = getattr(tpf, "wcs", None)
    if wcs_obj is not None:
        try:
            use_ra, use_dec = float(ra_deg), float(dec_deg)
            c_pix, r_pix = wcs_obj.world_to_pixel_values(use_ra, use_dec)
            in_bounds = (
                math.isfinite(float(c_pix))
                and math.isfinite(float(r_pix))
                and (-2.0 <= float(c_pix) <= float(n_cols) + 1.0)
                and (-2.0 <= float(r_pix) <= float(n_rows) + 1.0)
            )
            if not in_bounds:
                tpf_ra = getattr(tpf, "ra", None)
                tpf_dec = getattr(tpf, "dec", None)
                if tpf_ra is not None and tpf_dec is not None:
                    c2, r2 = wcs_obj.world_to_pixel_values(float(tpf_ra), float(tpf_dec))
                    if (
                        math.isfinite(float(c2))
                        and math.isfinite(float(r2))
                        and (-2.0 <= float(c2) <= float(n_cols) + 1.0)
                        and (-2.0 <= float(r2) <= float(n_rows) + 1.0)
                    ):
                        c_pix, r_pix = c2, r2
                        in_bounds = True
            if in_bounds:
                t_col = float(c_pix)
                t_row = float(r_pix)
            offs: list[tuple[float, float]] = []
            for nb in neighbors[:10]:
                nc, nr = wcs_obj.world_to_pixel_values(
                    float(nb.ra_deg_at_epoch), float(nb.dec_deg_at_epoch)
                )
                offs.append((float(nc) - t_col, float(nr) - t_row))
            nb_offsets = offs
        except Exception:  # pylint: disable=broad-except
            nb_offsets = None
    return cube, time_arr, qual_arr, t_col, t_row, nb_offsets


def _tangent_neighbor_offsets(
    ra_deg: float,
    dec_deg: float,
    neighbors: Sequence[GaiaNeighbor],
) -> list[tuple[float, float]]:
    cos_dec = max(math.cos(math.radians(dec_deg)), 1e-4)
    out: list[tuple[float, float]] = []
    for nb in neighbors[:10]:
        dra_arcsec = (nb.ra_deg_at_epoch - ra_deg) * cos_dec * 3600.0
        ddec_arcsec = (nb.dec_deg_at_epoch - dec_deg) * 3600.0
        out.append((-dra_arcsec / TESS_PIXEL_SCALE_ARCSEC, ddec_arcsec / TESS_PIXEL_SCALE_ARCSEC))
    return out


def gather_candidate_telemetry(
    tic_id: int,
    ra_deg: float,
    dec_deg: float,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    sector: int,
    gaia_source_id: int | None = None,
    tmag: float = 10.0,
    host_radius_rsun: float = 1.0,
    host_radius_err_rsun: float = 0.05,
    host_mass_msun: float = 1.0,
    host_logg: float = 4.4,
    host_teff_k: float = 5770.0,
    rho_star_cgs: float | None = None,
    parallax_mas: float = 10.0,
    gaia_client: GaiaDR4Client | None = None,
    tess_client: TessClient | None = None,
    http_client: httpx.Client | None = None,
    cfg: config.PipelineConfig | None = None,
    offline: bool = False,
    fetch_tpf: bool = True,
    star_cache: dict[int, dict[str, Any]] | None = None,
) -> CandidateTelemetry:
    """Collect host stellar parameters, Gaia DR4 neighbors/DataLink epochs, and TPF cutout.

    When `star_cache` is provided (typically a per-star dict shared across multiple hits
    on the same TIC), host stellar parameters, Gaia DataLink epoch products, and valid
    Gaia neighbor cones are reused instead of re-queried.
    """
    cfg = cfg or config.PipelineConfig()
    warnings: list[str] = []
    cached_star = star_cache.get(int(tic_id)) if star_cache is not None else None

    if not offline:
        if cached_star is not None and "host_params" in cached_star:
            host_params = dict(cached_star["host_params"])
        else:
            host_params, h_warns = fetch_host_stellar_params(
                tic_id=tic_id,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                gaia_source_id=gaia_source_id,
                default_tmag=tmag,
                default_radius_rsun=host_radius_rsun,
                default_radius_err_rsun=host_radius_err_rsun,
                default_mass_msun=host_mass_msun,
                default_logg=host_logg,
                default_teff_k=host_teff_k,
                default_rho_star_cgs=rho_star_cgs,
                default_parallax_mas=parallax_mas,
                gaia_client=gaia_client,
                http_client=http_client,
            )
            warnings.extend(h_warns)
            if star_cache is not None and not h_warns:
                star_cache.setdefault(int(tic_id), {})["host_params"] = dict(host_params)
    else:
        eff_rho = (
            float(rho_star_cgs)
            if rho_star_cgs is not None and rho_star_cgs > 0.0
            else (host_mass_msun / max(host_radius_rsun, 0.1) ** 3) * RHO_SUN_CGS
        )
        host_params = {
            "gaia_source_id": gaia_source_id,
            "tmag": float(tmag),
            "host_radius_rsun": float(host_radius_rsun),
            "host_radius_err_rsun": float(host_radius_err_rsun),
            "host_mass_msun": float(host_mass_msun),
            "host_logg": float(host_logg),
            "host_teff_k": float(host_teff_k),
            "rho_star_cgs": eff_rho,
            "parallax_mas": float(parallax_mas),
            "ruwe": None,
            "grvs_mag": None,
            "rv_scatter_kms": None,
        }

    eff_ra = float(host_params.get("ra_deg", ra_deg))
    eff_dec = float(host_params.get("dec_deg", dec_deg))
    eff_tmag = float(host_params["tmag"])
    eff_gid = host_params["gaia_source_id"]
    cone = (
        cfg.vetting.gaia_neighbor_search_bright_arcsec
        if eff_tmag < 8.0
        else cfg.vetting.gaia_neighbor_search_arcsec
    )
    obs_epoch_jy = 2018.5 + max(float(t0_btjd) - 1325.0, 0.0) / 365.25
    needed_dm = adaptive_blend_delta_mag(max(depth_ppm, 50.0))

    neighbors: list[GaiaNeighbor] = []
    queried_cone: float | None = None
    epoch_rv: GaiaEpochRV | None = None
    epoch_astro: GaiaEpochAstrometry | None = None
    epoch_phot: GaiaEpochPhotometry | None = None
    tpf_path: Path | None = None

    cached_star = star_cache.get(int(tic_id)) if star_cache is not None else None
    reuse_neighbors = (
        cached_star is not None
        and "neighbors" in cached_star
        and float(cached_star.get("neighbors_cone", 0.0)) >= float(cone)
        and float(cached_star.get("neighbors_dm", -1.0)) >= float(needed_dm)
        and abs(float(cached_star.get("neighbors_epoch", -1e9)) - obs_epoch_jy) < 0.5
    )
    reuse_datalink = cached_star is not None and cached_star.get("datalink_fetched", False)

    def _fetch_neighbors() -> tuple[list[GaiaNeighbor], float | None, list[str]]:
        if reuse_neighbors and cached_star is not None:
            return list(cached_star["neighbors"]), float(cached_star["neighbors_cone"]), []
        if offline or gaia_client is None:
            return [], None, []
        try:
            nb = gaia_client.query_neighbors(
                ra_deg=eff_ra,
                dec_deg=eff_dec,
                radius_arcsec=cone,
                target_gmag=eff_tmag,
                max_delta_mag=needed_dm,
                obs_epoch_jyear=obs_epoch_jy,
            )
            return nb, float(cone), []
        except Exception as exc:  # pylint: disable=broad-except
            return [], None, [f"Gaia neighbor cone query failed for TIC {tic_id}: {exc}"]

    def _fetch_datalink() -> tuple[
        GaiaEpochRV | None,
        GaiaEpochAstrometry | None,
        GaiaEpochPhotometry | None,
        str | None,
        list[str],
    ]:
        if reuse_datalink and cached_star is not None:
            return (
                cached_star.get("epoch_rv"),
                cached_star.get("epoch_astro"),
                cached_star.get("epoch_phot"),
                None,
                [],
            )
        if offline or gaia_client is None or eff_gid is None:
            return None, None, None, None, []
        if getattr(gaia_client, "datalink_circuit_open", False):
            reason = (
                "Gaia DR4 DataLink paused (circuit-breaker cooldown after repeated timeouts); "
                "epoch RV/astrometry/photometry checks skipped."
            )
            return None, None, None, reason, [f"{reason} (source_id={eff_gid})"]
        rv_p: GaiaEpochRV | None = None
        astro_p: GaiaEpochAstrometry | None = None
        phot_p: GaiaEpochPhotometry | None = None
        for ptype, attr in (
            ("epoch_rv", "rv"),
            ("epoch_astrometry", "astro"),
            ("epoch_photometry", "phot"),
        ):
            try:
                prod = gaia_client.fetch_epoch_product(eff_gid, ptype)  # type: ignore[arg-type]
                if attr == "rv" and isinstance(prod, GaiaEpochRV):
                    rv_p = prod
                elif attr == "astro" and isinstance(prod, GaiaEpochAstrometry):
                    astro_p = prod
                elif attr == "phot" and isinstance(prod, GaiaEpochPhotometry):
                    phot_p = prod
            except httpx.TransportError as exc:
                reason = (
                    f"Gaia DR4 DataLink transport timeout/error ({exc}); "
                    "epoch RV/astrometry/photometry checks incomplete."
                )
                return rv_p, astro_p, phot_p, reason, [f"{reason} (source_id={eff_gid})"]
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else 0
                if status_code in (429, 502, 503, 504):
                    reason = (
                        f"Gaia DR4 DataLink HTTP {status_code} service error ({exc}); "
                        "epoch RV/astrometry/photometry checks incomplete."
                    )
                    return rv_p, astro_p, phot_p, reason, [f"{reason} (source_id={eff_gid})"]
                logging.debug("Gaia DataLink %s unavailable for %s: %s", ptype, eff_gid, exc)
            except Exception as exc:  # pylint: disable=broad-except
                logging.debug("Gaia DataLink %s unavailable for %s: %s", ptype, eff_gid, exc)
        return rv_p, astro_p, phot_p, None, []

    def _fetch_tpf() -> tuple[Path | None, list[str]]:
        if offline or not fetch_tpf or tess_client is None or sector <= 0:
            return None, []
        try:
            return tess_client.fetch_tpf_path(tic_id=tic_id, sector=sector), []
        except Exception as exc:  # pylint: disable=broad-except
            return None, [f"TPF DIA fetch/parse failed for TIC {tic_id} S{sector}: {exc}"]

    datalink_unavail_reason: str | None = None
    if not offline and (gaia_client is not None or (fetch_tpf and tess_client is not None and sector > 0)):
        with futures.ThreadPoolExecutor(max_workers=3) as pool:
            f_nb = pool.submit(_fetch_neighbors)
            f_dl = pool.submit(_fetch_datalink)
            f_tpf = pool.submit(_fetch_tpf)

            neighbors, queried_cone, nb_warns = f_nb.result()
            epoch_rv, epoch_astro, epoch_phot, datalink_unavail_reason, dl_warns = f_dl.result()
            tpf_path, tpf_warns = f_tpf.result()
            warnings.extend(nb_warns)
            warnings.extend(dl_warns)
            warnings.extend(tpf_warns)

        if star_cache is not None:
            entry = star_cache.setdefault(int(tic_id), {})
            if queried_cone is not None and not reuse_neighbors:
                entry["neighbors"] = list(neighbors)
                entry["neighbors_cone"] = float(queried_cone)
                entry["neighbors_dm"] = float(needed_dm)
                entry["neighbors_epoch"] = float(obs_epoch_jy)
            if eff_gid is not None and not reuse_datalink and datalink_unavail_reason is None:
                entry["datalink_fetched"] = True
                entry["epoch_rv"] = epoch_rv
                entry["epoch_astro"] = epoch_astro
                entry["epoch_phot"] = epoch_phot

    tpf_cube = tpf_time = tpf_qual = diff_img = None
    target_col = 5.0
    target_row = 5.0
    nb_offsets: list[tuple[float, float]] | None = None

    if tpf_path is not None:
        try:
            tpf_cube, tpf_time, tpf_qual, target_col, target_row, nb_offsets = read_tpf_cube_and_wcs(
                tpf_path, ra_deg=eff_ra, dec_deg=eff_dec, neighbors=neighbors
            )
            diff_img = compute_tpf_diff_image(
                tpf_cube, tpf_time, t0_btjd=t0_btjd, duration_hours=duration_hours, quality=tpf_qual
            )
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"TPF DIA fetch/parse failed for TIC {tic_id} S{sector}: {exc}")

    if nb_offsets is None and neighbors:
        nb_offsets = _tangent_neighbor_offsets(eff_ra, eff_dec, neighbors)

    host_summary: dict[str, MetricValue] = {
        "tmag": float(host_params["tmag"]),
        "host_radius_rsun": float(host_params["host_radius_rsun"]),
        "host_mass_msun": float(host_params["host_mass_msun"]),
        "host_logg": float(host_params["host_logg"]),
        "host_teff_k": float(host_params["host_teff_k"]),
        "rho_star_cgs": float(host_params["rho_star_cgs"]),
        "parallax_mas": float(host_params["parallax_mas"]),
        "ruwe": host_params["ruwe"],
        "grvs_mag": host_params["grvs_mag"],
    }

    return CandidateTelemetry(
        tic_id=tic_id,
        ra_deg=eff_ra,
        dec_deg=eff_dec,
        gaia_source_id=eff_gid,
        tmag=float(host_params["tmag"]),
        host_radius_rsun=float(host_params["host_radius_rsun"]),
        host_radius_err_rsun=float(host_params["host_radius_err_rsun"]),
        host_mass_msun=float(host_params["host_mass_msun"]),
        host_logg=float(host_params["host_logg"]),
        host_teff_k=float(host_params["host_teff_k"]),
        rho_star_cgs=float(host_params["rho_star_cgs"]),
        parallax_mas=float(host_params["parallax_mas"]),
        ruwe=host_params["ruwe"],
        grvs_mag=host_params["grvs_mag"],
        rv_scatter_kms=host_params["rv_scatter_kms"],
        gaia_neighbors=neighbors,
        queried_cone_arcsec=queried_cone,
        epoch_rv=epoch_rv,
        epoch_astro=epoch_astro,
        epoch_phot=epoch_phot,
        target_col=target_col,
        target_row=target_row,
        tpf_cube=tpf_cube,
        tpf_time_btjd=tpf_time,
        tpf_quality=tpf_qual,
        diff_image=diff_img,
        neighbor_pixel_offsets=nb_offsets,
        host_summary=host_summary,
        datalink_unavailable_reason=datalink_unavail_reason,
        warnings=warnings,
    )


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
    rho_star_err_cgs: float | None = None,
    parallax_mas: float = 10.0,
    ruwe: float | None = None,
    hgca_chi2: float | None = None,
    grvs_mag: float | None = None,
    rv_scatter_kms: float | None = None,
    gaia_source_id: int | None = None,
    time_btjd: Sequence[float] | np.ndarray | None = None,
    flux: Sequence[float] | np.ndarray | None = None,
    flux_err: Sequence[float] | np.ndarray | None = None,
    quality: Sequence[int] | np.ndarray | None = None,
    raw_flux: Sequence[float] | np.ndarray | None = None,
    raw_time_btjd: Sequence[float] | np.ndarray | None = None,
    raw_quality: Sequence[int] | np.ndarray | None = None,
    raw_flux_full: Sequence[float] | np.ndarray | None = None,
    reported_snr_red: float | None = None,
    extra_sectors: Sequence[tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] | None = None,
    sap_bkg: Sequence[float] | np.ndarray | None = None,
    pos_corr1: Sequence[float] | np.ndarray | None = None,
    pos_corr2: Sequence[float] | np.ndarray | None = None,
    tpf_cube: np.ndarray | None = None,
    tpf_time_btjd: Sequence[float] | np.ndarray | None = None,
    tpf_quality: Sequence[int] | np.ndarray | None = None,
    target_col: float = 5.0,
    target_row: float = 5.0,
    ccd_events: Sequence[instrumental.CcdEvent] | None = None,
    camera: int = 1,
    ccd: int = 1,
    gaia_neighbors: Sequence[GaiaNeighbor] | None = None,
    queried_cone_arcsec: float | None = None,
    epoch_rv: GaiaEpochRV | None = None,
    epoch_astro: GaiaEpochAstrometry | None = None,
    epoch_phot: GaiaEpochPhotometry | None = None,
    archive_client: ArchiveClient | None = None,
    vizier_rows_by_catalog: dict[str, list[dict[str, Any]]] | None = None,
    allow_evolved: bool = False,
    has_high_res_imaging: bool = False,
    primary_author: str = "SPOC",
    secondary_lc: Any | None = None,
    crowdsap: float | None = None,
    tess_client: TessClient | None = None,
    cfg: config.PipelineConfig | None = None,
) -> tuple[list[CheckResult], physics.PeriodPosteriorResult]:
    """Execute deterministic Phase 3a + Phase 3b vetting checks with full telemetry."""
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

    # Use unfiltered raw timestamps & quality flags for quality/pointing checks when
    # supplied so Bit 6 Desat, Bit 12 Straylight, and QLP Bit 30 are never stripped.
    t_qual = np.asarray(raw_time_btjd, dtype=float) if raw_time_btjd is not None else t_arr
    if raw_quality is not None and len(raw_quality) == t_qual.size:
        q_qual = np.asarray(raw_quality, dtype=np.int64)
    elif len(q_arr) == t_qual.size:
        q_qual = q_arr
    else:
        q_qual = np.zeros(t_qual.size, dtype=np.int64)

    r_sat = instrumental.check_saturated_star_guard(tmag=tmag)
    is_sat = bool(r_sat.metrics.get("is_saturated", False))

    qual_flux = (
        raw_flux_full
        if (raw_flux_full is not None and len(raw_flux_full) == t_qual.size)
        else (raw_flux if (raw_flux is not None and len(raw_flux) == t_qual.size) else None)
    )
    results: list[CheckResult] = [
        instrumental.check_quality_and_pointing(
            time_btjd=t_qual,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            quality=q_qual,
            flux=qual_flux,
            sap_bkg=sap_bkg if (sap_bkg is not None and len(sap_bkg) == t_qual.size) else None,
            pos_corr1=pos_corr1 if (pos_corr1 is not None and len(pos_corr1) == t_qual.size) else None,
            pos_corr2=pos_corr2 if (pos_corr2 is not None and len(pos_corr2) == t_qual.size) else None,
            cfg=vet_cfg,
        ),
        r_sat,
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
    if has_photometry:
        raw_f_aligned = (
            raw_flux
            if (raw_flux is not None and len(raw_flux) == t_arr.size)
            else None
        )
        results.append(
            instrumental.check_gap_and_ramp(
                time_btjd=t_arr,
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                depth_ppm=depth_ppm,
                raw_flux=raw_f_aligned,
                raw_time_btjd=raw_time_btjd,
                raw_quality=raw_quality,
                cfg=vet_cfg,
            )
        )
        results.append(
            instrumental.check_red_noise_snr(
                time_btjd=t_arr,
                detrended_flux=f_arr,
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                flux_err=fe_arr,
                reported_snr_red=reported_snr_red,
                cfg=vet_cfg,
            )
        )
        results.append(
            physics.check_stellar_rotation(
                time_btjd=t_arr,
                raw_flux=raw_f_aligned if raw_f_aligned is not None else f_arr,
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                depth_ppm=depth_ppm,
                extra_sectors=extra_sectors,
                cfg=vet_cfg,
            )
        )

    neighbors_list = list(gaia_neighbors) if gaia_neighbors is not None else []
    r_blend = pixel_vet.check_gaia_blend_budget(
        target_tmag=tmag,
        observed_depth_ppm=depth_ppm,
        neighbors=neighbors_list,
        target_source_id=gaia_source_id,
        queried_cone_arcsec=queried_cone_arcsec,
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
        cube_arr = np.asarray(tpf_cube, dtype=float)
        prf = pixel_vet.load_tess_prf_model(
            camera=camera,
            ccd=ccd,
            col_pix=target_col,
            row_pix=target_row,
            sector=sector if sector > 0 else None,
        )
        r_dia = pixel_vet.compute_difference_image_centroid(
            flux_cube=cube_arr,
            time_btjd=tpf_time_btjd,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            target_col=target_col,
            target_row=target_row,
            quality=tpf_quality,
            prf_model=prf,
            is_saturated=is_sat,
            cfg=vet_cfg,
        )
        results.append(r_dia)
        cs = r_dia.metrics.get("centroid_offset_sigma")
        centroid_sigma = float(cs) if cs is not None else None

        # Phase 0 automated pixel falsification gates (multi-aperture/sky-ring & co-moving drift).
        results.append(
            pixel_vet.check_multi_aperture_and_sky_ring(
                flux_cube=cube_arr,
                time_btjd=tpf_time_btjd,
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                target_col=target_col,
                target_row=target_row,
                quality=tpf_quality,
                is_saturated=is_sat,
                reported_depth_ppm=depth_ppm,
                cfg=vet_cfg,
            )
        )
        results.append(
            pixel_vet.check_comoving_field_centroid(
                flux_cube=cube_arr,
                time_btjd=tpf_time_btjd,
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                target_col=target_col,
                target_row=target_row,
                quality=tpf_quality,
                is_saturated=is_sat,
                cfg=vet_cfg,
            )
        )

    # Cross-pipeline consistency gate (SPOC vs QLP vs TGLC) for surviving candidates.
    eff_crowdsap = crowdsap
    if eff_crowdsap is None and secondary_lc is not None:
        eff_crowdsap = getattr(secondary_lc, "crowdsap", None)
    if secondary_lc is not None:
        results.append(
            instrumental.check_cross_pipeline_consistency(
                t0_btjd=t0_btjd,
                duration_hours=duration_hours,
                primary_depth_ppm=depth_ppm,
                primary_author=primary_author,
                secondary_time_btjd=secondary_lc.time_btjd,
                secondary_flux=secondary_lc.flux,
                secondary_flux_err=secondary_lc.flux_err,
                secondary_quality=secondary_lc.quality,
                secondary_author=secondary_lc.author,
                crowdsap=eff_crowdsap,
            )
        )
    elif tess_client is not None and sector > 0 and aggregate_status(results) != "FAIL":
        r_xpipe = instrumental.check_cross_pipeline_consistency(
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            primary_depth_ppm=depth_ppm,
            primary_author=primary_author,
            tess_client=tess_client,
            tic_id=tic_id,
            sector=sector,
            crowdsap=eff_crowdsap,
        )
        if r_xpipe.metrics.get("secondary_available"):
            results.append(r_xpipe)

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
                "Photometry absent; skipped Mandel-Agol fit and estimated "
                f"Rp={rp_fit:.2f} R_J analytically from depth_ppm={depth_ppm:.0f}."
            ),
        )
    results.append(r_morph)

    eff_rho_err = (
        float(rho_star_err_cgs) if rho_star_err_cgs is not None else 0.1 * float(rho_star_cgs)
    )
    period_post, r_period = physics.compute_period_posterior(
        t14_hours=t14_fit,
        t14_err_hours=max(0.5, 0.05 * t14_fit),
        depth_ppm=depth_ppm,
        k=k_fit,
        b_est=b_fit,
        rho_star_cgs=rho_star_cgs,
        rho_star_err_cgs=eff_rho_err,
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
            rho_star_stellar_err_cgs=eff_rho_err,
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
        rv_scatter_kms=rv_scatter_kms,
        grvs_mag=grvs_mag,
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
    # Do not leak an unreliable/guarded (WARN-downgraded: saturated, low diff-image SNR,
    # or >= 3-sigma non-FAIL) centroid offset into FPP, matching Skeptic unreliable-centroid policy.
    eff_centroid_sigma = centroid_sigma
    if eff_centroid_sigma is not None and r_dia.status != "FAIL":
        dia_snr = r_dia.metrics.get("diff_image_snr")
        dia_sat = bool(r_dia.metrics.get("is_saturated", False))
        dia_pix = r_dia.metrics.get("centroid_offset_pix")
        dia_unreliable = (
            eff_centroid_sigma >= 3.0
            or (
                r_dia.status == "WARN"
                and (
                    dia_sat
                    or (isinstance(dia_snr, (int, float)) and float(dia_snr) < 6.0)
                    or (
                        isinstance(dia_snr, (int, float))
                        and isinstance(dia_pix, (int, float))
                        and float(dia_pix) < 1.0
                        and float(dia_snr) < 10.0
                    )
                )
            )
        )
        if dia_unreliable:
            eff_centroid_sigma = None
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
            secondary_status=r_sec.status,
            v_shaped=v_shaped,
            has_high_res_imaging=has_high_res_imaging,
            centroid_offset_sigma=eff_centroid_sigma,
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


def build_chromaticity_and_packet_summaries(
    depth_ppm: float,
    host_teff_k: float,
    checks: Sequence[CheckResult],
    telemetry: CandidateTelemetry | None = None,
) -> tuple[list[dossier_mod.ChromaticityPrediction], dict[str, MetricValue], dict[str, float], str]:
    """Compute chromaticity table, flat Skeptic host/chromaticity summaries & archival exclusion summary."""
    morph_chk = next((c for c in checks if c.name == "transit_fit_morphology"), None)
    b_fit = float(morph_chk.metrics.get("impact_parameter_b") or 0.3) if morph_chk else 0.3
    chrom = dossier_mod.compute_chromaticity_predictions(
        depth_ppm=depth_ppm,
        host_teff_k=host_teff_k,
        impact_parameter_b=b_fit,
    )
    g_pred = next((c for c in chrom if c.band_name == "g'"), None)
    z_pred = next((c for c in chrom if c.band_name == "z'"), None)
    chrom_summary: dict[str, float] = {}
    if g_pred is not None:
        chrom_summary["g_planet_ppm"] = float(g_pred.planet_depth_ppm)
        chrom_summary["g_eb_ppm"] = float(g_pred.eb_depth_ppm)
        chrom_summary["g_discriminator"] = float(g_pred.delta_depth_over_depth)
    if z_pred is not None:
        chrom_summary["z_planet_ppm"] = float(z_pred.planet_depth_ppm)
        chrom_summary["z_eb_ppm"] = float(z_pred.eb_depth_ppm)
        chrom_summary["z_discriminator"] = float(z_pred.delta_depth_over_depth)
    if g_pred is not None and z_pred is not None:
        chrom_summary["gz_eb_color_ppm"] = float(abs(z_pred.eb_depth_ppm - g_pred.eb_depth_ppm))

    host_summary: dict[str, MetricValue] = dict(telemetry.host_summary) if telemetry else {}
    tmag_val = float(telemetry.tmag) if telemetry else 10.0
    surveys = recommended_archives_for_target(target_mag=tmag_val, observed_depth_ppm=depth_ppm)
    survey_names = ", ".join(s.name for s in surveys[:4]) if surveys else "None unsaturated/sensitive"
    arch_summary = f"SNR-aware archives (T={tmag_val:.2f}, d={depth_ppm:.0f} ppm): {survey_names}"
    return chrom, host_summary, chrom_summary, arch_summary


def render_candidate_dossier_bundle(
    dossier: dossier_mod.DossierData,
    output_dir: str | Path,
    time_btjd: Sequence[float] | np.ndarray | None = None,
    raw_flux: Sequence[float] | np.ndarray | None = None,
    detrended_flux: Sequence[float] | np.ndarray | None = None,
    flux_err: Sequence[float] | np.ndarray | None = None,
    model_flux: Sequence[float] | np.ndarray | None = None,
    quality: Sequence[int] | np.ndarray | None = None,
    diff_image: np.ndarray | None = None,
    target_col: float = 5.0,
    target_row: float = 5.0,
    centroid_col: float | None = None,
    centroid_row: float | None = None,
    centroid_err_col: float = 0.05,
    centroid_err_row: float = 0.05,
    gaia_neighbors: Sequence[GaiaNeighbor] = (),
    neighbor_pixel_offsets: Sequence[tuple[float, float]] | None = None,
    period_posterior: physics.PeriodPosteriorResult | None = None,
    p_circular_days: float | None = None,
) -> dict[str, str]:
    """Render populated 4-panel PNG, HTML/MD dossier, and ExoFOP/RNAAS exports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_name = f"{dossier.candidate_id}_4panel.png"

    # Extract real DIA centroid + Gaia DR4 companion mass upper limits from check metrics
    dia_chk = next((c for c in dossier.checks if c.name == "difference_image_centroid"), None)
    if dia_chk is not None:
        if centroid_col is None and dia_chk.metrics.get("centroid_col") is not None:
            centroid_col = float(dia_chk.metrics["centroid_col"])  # type: ignore[arg-type]
        if centroid_row is None and dia_chk.metrics.get("centroid_row") is not None:
            centroid_row = float(dia_chk.metrics["centroid_row"])  # type: ignore[arg-type]
        if dia_chk.metrics.get("target_col") is not None:
            target_col = float(dia_chk.metrics["target_col"])  # type: ignore[arg-type]
        if dia_chk.metrics.get("target_row") is not None:
            target_row = float(dia_chk.metrics["target_row"])  # type: ignore[arg-type]

    rv_chk = next((c for c in dossier.checks if c.name == "gaia_epoch_rv"), None)
    astro_chk = next((c for c in dossier.checks if c.name == "gaia_epoch_astrometry"), None)
    rv_upper_ms = 200.0
    if rv_chk is not None and rv_chk.metrics.get("rv_scatter_kms") is not None:
        scat_kms = float(rv_chk.metrics["rv_scatter_kms"])  # type: ignore[arg-type]
        rv_upper_ms = max(25.0, scat_kms * 1000.0 * math.sqrt(2.0))
    astro_a0_mas = 0.25
    if astro_chk is not None and astro_chk.metrics.get("ruwe") is not None:
        ruwe_v = float(astro_chk.metrics["ruwe"])  # type: ignore[arg-type]
        astro_a0_mas = max(0.10, 0.20 * max(ruwe_v, 1.0))

    if p_circular_days is None and period_posterior is not None:
        try:
            rho_chk = next((c for c in dossier.checks if c.name == "rho_star_consistency"), None)
            morph_chk = next((c for c in dossier.checks if c.name == "transit_fit_morphology"), None)
            rho_s = float(rho_chk.metrics.get("rho_star_stellar_cgs") or RHO_SUN_CGS) if rho_chk else RHO_SUN_CGS
            k_s = float(morph_chk.metrics.get("k_ratio") or math.sqrt(max(dossier.depth_ppm * 1e-6, 1e-6))) if morph_chk else 0.1
            b_s = float(morph_chk.metrics.get("impact_parameter_b") or 0.2) if morph_chk else 0.2
            p_circular_days = physics.estimate_period_from_duration(
                t14_hours=dossier.duration_hours,
                rho_star_cgs=rho_s,
                k=k_s,
                b=b_s,
            )
        except Exception:  # pylint: disable=broad-except
            p_circular_days = period_posterior.p50_days

    mass_curve = dossier_mod.compute_companion_mass_limit_curve(
        host_mass_msun=dossier.host_mass_msun,
        parallax_mas=dossier.parallax_mas,
        rv_upper_semi_amp_ms=rv_upper_ms,
        astro_upper_a0_mas=astro_a0_mas,
        archival_summary=dossier.archival_summary,
    )

    png_path = dossier_mod.render_four_panel_png(
        output_path=out_dir / png_name,
        candidate_id=dossier.candidate_id,
        t0_btjd=dossier.t0_btjd,
        duration_hours=dossier.duration_hours,
        depth_ppm=dossier.depth_ppm,
        time_btjd=time_btjd,
        raw_flux=raw_flux,
        detrended_flux=detrended_flux,
        flux_err=flux_err,
        model_flux=model_flux,
        quality=quality,
        diff_image=diff_image,
        target_col=target_col,
        target_row=target_row,
        centroid_col=centroid_col,
        centroid_row=centroid_row,
        centroid_err_col=centroid_err_col,
        centroid_err_row=centroid_err_row,
        gaia_neighbors=gaia_neighbors,
        neighbor_pixel_offsets=neighbor_pixel_offsets,
        period_posterior=period_posterior,
        p_circular_days=p_circular_days,
        duotransit_aliases=dossier.duotransit_aliases_days,
        mass_limit_curve=mass_curve,
    )
    chrom = dossier.chromaticity or dossier_mod.compute_chromaticity_predictions(
        depth_ppm=dossier.depth_ppm,
        host_teff_k=dossier.host_teff_k,
    )
    enriched = dossier.model_copy(
        update={
            "four_panel_png_path": png_name,
            "chromaticity": chrom,
            "created_utc": dossier.created_utc
            or datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
    )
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


class CampaignCheckpoint:
    """Crash-safe JSON checkpoint & blinded survivor packet exporter for long campaigns."""

    def __init__(self, checkpoint_path: Path, survivor_packets_path: Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.survivor_packets_path = Path(survivor_packets_path)
        self.completed_keys: set[str] = set()
        self.survivor_packets: list[dict[str, Any]] = []
        self._seen_survivor_ids: set[str] = set()
        self.counters: dict[str, int] = {}
        self.hits: list[dict[str, Any]] = []
        self._seen_hit_ids: set[str] = set()

    def load(self) -> None:
        if self.checkpoint_path.exists():
            try:
                data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                self.completed_keys = set(str(k) for k in data.get("completed_keys", []))
                raw_cnt = data.get("counters")
                if isinstance(raw_cnt, dict):
                    self.counters = {str(k): int(v) for k, v in raw_cnt.items()}
                raw_hits = data.get("hits")
                if isinstance(raw_hits, list):
                    self.hits = [h for h in raw_hits if isinstance(h, dict)]
                    self._seen_hit_ids = {
                        str(h.get("candidate_id")) for h in self.hits if h.get("candidate_id")
                    }
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning(
                    "Corrupt or unreadable checkpoint %s (%s); starting fresh.",
                    self.checkpoint_path,
                    exc,
                )
                self.completed_keys = set()
                self.counters = {}
                self.hits = []
                self._seen_hit_ids = set()
        if self.survivor_packets_path.exists():
            try:
                pkts = json.loads(self.survivor_packets_path.read_text(encoding="utf-8"))
                if isinstance(pkts, list):
                    self.survivor_packets = pkts
                    self._seen_survivor_ids = {
                        str(p.get("candidate_id")) for p in pkts if isinstance(p, dict)
                    }
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning(
                    "Corrupt or unreadable survivor packets %s (%s); starting fresh.",
                    self.survivor_packets_path,
                    exc,
                )
                self.survivor_packets = []
                self._seen_survivor_ids = set()

    def is_done(self, key: str) -> bool:
        return str(key) in self.completed_keys

    def mark_done(self, key: str) -> None:
        self.completed_keys.add(str(key))

    def add_hit(self, hit_dict: dict[str, Any]) -> None:
        cid = str(hit_dict.get("candidate_id", ""))
        if cid and cid not in self._seen_hit_ids:
            self._seen_hit_ids.add(cid)
            self.hits.append(hit_dict)

    def add_survivor_packet(self, packet_dict: dict[str, Any]) -> None:
        cid = str(packet_dict.get("candidate_id", ""))
        if cid and cid not in self._seen_survivor_ids:
            self._seen_survivor_ids.add(cid)
            self.survivor_packets.append(packet_dict)

    def flush(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_cp = self.checkpoint_path.with_suffix(".json.tmp")
        tmp_cp.write_text(
            json.dumps(
                {
                    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "n_completed": len(self.completed_keys),
                    "completed_keys": sorted(self.completed_keys),
                    "counters": self.counters,
                    "hits": self.hits,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp_cp.replace(self.checkpoint_path)

        self.survivor_packets_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_sp = self.survivor_packets_path.with_suffix(".json.tmp")
        tmp_sp.write_text(json.dumps(self.survivor_packets, indent=2), encoding="utf-8")
        tmp_sp.replace(self.survivor_packets_path)


def extract_other_sector_raw_series(
    best_by_sec: dict[int, Any],
    current_sector: int,
    max_extra: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract quality-filtered `(time_btjd, raw_flux)` arrays from other sectors of the same star."""
    from exomono.data import tess as tess_mod

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for sec, lc in sorted(best_by_sec.items()):
        if int(sec) == int(current_sector):
            continue
        t_raw = np.asarray(lc.time_btjd, dtype=float)
        f_raw = np.asarray(lc.flux, dtype=float)
        q_raw = (
            np.asarray(lc.quality, dtype=np.int64)
            if len(lc.quality) == len(t_raw)
            else np.zeros_like(t_raw, dtype=np.int64)
        )
        ok = tess_mod.quality_good_mask(q_raw) & np.isfinite(t_raw) & np.isfinite(f_raw) & (f_raw > 0.0)
        if int(np.sum(ok)) >= 25:
            out.append((t_raw[ok], f_raw[ok]))
            if len(out) >= max_extra:
                break
    return out


def run_fast_prefilter_checks(
    tic_id: int,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    sector: int,
    time_btjd: Sequence[float] | np.ndarray,
    flux: Sequence[float] | np.ndarray,
    flux_err: Sequence[float] | np.ndarray | None = None,
    quality: Sequence[int] | np.ndarray | None = None,
    raw_flux: Sequence[float] | np.ndarray | None = None,
    raw_time_btjd: Sequence[float] | np.ndarray | None = None,
    raw_quality: Sequence[int] | np.ndarray | None = None,
    raw_flux_full: Sequence[float] | np.ndarray | None = None,
    reported_snr_red: float | None = None,
    extra_sectors: Sequence[tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] | None = None,
    sap_bkg: Sequence[float] | np.ndarray | None = None,
    pos_corr1: Sequence[float] | np.ndarray | None = None,
    pos_corr2: Sequence[float] | np.ndarray | None = None,
    ccd_events: Sequence[instrumental.CcdEvent] | None = None,
    camera: int = 1,
    ccd: int = 1,
    host_radius_rsun: float | None = None,
    cfg: config.PipelineConfig | None = None,
) -> tuple[list[CheckResult], CheckStatus]:
    """Run fast zero-network kill-switches before heavy TPF / Gaia DataLink downloads.

    Uses unfiltered `raw_time_btjd`/`raw_quality` (when supplied) so `FLAG_DESAT`
    momentum dumps and severe quality flags are never stripped prior to inspection.
    Only runs the `Rp > max_planet_radius_rjup` morphology kill-switch when the true
    `host_radius_rsun` is explicitly known (avoiding false rejection of giant planets
    around small M-dwarfs).
    """
    cfg = cfg or config.PipelineConfig()
    vet_cfg = cfg.vetting
    t_arr = np.asarray(time_btjd, dtype=float)
    f_arr = np.asarray(flux, dtype=float)
    fe_arr = (
        np.asarray(flux_err, dtype=float)
        if flux_err is not None and len(flux_err) == t_arr.size
        else np.full_like(t_arr, 5e-4)
    )
    t_qual = np.asarray(raw_time_btjd, dtype=float) if raw_time_btjd is not None else t_arr
    if raw_quality is not None and len(raw_quality) == t_qual.size:
        q_qual = np.asarray(raw_quality, dtype=np.int64)
    elif quality is not None and len(quality) == t_qual.size:
        q_qual = np.asarray(quality, dtype=np.int64)
    else:
        q_qual = np.zeros(t_qual.size, dtype=np.int64)

    raw_f_aligned = (
        raw_flux
        if (raw_flux is not None and len(raw_flux) == t_arr.size)
        else None
    )
    qual_flux = (
        raw_flux_full
        if (raw_flux_full is not None and len(raw_flux_full) == t_qual.size)
        else (raw_flux if (raw_flux is not None and len(raw_flux) == t_qual.size) else None)
    )
    checks: list[CheckResult] = [
        instrumental.check_quality_and_pointing(
            time_btjd=t_qual,
            quality=q_qual,
            flux=qual_flux,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            sap_bkg=sap_bkg if (sap_bkg is not None and len(sap_bkg) == t_qual.size) else None,
            pos_corr1=pos_corr1 if (pos_corr1 is not None and len(pos_corr1) == t_qual.size) else None,
            pos_corr2=pos_corr2 if (pos_corr2 is not None and len(pos_corr2) == t_qual.size) else None,
            cfg=vet_cfg,
        ),
        instrumental.check_gap_and_ramp(
            time_btjd=t_arr,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            depth_ppm=depth_ppm,
            raw_flux=raw_f_aligned,
            raw_time_btjd=raw_time_btjd,
            raw_quality=raw_quality,
            cfg=vet_cfg,
        ),
        instrumental.check_red_noise_snr(
            time_btjd=t_arr,
            detrended_flux=f_arr,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            flux_err=fe_arr,
            reported_snr_red=reported_snr_red,
            cfg=vet_cfg,
        ),
        physics.check_stellar_rotation(
            time_btjd=t_arr,
            raw_flux=raw_f_aligned if raw_f_aligned is not None else f_arr,
            t0_btjd=t0_btjd,
            duration_hours=duration_hours,
            depth_ppm=depth_ppm,
            extra_sectors=extra_sectors,
            cfg=vet_cfg,
        ),
    ]
    if ccd_events is not None:
        checks.append(
            instrumental.check_ccd_coincidence(
                t0_btjd=t0_btjd,
                sector=sector,
                camera=camera,
                ccd=ccd,
                batch_events=ccd_events,
                target_tic_id=tic_id,
            )
        )
    # Only apply the morphology radius kill-switch when the true host radius is known
    # (never assume 1.0 R_sun, which would kill 1 R_J planets around small M-dwarfs!).
    if host_radius_rsun is not None and host_radius_rsun > 0.0 and depth_ppm >= 120000.0:
        checks.append(
            physics.fit_transit_morphology(
                time_btjd=t_arr,
                flux=f_arr,
                t0_init=t0_btjd,
                duration_init_hr=duration_hours,
                depth_init_ppm=depth_ppm,
                flux_err=fe_arr,
                host_radius_rsun=host_radius_rsun,
                is_monotransit=True,
                cfg=vet_cfg,
            )
        )
    return checks, aggregate_status(checks)


class FullChainInjectionTrial(BaseModel):
    """Outcome of a single end-to-end synthetic transit injection trial."""

    trial_id: int
    duration_hours: float
    depth_ppm: float
    impact_parameter_b: float
    injected_t0_btjd: float
    mf_detected: bool
    mf_snr_red: float | None = None
    gauntlet_status: str | None = None
    failed_guards: list[str] = Field(default_factory=list)


class FullChainAuditReport(BaseModel):
    """End-to-end detrend + matched_filter + vetting gauntlet recall calibration report."""

    created_utc: str
    n_injections: int
    n_mf_detected: int
    n_gauntlet_survived: int
    mf_recall: float
    end_to_end_recall: float
    snr_gt_10_detected: int
    snr_gt_10_survived: int
    snr_gt_10_recall: float
    per_guard_fail_counts: dict[str, int] = Field(default_factory=dict)
    per_guard_fail_rates: dict[str, float] = Field(default_factory=dict)
    trials: list[FullChainInjectionTrial] = Field(default_factory=list)


def run_full_chain_injection_recovery(
    lightcurves: Sequence[tuple[np.ndarray, np.ndarray]],
    n_injections: int = 250,
    duration_range_hours: tuple[float, float] = (3.0, 36.0),
    depth_range_ppm: tuple[float, float] = (500.0, 5000.0),
    min_snr: float = 6.5,
    cfg: config.PipelineConfig | None = None,
    seed: int = 2026,
    extra_contexts: Sequence[dict[str, Any]] | None = None,
) -> FullChainAuditReport:
    """Inject synthetic Mandel-Agol transits into real TESS light curves and run the FULL chain.

    Exercises `detrend_lightcurve` -> `scan_single_transits` -> `run_vetting_gauntlet_for_candidate`
    (offline, zero-network) to measure true end-to-end recall and per-guard false-rejection rates.
    When `extra_contexts` is provided (1:1 aligned with `lightcurves`), also exercises raw quality
    flags, TPF pixel vetting (injecting the same transit onto the target PRF in the TPF cube),
    and cross-pipeline consistency (injecting the transit into the secondary pipeline LC).
    """
    from exomono.detect import detrend as det_mod
    from exomono.detect import matched_filter as mf_mod

    cfg = cfg or config.PipelineConfig()
    if not lightcurves:
        raise ValueError("lightcurves must contain at least one (time_btjd, flux) pair.")

    rng = np.random.default_rng(seed)
    n_inj = max(1, int(n_injections))
    dur_lo, dur_hi = float(duration_range_hours[0]), float(duration_range_hours[1])
    dep_lo, dep_hi = float(depth_range_ppm[0]), float(depth_range_ppm[1])

    # Pre-clean supplied light curves once so each trial selects a valid interior epoch.
    clean_lcs: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    for idx_lc, (t_raw, f_raw) in enumerate(lightcurves):
        t_a = np.asarray(t_raw, dtype=float)
        f_a = np.asarray(f_raw, dtype=float)
        ok = np.isfinite(t_a) & np.isfinite(f_a) & (f_a > 0.0)
        if int(np.sum(ok)) < 100:
            continue
        ord_i = np.argsort(t_a[ok])
        t_c = t_a[ok][ord_i]
        f_c = f_a[ok][ord_i]
        med_f = float(np.median(f_c))
        if med_f > 0.0 and float(t_c[-1] - t_c[0]) >= 5.0:
            ctx = (
                dict(extra_contexts[idx_lc])
                if (extra_contexts is not None and idx_lc < len(extra_contexts))
                else {}
            )
            clean_lcs.append((t_c, f_c / med_f, ctx))
    if not clean_lcs:
        raise ValueError("No valid light curves with >= 100 finite cadences and >= 5 d baseline.")

    trials: list[FullChainInjectionTrial] = []
    per_guard_fails: dict[str, int] = {}
    n_mf_det = 0
    n_survived = 0
    n_snr10_det = 0
    n_snr10_surv = 0

    for trial_idx in range(n_inj):
        t_lc, f_lc, ctx = clean_lcs[int(rng.integers(0, len(clean_lcs)))]
        dur_h = float(np.exp(rng.uniform(math.log(dur_lo), math.log(dur_hi))))
        dep_ppm = float(np.exp(rng.uniform(math.log(dep_lo), math.log(dep_hi))))
        b_imp = float(rng.uniform(0.0, 0.65))
        dur_d = dur_h / 24.0

        # Pick an interior epoch with >= 1.5 d margin from segment edges and continuous coverage.
        margin = max(1.5, 1.2 * dur_d)
        lo_t = float(t_lc[0]) + margin
        hi_t = float(t_lc[-1]) - margin
        if hi_t <= lo_t:
            lo_t = float(t_lc[0]) + 0.5 * dur_d
            hi_t = float(t_lc[-1]) - 0.5 * dur_d

        raw_t_ctx = ctx.get("raw_time_btjd")
        raw_q_ctx = ctx.get("raw_quality")
        desat_times = np.array([], dtype=float)
        stray_times = np.array([], dtype=float)
        if raw_t_ctx is not None and raw_q_ctx is not None and len(raw_t_ctx) == len(raw_q_ctx):
            rt_a = np.asarray(raw_t_ctx, dtype=float)
            rq_a = np.asarray(raw_q_ctx, dtype=np.int64)
            fin_rt = np.isfinite(rt_a)
            desat_times = rt_a[fin_rt & ((rq_a & FLAG_DESAT) != 0)]
            stray_times = rt_a[fin_rt & ((rq_a & (FLAG_STRAYLIGHT | FLAG_QLP_LOW_PRECISION)) != 0)]

        t0_inj = float(rng.uniform(lo_t, hi_t))
        for _ in range(30):
            cand_t0 = float(rng.uniform(lo_t, hi_t))
            in_pts = t_lc[np.abs(t_lc - cand_t0) <= 0.5 * dur_d]
            if in_pts.size < 6 or (in_pts.size >= 2 and float(np.max(np.diff(in_pts))) >= 0.10):
                continue
            # Also require clean margins around cand_t0 (avoiding mid-sector downlink gaps & Bit 6 desat).
            wing_pts = t_lc[np.abs(t_lc - cand_t0) <= 0.5 * dur_d + 0.35]
            if wing_pts.size >= 2 and float(np.max(np.diff(wing_pts))) >= 0.15:
                continue
            if desat_times.size > 0 and bool(
                np.any(np.abs(desat_times - cand_t0) <= 0.5 * dur_d + 0.15)
            ):
                continue
            if stray_times.size > 0:
                n_stray_in = int(np.sum(np.abs(stray_times - cand_t0) <= 0.5 * dur_d))
                if n_stray_in >= max(1, int(0.4 * in_pts.size)):
                    continue
            t0_inj = cand_t0
            break

        # Inject a physical quadratic limb-darkened Mandel-Agol transit.
        k_inj = math.sqrt(dep_ppm * 1e-6)
        half_chord = math.sqrt(max((1.0 + k_inj) ** 2 - b_imp ** 2, 1e-6))

        def _transit_model_on(t_eval: np.ndarray) -> np.ndarray:
            x_sky = half_chord * ((t_eval - t0_inj) / (0.5 * dur_d))
            z_grid = np.hypot(x_sky, b_imp)
            return physics.mandel_agol_quad_flux(z_grid, k=k_inj, u1=0.35, u2=0.25)

        model_f = _transit_model_on(t_lc)
        f_inj = f_lc * model_f

        det = det_mod.detrend_lightcurve(t_lc, f_inj, cfg=cfg.detrend)
        hits = mf_mod.scan_single_transits(
            time_btjd=det.time_btjd,
            detrended_flux=det.detrended_flux,
            cfg=cfg.matched_filter,
            tic_id=900000 + trial_idx,
            sector=1,
            min_snr=min_snr,
            search_window_btjd=(t0_inj - max(1.0, dur_d), t0_inj + max(1.0, dur_d)),
        )
        tol_d = max(0.5 * dur_d, 0.25)
        matched = [h for h in hits if abs(h.t0_btjd - t0_inj) <= tol_d]
        if not matched:
            trials.append(
                FullChainInjectionTrial(
                    trial_id=trial_idx,
                    duration_hours=dur_h,
                    depth_ppm=dep_ppm,
                    impact_parameter_b=b_imp,
                    injected_t0_btjd=t0_inj,
                    mf_detected=False,
                )
            )
            continue

        best_h = max(matched, key=lambda h: h.snr_red)
        n_mf_det += 1
        is_snr10 = float(best_h.snr_red) >= 10.0
        if is_snr10:
            n_snr10_det += 1

        df_p2p = np.diff(det.detrended_flux)
        sig_est = (
            1.4826 * float(np.median(np.abs(df_p2p - np.median(df_p2p)))) / math.sqrt(2.0)
            if df_p2p.size >= 4
            else 5e-4
        )
        fe_est = np.full_like(det.time_btjd, max(sig_est, 1e-5))

        # Optional TPF injection onto the target PRF so DIA & multi-aperture/co-moving checks execute.
        tpf_cube_inj = None
        tpf_t = ctx.get("tpf_time_btjd")
        tpf_q = ctx.get("tpf_quality")
        t_col = float(ctx.get("target_col", 5.0))
        t_row = float(ctx.get("target_row", 5.0))
        if ctx.get("tpf_cube") is not None and tpf_t is not None:
            base_cube = np.asarray(ctx["tpf_cube"], dtype=float)
            tpf_t_arr = np.asarray(tpf_t, dtype=float)
            if base_cube.ndim == 3 and base_cube.shape[0] == tpf_t_arr.size:
                n_r, n_c = base_cube.shape[1], base_cube.shape[2]
                cc, rr = np.meshgrid(np.arange(n_c, dtype=float), np.arange(n_r, dtype=float))
                prf = pixel_vet.GaussianPrfModel()
                prf_stamp = prf.evaluate(cc, rr, t_col, t_row)
                c0, r0 = int(np.clip(round(t_col), 0, n_c - 1)), int(np.clip(round(t_row), 0, n_r - 1))
                med_cube = np.nanmedian(base_cube, axis=0)
                sky_lvl = float(np.nanpercentile(med_cube, 20.0)) if np.any(np.isfinite(med_cube)) else 0.0
                ap3 = med_cube[max(0, r0 - 1):min(n_r, r0 + 2), max(0, c0 - 1):min(n_c, c0 + 2)] - sky_lvl
                star_flux = float(np.nansum(np.maximum(ap3, 0.0)))
                mod_tpf = _transit_model_on(tpf_t_arr)
                delta_tpf = (1.0 - mod_tpf)[:, None, None] * (star_flux * prf_stamp[None, :, :])
                tpf_cube_inj = base_cube - delta_tpf

        # Optional secondary pipeline LC injection for cross-pipeline consistency coverage.
        sec_lc_inj = None
        raw_sec_lc = ctx.get("secondary_lc")
        if raw_sec_lc is not None:
            st = np.asarray(raw_sec_lc.time_btjd, dtype=float)
            sf = np.asarray(raw_sec_lc.flux, dtype=float)
            mod_sec = _transit_model_on(st)
            sec_lc_inj = raw_sec_lc.model_copy(update={"flux": (sf * mod_sec).tolist()})

        checks, _post = run_vetting_gauntlet_for_candidate(
            tic_id=900000 + trial_idx,
            t0_btjd=best_h.t0_btjd,
            duration_hours=best_h.duration_hours,
            depth_ppm=best_h.depth_ppm,
            sector=1,
            tmag=float(ctx.get("tmag", 10.0)),
            host_radius_rsun=float(ctx.get("host_radius_rsun", 1.0)),
            host_mass_msun=float(ctx.get("host_mass_msun", 1.0)),
            host_logg=float(ctx.get("host_logg", 4.44)),
            host_teff_k=float(ctx.get("host_teff_k", 5778.0)),
            rho_star_cgs=float(ctx.get("rho_star_cgs", RHO_SUN_CGS)),
            time_btjd=det.time_btjd,
            flux=det.detrended_flux,
            flux_err=fe_est,
            raw_flux=det.raw_flux,
            raw_time_btjd=ctx.get("raw_time_btjd", t_lc),
            raw_quality=ctx.get("raw_quality"),
            raw_flux_full=ctx.get("raw_flux"),
            reported_snr_red=best_h.snr_red,
            tpf_cube=tpf_cube_inj,
            tpf_time_btjd=tpf_t if tpf_cube_inj is not None else None,
            tpf_quality=tpf_q if tpf_cube_inj is not None else None,
            target_col=t_col,
            target_row=t_row,
            primary_author=str(ctx.get("primary_author", "SPOC")),
            secondary_lc=sec_lc_inj,
            crowdsap=ctx.get("crowdsap"),
            gaia_neighbors=[],
            vizier_rows_by_catalog={},
            cfg=cfg,
        )
        agg = aggregate_status(checks)
        failed = [c.name for c in checks if c.status == "FAIL"]
        for gname in failed:
            per_guard_fails[gname] = per_guard_fails.get(gname, 0) + 1
        if agg != "FAIL":
            n_survived += 1
            if is_snr10:
                n_snr10_surv += 1

        trials.append(
            FullChainInjectionTrial(
                trial_id=trial_idx,
                duration_hours=dur_h,
                depth_ppm=dep_ppm,
                impact_parameter_b=b_imp,
                injected_t0_btjd=t0_inj,
                mf_detected=True,
                mf_snr_red=float(best_h.snr_red),
                gauntlet_status=agg,
                failed_guards=failed,
            )
        )

    per_guard_rates = {
        k: float(v / max(n_mf_det, 1)) for k, v in sorted(per_guard_fails.items())
    }
    return FullChainAuditReport(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        n_injections=n_inj,
        n_mf_detected=n_mf_det,
        n_gauntlet_survived=n_survived,
        mf_recall=float(n_mf_det / n_inj),
        end_to_end_recall=float(n_survived / n_inj),
        snr_gt_10_detected=n_snr10_det,
        snr_gt_10_survived=n_snr10_surv,
        snr_gt_10_recall=float(n_snr10_surv / max(n_snr10_det, 1)),
        per_guard_fail_counts=dict(sorted(per_guard_fails.items())),
        per_guard_fail_rates=per_guard_rates,
        trials=trials,
    )
