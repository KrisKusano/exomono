"""Pilot B: Mode B Target Selection, 4-48h Engineering Pilot, Empirical FAR & FFI Sweep."""

from __future__ import annotations

from concurrent import futures
import datetime
import json
import math
from pathlib import Path
import time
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
    build_chromaticity_and_packet_summaries,
    extract_other_sector_raw_series,
    gather_candidate_telemetry,
    persist_vetting_results_for_candidate,
    render_candidate_dossier_bundle,
    run_fast_prefilter_checks,
    run_vetting_gauntlet_for_candidate,
)
from exomono.constants import RHO_SUN_CGS
from exomono.data import gaia_dr4, tess
from exomono.data.archives import VIZIER_ASU_FALLBACK_URL, ArchiveClient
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
    radius_is_measured: bool = False
    mass_msun: float = 1.0
    rho_star_cgs: float | None = None
    teff_k: float = 5778.0
    parallax_mas: float | None = None
    gaia_source_id: int | None = None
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
    empirical_far_inverted_at_calibrated: float = 0.0
    empirical_far_scrambled_at_calibrated: float = 0.0
    calibrated_min_snr_blind: float
    completeness_png_path: str | None = None


class PilotBSweepCandidate(BaseModel):
    """Candidate hit detected and vetted during the scaled FFI sweep."""

    candidate_id: str
    tic_id: int
    sector: int
    camera: int = 1
    ccd: int = 1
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
    min_snr_used: float = 7.5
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


def _parse_asu_tsv_rows(text: str) -> list[dict[str, str]]:
    if "QUERY_STATUS=ERROR" in text:
        return []
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 3:
        return []
    headers = [h.strip() for h in lines[0].split("\t")]
    out: list[dict[str, str]] = []
    for row_line in lines[2:]:
        if row_line.startswith("---"):
            continue
        vals = [v.strip() for v in row_line.split("\t")]
        if len(vals) == len(headers):
            out.append(dict(zip(headers, vals)))
    return out


def _fetch_mast_tic_row(
    ra_deg: float,
    dec_deg: float,
    source_id: int | None,
    http_client: httpx.Client,
) -> dict[str, Any] | None:
    """Query MAST `Mast.Catalogs.Tic.Cone` around `(ra_deg, dec_deg)` for real TIC parameters."""
    req = {
        "service": "Mast.Catalogs.Tic.Cone",
        "params": {"ra": float(ra_deg), "dec": float(dec_deg), "radius": 5.0 / 3600.0},
        "format": "json",
        "pagesize": 10,
        "page": 1,
    }
    resp = http_client.post(gaia_dr4.MAST_INVOKE_URL, data={"request": json.dumps(req)})
    resp.raise_for_status()
    data = resp.json().get("data", [])
    if not data:
        return None
    if source_id is not None:
        sid_str = str(int(source_id))
        for r in data:
            if str(r.get("GAIA") or "").strip() == sid_str:
                return r
    return data[0]


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


MODE_B_CVZ_FIELDS: tuple[tuple[float, float], ...] = (
    # Interleaved Northern (NEP RA=270, Dec=+66.56) and Southern (SEP RA=90, Dec=-66.56,
    # avoiding dense LMC core near RA=80.9, Dec=-69.8) 1.8-deg non-overlapping cones
    # (minimum pairwise great-circle separation >= 3.84 deg > 2 * 1.8 deg).
    (270.0, 66.56),
    (98.0, -70.00),
    (258.0, 68.50),
    (102.0, -65.00),
    (282.0, 64.50),
    (92.0, -61.50),
    (270.0, 70.50),
    (108.0, -68.50),
    (270.0, 62.50),
    (106.0, -61.00),
    (255.0, 64.50),
    (86.0, -59.00),
    (285.0, 68.50),
    (114.0, -64.50),
    (256.0, 72.50),
    (96.0, -74.00),
)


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
    """Query MAST/VizieR TIC v8.2 (`IV/39/tic82`) for bright dwarfs/subgiants (`T<=11`, `logg>=3.5`), >=3 sectors, non-TOI/CTOI."""
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    if supplied_rows is not None:
        rows = list(supplied_rows)
    elif not offline:
        # Query TIC v8.2 via CfA ASU-TSV across 16 non-overlapping 1.8-deg Northern/Southern TESS CVZ cones
        # (1.8-deg cones return ~150 bright dwarfs in ~12-15s each; 2 concurrent workers fetch 2,000+ stars).
        cvz_fields = MODE_B_CVZ_FIELDS
        # Keep cone count proportional to max_targets (with ~20% headroom) so small unit tests stay fast
        n_cones = min(len(cvz_fields), max(4, math.ceil(max_targets / 100)))
        active_cones = cvz_fields[:n_cones]
        owns_http = http_client is None
        h_cli = http_client or httpx.Client(timeout=30.0)
        try:
            def _fetch_one_cone(ra_dec: tuple[float, float]) -> tuple[list[dict[str, Any]], str | None]:
                ra_f, dec_f = ra_dec
                coord_str = f"{ra_f:.2f} {dec_f:+.2f}"
                cone_params = {
                    "-source": "IV/39/tic82",
                    "-c": coord_str,
                    "-c.rd": "1.8",
                    "-out.max": str(max(40, min(500, max_targets * 2))),
                    "-out": "TIC,RAJ2000,DEJ2000,Tmag,logg,Rad,Mass,rho,Teff,Plx,GAIA,S/G,Disp",
                    "Tmag": f"6.0..{float(max_tmag):.2f}",
                    "logg": f">={float(min_logg):.2f}",
                }
                last_exc: Exception | None = None
                for attempt in range(2):
                    try:
                        resp = h_cli.get(VIZIER_ASU_FALLBACK_URL, params=cone_params)
                        resp.raise_for_status()
                        cone_rows: list[dict[str, Any]] = []
                        for tr in _parse_asu_tsv_rows(resp.text):
                            sg = str(tr.get("S/G") or "STAR").upper()
                            disp = str(tr.get("Disp") or "").upper()
                            if disp == "DUPLICATE" or sg == "GALAXY":
                                continue
                            cone_rows.append(
                                {
                                    "ID": tr.get("TIC"),
                                    "ra": tr.get("RAJ2000"),
                                    "dec": tr.get("DEJ2000"),
                                    "Tmag": tr.get("Tmag"),
                                    "logg": tr.get("logg"),
                                    "rad": tr.get("Rad"),
                                    "mass": tr.get("Mass"),
                                    "rho": tr.get("rho"),
                                    "Teff": tr.get("Teff"),
                                    "plx": tr.get("Plx"),
                                    "GAIA": tr.get("GAIA"),
                                    "objType": sg or "STAR",
                                }
                            )
                        return cone_rows, None
                    except Exception as exc:  # pylint: disable=broad-except
                        last_exc = exc
                        if attempt == 0:
                            if owns_http:
                                time.sleep(1.0)
                            continue
                        break
                return [], f"TIC v8.2 query warning at ({ra_f}, {dec_f}): {last_exc}"

            if http_client is not None or len(active_cones) <= 4:
                for cone in active_cones:
                    if len(rows) >= max(40, max_targets * 3):
                        break
                    c_rows, c_warn = _fetch_one_cone(cone)
                    rows.extend(c_rows)
                    if c_warn:
                        warnings.append(c_warn)
            else:
                with futures.ThreadPoolExecutor(max_workers=2) as pool:
                    cone_results = list(pool.map(_fetch_one_cone, active_cones))
                for c_rows, c_warn in cone_results:
                    rows.extend(c_rows)
                    if c_warn:
                        warnings.append(c_warn)

            # Fallback if VizieR TIC v8.2 mirror is unreachable/down: seed bright CVZ coordinates
            # from Gaia DR4 and resolve exact MAST TIC records via Mast.Catalogs.Tic.Cone.
            if not rows:
                try:
                    with gaia_dr4.GaiaDR4Client(http_client=h_cli, timeout_sec=15.0) as g_cli:
                        g_rows = g_cli.query_adql(
                            f"SELECT TOP {max(20, max_targets * 3)} source_id, ra, dec "
                            f"FROM gaiadr4.gaia_source "
                            f"WHERE ra BETWEEN 255.0 AND 285.0 AND dec BETWEEN 58.0 AND 74.0 "
                            f"AND phot_g_mean_mag BETWEEN 6.0 AND {float(max_tmag) + 0.5:.2f} "
                            f"AND logg >= {float(min_logg):.2f}"
                        )
                    for gr in g_rows:
                        if len(rows) >= max(25, max_targets * 2):
                            break
                        try:
                            mr = _fetch_mast_tic_row(
                                float(gr["ra"]),
                                float(gr["dec"]),
                                int(gr["source_id"]),
                                h_cli,
                            )
                            if mr is not None:
                                rows.append(mr)
                        except Exception:  # pylint: disable=broad-except
                            continue
                except Exception as exc:  # pylint: disable=broad-except
                    warnings.append(f"MAST TIC Cone CVZ fallback failed: {exc}")
        finally:
            if owns_http:
                h_cli.close()

    selected: list[ModeBTarget] = []
    seen_tics: set[int] = set()
    pred_fn = sector_predictor or tess.predict_tess_sectors
    # Vectorized tess-point batch lookup when using default sector predictor on >25 rows
    batch_sectors_by_tic: dict[int, list[int]] | None = None
    if sector_predictor is None and len(rows) > 25:
        try:
            from tess_stars2px import tess_stars2px_function_entry

            q_ids: list[int] = []
            q_ras: list[float] = []
            q_decs: list[float] = []
            seen_q: set[int] = set()
            for r in rows:
                t_val = r.get("ID") or r.get("tic_id") or r.get("TIC")
                ra_v = _opt_float(r.get("ra") if r.get("ra") is not None else r.get("ra_deg"))
                dec_v = _opt_float(r.get("dec") if r.get("dec") is not None else r.get("dec_deg"))
                if t_val is None or ra_v is None or dec_v is None:
                    continue
                try:
                    tid_i = int(t_val)
                except (TypeError, ValueError):
                    continue
                if tid_i <= 0 or tid_i in seen_q:
                    continue
                seen_q.add(tid_i)
                q_ids.append(tid_i)
                q_ras.append(ra_v)
                q_decs.append(dec_v)
            if q_ids:
                out_id, _el, _eb, out_sec, *_rest = tess_stars2px_function_entry(
                    np.asarray(q_ids, dtype=np.int64),
                    np.asarray(q_ras, dtype=float),
                    np.asarray(q_decs, dtype=float),
                )
                tmp_sec: dict[int, set[int]] = {}
                for oid, osec in zip(out_id, out_sec):
                    if int(osec) > 0:
                        tmp_sec.setdefault(int(oid), set()).add(int(osec))
                batch_sectors_by_tic = {k: sorted(v) for k, v in tmp_sec.items()}
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Batch tess-point lookup failed ({exc}); falling back to per-star lookup.")
            batch_sectors_by_tic = None
    own_a = archive_client is None and not offline and known_toi_tics is None
    a_cli = archive_client or (ArchiveClient(timeout_sec=15.0) if own_a else None)
    eff_toi_tics: set[int] | None = set(known_toi_tics) if known_toi_tics is not None else None
    if eff_toi_tics is None and not offline and a_cli is not None:
        try:
            toi_rows = a_cli.query_nasa_exoplanet_archive(
                "SELECT DISTINCT tid FROM toi WHERE tid IS NOT NULL"
            )
            parsed_tois: set[int] = set()
            for tr in toi_rows:
                raw_tid = tr.get("tid")
                if raw_tid in (None, ""):
                    continue
                try:
                    parsed_tois.add(int(raw_tid))
                except (TypeError, ValueError):
                    continue
            eff_toi_tics = parsed_tois
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Bulk TOI exclusion fetch failed ({exc}); falling back to per-TIC check.")
            eff_toi_tics = None
        if eff_toi_tics is not None:
            try:
                eff_toi_tics |= a_cli.query_all_exofop_ctoi_tics()
            except Exception as exc:  # pylint: disable=broad-except
                warnings.append(
                    f"Bulk ExoFOP CTOI exclusion fetch failed ({exc}); continuing with bulk TOI exclusion only."
                )

    try:
        for r in rows:
            if len(selected) >= max_targets:
                break
            try:
                tic = int(r.get("ID") or r.get("tic_id") or r.get("TIC") or 0)
                tmag = _opt_float(r.get("Tmag") if r.get("Tmag") is not None else r.get("tmag"))
                logg = _opt_float(r.get("logg") if r.get("logg") is not None else r.get("host_logg"))
                ra = _opt_float(r.get("ra") if r.get("ra") is not None else r.get("ra_deg"))
                dec = _opt_float(r.get("dec") if r.get("dec") is not None else r.get("dec_deg"))
            except (TypeError, ValueError):
                continue

            if tic <= 0 or tic in seen_tics or tmag is None or logg is None or ra is None or dec is None:
                continue
            obj_type = str(r.get("objType") or "STAR").upper()
            if obj_type != "STAR":
                continue
            if tmag > max_tmag or logg < min_logg:
                continue

            if batch_sectors_by_tic is not None:
                batch_secs = batch_sectors_by_tic.get(tic, [])
                secs = batch_secs if batch_secs else [int(s) for s in r.get("sectors", [])]
            else:
                try:
                    vis = pred_fn(ra, dec)
                except Exception:  # pylint: disable=broad-except
                    vis = []
                secs = sorted({v.sector for v in vis}) if vis else [int(s) for s in r.get("sectors", [])]
            if len(secs) < min_sectors:
                continue

            if eff_toi_tics is not None:
                if tic in eff_toi_tics:
                    continue
            elif a_cli is not None:
                try:
                    if a_cli.query_tois_by_tic(tic) or a_cli.query_exofop_ctois(tic):
                        continue
                except Exception as exc:  # pylint: disable=broad-except
                    warnings.append(f"TOI/CTOI exclusion check warning for TIC {tic}: {exc}")

            rad_opt = _opt_float(r.get("rad") if r.get("rad") is not None else r.get("radius_rsun"))
            rad_measured = rad_opt is not None and rad_opt > 0.0
            rad_val = rad_opt if rad_measured else 1.0
            mass_val = _opt_float(r.get("mass") if r.get("mass") is not None else r.get("mass_msun")) or 1.0
            rho_solar = _opt_float(r.get("rho"))
            rho_cgs = (
                rho_solar * RHO_SUN_CGS
                if rho_solar is not None and rho_solar > 0.0
                else (mass_val / max(rad_val, 0.1) ** 3) * RHO_SUN_CGS
            )
            teff_val = _opt_float(r.get("Teff") if r.get("Teff") is not None else r.get("teff_k")) or 5778.0
            plx_val = _opt_float(r.get("plx") if r.get("plx") is not None else r.get("parallax_mas"))
            gaia_id: int | None = None
            raw_g = r.get("GAIA") or r.get("gaia_source_id")
            if raw_g not in (None, ""):
                try:
                    gaia_id = int(str(raw_g).strip())
                except (TypeError, ValueError):
                    gaia_id = None

            seen_tics.add(tic)
            selected.append(
                ModeBTarget(
                    tic_id=tic,
                    ra_deg=ra,
                    dec_deg=dec,
                    tmag=tmag,
                    logg=logg,
                    radius_rsun=rad_val,
                    radius_is_measured=rad_measured,
                    mass_msun=mass_val,
                    rho_star_cgs=rho_cgs,
                    teff_k=teff_val,
                    parallax_mas=plx_val,
                    gaia_source_id=gaia_id,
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


def _draw_gap_safe_t0(
    base_t: np.ndarray,
    dur_d: float,
    rng: np.random.Generator,
) -> float:
    """Sample an injection epoch `t0` with >=50% quiet in-transit cadence & wing coverage."""
    span = float(base_t[-1] - base_t[0])
    margin = max(0.5 * dur_d + 1.0, min(0.15 * span, 2.0))
    lo = float(base_t[0]) + margin
    hi = float(base_t[-1]) - margin
    if hi <= lo:
        return float(0.5 * (base_t[0] + base_t[-1]))

    diffs = np.diff(base_t)
    pos_diffs = diffs[diffs > 0.0]
    cad_days = float(np.median(pos_diffs)) if pos_diffs.size > 0 else (1.0 / 48.0)
    expected_in = max(4.0, dur_d / max(cad_days, 1e-4))
    min_in_pts = max(4, int(0.5 * expected_in))

    best_t0 = float(0.5 * (lo + hi))
    best_cov = -1
    for _ in range(35):
        cand = float(rng.uniform(lo, hi))
        n_in = int(np.sum((base_t >= cand - 0.5 * dur_d) & (base_t <= cand + 0.5 * dur_d)))
        n_left = int(np.sum((base_t >= cand - 1.5 * dur_d) & (base_t < cand - 0.5 * dur_d)))
        n_right = int(np.sum((base_t > cand + 0.5 * dur_d) & (base_t <= cand + 1.5 * dur_d)))
        if n_in >= min_in_pts and n_left >= 4 and n_right >= 4:
            return cand
        if n_left >= 3 and n_right >= 3 and n_in > best_cov:
            best_cov = n_in
            best_t0 = cand
    return best_t0


def run_engineering_pilot(
    lightcurves: Sequence[tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
    durations_grid_hours: Sequence[float] = (4.0, 8.0, 16.0, 24.0, 36.0, 48.0),
    depths_grid_ppm: Sequence[float] = (500.0, 1500.0, 4000.0, 10000.0, 15000.0),
    n_trials_per_cell: int = 5,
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
    inv_hit_snrs: list[float] = []
    scr_hit_snrs: list[float] = []
    for t, f in clean_lcs:
        det = detrend.detrend_lightcurve(t, f, cfg=det_cfg)
        detrended_pairs.append((det.time_btjd, det.detrended_flux))
        inv_hits = matched_filter.scan_single_transits(
            det.time_btjd,
            2.0 - det.detrended_flux,
            cfg=mf_cfg,
            min_snr=mf_cfg.min_snr_blind,
        )
        inv_hit_snrs.extend(h.snr_red for h in inv_hits)

        scrambled_flux = det.detrended_flux[rng.permutation(det.detrended_flux.size)]
        scr_hits = matched_filter.scan_single_transits(
            det.time_btjd,
            scrambled_flux,
            cfg=mf_cfg,
            min_snr=mf_cfg.min_snr_blind,
        )
        scr_hit_snrs.extend(h.snr_red for h in scr_hits)

    cal_snr = matched_filter.calibrate_empirical_threshold(
        detrended_pairs,
        cfg=mf_cfg,
        target_far_per_star=target_far_per_star,
        min_floor_snr=mf_cfg.min_snr_blind,
    )
    n_inv_hits = len(inv_hit_snrs)
    n_scr_hits = len(scr_hit_snrs)
    n_inv_cal = sum(1 for s in inv_hit_snrs if s > cal_snr)
    n_scr_cal = sum(1 for s in scr_hit_snrs if s > cal_snr)

    # 2. Identical-pipeline injection-recovery across duration (4-48 h) x depth (500-15000 ppm)
    cells: list[CompletenessCell] = []
    for dur_h in durations_grid_hours:
        dur_d = float(dur_h) / 24.0
        for dep_ppm in depths_grid_ppm:
            recovered = 0
            snrs: list[float] = []
            for trial in range(n_trials_per_cell):
                lc_idx = int(rng.integers(0, len(clean_lcs))) if len(clean_lcs) > n_trials_per_cell else (trial % len(clean_lcs))
                base_t, base_f = clean_lcs[lc_idx]
                t0_inj = _draw_gap_safe_t0(base_t, dur_d, rng)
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
                    snrs.append(0.0)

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
        empirical_far_inverted_at_calibrated=float(n_inv_cal / n_lcs),
        empirical_far_scrambled_at_calibrated=float(n_scr_cal / n_lcs),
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
        (
            f"- **Empirical FAR (Baseline min_snr={mf_cfg.min_snr_blind:.1f}):** "
            f"Inverted=`{report.empirical_far_inverted_per_star:.4e}`/star, "
            f"Scrambled=`{report.empirical_far_scrambled_per_star:.4e}`/star"
        ),
        (
            f"- **Calibrated Threshold:** `calibrated_min_snr={report.calibrated_min_snr_blind:.2f}` "
            f"(Empirical FAR above threshold: Inverted=`{report.empirical_far_inverted_at_calibrated:.4e}`, "
            f"Scrambled=`{report.empirical_far_scrambled_at_calibrated:.4e}`/star)"
        ),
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


def _resolve_sector_camera_ccd(
    tgt: ModeBTarget,
    sector: int,
    vis_cache: dict[int, list[tess.TessSectorVisibility]],
    pred_fn: Callable[[float, float], list[tess.TessSectorVisibility]],
) -> tuple[int, int]:
    """Look up true TESS (camera, ccd) for `(target, sector)` via `tess-point`."""
    if tgt.tic_id not in vis_cache:
        try:
            vis_cache[tgt.tic_id] = pred_fn(tgt.ra_deg, tgt.dec_deg)
        except Exception:  # pylint: disable=broad-except
            vis_cache[tgt.tic_id] = []
    for v in vis_cache[tgt.tic_id]:
        if int(v.sector) == int(sector):
            return int(v.camera), int(v.ccd)
    if vis_cache[tgt.tic_id]:
        return int(vis_cache[tgt.tic_id][0].camera), int(vis_cache[tgt.tic_id][0].ccd)
    return 1, 1


def run_scaled_ffi_sweep(
    targets: Sequence[ModeBTarget],
    output_dir: str | Path,
    cfg: config.PipelineConfig | None = None,
    min_snr_blind: float | None = None,
    lc_fetcher: Callable[[ModeBTarget], list[tess.TessLightCurveData]] | None = None,
    sector_predictor: Callable[[float, float], list[tess.TessSectorVisibility]] | None = None,
    gaia_client: gaia_dr4.GaiaDR4Client | None = None,
    archive_client: ArchiveClient | None = None,
    offline: bool = False,
    fast_prefilter: bool = True,
    max_workers: int = 1,
) -> PilotBSweepReport:
    """Stream QLP/TGLC light curves, apply real (camera, ccd) CCD coincidence check, vet, & build dossiers."""
    cfg = cfg or config.PipelineConfig()
    det_cfg, mf_cfg = pilot_b_extended_configs()
    eff_min_snr = float(min_snr_blind) if min_snr_blind is not None else float(mf_cfg.min_snr_blind)
    eff_workers = max(1, int(max_workers))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dossier_dir = out_dir / "pilot_b_dossiers"
    warnings: list[str] = []

    raw_detections: list[
        tuple[
            ModeBTarget,
            tess.TessLightCurveData,
            detrend.DetrendResult,
            matched_filter.SingleTransitCandidate,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            int,
            int,
        ]
    ] = []
    ccd_events: list[instrumental.CcdEvent] = []
    n_lcs_scanned = 0
    pred_fn = sector_predictor or tess.predict_tess_sectors

    with db.ExoMonoDB(cfg.db_path) as store:
        cache = cache_manager.TieredCacheManager(
            cache_dir=cfg.cache_dir,
            db=store,
            max_bytes=int(cfg.cache_max_gb * 1024**3),
        )
        t_cli = tess.TessClient(cache=cache) if not offline else None
        own_g = gaia_client is None and not offline
        g_cli = gaia_client or (gaia_dr4.GaiaDR4Client(cache=cache, timeout_sec=20.0) if not offline else None)
        own_a = archive_client is None and not offline
        a_cli = archive_client or (ArchiveClient(timeout_sec=5.0) if own_a else None)

        def _scan_one_target(tgt: ModeBTarget):
            local_warns: list[str] = []
            local_dets = []
            local_ccd = []
            local_lcs = 0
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
                local_warns.append(f"FFI fetch failed for TIC {tgt.tic_id}: {exc}")
                return local_lcs, local_dets, local_ccd, local_warns

            local_vis: dict[int, list[tess.TessSectorVisibility]] = {}
            best_by_sec: dict[int, Any] = {}
            for lc_cand in lcs:
                if lc_cand.sector not in best_by_sec:
                    best_by_sec[lc_cand.sector] = lc_cand
            for lc in best_by_sec.values():
                try:
                    raw_t = np.asarray(lc.time_btjd, dtype=float)
                    raw_f = np.asarray(lc.flux, dtype=float)
                    raw_fe = (
                        np.asarray(lc.flux_err, dtype=float)
                        if len(lc.flux_err) == len(raw_t)
                        else np.full_like(raw_t, 5e-4, dtype=float)
                    )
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
                    if int(np.sum(good)) < 30:
                        continue
                    local_lcs += 1
                    g_idx = np.flatnonzero(good)
                    g_ord = g_idx[np.argsort(raw_t[g_idx])]
                    t_good = raw_t[g_ord]
                    f_good = raw_f[g_ord]
                    fe_good = raw_fe[g_ord]
                    q_good = raw_q[g_ord]
                    sap_bkg_g = np.asarray(lc.sap_bkg, dtype=float)[g_ord] if len(lc.sap_bkg) == len(raw_t) else None
                    pos1_g = np.asarray(lc.pos_corr1, dtype=float)[g_ord] if len(lc.pos_corr1) == len(raw_t) else None
                    pos2_g = np.asarray(lc.pos_corr2, dtype=float)[g_ord] if len(lc.pos_corr2) == len(raw_t) else None

                    det = detrend.detrend_lightcurve(t_good, f_good, cfg=det_cfg)
                    hits = matched_filter.scan_single_transits(
                        det.time_btjd,
                        det.detrended_flux,
                        cfg=mf_cfg,
                        tic_id=tgt.tic_id,
                        sector=lc.sector,
                        min_snr=eff_min_snr,
                    )
                    cam_id, ccd_id = _resolve_sector_camera_ccd(tgt, lc.sector, local_vis, pred_fn)
                    other_secs = extract_other_sector_raw_series(best_by_sec, lc.sector)
                    for hit in hits[:2]:
                        local_ccd.append(
                            instrumental.CcdEvent(
                                tic_id=tgt.tic_id,
                                sector=lc.sector,
                                camera=cam_id,
                                ccd=ccd_id,
                                t0_btjd=hit.t0_btjd,
                                duration_hours=hit.duration_hours,
                            )
                        )
                        local_dets.append(
                            (tgt, lc, det, hit, raw_t, raw_q, f_good, fe_good, q_good, sap_bkg_g, pos1_g, pos2_g, cam_id, ccd_id, other_secs)
                        )
                except Exception as exc:  # pylint: disable=broad-except
                    local_warns.append(f"FFI scan failed for TIC {tgt.tic_id} S{lc.sector}: {exc}")
            return local_lcs, local_dets, local_ccd, local_warns

        try:
            if eff_workers <= 1:
                for idx_t, tgt in enumerate(targets, start=1):
                    ll, ld, lc_ev, lw = _scan_one_target(tgt)
                    n_lcs_scanned += ll
                    raw_detections.extend(ld)
                    ccd_events.extend(lc_ev)
                    warnings.extend(lw)
                    if idx_t % 50 == 0 or idx_t == len(targets):
                        print(f"[Mode B scan {idx_t}/{len(targets)}] lcs={n_lcs_scanned} raw_hits={len(raw_detections)}", flush=True)
            else:
                with futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    fut_map = {pool.submit(_scan_one_target, tgt): idx_t for idx_t, tgt in enumerate(targets)}
                    ordered_scan: dict[int, tuple[int, list, list, list[str]]] = {}
                    done_n = 0
                    for fut in futures.as_completed(fut_map):
                        idx_t = fut_map[fut]
                        try:
                            ordered_scan[idx_t] = fut.result()
                        except Exception as exc:  # pylint: disable=broad-except
                            ordered_scan[idx_t] = (0, [], [], [f"Mode B scan worker failed for target {idx_t}: {exc}"])
                        done_n += 1
                        if done_n % 50 == 0 or done_n == len(targets):
                            tot_l = sum(v[0] for v in ordered_scan.values())
                            tot_h = sum(len(v[1]) for v in ordered_scan.values())
                            print(f"[Mode B scan {done_n}/{len(targets)}] lcs={tot_l} raw_hits={tot_h}", flush=True)
                    for idx_t in range(len(targets)):
                        ll, ld, lc_ev, lw = ordered_scan[idx_t]
                        n_lcs_scanned += ll
                        raw_detections.extend(ld)
                        ccd_events.extend(lc_ev)
                        warnings.extend(lw)

            cand_out: list[PilotBSweepCandidate] = []
            triage_entries: list[tuple[DossierData, str]] = []
            survivor_packets: list[dict[str, Any]] = []
            seen_cand_ids: set[str] = set()
            n_ccd_filtered = 0
            n_prefiltered = 0

            def _vet_one_detection(item, star_cache: dict[str, Any]):
                tgt, lc, det, hit, raw_t, raw_q, f_good, fe_good, q_good, sap_bkg_g, pos1_g, pos2_g, cam_id, ccd_id, other_secs = item
                ccd_chk = instrumental.check_ccd_coincidence(
                    t0_btjd=hit.t0_btjd,
                    sector=lc.sector,
                    camera=cam_id,
                    ccd=ccd_id,
                    batch_events=ccd_events,
                    target_tic_id=tgt.tic_id,
                )
                is_ccd_coincident = ccd_chk.status == "FAIL"
                cand_id = f"modeb_tic{tgt.tic_id}_s{lc.sector}_t{hit.t0_btjd:.2f}"
                med_f = float(np.nanmedian(f_good))
                fe_norm = (fe_good / med_f) if med_f > 0 else fe_good

                if fast_prefilter:
                    raw_sap_bkg = np.asarray(lc.sap_bkg, dtype=float) if len(lc.sap_bkg) == len(raw_t) else None
                    raw_pos1 = np.asarray(lc.pos_corr1, dtype=float) if len(lc.pos_corr1) == len(raw_t) else None
                    raw_pos2 = np.asarray(lc.pos_corr2, dtype=float) if len(lc.pos_corr2) == len(raw_t) else None
                    pre_checks, pre_status = run_fast_prefilter_checks(
                        t0_btjd=hit.t0_btjd,
                        duration_hours=hit.duration_hours,
                        depth_ppm=hit.depth_ppm,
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
                        ccd_events=ccd_events,
                        tic_id=tgt.tic_id,
                        sector=lc.sector,
                        camera=cam_id,
                        ccd=ccd_id,
                        host_radius_rsun=(tgt.radius_rsun if tgt.radius_is_measured else None),
                        cfg=cfg,
                    )
                    if pre_status == "FAIL" or is_ccd_coincident:
                        if is_ccd_coincident and all(c.name != "ccd_coincidence" for c in pre_checks):
                            pre_checks = list(pre_checks) + [ccd_chk]
                        return ("prefiltered", cand_id, tgt, lc, det, hit, is_ccd_coincident, pre_checks, None, None, cam_id, ccd_id, f_good, fe_norm, q_good)

                telemetry = gather_candidate_telemetry(
                    tic_id=tgt.tic_id,
                    ra_deg=tgt.ra_deg,
                    dec_deg=tgt.dec_deg,
                    t0_btjd=hit.t0_btjd,
                    duration_hours=hit.duration_hours,
                    depth_ppm=hit.depth_ppm,
                    sector=lc.sector,
                    gaia_source_id=tgt.gaia_source_id,
                    tmag=tgt.tmag,
                    host_radius_rsun=tgt.radius_rsun,
                    host_mass_msun=tgt.mass_msun,
                    host_logg=tgt.logg,
                    host_teff_k=tgt.teff_k,
                    rho_star_cgs=tgt.rho_star_cgs,
                    parallax_mas=tgt.parallax_mas or 10.0,
                    gaia_client=g_cli,
                    tess_client=t_cli,
                    cfg=cfg,
                    offline=offline,
                    fetch_tpf=(not is_ccd_coincident),
                    star_cache=star_cache,
                )
                vet_results, post = run_vetting_gauntlet_for_candidate(
                    tic_id=tgt.tic_id,
                    t0_btjd=hit.t0_btjd,
                    duration_hours=hit.duration_hours,
                    depth_ppm=hit.depth_ppm,
                    sector=lc.sector,
                    ra_deg=tgt.ra_deg,
                    dec_deg=tgt.dec_deg,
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
                    ccd_events=ccd_events,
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
                return ("vetted", cand_id, tgt, lc, det, hit, is_ccd_coincident, vet_results, telemetry, post, cam_id, ccd_id, f_good, fe_norm, q_good)

            # Group detections by TIC ID so each worker reuses thread-local star_cache across hits/sectors.
            dets_by_tic: dict[int, list[tuple[int, Any]]] = {}
            for idx_d, it in enumerate(raw_detections):
                dets_by_tic.setdefault(it[0].tic_id, []).append((idx_d, it))

            def _vet_tic_group(group: list[tuple[int, Any]]):
                local_star_cache: dict[str, Any] = {}
                out: list[tuple[int, Any | None, str | None]] = []
                for idx_d, it in group:
                    try:
                        out.append((idx_d, _vet_one_detection(it, local_star_cache), None))
                    except Exception as exc:  # pylint: disable=broad-except
                        out.append((idx_d, None, f"Pilot B vetting failed for detection {idx_d}: {exc}"))
                return out

            vet_outputs_map: dict[int, Any] = {}
            if eff_workers <= 1:
                for grp in dets_by_tic.values():
                    for idx_d, res, err in _vet_tic_group(grp):
                        if err is not None:
                            warnings.append(err)
                        elif res is not None:
                            vet_outputs_map[idx_d] = res
            else:
                with futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    vfut_map = {pool.submit(_vet_tic_group, grp): len(grp) for grp in dets_by_tic.values()}
                    vdone = 0
                    for fut in futures.as_completed(vfut_map):
                        grp_len = vfut_map[fut]
                        try:
                            for idx_d, res, err in fut.result():
                                if err is not None:
                                    warnings.append(err)
                                elif res is not None:
                                    vet_outputs_map[idx_d] = res
                        except Exception as exc:  # pylint: disable=broad-except
                            warnings.append(f"Pilot B vetting worker failed: {exc}")
                        vdone += grp_len
                        if vdone % 25 == 0 or vdone == len(raw_detections):
                            print(f"[Mode B vet {vdone}/{len(raw_detections)}]", flush=True)
            vet_outputs = [vet_outputs_map[i] for i in sorted(vet_outputs_map)]

            for kind, cand_id, tgt, lc, det, hit, is_ccd_coincident, vet_results, telemetry, post, cam_id, ccd_id, f_good, fe_norm, q_good in vet_outputs:
                if cand_id in seen_cand_ids:
                    continue
                seen_cand_ids.add(cand_id)
                if is_ccd_coincident:
                    n_ccd_filtered += 1
                if kind == "prefiltered":
                    n_prefiltered += 1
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
                        rho_star_cgs=tgt.rho_star_cgs,
                        gaia_source_id=tgt.gaia_source_id,
                        run_id="pilot_b",
                        discovery_mode="mode_b_blind",
                        config_hash=cfg.config_hash(),
                        snr=hit.snr_red,
                    )
                    cand_out.append(
                        PilotBSweepCandidate(
                            candidate_id=cand_id,
                            tic_id=tgt.tic_id,
                            sector=lc.sector,
                            camera=cam_id,
                            ccd=ccd_id,
                            t0_btjd=hit.t0_btjd,
                            duration_hours=hit.duration_hours,
                            depth_ppm=hit.depth_ppm,
                            snr_red=hit.snr_red,
                            ccd_coincident=is_ccd_coincident,
                            aggregate_vetting_status=agg,
                            skeptic_disposition="REJECT",
                            dossier_html_path=None,
                        )
                    )
                    continue

                warnings.extend(telemetry.warnings)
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
                    tmag=telemetry.tmag,
                    host_radius_rsun=telemetry.host_radius_rsun,
                    host_mass_msun=telemetry.host_mass_msun,
                    rho_star_cgs=telemetry.rho_star_cgs,
                    gaia_source_id=telemetry.gaia_source_id,
                    run_id="pilot_b",
                    discovery_mode="mode_b_blind",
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
                    tic_id_for_blinding=tgt.tic_id,
                    discovery_mode="mode_b_blind",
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
                    tic_id=tgt.tic_id,
                    sector=lc.sector,
                    run_id="pilot_b",
                )
                if agg != "FAIL":
                    survivor_packets.append(pkt.model_dump(mode="json"))
                dossier_obj = DossierData(
                    candidate_id=cand_id,
                    tic_id=tgt.tic_id,
                    gaia_dr4_source_id=telemetry.gaia_source_id,
                    sector=lc.sector,
                    discovery_mode="mode_b_blind",
                    ra_deg=tgt.ra_deg,
                    dec_deg=tgt.dec_deg,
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
                    raw_flux=f_good,
                    detrended_flux=det.detrended_flux,
                    flux_err=fe_norm,
                    quality=q_good,
                    diff_image=telemetry.diff_image,
                    target_col=telemetry.target_col,
                    target_row=telemetry.target_row,
                    gaia_neighbors=telemetry.gaia_neighbors,
                    neighbor_pixel_offsets=telemetry.neighbor_pixel_offsets,
                    period_posterior=post,
                )
                triage_entries.append((dossier_obj, Path(bun["html_path"]).name))
                cand_out.append(
                    PilotBSweepCandidate(
                        candidate_id=cand_id,
                        tic_id=tgt.tic_id,
                        sector=lc.sector,
                        camera=cam_id,
                        ccd=ccd_id,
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
            (out_dir / "pilot_b_survivor_packets.json").write_text(
                json.dumps(survivor_packets, indent=2) + "\n",
                encoding="utf-8",
            )
        finally:
            if own_g and g_cli is not None:
                g_cli.close()
            if own_a and a_cli is not None:
                a_cli.close()

    report = PilotBSweepReport(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        min_snr_used=eff_min_snr,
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
        f"- **Threshold Used (`min_snr_blind`):** `{report.min_snr_used:.2f}`",
        f"- **Targets Scanned:** {report.n_targets} | **Light Curves:** {report.n_lightcurves_scanned}",
        f"- **Raw Dip Events:** {report.n_raw_dip_events} | **CCD-Coincident Filtered:** {report.n_ccd_coincident_filtered} | **Non-Rejected Survivors:** {report.n_survivors}",
        "",
    ]
    (out_dir / "pilot_b_sweep_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
