"""End-to-end real-sky evaluation benchmark for ExoMono (Blind Detection + Vetting + Skeptic).

Evaluates ExoMono against a curated 15-target real-sky suite spanning:
- Tier 1: Confirmed TESS monotransit giants
- Tier 2: Hard / edge-case confirmed planets (binary host, extreme e, subgiant, young active)
- Tier 3: Shallow TESS duotransit sub-Neptunes / warm Neptunes
- Tier 4: Long-period real-sky impostors (transiting brown dwarf & low-mass EBs)

Outputs:
- `artifacts/real_sky_eval/packets.json`: blinded SkepticPackets (novelty-masked) for LLM replay
- `artifacts/real_sky_eval/run1_deterministic.{json,md}`: Run 1 (DeterministicSkepticBackend)
- `artifacts/real_sky_eval/comparison_report.{json,md}`: Side-by-side Non-LLM vs Antigravity LLM
"""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any, Literal

import lightkurve as lk
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from exomono import config
from exomono.agent.protocol import (
    AgentVerdict,
    SkepticPacket,
    build_skeptic_packet,
    validate_and_gate_verdict,
)
from exomono.agent.skeptic import DeterministicSkepticBackend, run_skeptic_review
from exomono.campaigns.pipeline_steps import (
    build_chromaticity_and_packet_summaries,
    gather_candidate_telemetry,
    run_vetting_gauntlet_for_candidate,
)
from exomono.constants import BTJD_OFFSET
from exomono.data import gaia_dr4, tess
from exomono.data.archives import ArchiveClient
from exomono.detect import detrend, matched_filter
from exomono.storage import cache_manager, db
from exomono.vet.schema import CheckResult, aggregate_status


class EvalTarget(BaseModel):
    """Specification for one real-sky benchmark target."""

    eval_id: str
    name: str
    tic_id: int
    tier: str
    label: Literal["positive", "negative"]
    ps_name: str | None = None
    toi_id: str | None = None
    fallback_period_days: float | None = None
    fallback_t0_btjd: float | None = None
    fallback_duration_hours: float = 8.0
    fallback_depth_ppm: float = 5000.0
    preferred_sectors: list[int] = Field(default_factory=list)
    notes: str = ""


CURATED_REAL_SKY_TARGETS: list[EvalTarget] = [
    # Tier 1: Confirmed TESS monotransits (baseline real-sky recall)
    EvalTarget(
        eval_id="eval_01",
        name="TOI-6692 b",
        tic_id=324609409,
        tier="Tier 1: Monotransit Giant",
        label="positive",
        ps_name="TOI-6692 b",
        toi_id="6692.01",
        fallback_period_days=131.12,
        fallback_duration_hours=11.0,
        fallback_depth_ppm=7000.0,
        notes="Eccentric (e~0.54) giant spotted by Visual Survey Group / Planet Hunters TESS.",
    ),
    EvalTarget(
        eval_id="eval_02",
        name="TOI-4465 b",
        tic_id=157236902,
        tier="Tier 1: Monotransit Giant",
        label="positive",
        ps_name="TOI-4465 b",
        toi_id="4465.01",
        fallback_period_days=101.96,
        fallback_duration_hours=12.0,
        fallback_depth_ppm=10000.0,
        notes="Temperate giant from single TESS transit; confirmed via international citizen-science campaign.",
    ),
    EvalTarget(
        eval_id="eval_03",
        name="TOI-5542 b",
        tic_id=466206508,
        tier="Tier 1: Monotransit Giant",
        label="positive",
        ps_name="TOI-5542 b",
        toi_id="5542.01",
        fallback_period_days=75.12375,
        fallback_duration_hours=8.6,
        fallback_depth_ppm=9000.0,
        notes="Warm Jupiter monotransit benchmark.",
    ),
    EvalTarget(
        eval_id="eval_04",
        name="TOI-2447 b",
        tic_id=1167538,
        tier="Tier 1: Monotransit Giant",
        label="positive",
        ps_name="TOI-2447 b",
        toi_id="2447.01",
        fallback_period_days=69.34,
        fallback_duration_hours=7.3,
        fallback_depth_ppm=6000.0,
        preferred_sectors=[31],
        notes="Saturn-mass cool giant from TESS Sector 31 single transit (NGTS-29 b).",
    ),
    # Tier 2: Hard / edge-case confirmed planets
    EvalTarget(
        eval_id="eval_05",
        name="TOI-4633 c",
        tic_id=307958020,
        tier="Tier 2: Hard Edge Case",
        label="positive",
        ps_name="TOI-4633 c",
        toi_id="4633.01",
        fallback_period_days=271.9445,
        fallback_duration_hours=10.0,
        fallback_depth_ppm=800.0,
        notes="3.2 R_earth habitable-zone mini-Neptune in a bound binary (Planet Hunters TESS).",
    ),
    EvalTarget(
        eval_id="eval_06",
        name="TIC 241249530 b",
        tic_id=241249530,
        tier="Tier 2: Hard Edge Case",
        label="positive",
        ps_name="TIC 241249530 b",
        fallback_period_days=165.77,
        fallback_duration_hours=4.0,
        fallback_depth_ppm=6000.0,
        notes="Ultra-eccentric (e>0.9) retrograde hot-Jupiter progenitor from a single TESS transit.",
    ),
    EvalTarget(
        eval_id="eval_07",
        name="HD 80606 b",
        tic_id=457134360,
        tier="Tier 2: Hard Edge Case",
        label="positive",
        ps_name="HD 80606 b",
        fallback_period_days=111.4367,
        fallback_duration_hours=11.64,
        fallback_depth_ppm=10500.0,
        preferred_sectors=[21],
        notes="Extreme eccentricity (e~0.93) and long 11.6 h transit in TESS Sector 21.",
    ),
    EvalTarget(
        eval_id="eval_08",
        name="TOI-813 b",
        tic_id=55525572,
        tier="Tier 2: Hard Edge Case",
        label="positive",
        ps_name="TOI-813 b",
        toi_id="813.01",
        fallback_period_days=83.8911,
        fallback_duration_hours=13.0,
        fallback_depth_ppm=1200.0,
        notes="Saturn-sized planet around an evolved subgiant (Planet Hunters TESS).",
    ),
    EvalTarget(
        eval_id="eval_09",
        name="HD 114082 b",
        tic_id=441546821,
        tier="Tier 2: Hard Edge Case",
        label="positive",
        ps_name="HD 114082 b",
        fallback_period_days=109.75,
        fallback_duration_hours=10.0,
        fallback_depth_ppm=4000.0,
        notes="Young (~15 Myr) active star with debris disk.",
    ),
    # Tier 3: Shallow TESS duotransit sub-Neptunes / warm Neptunes
    EvalTarget(
        eval_id="eval_10",
        name="HIP 9618 c",
        tic_id=306263608,
        tier="Tier 3: Shallow Sub-Neptune",
        label="positive",
        ps_name="HIP 9618 c",
        toi_id="1471.02",
        fallback_period_days=52.5635,
        fallback_duration_hours=5.5,
        fallback_depth_ppm=1000.0,
        notes="3.34 R_earth warm sub-Neptune (680-day duotransit gap).",
    ),
    EvalTarget(
        eval_id="eval_11",
        name="TOI-5678 b",
        tic_id=209464063,
        tier="Tier 3: Shallow Sub-Neptune",
        label="positive",
        ps_name="TOI-5678 b",
        toi_id="5678.01",
        fallback_period_days=47.7302,
        fallback_duration_hours=5.0,
        fallback_depth_ppm=2200.0,
        notes="Warm Neptune from TESS duotransits (confirmed with CHEOPS + HARPS).",
    ),
    EvalTarget(
        eval_id="eval_12",
        name="HD 22946 d",
        tic_id=100990000,
        tier="Tier 3: Shallow Sub-Neptune",
        label="positive",
        ps_name="HD 22946 d",
        toi_id="411.03",
        fallback_period_days=47.4249,
        fallback_duration_hours=5.0,
        fallback_depth_ppm=500.0,
        notes="2.61 R_earth shallow duotransit sub-Neptune (sensitivity floor test).",
    ),
    # Tier 4: Long-period real-sky impostors (hard negative controls)
    EvalTarget(
        eval_id="eval_13",
        name="TOI-2490 b (BD)",
        tic_id=77437543,
        tier="Tier 4: Long-Period Impostor",
        label="negative",
        ps_name="TOI-2490 b",
        toi_id="2490.01",
        fallback_period_days=60.33,
        fallback_duration_hours=4.0,
        fallback_depth_ppm=8000.0,
        preferred_sectors=[5, 32],
        notes="73.6 M_Jup eccentric (e~0.78) transiting brown dwarf from TESS single transit.",
    ),
    EvalTarget(
        eval_id="eval_14",
        name="TIC 231005575 (LMEB)",
        tic_id=231005575,
        tier="Tier 4: Long-Period Impostor",
        label="negative",
        fallback_period_days=61.777,
        fallback_t0_btjd=1397.77783,
        fallback_duration_hours=6.5,
        fallback_depth_ppm=22000.0,
        preferred_sectors=[3],
        notes="61.8 d G+M5V low-mass eclipsing binary found as a TESS Sector 3 single transit (Gill et al. 2020).",
    ),
    EvalTarget(
        eval_id="eval_15",
        name="TOI-222 (LMEB)",
        tic_id=144440290,
        tier="Tier 4: Long-Period Impostor",
        label="negative",
        toi_id="222.01",
        fallback_period_days=33.9,
        fallback_t0_btjd=1363.26,
        fallback_duration_hours=5.5,
        fallback_depth_ppm=16000.0,
        preferred_sectors=[2],
        notes="33.9 d F+M-dwarf low-mass eclipsing binary (Lendl et al. 2020; TIC 144440290, Sector 2).",
    ),
]


class TargetEvalResult(BaseModel):
    """End-to-end evaluation result for one real-sky target."""

    eval_id: str
    candidate_id: str
    name: str
    tic_id: int
    tier: str
    label: Literal["positive", "negative"]
    sector_used: int = 0
    lc_author: str = ""
    status: str = "OK"
    error_message: str | None = None
    # Reference ephemeris
    ref_t0_btjd: float | None = None
    ref_period_days: float | None = None
    ref_duration_hours: float | None = None
    ref_depth_ppm: float | None = None
    # Blind detection metrics
    blind_recovered_7sigma: bool = False
    blind_recovered_5sigma: bool = False
    ephemeris_source: str = "blind"
    detected_t0_btjd: float | None = None
    delta_t0_hours: float | None = None
    detected_duration_hours: float | None = None
    detected_depth_ppm: float | None = None
    detected_snr_red: float | None = None
    # Vetting metrics
    raw_novelty_status: str = "UNKNOWN"
    aggregate_vet_status_blinded: str = "WARN"
    fail_checks: list[str] = Field(default_factory=list)
    warn_checks: list[str] = Field(default_factory=list)
    # Deterministic Skeptic (Run 1)
    det_disposition: str = "N/A"
    det_citations_valid: bool = False
    det_summary: str = ""


def _resolve_reference_ephemeris(
    target: EvalTarget,
    arch: ArchiveClient,
) -> dict[str, Any]:
    """Query NASA Exoplanet Archive `pscomppars` and `toi` for exact ephemeris."""
    out: dict[str, Any] = {
        "ra_deg": None,
        "dec_deg": None,
        "t0_btjd": target.fallback_t0_btjd,
        "period_days": target.fallback_period_days,
        "duration_hours": target.fallback_duration_hours,
        "depth_ppm": target.fallback_depth_ppm,
    }
    if target.ps_name:
        try:
            q = (
                "SELECT pl_name, ra, dec, pl_orbper, pl_tranmid, pl_trandur, pl_trandep "
                f"FROM pscomppars WHERE pl_name = '{target.ps_name}'"
            )
            rows = arch.query_nasa_exoplanet_archive(q)
            if rows:
                r = rows[0]
                if r.get("ra") is not None:
                    out["ra_deg"] = float(r["ra"])
                if r.get("dec") is not None:
                    out["dec_deg"] = float(r["dec"])
                if r.get("pl_tranmid") is not None:
                    out["t0_btjd"] = float(r["pl_tranmid"]) - BTJD_OFFSET
                if r.get("pl_orbper") is not None:
                    out["period_days"] = float(r["pl_orbper"])
                if r.get("pl_trandur") is not None:
                    out["duration_hours"] = float(r["pl_trandur"])
                if r.get("pl_trandep") is not None:
                    # pscomppars pl_trandep is in percent -> * 1e4 = ppm
                    out["depth_ppm"] = float(r["pl_trandep"]) * 1e4
        except Exception:
            pass

    if target.toi_id and (out["t0_btjd"] is None or out["ra_deg"] is None):
        try:
            q = (
                "SELECT toi, ra, dec, pl_orbper, pl_tranmid, pl_trandurh, pl_trandep "
                f"FROM toi WHERE toi = '{target.toi_id}'"
            )
            rows = arch.query_nasa_exoplanet_archive(q)
            if rows:
                r = rows[0]
                if out["ra_deg"] is None and r.get("ra") is not None:
                    out["ra_deg"] = float(r["ra"])
                if out["dec_deg"] is None and r.get("dec") is not None:
                    out["dec_deg"] = float(r["dec"])
                if out["t0_btjd"] is None and r.get("pl_tranmid") is not None:
                    out["t0_btjd"] = float(r["pl_tranmid"]) - BTJD_OFFSET
                if out["period_days"] is None and r.get("pl_orbper") is not None:
                    out["period_days"] = float(r["pl_orbper"])
                if r.get("pl_trandurh") is not None:
                    out["duration_hours"] = float(r["pl_trandurh"])
                if r.get("pl_trandep") is not None:
                    # toi table pl_trandep is already in ppm
                    out["depth_ppm"] = float(r["pl_trandep"])
        except Exception:
            pass

    return out


def _find_transit_in_sector(
    t_arr: np.ndarray,
    t0_ref: float | None,
    period_days: float | None,
) -> float | None:
    """Project reference ephemeris into `[t_arr.min(), t_arr.max()]` if a transit falls inside."""
    if t0_ref is None or t_arr.size < 20:
        return None
    tmin = float(t_arr.min())
    tmax = float(t_arr.max())
    if tmin <= t0_ref <= tmax:
        if np.sum(np.abs(t_arr - t0_ref) < 0.25) >= 3:
            return t0_ref
    if period_days is None or period_days <= 0:
        return None
    k_lo = math.floor((tmin - t0_ref) / period_days)
    k_hi = math.ceil((tmax - t0_ref) / period_days)
    for k in range(k_lo, k_hi + 1):
        cand = t0_ref + k * period_days
        if tmin + 0.15 <= cand <= tmax - 0.15:
            if np.sum(np.abs(t_arr - cand) < 0.25) >= 3:
                return float(cand)
    return None


def _mask_novelty_check(checks: list[CheckResult]) -> tuple[list[CheckResult], str]:
    """Return a novelty-blinded copy of checks plus the original novelty_status."""
    raw_status = "UNKNOWN"
    out: list[CheckResult] = []
    for c in checks:
        if c.name == "novelty_crossmatch":
            raw_status = str(c.metrics.get("novelty_status", "UNKNOWN"))
            out.append(
                CheckResult(
                    name="novelty_crossmatch",
                    status="PASS",
                    score=1.0,
                    metrics={"novelty_status": "BLINDED_FOR_EVAL"},
                    explanation="Novelty masked for retrospective astrophysical benchmark.",
                )
            )
        else:
            out.append(c)
    return out, raw_status


def _pick_candidate_sectors(
    tic_id: int,
    t0_ref: float | None,
    period_days: float | None,
    preferred_sectors: list[int],
) -> list[int]:
    """List available TESS sectors via metadata search and pick 1-3 sectors matching a transit."""
    if preferred_sectors:
        return list(preferred_sectors)
    try:
        srch = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
        if len(srch) == 0:
            return []
        avail_secs: list[int] = []
        for idx in range(len(srch)):
            m_str = str(srch.mission[idx])
            parts = m_str.split()
            for p in parts:
                if p.isdigit():
                    sec = int(p)
                    if sec not in avail_secs:
                        avail_secs.append(sec)
        avail_secs.sort()
        if not avail_secs:
            return []
        if t0_ref is None:
            return avail_secs[:2]
        matched: list[int] = []
        for sec in avail_secs:
            s_lo = 1325.3 + (sec - 1) * 27.4 - 4.0
            s_hi = 1325.3 + sec * 27.4 + 4.0
            if s_lo <= t0_ref <= s_hi:
                matched.append(sec)
                continue
            if period_days is not None and period_days > 0:
                k_lo = math.floor((s_lo - t0_ref) / period_days)
                k_hi = math.ceil((s_hi - t0_ref) / period_days)
                for k in range(k_lo, k_hi + 1):
                    cand = t0_ref + k * period_days
                    if s_lo <= cand <= s_hi:
                        matched.append(sec)
                        break
        return matched[:3] if matched else avail_secs[:2]
    except Exception:
        return []


def _load_cached_lightcurves(
    cache_root: Path,
    tic_id: int,
    preferred_sectors: list[int] | None = None,
) -> list[tess.TessLightCurveData]:
    """Load already-cached Tier-1 TESS parquet light curves directly without MAST search."""
    tic_dir = cache_root / "tier1" / "tess" / f"tic_{int(tic_id)}"
    if not tic_dir.exists():
        return []
    pref_set = set(preferred_sectors) if preferred_sectors else None
    out: list[tess.TessLightCurveData] = []
    # Prefer SPOC 120s first, then TESS-SPOC, then QLP
    files = sorted(
        tic_dir.glob("*.parquet"),
        key=lambda p: (
            0 if "_SPOC_" in p.name else (1 if "_TESS-SPOC_" in p.name else 2),
            p.name,
        ),
    )
    for pf in files:
        try:
            stem = pf.stem  # e.g. s039_SPOC_120s
            parts = stem.split("_")
            sec = int(parts[0].lstrip("s"))
            if pref_set is not None and sec not in pref_set:
                continue
            author = parts[1] if len(parts) > 1 else "SPOC"
            cad = float(parts[2].rstrip("s")) if len(parts) > 2 else 120.0
            df = pd.read_parquet(pf)
            out.append(
                tess.TessLightCurveData(
                    tic_id=int(tic_id),
                    sector=sec,
                    author=author,
                    cadence_sec=cad,
                    time_btjd=df["time_btjd"].to_numpy(dtype=float).tolist(),
                    flux=df["flux"].to_numpy(dtype=float).tolist(),
                    flux_err=df["flux_err"].to_numpy(dtype=float).tolist(),
                    quality=df["quality"].to_numpy(dtype=int).tolist(),
                )
            )
        except Exception:
            continue
    return out


def run_real_sky_evaluation(
    out_dir: Path = Path("artifacts/real_sky_eval"),
    cache_root: Path = Path("cache"),
    targets: list[EvalTarget] | None = None,
) -> tuple[list[TargetEvalResult], list[dict[str, Any]]]:
    """Execute Run 1 (blind detection + live vetting + DeterministicSkepticBackend)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_list = targets or CURATED_REAL_SKY_TARGETS
    cfg = config.PipelineConfig()
    # Lower search floor to 5.0 during eval so we can measure both 7-sigma and 5-sigma recall
    mf_cfg = config.MatchedFilterConfig(min_snr_blind=5.0)

    results: list[TargetEvalResult] = []
    exported_packets: list[dict[str, Any]] = []

    with db.ExoMonoDB(cache_root / "exomono.db") as store:
        cache = cache_manager.TieredCacheManager(cache_root, store)
        t_client = tess.TessClient(cache=cache)
        g_client = gaia_dr4.GaiaDR4Client(cache=cache, timeout_sec=12.0)
        det_backend = DeterministicSkepticBackend(temperature=0.0)

        with ArchiveClient(timeout_sec=15.0) as arch:
            for tgt in target_list:
                print(f"\n=== [{tgt.eval_id}] {tgt.name} (TIC {tgt.tic_id}) [{tgt.tier}] ===", flush=True)
                cand_id = f"{tgt.eval_id}_BLIND-{tgt.tic_id}"
                rec = TargetEvalResult(
                    eval_id=tgt.eval_id,
                    candidate_id=cand_id,
                    name=tgt.name,
                    tic_id=tgt.tic_id,
                    tier=tgt.tier,
                    label=tgt.label,
                )
                try:
                    ref = _resolve_reference_ephemeris(tgt, arch)
                    rec.ref_period_days = ref["period_days"]
                    rec.ref_duration_hours = ref["duration_hours"]
                    rec.ref_depth_ppm = ref["depth_ppm"]

                    # Prefer already-cached Tier-1 TESS light curves (instant); fall back to MAST.
                    lcs = _load_cached_lightcurves(
                        cache_root, tgt.tic_id, preferred_sectors=tgt.preferred_sectors
                    )
                    if not lcs:
                        cand_secs = _pick_candidate_sectors(
                            tgt.tic_id,
                            ref["t0_btjd"],
                            ref["period_days"],
                            tgt.preferred_sectors,
                        )
                        lcs = t_client.fetch_lightcurves(
                            tic_id=tgt.tic_id,
                            authors=("SPOC",),
                            sectors=cand_secs if cand_secs else None,
                        )
                        if not lcs:
                            lcs = t_client.fetch_lightcurves(
                                tic_id=tgt.tic_id,
                                authors=("TESS-SPOC", "QLP"),
                                sectors=cand_secs if cand_secs else None,
                            )
                    if not lcs:
                        rec.status = "NO_LIGHTCURVE"
                        rec.error_message = f"No TESS light curves returned for TIC {tgt.tic_id}."
                        results.append(rec)
                        print(f"  -> {rec.status}: {rec.error_message}", flush=True)
                        continue

                    # Pick the first sector light curve that actually contains a reference transit
                    chosen_lc = None
                    chosen_t0 = None
                    for lc in lcs:
                        raw_t = np.asarray(lc.time_btjd, dtype=float)
                        raw_q = np.asarray(lc.quality, dtype=np.int64)
                        good = tess.quality_good_mask(raw_q) & np.isfinite(raw_t)
                        if int(np.sum(good)) < 30:
                            continue
                        t_in = _find_transit_in_sector(raw_t[good], ref["t0_btjd"], ref["period_days"])
                        if t_in is not None:
                            chosen_lc = lc
                            chosen_t0 = t_in
                            break

                    if chosen_lc is None:
                        # Fallback to first available sector
                        chosen_lc = lcs[0]
                        raw_t = np.asarray(chosen_lc.time_btjd, dtype=float)
                        chosen_t0 = ref["t0_btjd"]

                    rec.sector_used = int(chosen_lc.sector)
                    rec.lc_author = str(chosen_lc.author)
                    rec.ref_t0_btjd = float(chosen_t0) if chosen_t0 is not None else None

                    raw_t = np.asarray(chosen_lc.time_btjd, dtype=float)
                    raw_f = np.asarray(chosen_lc.flux, dtype=float)
                    raw_fe = np.asarray(chosen_lc.flux_err, dtype=float)
                    raw_q = np.asarray(chosen_lc.quality, dtype=np.int64)
                    good = (
                        tess.quality_good_mask(raw_q)
                        & np.isfinite(raw_t)
                        & np.isfinite(raw_f)
                        & (raw_f > 0)
                    )
                    t_good = raw_t[good]
                    f_good = raw_f[good]
                    med_raw = float(np.median(f_good))
                    fe_good = (
                        (raw_fe[good] / med_raw)
                        if (raw_fe.size == raw_t.size and med_raw > 0)
                        else np.full_like(t_good, 5e-4)
                    )
                    q_good = raw_q[good]

                    # 1. Detrend
                    det = detrend.detrend_lightcurve(t_good, f_good, cfg=cfg.detrend)

                    # 2. Blind matched filter
                    dips = matched_filter.scan_single_transits(
                        det.time_btjd,
                        det.detrended_flux,
                        cfg=mf_cfg,
                        tic_id=tgt.tic_id,
                        sector=rec.sector_used,
                    )

                    # Match against reference t0 (within max(0.6 * T14, 0.35 d))
                    match_tol_days = max(0.6 * (float(ref["duration_hours"] or 8.0) / 24.0), 0.35)
                    matched_dip = None
                    if chosen_t0 is not None and dips:
                        near = [d for d in dips if abs(d.t0_btjd - chosen_t0) <= match_tol_days]
                        if near:
                            matched_dip = max(near, key=lambda d: d.snr_red)
                    elif chosen_t0 is None and dips:
                        matched_dip = max(dips, key=lambda d: d.snr_red)

                    if matched_dip is not None:
                        rec.blind_recovered_5sigma = True
                        rec.blind_recovered_7sigma = matched_dip.snr_red >= cfg.matched_filter.min_snr_blind
                        rec.ephemeris_source = "blind"
                        rec.detected_t0_btjd = float(matched_dip.t0_btjd)
                        rec.delta_t0_hours = (
                            float((matched_dip.t0_btjd - chosen_t0) * 24.0)
                            if chosen_t0 is not None
                            else None
                        )
                        rec.detected_duration_hours = float(matched_dip.duration_hours)
                        rec.detected_depth_ppm = float(matched_dip.depth_ppm)
                        rec.detected_snr_red = float(matched_dip.snr_red)
                        use_t0 = float(matched_dip.t0_btjd)
                        use_dur = float(matched_dip.duration_hours)
                        use_depth = float(matched_dip.depth_ppm)
                        use_snr = float(matched_dip.snr_red)
                    else:
                        rec.ephemeris_source = "reference_fallback"
                        use_t0 = float(chosen_t0) if chosen_t0 is not None else float(np.median(det.time_btjd))
                        use_dur = float(ref["duration_hours"] or 8.0)
                        use_depth = float(ref["depth_ppm"] or 5000.0)
                        use_snr = 5.0

                    print(
                        f"  Sector {rec.sector_used} ({rec.lc_author}): "
                        f"blind_7sig={rec.blind_recovered_7sigma}, blind_5sig={rec.blind_recovered_5sigma}, "
                        f"SNR={rec.detected_snr_red}, dT0_hr={rec.delta_t0_hours}",
                        flush=True,
                    )

                    # 3. Gather multi-modal telemetry (TIC, Gaia DR4, TPF DIA)
                    ra_deg = float(ref["ra_deg"]) if ref["ra_deg"] is not None else 0.0
                    dec_deg = float(ref["dec_deg"]) if ref["dec_deg"] is not None else 0.0
                    telemetry = gather_candidate_telemetry(
                        tic_id=tgt.tic_id,
                        t0_btjd=use_t0,
                        duration_hours=use_dur,
                        depth_ppm=use_depth,
                        sector=rec.sector_used,
                        ra_deg=ra_deg,
                        dec_deg=dec_deg,
                        gaia_client=g_client,
                        tess_client=t_client,
                        cfg=cfg,
                        fetch_tpf=True,
                        offline=False,
                    )

                    # 4. Run full deterministic vetting gauntlet using TIC-resolved coordinates
                    checks, _post = run_vetting_gauntlet_for_candidate(
                        tic_id=tgt.tic_id,
                        t0_btjd=use_t0,
                        duration_hours=use_dur,
                        depth_ppm=use_depth,
                        sector=rec.sector_used,
                        ra_deg=telemetry.ra_deg,
                        dec_deg=telemetry.dec_deg,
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
                        flux_err=fe_good,
                        quality=q_good,
                        raw_flux=f_good,
                        raw_time_btjd=raw_t,
                        raw_quality=raw_q,
                        reported_snr_red=use_snr,
                        tpf_cube=telemetry.tpf_cube,
                        tpf_time_btjd=telemetry.tpf_time_btjd,
                        tpf_quality=telemetry.tpf_quality,
                        target_col=telemetry.target_col,
                        target_row=telemetry.target_row,
                        gaia_neighbors=telemetry.gaia_neighbors,
                        queried_cone_arcsec=telemetry.queried_cone_arcsec,
                        epoch_rv=telemetry.epoch_rv,
                        epoch_astro=telemetry.epoch_astro,
                        epoch_phot=telemetry.epoch_phot,
                        archive_client=arch,
                        allow_evolved=False,
                        cfg=cfg,
                    )

                    blinded_checks, raw_nov = _mask_novelty_check(checks)
                    rec.raw_novelty_status = raw_nov
                    rec.aggregate_vet_status_blinded = aggregate_status(blinded_checks)
                    rec.fail_checks = [c.name for c in blinded_checks if c.status == "FAIL"]
                    rec.warn_checks = [c.name for c in blinded_checks if c.status == "WARN"]

                    _chrom, host_sum, chrom_sum, _arch_sum = build_chromaticity_and_packet_summaries(
                        depth_ppm=use_depth,
                        host_teff_k=telemetry.host_teff_k,
                        checks=blinded_checks,
                        telemetry=telemetry,
                    )

                    packet = build_skeptic_packet(
                        candidate_id=cand_id,
                        tic_id_for_blinding=tgt.tic_id,
                        t0_btjd=use_t0,
                        duration_hours=use_dur,
                        depth_ppm=use_depth,
                        snr_red=use_snr,
                        discovery_mode="mode_b_blind",
                        check_results=blinded_checks,
                        host_summary=host_sum,
                        chromaticity_summary=chrom_sum,
                    )

                    # 5. Run 1: Deterministic Skeptic
                    det_verdict = run_skeptic_review(packet=packet, backend=det_backend)
                    rec.det_disposition = det_verdict.disposition
                    rec.det_citations_valid = bool(det_verdict.citation_validation_passed)
                    rec.det_summary = det_verdict.summary

                    exported_packets.append(
                        {
                            "eval_id": tgt.eval_id,
                            "candidate_id": cand_id,
                            "label": tgt.label,
                            "tier": tgt.tier,
                            "packet": packet.model_dump(mode="json"),
                        }
                    )
                    print(
                        f"  Vet(blinded)={rec.aggregate_vet_status_blinded} "
                        f"FAIL={rec.fail_checks} WARN={rec.warn_checks} "
                        f"raw_novelty={raw_nov} -> DetSkeptic={rec.det_disposition}",
                        flush=True,
                    )
                except Exception as exc:  # pylint: disable=broad-except
                    rec.status = "ERROR"
                    rec.error_message = str(exc)
                    print(f"  -> ERROR: {exc}", flush=True)

                results.append(rec)

    # Save packets & Run 1 report
    (out_dir / "packets.json").write_text(
        json.dumps(exported_packets, indent=2), encoding="utf-8"
    )
    run1_payload = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "backend": "deterministic_skeptic (exomono-rule-v1)",
        "results": [r.model_dump(mode="json") for r in results],
    }
    (out_dir / "run1_deterministic.json").write_text(
        json.dumps(run1_payload, indent=2), encoding="utf-8"
    )
    _write_run1_markdown(results, out_dir / "run1_deterministic.md")
    return results, exported_packets


def _write_run1_markdown(results: list[TargetEvalResult], md_path: Path) -> None:
    pos = [r for r in results if r.label == "positive" and r.status == "OK"]
    neg = [r for r in results if r.label == "negative" and r.status == "OK"]
    pos_7sig = sum(1 for r in pos if r.blind_recovered_7sigma)
    pos_5sig = sum(1 for r in pos if r.blind_recovered_5sigma)
    pos_pass_det = sum(1 for r in pos if r.det_disposition == "CANDIDATE_FOR_HUMAN_REVIEW")
    pos_surv_det = sum(1 for r in pos if r.det_disposition != "REJECT")
    neg_rej_det = sum(1 for r in neg if r.det_disposition == "REJECT")
    neg_noncand_det = sum(1 for r in neg if r.det_disposition != "CANDIDATE_FOR_HUMAN_REVIEW")

    lines = [
        "# ExoMono Real-Sky Evaluation — Run 1 (Deterministic / Non-LLM)",
        "",
        f"- **Targets Evaluated:** {len(results)} (`{len(pos)}` positive OK, `{len(neg)}` negative OK)",
        f"- **Blind Detection Recall (Positives, SNR >= 7.0):** {pos_7sig}/{len(pos)}",
        f"- **Blind Detection Recall (Positives, SNR >= 5.0):** {pos_5sig}/{len(pos)}",
        f"- **Deterministic Skeptic Strict TPR (`CANDIDATE`):** {pos_pass_det}/{len(pos)}",
        f"- **Deterministic Skeptic Survival (`CANDIDATE` or `HOLD`):** {pos_surv_det}/{len(pos)}",
        f"- **Deterministic Skeptic Negative Rejection (`REJECT`):** {neg_rej_det}/{len(neg)} (Non-Candidate TNR: {neg_noncand_det}/{len(neg)})",
        "",
        "| ID | Target | Tier | Label | Sec | Blind 7σ | SNR | Vet Status | FAIL Checks | Det Skeptic | Raw Novelty |",
        "| :--- | :--- | :--- | :--- | ---: | :---: | ---: | :--- | :--- | :--- | :--- |",
    ]
    for r in results:
        snr_txt = f"{r.detected_snr_red:.1f}" if r.detected_snr_red is not None else "—"
        fails = ", ".join(r.fail_checks) if r.fail_checks else "—"
        b7 = "YES" if r.blind_recovered_7sigma else ("5σ" if r.blind_recovered_5sigma else "NO")
        lines.append(
            f"| `{r.eval_id}` | {r.name} (`TIC {r.tic_id}`) | {r.tier} | {r.label} | "
            f"{r.sector_used} | {b7} | {snr_txt} | `{r.aggregate_vet_status_blinded}` | "
            f"{fails} | `{r.det_disposition}` | `{r.raw_novelty_status}` |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_antigravity_llm_verdicts(
    out_dir: Path = Path("artifacts/real_sky_eval"),
    llm_model_label: str = "antigravity-llm",
) -> Path:
    """Validate Antigravity LLM verdicts against blinded packets and write side-by-side comparison."""
    run1_data = json.loads((out_dir / "run1_deterministic.json").read_text(encoding="utf-8"))
    packets_raw = json.loads((out_dir / "packets.json").read_text(encoding="utf-8"))
    llm_raw = json.loads((out_dir / "llm_raw_verdicts.json").read_text(encoding="utf-8"))

    pkt_by_id = {
        p["candidate_id"]: SkepticPacket.model_validate(p["packet"]) for p in packets_raw
    }
    llm_by_id: dict[str, AgentVerdict] = {}
    for item in llm_raw:
        cid = item["candidate_id"]
        pkt = pkt_by_id[cid]
        raw_v = AgentVerdict.model_validate(item)
        gated = validate_and_gate_verdict(pkt, raw_v)
        llm_by_id[cid] = gated

    rows = []
    for r in run1_data["results"]:
        cid = r["candidate_id"]
        lv = llm_by_id.get(cid)
        rows.append(
            {
                **r,
                "llm_disposition": lv.disposition if lv else "MISSING",
                "llm_citations_valid": bool(lv.citation_validation_passed) if lv else False,
                "llm_fail_locked": bool(lv.deterministic_fail_locked) if lv else False,
                "llm_validation_errors": lv.validation_errors if lv else [],
                "llm_summary": lv.summary if lv else "",
            }
        )

    pos = [r for r in rows if r["label"] == "positive" and r["status"] == "OK"]
    neg = [r for r in rows if r["label"] == "negative" and r["status"] == "OK"]

    def _stats(key: str) -> dict[str, Any]:
        tp = sum(1 for r in pos if r[key] == "CANDIDATE_FOR_HUMAN_REVIEW")
        surv = sum(1 for r in pos if r[key] != "REJECT")
        tn_strict = sum(1 for r in neg if r[key] == "REJECT")
        tn_noncand = sum(1 for r in neg if r[key] != "CANDIDATE_FOR_HUMAN_REVIEW")
        return {
            "tp": tp,
            "surv": surv,
            "n_pos": len(pos),
            "tn_reject": tn_strict,
            "tn_noncand": tn_noncand,
            "n_neg": len(neg),
        }

    s_det = _stats("det_disposition")
    s_llm = _stats("llm_disposition")
    llm_cit_ok = sum(1 for r in rows if r["status"] == "OK" and r["llm_citations_valid"])
    n_ok = len(pos) + len(neg)

    comp = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "llm_model": llm_model_label,
        "deterministic_stats": s_det,
        "llm_stats": s_llm,
        "llm_citation_valid_count": llm_cit_ok,
        "n_ok": n_ok,
        "rows": rows,
    }
    (out_dir / "comparison_report.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    md_lines = [
        "# ExoMono Real-Sky Evaluation — Run 1 (Non-LLM) vs Run 2 (Antigravity LLM)",
        "",
        f"- **Run 1 Backend:** `deterministic_skeptic` (`exomono-rule-v1`)",
        f"- **Run 2 Backend:** `{llm_model_label}` (isolated blinded `SkepticPacket` review in Antigravity)",
        "",
        "## Summary Comparison",
        "",
        "| Metric | Run 1 (Non-LLM) | Run 2 (Antigravity LLM) |",
        "| :--- | ---: | ---: |",
        f"| **Positive Strict TPR (`CANDIDATE`)** | {s_det['tp']}/{s_det['n_pos']} | {s_llm['tp']}/{s_llm['n_pos']} |",
        f"| **Positive Survival (`CANDIDATE` + `HOLD`)** | {s_det['surv']}/{s_det['n_pos']} | {s_llm['surv']}/{s_llm['n_pos']} |",
        f"| **Negative Strict Rejection (`REJECT`)** | {s_det['tn_reject']}/{s_det['n_neg']} | {s_llm['tn_reject']}/{s_llm['n_neg']} |",
        f"| **Negative Specificity (Non-`CANDIDATE`)** | {s_det['tn_noncand']}/{s_det['n_neg']} | {s_llm['tn_noncand']}/{s_llm['n_neg']} |",
        f"| **Citation Validation Pass Rate** | {sum(1 for r in rows if r['status']=='OK' and r['det_citations_valid'])}/{n_ok} | {llm_cit_ok}/{n_ok} |",
        "",
        "## Target-by-Target Breakdown",
        "",
        "| ID | Target | Label | Blind 7σ | SNR | Vet Status | Run 1 (Non-LLM) | Run 2 (LLM) | LLM Cit Valid | Agreement |",
        "| :--- | :--- | :--- | :---: | ---: | :--- | :--- | :--- | :---: | :---: |",
    ]
    for r in rows:
        snr_txt = f"{r['detected_snr_red']:.1f}" if r["detected_snr_red"] is not None else "—"
        b7 = "YES" if r["blind_recovered_7sigma"] else ("5σ" if r["blind_recovered_5sigma"] else "NO")
        agree = "MATCH" if r["det_disposition"] == r["llm_disposition"] else "DIFF"
        md_lines.append(
            f"| `{r['eval_id']}` | {r['name']} | {r['label']} | {b7} | {snr_txt} | "
            f"`{r['aggregate_vet_status_blinded']}` | `{r['det_disposition']}` | "
            f"`{r['llm_disposition']}` | {r['llm_citations_valid']} | **{agree}** |"
        )
    md_path = out_dir / "comparison_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return md_path


if __name__ == "__main__":
    run_real_sky_evaluation()
