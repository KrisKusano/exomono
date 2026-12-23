"""Instrumental and systematic adversarial vetting checks (Phase 3a).

Implements deterministic falsification kill-switches:
1. CCD-wide coincidence histogram across a batch sweep (catches scattered-light
   glints and rolling-band systematics).
2. Solar System object (asteroid) crossing check via IMCCE SkyBoT across both
   the target aperture and the background annulus (catches over-subtraction dips).
3. SPOC quality flags (Bit 6 = momentum dump/Desat, Bit 5 = Argabrightening,
   Bit 8 = ManualExclude, Bit 12 = Straylight), orbit/sector edges, `SAP_BKG`
   spikes, and pointing/attitude (`POS_CORR1/2`, `MOM_CENTR1/2`) excursions.
4. Saturated-star guard (`T <= 6.8`) and multi-aperture / multi-pipeline depth
   consistency check (`PDCSAP` vs `SAP` vs `QLP`/`TGLC`, small vs large aperture).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent import futures
import math
from typing import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field

from exomono import config
from exomono.constants import (
    BTJD_OFFSET,
    DEFAULT_TESS_SATURATION_TMAG,
    FLAG_DESAT,
    FLAG_QLP_LOW_PRECISION,
    FLAG_SEVERE_MASK,
    FLAG_STRAYLIGHT,
    FLAG_TPF_PHOTOMETRY_BAD_MASK,
)
from exomono.data.archives import ArchiveClient, SkyBoTMatch
from exomono.vet.schema import CheckResult, CheckStatus


class CcdEvent(BaseModel):
    """Minimal event record for CCD-wide coincidence histogramming."""

    tic_id: int
    sector: int
    camera: int
    ccd: int
    t0_btjd: float
    duration_hours: float = 0.0


class CcdCoincidenceBin(BaseModel):
    """A single time bin in a per-(sector, camera, ccd) coincidence histogram."""

    sector: int
    camera: int
    ccd: int
    bin_center_btjd: float
    distinct_tic_count: int
    tic_ids: list[int] = Field(default_factory=list)


def build_ccd_coincidence_histogram(
    events: Sequence[CcdEvent],
    bin_width_days: float = 0.25,
) -> list[CcdCoincidenceBin]:
    """Bin candidate epochs per (sector, camera, ccd) to detect CCD-wide glitches."""
    if bin_width_days <= 0.0:
        raise ValueError("bin_width_days must be positive.")

    grouped: dict[tuple[int, int, int, int], set[int]] = defaultdict(set)
    for ev in events:
        if not np.isfinite(ev.t0_btjd):
            continue
        bin_idx = int(np.floor(ev.t0_btjd / bin_width_days))
        grouped[(ev.sector, ev.camera, ev.ccd, bin_idx)].add(int(ev.tic_id))

    bins: list[CcdCoincidenceBin] = []
    for (sec, cam, ccd, bin_idx), tics in sorted(grouped.items()):
        bins.append(
            CcdCoincidenceBin(
                sector=sec,
                camera=cam,
                ccd=ccd,
                bin_center_btjd=(bin_idx + 0.5) * bin_width_days,
                distinct_tic_count=len(tics),
                tic_ids=sorted(tics),
            )
        )
    return bins


def check_ccd_coincidence(
    t0_btjd: float,
    sector: int,
    camera: int,
    ccd: int,
    batch_events: Sequence[CcdEvent],
    target_tic_id: int | None = None,
    window_days: float = 0.25,
    warn_other_stars: int = 2,
    fail_other_stars: int = 4,
) -> CheckResult:
    """Flag epochs where multiple unrelated stars on the same CCD dip simultaneously."""
    other_tics: set[int] = set()
    same_ccd_total = 0
    for ev in batch_events:
        if (ev.sector, ev.camera, ev.ccd) != (sector, camera, ccd):
            continue
        same_ccd_total += 1
        if target_tic_id is not None and int(ev.tic_id) == int(target_tic_id):
            continue
        if abs(ev.t0_btjd - t0_btjd) <= window_days:
            other_tics.add(int(ev.tic_id))

    n_coinc = len(other_tics)
    if n_coinc >= fail_other_stars:
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"{n_coinc} unrelated stars on Sector {sector} Cam {camera} CCD {ccd} "
            f"dipped within +/-{window_days:.2f} d of BTJD {t0_btjd:.3f} "
            "(CCD-wide systematic / scattered light)."
        )
    elif n_coinc >= warn_other_stars:
        status = "WARN"
        score = 0.4
        explanation = (
            f"{n_coinc} unrelated stars on Sector {sector} Cam {camera} CCD {ccd} "
            f"dipped within +/-{window_days:.2f} d of BTJD {t0_btjd:.3f}."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Isolated epoch on Sector {sector} Cam {camera} CCD {ccd} "
            f"({n_coinc} coincident unrelated stars within +/-{window_days:.2f} d)."
        )

    return CheckResult(
        name="ccd_coincidence",
        status=status,
        score=score,
        metrics={
            "sector": int(sector),
            "camera": int(camera),
            "ccd": int(ccd),
            "window_days": float(window_days),
            "coincident_other_stars": int(n_coinc),
            "same_ccd_batch_events": int(same_ccd_total),
        },
        explanation=explanation,
    )


def check_asteroid_crossing(
    t0_btjd: float,
    target_tmag: float,
    matches: Sequence[SkyBoTMatch] | None = None,
    archive_client: ArchiveClient | None = None,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    duration_hours: float = 0.0,
    aperture_radius_arcsec: float = 60.0,
    background_annulus_arcsec: float = 180.0,
) -> CheckResult:
    """Check for Solar System objects in the target aperture or background annulus.

    An asteroid passing through the background annulus elevates the local sky
    background estimate and induces an artificial dip via background
    over-subtraction. An asteroid passing through the target aperture induces a
    brightening spike that can corrupt detrending or centroids.
    """
    resolved_matches: list[SkyBoTMatch]
    if matches is not None:
        resolved_matches = list(matches)
    elif archive_client is not None and ra_deg is not None and dec_deg is not None:
        # Query midpoint and, for long durations (> 4 hr), ingress/egress as well.
        epochs_btjd = [t0_btjd]
        if duration_hours > 4.0:
            half_d = 0.5 * (duration_hours / 24.0)
            epochs_btjd = [t0_btjd - half_d, t0_btjd, t0_btjd + half_d]
        by_zone: dict[tuple[str, bool], SkyBoTMatch] = {}
        try:
            def _query_ep(ep: float) -> list[SkyBoTMatch]:
                return archive_client.query_skybot_asteroids(
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    epoch_jd=ep + BTJD_OFFSET,
                    aperture_radius_arcsec=aperture_radius_arcsec,
                    background_annulus_arcsec=background_annulus_arcsec,
                )

            if len(epochs_btjd) > 1:
                with futures.ThreadPoolExecutor(max_workers=len(epochs_btjd)) as pool:
                    all_ep_matches = list(pool.map(_query_ep, epochs_btjd))
            else:
                all_ep_matches = [_query_ep(epochs_btjd[0])]

            for ep_matches in all_ep_matches:
                for m in ep_matches:
                    key = (m.name, bool(m.in_background_annulus))
                    prev = by_zone.get(key)
                    if prev is None or m.separation_arcsec < prev.separation_arcsec:
                        by_zone[key] = m
        except Exception as exc:  # pylint: disable=broad-except
            return CheckResult(
                name="asteroid_crossing",
                status="WARN",
                score=0.5,
                metrics={
                    "n_aperture_matches": 0,
                    "n_background_matches": 0,
                    "brightest_vmag": None,
                    "closest_sep_arcsec": None,
                    "query_error": str(exc),
                },
                explanation=f"SkyBoT asteroid query failed ({exc}); treating as WARN.",
            )
        resolved_matches = list(by_zone.values())
    else:
        return CheckResult(
            name="asteroid_crossing",
            status="WARN",
            score=0.5,
            metrics={
                "n_aperture_matches": 0,
                "n_background_matches": 0,
                "brightest_vmag": None,
                "closest_sep_arcsec": None,
            },
            explanation="SkyBoT asteroid check skipped (neither matches nor ArchiveClient provided).",
        )

    ap_matches = [m for m in resolved_matches if not m.in_background_annulus]
    bkg_matches = [m for m in resolved_matches if m.in_background_annulus]

    vmags = [m.vmag for m in resolved_matches if m.vmag is not None]
    brightest_vmag = float(min(vmags)) if vmags else None
    closest = min(resolved_matches, key=lambda m: m.separation_arcsec) if resolved_matches else None

    # Background-annulus asteroids directly create artificial dips via sky over-subtraction.
    bright_bkg = [
        m for m in bkg_matches if (m.vmag is None or m.vmag <= target_tmag + 5.0)
    ]
    bright_ap = [
        m for m in ap_matches if (m.vmag is None or m.vmag <= target_tmag + 1.0)
    ]

    if bright_bkg:
        status: CheckStatus = "FAIL"
        score = 0.0
        names = ", ".join(m.name for m in bright_bkg[:3])
        explanation = (
            f"Bright Solar System object(s) in background annulus ({names}) "
            f"near BTJD {t0_btjd:.3f}: high risk of background over-subtraction dip."
        )
    elif bright_ap:
        status = "FAIL"
        score = 0.1
        names = ", ".join(m.name for m in bright_ap[:3])
        explanation = (
            f"Very bright Solar System object(s) inside target aperture ({names}) "
            f"near BTJD {t0_btjd:.3f}: severe flux/detrending contamination."
        )
    elif resolved_matches:
        status = "WARN"
        score = 0.5
        names = ", ".join(m.name for m in resolved_matches[:3])
        explanation = (
            f"{len(resolved_matches)} faint/nearby Solar System object(s) ({names}) "
            f"within {background_annulus_arcsec:.0f}\" of target at BTJD {t0_btjd:.3f}."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"No Solar System objects found within {background_annulus_arcsec:.0f}\" "
            f"(aperture + background annulus) at BTJD {t0_btjd:.3f}."
        )

    return CheckResult(
        name="asteroid_crossing",
        status=status,
        score=score,
        metrics={
            "n_aperture_matches": len(ap_matches),
            "n_background_matches": len(bkg_matches),
            "brightest_vmag": brightest_vmag,
            "closest_sep_arcsec": float(closest.separation_arcsec) if closest else None,
            "closest_name": closest.name if closest else None,
        },
        explanation=explanation,
    )


def _robust_mad(arr: np.ndarray) -> float:
    finite = arr[np.isfinite(arr)]
    if finite.size < 3:
        return float("nan")
    med = float(np.median(finite))
    return float(1.4826 * np.median(np.abs(finite - med)))


def check_quality_and_pointing(
    time_btjd: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    quality: Sequence[int] | np.ndarray | None = None,
    flux: Sequence[float] | np.ndarray | None = None,
    sap_bkg: Sequence[float] | np.ndarray | None = None,
    mom_centr1: Sequence[float] | np.ndarray | None = None,
    mom_centr2: Sequence[float] | np.ndarray | None = None,
    pos_corr1: Sequence[float] | np.ndarray | None = None,
    pos_corr2: Sequence[float] | np.ndarray | None = None,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Vet SPOC quality flags, momentum dumps, orbit edges, background, and pointing."""
    cfg = cfg or config.VettingConfig()
    t = np.asarray(time_btjd, dtype=float)
    valid_t = np.isfinite(t)
    if not np.any(valid_t):
        return CheckResult(
            name="quality_and_pointing",
            status="FAIL",
            score=0.0,
            metrics={"n_cadences": 0},
            explanation="No finite timestamps in light curve.",
        )

    order = np.argsort(t[valid_t])
    idx_valid = np.where(valid_t)[0][order]
    t_sorted = t[idx_valid]

    dur_days = max(float(duration_hours) / 24.0, 1.0 / 24.0)
    half_dur = 0.5 * dur_days
    t_start = t0_btjd - half_dur
    t_end = t0_btjd + half_dur

    in_mask = (t_sorted >= t_start) & (t_sorted <= t_end)
    oot_local = (
        (np.abs(t_sorted - t0_btjd) >= 0.75 * dur_days)
        & (np.abs(t_sorted - t0_btjd) <= max(3.0 * dur_days, 1.5))
    )

    reasons: list[str] = []
    sub_statuses: list[CheckStatus] = []

    # 1. Momentum dump (Bit 6 = 32), severe quality flags, Bit 12 Straylight, and QLP Bit 30.
    nearest_desat_hours: float | None = None
    severe_flag_frac: float = 0.0
    straylight_frac: float = 0.0
    qlp_low_precision_frac: float = 0.0
    if quality is not None and len(quality) == len(t):
        q_sorted = np.asarray(quality, dtype=np.int64)[idx_valid]
        desat_t = t_sorted[(q_sorted & FLAG_DESAT) != 0]
        if desat_t.size > 0:
            # Distance from the transit interval [t_start, t_end] to nearest Desat.
            dist_days = np.maximum(0.0, np.maximum(t_start - desat_t, desat_t - t_end))
            nearest_desat_hours = float(np.min(dist_days) * 24.0)
            if nearest_desat_hours <= cfg.momentum_dump_buffer_hours:
                sub_statuses.append("FAIL")
                reasons.append(
                    f"momentum dump (Bit 6) within {nearest_desat_hours:.2f} h of transit"
                )
        n_in = int(np.sum(in_mask))
        if n_in > 0:
            severe_in = int(np.sum((q_sorted[in_mask] & FLAG_SEVERE_MASK) != 0))
            severe_flag_frac = severe_in / float(n_in)
            if severe_flag_frac >= 0.5:
                sub_statuses.append("FAIL")
                reasons.append(
                    f"{100.0 * severe_flag_frac:.0f}% of in-transit cadences have severe quality flags"
                )
            elif severe_flag_frac > 0.1:
                sub_statuses.append("WARN")
                reasons.append(
                    f"{100.0 * severe_flag_frac:.0f}% of in-transit cadences have quality flags"
                )
            stray_in = int(np.sum((q_sorted[in_mask] & FLAG_STRAYLIGHT) != 0))
            straylight_frac = stray_in / float(n_in)
            if straylight_frac >= 0.90:
                sub_statuses.append("FAIL")
                reasons.append(
                    f"{100.0 * straylight_frac:.0f}% of in-transit cadences flagged continuous Straylight (Bit 12 >= 90%)"
                )
            elif straylight_frac >= 0.50:
                sub_statuses.append("WARN")
                reasons.append(
                    f"{100.0 * straylight_frac:.0f}% of in-transit cadences flagged Straylight (Bit 12)"
                )
            qlp_lp_in = int(np.sum((q_sorted[in_mask] & FLAG_QLP_LOW_PRECISION) != 0))
            qlp_low_precision_frac = qlp_lp_in / float(n_in)
            if qlp_low_precision_frac >= 0.75:
                sub_statuses.append("FAIL")
                reasons.append(
                    f"{100.0 * qlp_low_precision_frac:.0f}% of in-transit cadences flagged QLP LowPrecision/Straylight (Bit 30 >= 75%)"
                )
            elif qlp_low_precision_frac >= 0.50:
                sub_statuses.append("WARN")
                reasons.append(
                    f"{100.0 * qlp_low_precision_frac:.0f}% of in-transit cadences flagged QLP LowPrecision/Straylight (Bit 30)"
                )

    # 2. Orbit / sector edge proximity.
    # Exclude bad-quality and NaN/non-positive flux cadences when locating true
    # photometric segment boundaries (fixes trailing NaN/ManualExclude/ScatteredLight
    # cadences masking sector edges, e.g., TIC 331507855 S17), and split on gaps
    # > min(cfg.downlink_gap_days, 0.18) so Extended Mission 2 ~0.218 d perigee
    # downlink gaps (Sectors 56-109, e.g., TIC 5849443 S62/S63) properly break segments.
    edge_good = np.ones(t_sorted.size, dtype=bool)
    if quality is not None and len(quality) == len(t):
        q_sorted_edge = np.asarray(quality, dtype=np.int64)[idx_valid]
        edge_good &= (q_sorted_edge & (FLAG_SEVERE_MASK | FLAG_DESAT)) == 0
    if flux is not None and len(flux) == len(t):
        f_sorted_edge = np.asarray(flux, dtype=float)[idx_valid]
        edge_good &= np.isfinite(f_sorted_edge) & (f_sorted_edge > 0.0)
    t_seg = t_sorted[edge_good] if int(np.sum(edge_good)) >= 2 else t_sorted

    gap_thresh = min(float(cfg.downlink_gap_days), 0.18)
    split_indices = np.where(np.diff(t_seg) > gap_thresh)[0] + 1
    segments = np.split(t_seg, split_indices)
    seg_for_t0 = min(
        segments,
        key=lambda seg: min(abs(seg[0] - t0_btjd), abs(seg[-1] - t0_btjd))
        if not (seg[0] <= t0_btjd <= seg[-1])
        else 0.0,
    )
    dist_left_days = float(t_start - seg_for_t0[0])
    dist_right_days = float(seg_for_t0[-1] - t_end)
    min_edge_days = min(dist_left_days, dist_right_days)
    # Measure ingress/egress coverage within seg_for_t0 so clean complete transits near
    # an orbit edge (e.g., TOI-5678 b) remain WARN while truncated/partial edge dips FAIL.
    seg_dt = np.diff(seg_for_t0) if seg_for_t0.size >= 2 else np.array([1.0 / 48.0])
    seg_short_dt = seg_dt[(seg_dt > 0.0) & (seg_dt < 0.25)]
    seg_cad = float(np.median(seg_short_dt)) if seg_short_dt.size > 0 else (1.0 / 48.0)
    edge_span = 0.30 * dur_days
    exp_edge_pts = max(edge_span / max(seg_cad, 1e-5), 1.0)
    ing_cov = float(min(1.0, np.sum((seg_for_t0 >= t_start) & (seg_for_t0 <= t_start + edge_span)) / exp_edge_pts))
    eg_cov = float(min(1.0, np.sum((seg_for_t0 >= t_end - edge_span) & (seg_for_t0 <= t_end)) / exp_edge_pts))
    has_full_ing_eg = (ing_cov >= 0.80) and (eg_cov >= 0.80)

    if min_edge_days < 0.0:
        sub_statuses.append("FAIL")
        reasons.append(
            f"transit truncated by orbit/sector boundary (edge margin {min_edge_days:.2f} d)"
        )
    elif min_edge_days < 0.25 and not has_full_ing_eg:
        sub_statuses.append("FAIL")
        reasons.append(
            f"extreme orbit-edge dip ({min_edge_days:.2f} d < 0.25 d) without full ingress/egress "
            f"(ing_cov={ing_cov:.2f}, eg_cov={eg_cov:.2f})"
        )
    elif min_edge_days < cfg.sector_edge_buffer_days:
        sub_statuses.append("WARN")
        reasons.append(
            f"transit within {min_edge_days:.2f} d of orbit/sector edge "
            f"(buffer {cfg.sector_edge_buffer_days:.2f} d)"
        )

    # 3. Background flux (SAP_BKG) spike during transit.
    bkg_zscore: float | None = None
    if sap_bkg is not None and len(sap_bkg) == len(t):
        bkg = np.asarray(sap_bkg, dtype=float)[idx_valid]
        bkg_in = bkg[in_mask & np.isfinite(bkg)]
        bkg_oot = bkg[oot_local & np.isfinite(bkg)]
        if bkg_in.size >= 3 and bkg_oot.size >= 10:
            mad_oot = _robust_mad(bkg_oot)
            med_oot = float(np.median(bkg_oot))
            med_in = float(np.median(bkg_in))
            if np.isfinite(mad_oot) and mad_oot > 0.0:
                bkg_zscore = float((med_in - med_oot) / mad_oot)
                if bkg_zscore >= 5.0:
                    sub_statuses.append("FAIL")
                    reasons.append(f"SAP_BKG spike in-transit (+{bkg_zscore:.1f} sigma)")
                elif bkg_zscore >= 3.0:
                    sub_statuses.append("WARN")
                    reasons.append(f"elevated SAP_BKG in-transit (+{bkg_zscore:.1f} sigma)")

    # 4. Pointing / attitude excursion (prefer POS_CORR1/2, fallback to MOM_CENTR1/2).
    pointing_zscore: float | None = None
    pointing_source: str | None = None
    c1_arr = c2_arr = None
    if (
        pos_corr1 is not None
        and pos_corr2 is not None
        and len(pos_corr1) == len(t)
        and len(pos_corr2) == len(t)
    ):
        c1_arr = np.asarray(pos_corr1, dtype=float)[idx_valid]
        c2_arr = np.asarray(pos_corr2, dtype=float)[idx_valid]
        pointing_source = "pos_corr"
    elif (
        mom_centr1 is not None
        and mom_centr2 is not None
        and len(mom_centr1) == len(t)
        and len(mom_centr2) == len(t)
    ):
        c1_arr = np.asarray(mom_centr1, dtype=float)[idx_valid]
        c2_arr = np.asarray(mom_centr2, dtype=float)[idx_valid]
        pointing_source = "mom_centr"

    if c1_arr is not None and c2_arr is not None:
        fin = np.isfinite(c1_arr) & np.isfinite(c2_arr)
        in_p = in_mask & fin
        oot_p = oot_local & fin
        if int(np.sum(in_p)) >= 3 and int(np.sum(oot_p)) >= 10:
            c1_oot_med = float(np.median(c1_arr[oot_p]))
            c2_oot_med = float(np.median(c2_arr[oot_p]))
            dr_oot = np.hypot(c1_arr[oot_p] - c1_oot_med, c2_arr[oot_p] - c2_oot_med)
            dr_in = np.hypot(c1_arr[in_p] - c1_oot_med, c2_arr[in_p] - c2_oot_med)
            mad_dr = _robust_mad(dr_oot)
            med_dr_oot = float(np.median(dr_oot))
            med_dr_in = float(np.median(dr_in))
            if np.isfinite(mad_dr) and mad_dr > 0.0:
                pointing_zscore = float((med_dr_in - med_dr_oot) / mad_dr)
                if pointing_zscore >= 5.0:
                    sub_statuses.append("FAIL")
                    reasons.append(
                        f"{pointing_source} pointing excursion in-transit (+{pointing_zscore:.1f} sigma)"
                    )
                elif pointing_zscore >= 3.5:
                    sub_statuses.append("WARN")
                    reasons.append(
                        f"moderate {pointing_source} excursion (+{pointing_zscore:.1f} sigma)"
                    )

    if "FAIL" in sub_statuses:
        status: CheckStatus = "FAIL"
        score = 0.0
    elif "WARN" in sub_statuses:
        status = "WARN"
        score = 0.5
    else:
        status = "PASS"
        score = 1.0

    explanation = (
        "; ".join(reasons)
        if reasons
        else "Quality flags, momentum dumps, orbit edges, background, and pointing are clean."
    )

    return CheckResult(
        name="quality_and_pointing",
        status=status,
        score=score,
        metrics={
            "nearest_desat_hours": nearest_desat_hours,
            "severe_quality_frac": float(severe_flag_frac),
            "straylight_frac": float(straylight_frac),
            "qlp_low_precision_frac": float(qlp_low_precision_frac),
            "min_orbit_edge_days": float(min_edge_days),
            "edge_ingress_cov": float(ing_cov),
            "edge_egress_cov": float(eg_cov),
            "sap_bkg_zscore": bkg_zscore,
            "pointing_zscore": pointing_zscore,
            "pointing_source": pointing_source,
        },
        explanation=explanation,
    )


def check_saturated_star_guard(
    tmag: float,
    saturation_tmag: float = DEFAULT_TESS_SATURATION_TMAG,
) -> CheckResult:
    """Flag bright saturated stars (T <= 7.5 per TESS Instrument Handbook)."""
    is_sat = bool(tmag <= saturation_tmag)
    if is_sat:
        return CheckResult(
            name="saturated_star_guard",
            status="WARN",
            score=0.5,
            metrics={
                "tmag": float(tmag),
                "saturation_tmag": float(saturation_tmag),
                "is_saturated": True,
            },
            explanation=(
                f"Bright saturated host (T={tmag:.2f} <= {saturation_tmag:.1f}): "
                "TESS bleed columns can bias difference-image centroids; "
                "centroid FAILs will be downgraded to WARN."
            ),
        )
    return CheckResult(
        name="saturated_star_guard",
        status="PASS",
        score=1.0,
        metrics={
            "tmag": float(tmag),
            "saturation_tmag": float(saturation_tmag),
            "is_saturated": False,
        },
        explanation=f"Host is unsaturated (T={tmag:.2f} > {saturation_tmag:.1f}).",
    )


def check_multi_aperture_depth(
    depths_by_source: Mapping[str, tuple[float, float]],
    warn_sigma: float = 2.5,
    fail_sigma: float = 4.0,
    crowdsap: float | None = None,
) -> CheckResult:
    """Compare transit depth (ppm, err_ppm) across pipelines and aperture sizes.

    Catches pipeline-only artifacts (dip present in PDCSAP but absent in SAP/QLP)
    and severe aperture-dependent background blends (large aperture significantly
    deeper than small aperture).

    Note: `PDCSAP` is crowding-corrected by `CROWDSAP` (`delta_PDCSAP = delta_SAP / CROWDSAP`),
    whereas raw `SAP` is not. When comparing `PDCSAP` against raw `SAP` in a
    crowded field, pass `crowdsap` (in `(0, 1]`) so `SAP` is crowding-corrected
    before comparison, or supply crowding-corrected depths directly.
    """
    apply_crowdsap = crowdsap is not None and 0.0 < crowdsap <= 1.0
    valid: list[tuple[str, float, float]] = []
    for k, (d, e) in depths_by_source.items():
        df, ef = float(d), float(e)
        if not (np.isfinite(df) and np.isfinite(ef) and ef > 0.0):
            continue
        if apply_crowdsap and k.upper() == "SAP":
            assert crowdsap is not None
            df = df / float(crowdsap)
            ef = ef / float(crowdsap)
        valid.append((k, df, ef))
    if len(valid) < 2:
        return CheckResult(
            name="multi_aperture_depth",
            status="WARN",
            score=0.6,
            metrics={"n_sources": len(valid), "max_delta_sigma": None},
            explanation="Fewer than 2 valid aperture/pipeline depth measurements to compare.",
        )

    max_sigma = 0.0
    worst_pair = ""
    min_depth = min(d for _, d, _ in valid)
    max_depth = max(d for _, d, _ in valid)
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            n1, d1, e1 = valid[i]
            n2, d2, e2 = valid[j]
            sig = abs(d1 - d2) / float(np.hypot(e1, e2))
            if sig > max_sigma:
                max_sigma = sig
                worst_pair = f"{n1}_vs_{n2}"

    depth_ratio = (max_depth / min_depth) if min_depth > 0.0 else float("inf")
    any_vanished = (min_depth <= 0.0) and (max_depth > 0.0) and (max_sigma >= fail_sigma)

    if any_vanished or (max_sigma >= fail_sigma and depth_ratio >= 1.5):
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"Depth inconsistent across apertures/pipelines ({worst_pair}: "
            f"{max_sigma:.1f} sigma, min={min_depth:.0f} ppm, max={max_depth:.0f} ppm)."
        )
    elif max_sigma >= warn_sigma:
        status = "WARN"
        score = 0.5
        explanation = (
            f"Moderate depth tension across apertures/pipelines ({worst_pair}: "
            f"{max_sigma:.1f} sigma)."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Consistent transit depth across {len(valid)} apertures/pipelines "
            f"(max tension {max_sigma:.1f} sigma)."
        )

    return CheckResult(
        name="multi_aperture_depth",
        status=status,
        score=score,
        metrics={
            "n_sources": len(valid),
            "max_delta_sigma": float(max_sigma),
            "worst_pair": worst_pair,
            "min_depth_ppm": float(min_depth),
            "max_depth_ppm": float(max_depth),
            "depth_ratio": float(depth_ratio) if np.isfinite(depth_ratio) else None,
            "crowdsap_applied": float(crowdsap) if apply_crowdsap else None,
        },
        explanation=explanation,
    )


def check_gap_and_ramp(
    time_btjd: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    depth_ppm: float,
    raw_flux: Sequence[float] | np.ndarray | None = None,
    raw_time_btjd: Sequence[float] | np.ndarray | None = None,
    raw_quality: Sequence[int] | np.ndarray | None = None,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Guard against ingress/egress data gaps and post-downlink thermal ramps.

    Catches artifacts such as dips sitting immediately after a TESS downlink gap
    on a steep thermal ramp or truncated by a multi-hour gap overlapping ingress
    or egress (often accompanied by momentum dumps at the gap boundary).
    """
    cfg = cfg or config.VettingConfig()
    t = np.asarray(time_btjd, dtype=float)
    valid_t = np.isfinite(t)
    if int(np.sum(valid_t)) < 5:
        return CheckResult(
            name="gap_and_ramp",
            status="WARN",
            score=0.5,
            metrics={
                "max_intransit_gap_days": None,
                "max_intransit_gap_frac": None,
                "ingress_coverage": None,
                "egress_coverage": None,
                "post_downlink_days": None,
                "ramp_to_depth_ratio": None,
                "desat_on_gap": False,
            },
            explanation="Insufficient finite timestamps for gap/ramp vetting.",
        )

    idx_valid = np.flatnonzero(valid_t)
    order = idx_valid[np.argsort(t[idx_valid])]
    t_sorted = t[order]

    dur_days = max(float(duration_hours) / 24.0, 1.0 / 24.0)
    half_dur = 0.5 * dur_days
    t_start = float(t0_btjd) - half_dur
    t_end = float(t0_btjd) + half_dur

    dt = np.diff(t_sorted)
    short_dt = dt[(dt > 0.0) & (dt < 0.25)]
    cadence_days = float(np.median(short_dt)) if short_dt.size > 0 else (1.0 / 48.0)

    # 1. Data gaps overlapping the transit interval [t_start, t_end].
    t_left = t_sorted[:-1]
    t_right = t_sorted[1:]
    ov_mask = (t_right > t_start) & (t_left < t_end)
    if np.any(ov_mask):
        ov_indices = np.flatnonzero(ov_mask)
        best_ov = int(ov_indices[int(np.argmax(dt[ov_indices]))])
        max_gap_days = float(dt[best_ov])
        max_gap_start = float(t_left[best_ov])
        max_gap_end = float(t_right[best_ov])
    else:
        max_gap_days = 0.0
        max_gap_start = float("nan")
        max_gap_end = float("nan")
    max_gap_frac = float(max_gap_days / dur_days)

    # Ingress [t_start, t_start + 0.30 * dur_days] and egress [t_end - 0.30 * dur_days, t_end] coverage.
    edge_span = 0.30 * dur_days
    expected_edge_pts = edge_span / max(cadence_days, 1e-5)
    n_ing = int(np.sum((t_sorted >= t_start) & (t_sorted <= t_start + edge_span)))
    n_eg = int(np.sum((t_sorted >= t_end - edge_span) & (t_sorted <= t_end)))
    ingress_cov = float(min(1.0, n_ing / max(expected_edge_pts, 1.0)))
    egress_cov = float(min(1.0, n_eg / max(expected_edge_pts, 1.0)))
    min_edge_cov = min(ingress_cov, egress_cov)

    # Check if a raw momentum dump (Bit 6) fired directly inside/adjacent to an in-transit gap.
    desat_on_gap = False
    if raw_quality is not None and max_gap_days >= cfg.min_gap_days and np.isfinite(max_gap_start):
        tq_arr = (
            np.asarray(raw_time_btjd, dtype=float)
            if raw_time_btjd is not None
            else t
        )
        rq_arr = np.asarray(raw_quality, dtype=np.int64)
        if rq_arr.size == tq_arr.size:
            desat_t = tq_arr[np.isfinite(tq_arr) & ((rq_arr & FLAG_DESAT) != 0)]
            if desat_t.size > 0:
                desat_on_gap = bool(
                    np.any((desat_t >= max_gap_start - 0.10) & (desat_t <= max_gap_end + 0.10))
                )

    # 2. Proximity to major downlink/orbit gaps (>= cfg.downlink_gap_days) & sector edges + local raw-flux ramp.
    dl_indices = np.flatnonzero(dt >= cfg.downlink_gap_days)
    post_downlink_days: float | None = None
    pre_downlink_days: float | None = None
    seg_start = float(t_sorted[0])
    seg_end = float(t_sorted[-1])
    for gi in dl_indices:
        gap_end = float(t_right[gi])
        gap_start = float(t_left[gi])
        if gap_end <= t0_btjd:
            d_post = float(t0_btjd - gap_end)
            if post_downlink_days is None or d_post < post_downlink_days:
                post_downlink_days = d_post
                seg_start = gap_end
        if gap_start >= t0_btjd:
            d_pre = float(gap_start - t0_btjd)
            if pre_downlink_days is None or d_pre < pre_downlink_days:
                pre_downlink_days = d_pre
                seg_end = gap_start

    # Margin from transit interval [t_start, t_end] to nearest orbit/sector segment boundary.
    edge_to_boundary_days = float(min(t_start - seg_start, seg_end - t_end))
    edge_to_downlink_days: float | None = None
    if post_downlink_days is not None or pre_downlink_days is not None:
        dl_edges: list[float] = []
        if post_downlink_days is not None:
            dl_edges.append(float(t_start - seg_start))
        if pre_downlink_days is not None:
            dl_edges.append(float(seg_end - t_end))
        edge_to_downlink_days = min(dl_edges)

    boundary_dists: list[float] = [edge_to_boundary_days]
    if post_downlink_days is not None:
        boundary_dists.append(post_downlink_days)
    if pre_downlink_days is not None:
        boundary_dists.append(pre_downlink_days)
    min_downlink_days: float | None = float(min(boundary_dists)) if boundary_dists else None

    ramp_slope_ppm_per_day: float | None = None
    ramp_to_depth_ratio: float | None = None
    if raw_flux is not None and len(raw_flux) == len(t):
        f_sorted = np.asarray(raw_flux, dtype=float)[order]
        f_pos = np.isfinite(f_sorted) & (f_sorted > 0.0)
        if int(np.sum(f_pos)) >= 10:
            med_f = float(np.median(f_sorted[f_pos]))
            if med_f > 0.0:
                f_norm = f_sorted / med_f
                # Stay strictly within the same continuous orbit segment [seg_start, seg_end]
                # so inter-orbit flux step offsets across downlink gaps never masquerade as ramps.
                loc_oot = (
                    f_pos
                    & (t_sorted >= seg_start)
                    & (t_sorted <= seg_end)
                    & (np.abs(t_sorted - t0_btjd) > 0.75 * dur_days)
                    & (np.abs(t_sorted - t0_btjd) <= max(1.5, 2.0 * dur_days))
                )
                if int(np.sum(loc_oot)) >= 6:
                    x_loc = t_sorted[loc_oot] - float(t0_btjd)
                    y_loc = f_norm[loc_oot]
                    # Robust 4-sigma MAD clip so isolated flares/cosmic rays do not bias the ramp slope.
                    y_med = float(np.median(y_loc))
                    y_mad = 1.4826 * float(np.median(np.abs(y_loc - y_med)))
                    clip_thresh = 4.0 * y_mad if y_mad > 0.0 else 1e-6
                    inlier = np.abs(y_loc - y_med) <= clip_thresh
                    if int(np.sum(inlier)) >= 6:
                        x_loc = x_loc[inlier]
                        y_loc = y_loc[inlier]
                    if float(np.ptp(x_loc)) > 0.1:
                        slope_val = float(np.polyfit(x_loc, y_loc, 1)[0])
                        ramp_slope_ppm_per_day = float(slope_val * 1e6)
                        depth_frac = max(float(depth_ppm) * 1e-6, 1e-6)
                        ramp_to_depth_ratio = float(abs(slope_val) * dur_days / depth_frac)

    reasons: list[str] = []
    sub_statuses: list[CheckStatus] = []

    if max_gap_days >= cfg.min_gap_days and max_gap_frac >= cfg.max_intransit_gap_frac_fail:
        sub_statuses.append("FAIL")
        reasons.append(
            f"data gap ({max_gap_days:.2f} d = {100.0 * max_gap_frac:.0f}% of T14) overlaps transit/egress"
        )
    elif max_gap_days >= cfg.min_gap_days and max_gap_frac >= cfg.max_intransit_gap_frac_warn:
        sub_statuses.append("WARN")
        reasons.append(
            f"moderate data gap ({max_gap_days:.2f} d = {100.0 * max_gap_frac:.0f}% of T14) overlaps transit"
        )

    if expected_edge_pts >= 3.0 and min_edge_cov < 0.30:
        sub_statuses.append("FAIL")
        reasons.append(
            f"ingress/egress missing (ingress_cov={ingress_cov:.2f}, egress_cov={egress_cov:.2f})"
        )
    elif expected_edge_pts >= 3.0 and min_edge_cov < 0.60:
        sub_statuses.append("WARN")
        reasons.append(
            f"incomplete ingress/egress coverage (ingress_cov={ingress_cov:.2f}, egress_cov={egress_cov:.2f})"
        )

    if desat_on_gap:
        sub_statuses.append("FAIL")
        reasons.append(
            f"momentum dump (Bit 6) fired directly at/inside {max_gap_days:.2f} d transit gap"
        )

    near_downlink = (
        min_downlink_days is not None and min_downlink_days <= cfg.post_downlink_buffer_days
    )
    if near_downlink:
        if (
            ramp_to_depth_ratio is not None
            and ramp_to_depth_ratio >= cfg.post_downlink_ramp_to_depth_fail
        ):
            sub_statuses.append("FAIL")
            reasons.append(
                f"post-downlink/edge thermal ramp ({min_downlink_days:.2f} d from orbit/downlink boundary, "
                f"ramp/depth={ramp_to_depth_ratio:.2f})"
            )
        elif (
            edge_to_downlink_days is not None
            and edge_to_downlink_days < 0.25
            and ramp_to_depth_ratio is not None
            and ramp_to_depth_ratio >= cfg.post_downlink_ramp_to_depth_warn
        ):
            sub_statuses.append("FAIL")
            reasons.append(
                f"dip terminates {edge_to_downlink_days:.2f} d (< 0.25 d) from downlink gap "
                f"on elevated thermal ramp (ramp/depth={ramp_to_depth_ratio:.2f})"
            )
        elif max_gap_days >= cfg.min_gap_days and max_gap_frac >= cfg.max_intransit_gap_frac_warn:
            sub_statuses.append("FAIL")
            reasons.append(
                f"transit sits {min_downlink_days:.2f} d from downlink gap with {max_gap_days:.2f} d in-transit gap"
            )
        elif (
            ramp_to_depth_ratio is not None
            and ramp_to_depth_ratio >= cfg.post_downlink_ramp_to_depth_warn
        ):
            sub_statuses.append("WARN")
            reasons.append(
                f"moderate post-downlink slope ({min_downlink_days:.2f} d from downlink gap, "
                f"ramp/depth={ramp_to_depth_ratio:.2f})"
            )

    if "FAIL" in sub_statuses:
        status: CheckStatus = "FAIL"
        score = 0.0
    elif "WARN" in sub_statuses:
        status = "WARN"
        score = 0.5
    else:
        status = "PASS"
        score = 1.0

    explanation = (
        "; ".join(reasons)
        if reasons
        else (
            f"Clean ingress/egress continuity (max_gap={max_gap_days:.3f} d, "
            f"ing_cov={ingress_cov:.2f}, eg_cov={egress_cov:.2f})."
        )
    )

    return CheckResult(
        name="gap_and_ramp",
        status=status,
        score=score,
        metrics={
            "max_intransit_gap_days": float(max_gap_days),
            "max_intransit_gap_frac": float(max_gap_frac),
            "ingress_coverage": float(ingress_cov),
            "egress_coverage": float(egress_cov),
            "post_downlink_days": float(post_downlink_days) if post_downlink_days is not None else None,
            "min_downlink_days": float(min_downlink_days) if min_downlink_days is not None else None,
            "ramp_slope_ppm_per_day": ramp_slope_ppm_per_day,
            "ramp_to_depth_ratio": ramp_to_depth_ratio,
            "desat_on_gap": bool(desat_on_gap),
        },
        explanation=explanation,
    )


def check_red_noise_snr(
    time_btjd: Sequence[float] | np.ndarray,
    detrended_flux: Sequence[float] | np.ndarray,
    t0_btjd: float,
    duration_hours: float,
    flux_err: Sequence[float] | np.ndarray | None = None,
    reported_snr_red: float | None = None,
    cfg: config.VettingConfig | None = None,
) -> CheckResult:
    """Verify red-noise-calibrated SNR (Pont et al. 2006) against minimum vetting floor.

    Computes the wing-subtracted transit depth and empirical out-of-transit
    box-depth scatter `beta_red` at `duration_hours`, catching marginal ~5-sigma
    correlated red-noise fluctuations that can survive targeted Mode A searches.
    """
    cfg = cfg or config.VettingConfig()
    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(detrended_flux, dtype=float)
    valid = np.isfinite(t) & np.isfinite(f)
    if flux_err is not None and len(flux_err) == len(t):
        fe = np.asarray(flux_err, dtype=float)
        valid &= np.isfinite(fe) & (fe > 0.0)
        t, f, fe = t[valid], f[valid], fe[valid]
    else:
        t, f = t[valid], f[valid]
        df_p2p = np.diff(f) if f.size >= 5 else np.array([1e-3])
        sig_p2p = (
            1.4826 * float(np.median(np.abs(df_p2p - np.median(df_p2p)))) / math.sqrt(2.0)
            if df_p2p.size >= 4
            else 1e-3
        )
        fe = np.full_like(f, max(sig_p2p, 1e-5))

    order = np.argsort(t)
    t, f, fe = t[order], f[order], fe[order]

    dur_days = max(float(duration_hours) / 24.0, 1.0 / 24.0)
    half_d = 0.5 * dur_days

    local_snr_white: float | None = None
    local_snr_red: float | None = None
    beta_red: float = 1.0

    in_mask = np.abs(t - t0_btjd) <= half_d
    lw_mask = (t >= t0_btjd - 1.5 * dur_days) & (t < t0_btjd - half_d)
    rw_mask = (t > t0_btjd + half_d) & (t <= t0_btjd + 1.5 * dur_days)

    def _trap_weights(dt_abs: np.ndarray) -> np.ndarray:
        tau = 0.15 * dur_days
        half_flat = max(0.0, half_d - tau)
        w_t = np.zeros_like(dt_abs, dtype=float)
        w_t[dt_abs <= half_flat] = 1.0
        in_sl = (dt_abs > half_flat) & (dt_abs < half_d)
        w_t[in_sl] = (half_d - dt_abs[in_sl]) / max(tau, 1e-9)
        return w_t

    if int(np.sum(in_mask)) >= 3 and int(np.sum(lw_mask)) >= 3 and int(np.sum(rw_mask)) >= 3:
        fl = float(np.median(f[lw_mask]))
        fr = float(np.median(f[rw_mask]))
        tl = float(np.median(t[lw_mask]))
        tr = float(np.median(t[rw_mask]))
        sl = (fr - fl) / max(tr - tl, 1e-6)
        base_in = fl + sl * (t[in_mask] - tl)
        oot_resid = np.concatenate([f[lw_mask] - fl, f[rw_mask] - fr])
        oot_mad = 1.4826 * float(np.median(np.abs(oot_resid - np.median(oot_resid))))
        wt_in = _trap_weights(np.abs(t[in_mask] - t0_btjd))
        iv_in = 1.0 / (fe[in_mask] ** 2)
        w2_iv = float(np.sum((wt_in * wt_in) * iv_in))
        w2_sum = float(np.sum(wt_in * wt_in))
        if w2_iv > 0.0 and w2_sum > 0.0:
            d_hat = float(np.sum(wt_in * iv_in * (base_in - f[in_mask])) / w2_iv)
            e_in_phot = max(1.0 / math.sqrt(w2_iv), 1e-9)

            # Empirical white-noise cadence scatter from full OOT point-to-point MAD
            # (scale-invariant to both under- and over-estimated photometric error bars).
            oot_all = np.abs(t - t0_btjd) > 0.75 * dur_days
            t_oot, f_oot, fe_oot = t[oot_all], f[oot_all], fe[oot_all]
            sig_white_p2p = 0.0
            if f_oot.size >= 10:
                df_oot = np.diff(f_oot)
                sig_white_p2p = 1.4826 * float(np.median(np.abs(df_oot - np.median(df_oot)))) / math.sqrt(2.0)
            sig_white_emp = sig_white_p2p if sig_white_p2p > 0.0 else oot_mad
            e_in_white = (
                max(sig_white_emp / math.sqrt(w2_sum), 1e-9)
                if sig_white_emp > 0.0
                else e_in_phot
            )
            local_snr_white = float(d_hat / e_in_white)

            # Calibrate empirical Pont et al. (2006) red-noise factor beta_red on OOT cadences.
            # Using identical photometric denominator `e_c` for both `z_transit_phot` and `z_cal`
            # without clamping `sigma_z` at 1.0 makes `snr_emp` strictly invariant to any positive
            # constant scaling error in `flux_err` (both under- and over-estimated).
            calibrated = False
            if t_oot.size >= 40:
                step_cal = max(0.25 * dur_days, 0.05)
                grid_cal = np.arange(
                    float(t_oot[0]) + 1.5 * dur_days,
                    float(t_oot[-1]) - 1.5 * dur_days,
                    step_cal,
                )
                z_cal: list[float] = []
                for tc in grid_cal:
                    in_c = np.abs(t_oot - tc) <= half_d
                    lw_c = (t_oot >= tc - 1.5 * dur_days) & (t_oot < tc - half_d)
                    rw_c = (t_oot > tc + half_d) & (t_oot <= tc + 1.5 * dur_days)
                    if int(np.sum(in_c)) < 3 or int(np.sum(lw_c)) < 3 or int(np.sum(rw_c)) < 3:
                        continue
                    fl_c = float(np.median(f_oot[lw_c]))
                    fr_c = float(np.median(f_oot[rw_c]))
                    tl_c = float(np.median(t_oot[lw_c]))
                    tr_c = float(np.median(t_oot[rw_c]))
                    sl_c = (fr_c - fl_c) / max(tr_c - tl_c, 1e-6)
                    base_c = fl_c + sl_c * (t_oot[in_c] - tl_c)
                    wt_c = _trap_weights(np.abs(t_oot[in_c] - tc))
                    iv_c = 1.0 / (fe_oot[in_c] ** 2)
                    w2_iv_c = float(np.sum((wt_c * wt_c) * iv_c))
                    if w2_iv_c <= 0.0:
                        continue
                    d_c = float(np.sum(wt_c * iv_c * (base_c - f_oot[in_c])) / w2_iv_c)
                    e_c = max(1.0 / math.sqrt(w2_iv_c), 1e-9)
                    z_cal.append(d_c / e_c)
                if len(z_cal) >= 8:
                    z_arr = np.asarray(z_cal, dtype=float)
                    z_med = float(np.median(z_arr))
                    sigma_z = 1.4826 * float(np.median(np.abs(z_arr - z_med)))
                    if sigma_z > 1e-9:
                        z_transit_phot = float(d_hat / e_in_phot)
                        snr_emp = float((z_transit_phot - z_med) / sigma_z)
                        if local_snr_white > 0.0 and snr_emp > 0.0:
                            local_snr_red = float(min(local_snr_white, snr_emp))
                        else:
                            local_snr_red = snr_emp
                        beta_red = (
                            max(1.0, float(local_snr_white / max(local_snr_red, 1e-6)))
                            if local_snr_red > 0.0
                            else max(1.0, sigma_z)
                        )
                        calibrated = True

            if not calibrated:
                local_snr_red = local_snr_white

    # Effective SNR uses reported matched-filter SNR when supplied, cross-checked against local SNR.
    eff_snr: float | None
    if reported_snr_red is not None and np.isfinite(float(reported_snr_red)):
        rep = float(reported_snr_red)
        eff_snr = min(rep, local_snr_red) if local_snr_red is not None else rep
    else:
        eff_snr = local_snr_red

    reasons: list[str] = []
    sub_statuses: list[CheckStatus] = []

    if eff_snr is None:
        sub_statuses.append("WARN")
        reasons.append("insufficient local wing coverage to verify red-noise SNR")
    elif eff_snr < cfg.min_vetting_snr_red:
        sub_statuses.append("FAIL")
        reasons.append(
            f"red-noise-scaled SNR={eff_snr:.2f} < minimum vetting floor {cfg.min_vetting_snr_red:.1f} "
            f"(beta_red={beta_red:.2f})"
        )
    elif eff_snr < cfg.warn_vetting_snr_red:
        sub_statuses.append("WARN")
        reasons.append(
            f"marginal red-noise-scaled SNR={eff_snr:.2f} < {cfg.warn_vetting_snr_red:.1f} "
            f"(beta_red={beta_red:.2f})"
        )

    if beta_red >= cfg.warn_red_noise_beta:
        sub_statuses.append("WARN")
        reasons.append(
            f"elevated correlated red noise on transit timescale (beta_red={beta_red:.2f} >= {cfg.warn_red_noise_beta:.1f})"
        )

    if "FAIL" in sub_statuses:
        status: CheckStatus = "FAIL"
        score = 0.0
    elif "WARN" in sub_statuses:
        status = "WARN"
        score = 0.5
    else:
        status = "PASS"
        score = 1.0

    explanation = (
        "; ".join(reasons)
        if reasons
        else f"Red-noise-calibrated SNR={eff_snr:.2f} >= {cfg.min_vetting_snr_red:.1f} (beta_red={beta_red:.2f})."
    )

    return CheckResult(
        name="red_noise_snr",
        status=status,
        score=score,
        metrics={
            "effective_snr_red": eff_snr,
            "reported_snr_red": float(reported_snr_red) if reported_snr_red is not None else None,
            "local_snr_red": local_snr_red,
            "local_snr_white": local_snr_white,
            "beta_red": float(beta_red),
            "min_vetting_snr_red": float(cfg.min_vetting_snr_red),
        },
        explanation=explanation,
    )


def _pipeline_family(author: str | None) -> str:
    """Group TESS reductions into independent pipeline families (SPOC/TESS-SPOC share PDC-MAP)."""
    up = str(author or "").strip().upper()
    if up in ("SPOC", "TESS-SPOC"):
        return "SPOC"
    if up in ("QLP",):
        return "QLP"
    if up in ("TGLC",):
        return "TGLC"
    return up or "ALT"


def check_cross_pipeline_consistency(
    t0_btjd: float,
    duration_hours: float,
    primary_depth_ppm: float,
    primary_depth_err_ppm: float | None = None,
    primary_author: str = "SPOC",
    secondary_time_btjd: Sequence[float] | np.ndarray | None = None,
    secondary_flux: Sequence[float] | np.ndarray | None = None,
    secondary_flux_err: Sequence[float] | np.ndarray | None = None,
    secondary_quality: Sequence[int] | np.ndarray | None = None,
    secondary_author: str | None = None,
    tess_client: object | None = None,
    tic_id: int | None = None,
    sector: int = 0,
    crowdsap: float | None = None,
    max_depth_sigma: float = 3.0,
    min_expected_snr_for_null_fail: float = 4.0,
) -> CheckResult:
    """Verify dip consistency in a second independent TESS pipeline reduction (SPOC vs QLP vs TGLC).

    Flags pipeline-only artifacts as `FAIL` when the second independent pipeline has
    clean coverage with sufficient sensitivity (`expected_snr >= 4.0`) yet observes
    `< 2.0 sigma` dip and disagrees with `primary_depth_ppm` by `>= 3.0 sigma` (or
    measures a non-positive depth at `>= 4.0 sigma` tension). When both pipelines
    independently detect the dip (`sec_snr >= 3.0`), depth-ratio tension from
    unmodeled `CROWDSAP`/aperture differences is reported as `WARN` rather than
    falsely killing crowded real planets.
    """
    sec_t_raw = secondary_time_btjd
    sec_f_raw = secondary_flux
    sec_fe_raw = secondary_flux_err
    sec_q_raw = secondary_quality
    sec_auth = secondary_author
    prim_family = _pipeline_family(primary_author)

    if (
        (sec_t_raw is None or sec_f_raw is None)
        and tess_client is not None
        and tic_id is not None
        and sector > 0
    ):
        # Prefer genuinely independent pipeline families first (SPOC/TESS-SPOC vs QLP/TGLC).
        indep_authors = tuple(
            a
            for a in ("SPOC", "TESS-SPOC", "QLP", "TGLC")
            if _pipeline_family(a) != prim_family
        )
        same_family_alt = tuple(
            a
            for a in ("SPOC", "TESS-SPOC", "QLP", "TGLC")
            if _pipeline_family(a) == prim_family and a.upper() != str(primary_author).upper()
        )
        try:
            fetched = tess_client.fetch_lightcurves(  # type: ignore[attr-defined]
                tic_id=int(tic_id),
                authors=indep_authors,
                sectors=[int(sector)],
            )
            if not fetched and same_family_alt:
                fetched = tess_client.fetch_lightcurves(  # type: ignore[attr-defined]
                    tic_id=int(tic_id),
                    authors=same_family_alt,
                    sectors=[int(sector)],
                )
            if fetched:
                lc2 = fetched[0]
                sec_t_raw = lc2.time_btjd
                sec_f_raw = lc2.flux
                sec_fe_raw = lc2.flux_err
                sec_q_raw = lc2.quality
                sec_auth = lc2.author
                if crowdsap is None and getattr(lc2, "crowdsap", None) is not None:
                    crowdsap = float(lc2.crowdsap)
        except Exception as exc:  # pylint: disable=broad-except
            return CheckResult(
                name="cross_pipeline_consistency",
                status="WARN",
                score=0.6,
                metrics={
                    "primary_author": str(primary_author),
                    "secondary_available": False,
                    "fetch_error": str(exc),
                },
                explanation=f"Cross-pipeline TESS fetch failed ({exc}); treating as WARN.",
            )

    if sec_t_raw is None or sec_f_raw is None:
        return CheckResult(
            name="cross_pipeline_consistency",
            status="WARN",
            score=0.6,
            metrics={
                "primary_author": str(primary_author),
                "secondary_author": sec_auth,
                "secondary_available": False,
            },
            explanation="No independent second TESS pipeline light curve available.",
        )

    t2 = np.asarray(sec_t_raw, dtype=float)
    f2 = np.asarray(sec_f_raw, dtype=float)
    bad_mask = FLAG_TPF_PHOTOMETRY_BAD_MASK | FLAG_QLP_LOW_PRECISION
    good = np.isfinite(t2) & np.isfinite(f2) & (f2 > 0.0)
    if sec_q_raw is not None and len(sec_q_raw) == t2.size:
        q2 = np.asarray(sec_q_raw, dtype=np.int64)
        good &= (q2 & bad_mask) == 0

    t2 = t2[good]
    f2 = f2[good]
    if t2.size < 15:
        return CheckResult(
            name="cross_pipeline_consistency",
            status="WARN",
            score=0.6,
            metrics={
                "primary_author": str(primary_author),
                "secondary_author": sec_auth or "ALT",
                "secondary_available": False,
                "n_secondary_cadences": int(t2.size),
            },
            explanation="Second TESS pipeline lacks clean cadences around transit.",
        )

    order = np.argsort(t2)
    t2, f2 = t2[order], f2[order]
    dur_days = max(float(duration_hours) / 24.0, 0.5 / 24.0)
    half_d = 0.5 * dur_days
    in_m = np.abs(t2 - float(t0_btjd)) <= 0.45 * dur_days
    if int(np.sum(in_m)) < 3:
        in_m = np.abs(t2 - float(t0_btjd)) <= half_d

    oot_w = max(2.5 * dur_days, 1.5)
    lw_m = (t2 >= float(t0_btjd) - oot_w) & (t2 <= float(t0_btjd) - 0.65 * dur_days)
    rw_m = (t2 >= float(t0_btjd) + 0.65 * dur_days) & (t2 <= float(t0_btjd) + oot_w)
    oot_m = lw_m | rw_m
    if int(np.sum(oot_m)) < 10:
        lw_m = t2 <= float(t0_btjd) - 0.65 * dur_days
        rw_m = t2 >= float(t0_btjd) + 0.65 * dur_days
        oot_m = lw_m | rw_m

    n_in = int(np.sum(in_m))
    n_oot = int(np.sum(oot_m))
    if n_in < 3 or n_oot < 10:
        return CheckResult(
            name="cross_pipeline_consistency",
            status="WARN",
            score=0.6,
            metrics={
                "primary_author": str(primary_author),
                "secondary_author": sec_auth or "ALT",
                "secondary_available": False,
                "n_in_cadences": n_in,
                "n_oot_cadences": n_oot,
            },
            explanation=(
                f"Second pipeline ({sec_auth or 'ALT'}) has insufficient clean transit coverage "
                f"(n_in={n_in}, n_oot={n_oot})."
            ),
        )

    if int(np.sum(lw_m)) >= 3 and int(np.sum(rw_m)) >= 3:
        tl, tr = float(np.median(t2[lw_m])), float(np.median(t2[rw_m]))
        fl, fr = float(np.median(f2[lw_m])), float(np.median(f2[rw_m]))
        slope = (fr - fl) / max(tr - tl, 1e-6)
        base_in = fl + slope * (t2[in_m] - tl)
        base_oot = fl + slope * (t2[oot_m] - tl)
    else:
        med_oot = float(np.median(f2[oot_m]))
        base_in = np.full(n_in, med_oot, dtype=float)
        base_oot = np.full(n_oot, med_oot, dtype=float)

    base_med = float(np.median(base_in))
    if not np.isfinite(base_med) or base_med <= 0.0:
        return CheckResult(
            name="cross_pipeline_consistency",
            status="WARN",
            score=0.6,
            metrics={"secondary_available": False},
            explanation="Non-positive baseline flux in second TESS pipeline.",
        )

    sec_depth_ppm = float(np.mean(base_in - f2[in_m]) / base_med * 1e6)
    oot_resid_ppm = (f2[oot_m] - base_oot) / base_med * 1e6
    sig_oot_ppm = _robust_mad(oot_resid_ppm)
    if not np.isfinite(sig_oot_ppm) or sig_oot_ppm <= 0.0:
        sig_oot_ppm = float(np.std(oot_resid_ppm, ddof=1))
    sec_err_emp = float(sig_oot_ppm * math.sqrt(1.0 / n_in + 1.0 / n_oot))
    if sec_fe_raw is not None and len(sec_fe_raw) == len(sec_t_raw):
        fe_good = np.asarray(sec_fe_raw, dtype=float)[good][order]
        fe_in = fe_good[in_m]
        fin_fe = fe_in[np.isfinite(fe_in) & (fe_in > 0.0)]
        if fin_fe.size == n_in:
            fe_mean_ppm = float(np.sqrt(np.sum((fin_fe / base_med * 1e6) ** 2)) / n_in)
            sec_err_ppm = max(sec_err_emp, fe_mean_ppm, 1.0)
        else:
            sec_err_ppm = max(sec_err_emp, 1.0)
    else:
        sec_err_ppm = max(sec_err_emp, 1.0)

    sec_label = str(sec_auth or "ALT")
    sec_family = _pipeline_family(sec_label)
    apply_crowdsap = crowdsap is not None and 0.0 < float(crowdsap) <= 1.0
    prim_depth_cmp = float(primary_depth_ppm)
    sec_depth_cmp = float(sec_depth_ppm)
    sec_err_cmp = float(sec_err_ppm)
    if apply_crowdsap and prim_family != sec_family:
        assert crowdsap is not None
        cs = float(crowdsap)
        # QLP SAP/KSPSAP is not crowding-corrected, whereas SPOC/TESS-SPOC PDCSAP and TGLC are.
        if sec_family == "QLP" and prim_family in ("SPOC", "TGLC"):
            sec_depth_cmp = sec_depth_ppm / cs
            sec_err_cmp = sec_err_ppm / cs
        elif prim_family == "QLP" and sec_family in ("SPOC", "TGLC"):
            prim_depth_cmp = float(primary_depth_ppm) / cs

    prim_err_ppm = (
        float(primary_depth_err_ppm)
        if (primary_depth_err_ppm is not None and np.isfinite(primary_depth_err_ppm) and primary_depth_err_ppm > 0.0)
        else max(0.10 * abs(prim_depth_cmp), sec_err_cmp * 0.5, 1.0)
    )
    sec_snr = float(sec_depth_ppm / sec_err_ppm)
    expected_snr = float(prim_depth_cmp / sec_err_cmp)
    delta_sigma = float(abs(prim_depth_cmp - sec_depth_cmp) / math.hypot(prim_err_ppm, sec_err_cmp))

    is_pipeline_only = bool(
        expected_snr >= float(min_expected_snr_for_null_fail)
        and sec_snr < 2.0
        and delta_sigma >= float(max_depth_sigma)
    )
    # Only hard-FAIL a depth mismatch when the second pipeline fails to confirm the dip
    # (sec_snr < 3.0) or measures a non-positive depth. When BOTH pipelines clearly detect
    # the dip (sec_snr >= 3.0), crowding (CROWDSAP) or aperture differences legitimately
    # scale relative depth and must route to WARN rather than falsely killing a real planet.
    is_severe_mismatch = bool(
        delta_sigma >= max(float(max_depth_sigma) + 1.0, 4.0)
        and (
            sec_depth_ppm <= 0.0
            or (
                sec_snr < 3.0
                and max(prim_depth_cmp, sec_depth_cmp)
                / max(min(prim_depth_cmp, sec_depth_cmp), 1.0)
                >= 2.5
            )
        )
    )

    if is_pipeline_only or is_severe_mismatch:
        status: CheckStatus = "FAIL"
        score = 0.0
        explanation = (
            f"Pipeline-only artifact / severe cross-pipeline mismatch ({primary_author}={primary_depth_ppm:.0f} ppm "
            f"vs {sec_label}={sec_depth_ppm:.0f}+/-{sec_err_ppm:.0f} ppm, sec_SNR={sec_snr:.1f}, "
            f"expected_SNR={expected_snr:.1f}, tension={delta_sigma:.1f} sigma)."
        )
    elif delta_sigma >= float(max_depth_sigma):
        status = "WARN"
        score = 0.5
        explanation = (
            f"Dip detected in {sec_label} (sec_SNR={sec_snr:.1f}) with cross-pipeline depth tension "
            f"({primary_author}={primary_depth_ppm:.0f} ppm vs {sec_label}={sec_depth_ppm:.0f}+/-{sec_err_ppm:.0f} ppm, "
            f"tension={delta_sigma:.1f} sigma; check CROWDSAP/aperture dilution)."
        )
    else:
        status = "PASS"
        score = 1.0
        explanation = (
            f"Dip independently confirmed in {sec_label} ({sec_depth_ppm:.0f}+/-{sec_err_ppm:.0f} ppm, "
            f"sec_SNR={sec_snr:.1f} vs {primary_author}={primary_depth_ppm:.0f} ppm, tension={delta_sigma:.1f} sigma)."
        )

    return CheckResult(
        name="cross_pipeline_consistency",
        status=status,
        score=score,
        metrics={
            "primary_author": str(primary_author),
            "secondary_author": sec_label,
            "secondary_available": True,
            "primary_depth_ppm": float(primary_depth_ppm),
            "secondary_depth_ppm": float(sec_depth_ppm),
            "secondary_depth_err_ppm": float(sec_err_ppm),
            "secondary_snr": float(sec_snr),
            "expected_secondary_snr": float(expected_snr),
            "depth_delta_sigma": float(delta_sigma),
            "crowdsap_applied": float(crowdsap) if apply_crowdsap else None,
            "n_in_cadences": n_in,
            "n_oot_cadences": n_oot,
        },
        explanation=explanation,
    )
