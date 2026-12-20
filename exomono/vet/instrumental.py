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
from typing import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field

from exomono import config
from exomono.constants import (
    BTJD_OFFSET,
    DEFAULT_TESS_SATURATION_TMAG,
    FLAG_DESAT,
    FLAG_SEVERE_MASK,
    FLAG_STRAYLIGHT,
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

    # 1. Momentum dump (Bit 6 = 32), severe quality flags, and Bit 12 Straylight.
    nearest_desat_hours: float | None = None
    severe_flag_frac: float = 0.0
    straylight_frac: float = 0.0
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
            if straylight_frac >= 0.5:
                sub_statuses.append("WARN")
                reasons.append(
                    f"{100.0 * straylight_frac:.0f}% of in-transit cadences flagged Straylight (Bit 12)"
                )

    # 2. Orbit / sector edge proximity (split on gaps > break_tol = sector_edge_buffer_days).
    gap_thresh = max(cfg.sector_edge_buffer_days, 0.5)
    split_indices = np.where(np.diff(t_sorted) > gap_thresh)[0] + 1
    segments = np.split(t_sorted, split_indices)
    seg_for_t0 = min(
        segments,
        key=lambda seg: min(abs(seg[0] - t0_btjd), abs(seg[-1] - t0_btjd))
        if not (seg[0] <= t0_btjd <= seg[-1])
        else 0.0,
    )
    dist_left_days = float(t_start - seg_for_t0[0])
    dist_right_days = float(seg_for_t0[-1] - t_end)
    min_edge_days = min(dist_left_days, dist_right_days)
    if min_edge_days < 0.0:
        sub_statuses.append("WARN")
        reasons.append(
            f"transit truncated by orbit/sector gap (edge margin {min_edge_days:.2f} d)"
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
            "min_orbit_edge_days": float(min_edge_days),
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
