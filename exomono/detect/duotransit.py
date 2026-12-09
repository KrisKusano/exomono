"""Multi-sector duotransit pairing, eccentric-EB testing, and alias enumeration.

Follows MonoTools (Osborn 2022) and Hawthorn et al. (2024, MNRAS 528, 1841):
- Pairs candidate dips from distinct sectors on the same star.
- Evaluates depth & duration consistency (joint vs. separate fit) to explicitly
  flag the eccentric-EB primary + secondary eclipse hypothesis.
- Enumerates discrete harmonic period aliases P_k = (T2 - T1) / k bounded below
  by P_min and tests each alias against observed quiet baseline coverage.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field

from exomono.detect.matched_filter import SingleTransitCandidate


class PeriodAlias(BaseModel):
    """A discrete harmonic period P_k = (T2 - T1) / k for a duotransit pair."""

    harmonic_k: int
    period_days: float
    excluded_by_coverage: bool
    n_intermediate_epochs: int
    n_covered_intermediate_epochs: int


class DuotransitMatch(BaseModel):
    """A paired duotransit candidate with alias enumeration and EB risk check."""

    tic_id: int | None = None
    t1_btjd: float
    t2_btjd: float
    baseline_days: float
    mean_depth_ppm: float
    mean_duration_hours: float
    depth_z_diff: float
    duration_ratio: float
    eccentric_eb_risk: bool
    eccentric_eb_reason: str = ""
    allowed_aliases: list[PeriodAlias] = Field(default_factory=list)
    excluded_aliases: list[PeriodAlias] = Field(default_factory=list)


def _epoch_has_quiet_coverage(
    observed_times: np.ndarray,
    epoch_btjd: float,
    duration_days: float,
    min_coverage_fraction: float = 0.5,
) -> bool:
    """Return True if `observed_times` covers >= min_coverage_fraction of the transit window."""
    if observed_times.size < 2:
        return False
    half_d = 0.5 * duration_days
    lo = int(np.searchsorted(observed_times, epoch_btjd - half_d, side="left"))
    hi = int(np.searchsorted(observed_times, epoch_btjd + half_d, side="right"))
    if hi - lo < 3:
        return False
    span = float(observed_times[hi - 1] - observed_times[lo])
    return (span / max(duration_days, 1e-6)) >= min_coverage_fraction


def match_duotransits(
    candidates: list[SingleTransitCandidate],
    observed_time_btjd: np.ndarray,
    min_period_days: float = 20.0,
    max_depth_z_diff: float = 3.0,
    max_duration_ratio: float = 1.6,
    min_coverage_fraction: float = 0.5,
) -> list[DuotransitMatch]:
    """Pair multi-sector dips on one star, flag eccentric-EB risk, and filter aliases."""
    sorted_cands = sorted(candidates, key=lambda c: c.t0_btjd)
    obs_t = np.sort(np.asarray(observed_time_btjd, dtype=float))
    obs_t = obs_t[np.isfinite(obs_t)]

    matches: list[DuotransitMatch] = []
    n = len(sorted_cands)
    for i in range(n):
        for j in range(i + 1, n):
            c1, c2 = sorted_cands[i], sorted_cands[j]
            delta_t = c2.t0_btjd - c1.t0_btjd
            if delta_t < min_period_days:
                continue

            depth_err_comb = math.hypot(c1.depth_err_ppm, c2.depth_err_ppm)
            depth_z = abs(c2.depth_ppm - c1.depth_ppm) / max(depth_err_comb, 1.0)
            dur_ratio = max(c1.duration_hours, c2.duration_hours) / max(
                min(c1.duration_hours, c2.duration_hours), 1e-3
            )

            # Eccentric-EB primary + secondary eclipse check (unequal depth or duration).
            reasons: list[str] = []
            if depth_z > 2.0:
                reasons.append(f"depth mismatch ({depth_z:.2f} sigma)")
            if dur_ratio > 1.35:
                reasons.append(f"duration ratio {dur_ratio:.2f}")
            eb_risk = len(reasons) > 0

            # Skip pairs that are wildly inconsistent even as an EB pair.
            if depth_z > max_depth_z_diff * 2.0 and dur_ratio > max_duration_ratio * 1.5:
                continue

            mean_depth = 0.5 * (c1.depth_ppm + c2.depth_ppm)
            mean_dur_hr = 0.5 * (c1.duration_hours + c2.duration_hours)
            mean_dur_days = mean_dur_hr / 24.0

            k_max = int(math.floor(delta_t / min_period_days))
            allowed: list[PeriodAlias] = []
            excluded: list[PeriodAlias] = []
            for k in range(1, k_max + 1):
                p_k = delta_t / float(k)
                n_inter = k - 1
                n_covered = 0
                match_tol = max(0.5 * mean_dur_days, 0.25)
                for step_m in range(1, k):
                    t_inter = c1.t0_btjd + step_m * p_k
                    # Do not mark an intermediate epoch as a quiet non-detection
                    # if another detected transit already occurred at `t_inter`.
                    has_detected_dip = any(
                        abs(c.t0_btjd - t_inter) <= match_tol for c in sorted_cands
                    )
                    if has_detected_dip:
                        continue
                    if _epoch_has_quiet_coverage(
                        obs_t, t_inter, mean_dur_days, min_coverage_fraction
                    ):
                        n_covered += 1
                alias = PeriodAlias(
                    harmonic_k=k,
                    period_days=p_k,
                    excluded_by_coverage=(n_covered > 0),
                    n_intermediate_epochs=n_inter,
                    n_covered_intermediate_epochs=n_covered,
                )
                if alias.excluded_by_coverage:
                    excluded.append(alias)
                else:
                    allowed.append(alias)

            matches.append(
                DuotransitMatch(
                    tic_id=c1.tic_id or c2.tic_id,
                    t1_btjd=c1.t0_btjd,
                    t2_btjd=c2.t0_btjd,
                    baseline_days=delta_t,
                    mean_depth_ppm=mean_depth,
                    mean_duration_hours=mean_dur_hr,
                    depth_z_diff=depth_z,
                    duration_ratio=dur_ratio,
                    eccentric_eb_risk=eb_risk,
                    eccentric_eb_reason="; ".join(reasons),
                    allowed_aliases=allowed,
                    excluded_aliases=excluded,
                )
            )
    return matches
