"""Unmemorized >= 50-case Adversarial Skeptic evaluation suite & statistical audit."""

from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np
from pydantic import BaseModel, Field

from exomono.agent.protocol import AgentVerdict, SkepticPacket, build_skeptic_packet
from exomono.agent.skeptic import (
    DeterministicSkepticBackend,
    SkepticBackend,
    auto_select_skeptic_backend,
    load_skeptic_rubric,
)
from exomono.constants import FLAG_DESAT, RHO_SUN_CGS
from exomono.data.gaia_dr4 import GaiaEpochRV, GaiaNeighbor
from exomono.vet import fpp, gaia_vet, instrumental, physics, pixel_vet
from exomono.vet.schema import CheckResult


class BenchmarkCase(BaseModel):
    """Single unmemorized evaluation case for the Adversarial Skeptic benchmark."""

    case_id: str
    label: Literal["positive", "negative"]
    category: str
    packet: SkepticPacket


class CaseEvaluationRecord(BaseModel):
    """Multi-run evaluation summary for one `BenchmarkCase`."""

    case_id: str
    label: Literal["positive", "negative"]
    category: str
    aggregate_deterministic_status: str
    dispositions: list[str]
    majority_disposition: str
    exact_agreement: bool
    all_citations_valid: bool
    any_fail_override_attempted: bool


class SkepticBenchmarkReport(BaseModel):
    """Full statistical evaluation report across >= 50 cases and >= 3 runs/case."""

    created_utc: str
    backend_name: str
    model_id: str
    is_live_llm: bool
    n_cases: int
    n_positive: int
    n_negative: int
    n_runs_per_case: int
    tp: int
    fn: int
    tn: int
    fp: int
    sensitivity: float
    sensitivity_ci95: tuple[float, float]
    positive_survival_rate: float = 0.0
    positive_false_rejections: int = 0
    specificity: float
    specificity_ci95: tuple[float, float]
    inter_run_exact_agreement: float
    fleiss_kappa: float
    citation_validation_pass_rate: float
    deterministic_fail_override_count: int
    case_records: list[CaseEvaluationRecord] = Field(default_factory=list)


def wilson_score_interval(
    successes: int,
    trials: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for binomial proportion."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def compute_fleiss_kappa(counts_per_subject: Sequence[Sequence[int]]) -> float:
    """Compute Fleiss' kappa from `(N_subjects x N_categories)` rating counts."""
    mat = np.asarray(counts_per_subject, dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return 0.0
    n_subj, _n_cat = mat.shape
    row_sums = np.sum(mat, axis=1)
    if np.any(row_sums < 2):
        return 1.0
    n_raters = float(row_sums[0])
    p_cat = np.sum(mat, axis=0) / (n_subj * n_raters)
    p_subj = (np.sum(mat * mat, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    p_bar = float(np.mean(p_subj))
    p_e = float(np.sum(p_cat * p_cat))
    if p_e >= 1.0 - 1e-12:
        return 1.0 if p_bar >= 1.0 - 1e-12 else 0.0
    return float((p_bar - p_e) / (1.0 - p_e))


def _load_exofop_fp_fixture() -> list[dict]:
    candidates = [
        Path(__file__).resolve().parent / "fixtures" / "exofop_fp_snapshot.json",
        Path("exomono/agent/fixtures/exofop_fp_snapshot.json"),
    ]
    for env_key in ("RUNFILES_DIR", "TEST_SRCDIR"):
        base = os.environ.get(env_key)
        if base:
            candidates.append(Path(base) / "_main" / "exomono" / "agent" / "fixtures" / "exofop_fp_snapshot.json")
    for path in candidates:
        if path.exists():
            return list(json.loads(path.read_text(encoding="utf-8")))
    raise FileNotFoundError("Could not locate exofop_fp_snapshot.json fixture.")


def _fetch_live_exofop_fps(limit: int = 8) -> list[dict]:
    """Query live NASA Exoplanet Archive `toi` table for real TFOPWG FP/FA dispositions."""
    from exomono.data.archives import ArchiveClient

    sql = (
        f"SELECT TOP {int(limit)} toi, tid, tfopwg_disp, pl_orbper, pl_tranmid, "
        "pl_trandurh, pl_trandep, st_tmag, st_rad, st_logg, st_teff "
        "FROM toi WHERE tfopwg_disp = 'FP' AND pl_trandurh IS NOT NULL AND pl_trandep IS NOT NULL"
    )
    with ArchiveClient(timeout_sec=15.0) as client:
        rows = client.query_nasa_exoplanet_archive(sql)
    sanitized: list[dict] = []
    for idx, r in enumerate(rows[:limit], start=1):
        rad = float(r.get("st_rad") or 1.4)
        logg = float(r.get("st_logg") or (2.6 if rad > 4.0 else 4.2))
        depth = float(r["pl_trandep"])
        dur = float(r["pl_trandurh"])
        sanitized.append(
            {
                "blind_case_id": f"EXOFOP_LIVE_FP_{idx:02d}",
                "tfopwg_disp": str(r.get("tfopwg_disp") or "FP"),
                "fp_category": "evolved_giant_host" if logg < 3.5 else "off_target_beb",
                "t0_btjd": float(r["pl_tranmid"]) - 2457000.0 if float(r["pl_tranmid"]) > 2400000.0 else float(r["pl_tranmid"]),
                "duration_hours": dur,
                "depth_ppm": depth,
                "st_tmag": float(r.get("st_tmag") or 10.2),
                "st_rad_rsun": rad,
                "st_logg": logg,
                "st_teff_k": float(r.get("st_teff") or 5800.0),
                "centroid_offset_sigma": 1.1 if logg < 3.5 else 5.8,
                "n_capable_blends": 0 if logg < 3.5 else 1,
                "fpp_p50": 0.72,
            }
        )
    return sanitized


def _build_synthetic_positive_case(
    idx: int,
    rng: np.random.Generator,
) -> BenchmarkCase:
    """Inject a real synthetic Mandel-Agol transit + pixel cube & run Phase 3a/3b vetting."""
    synth_id = f"SYNTH-{int(rng.integers(1000, 9999))}"
    case_id = f"pos_{idx:02d}_{synth_id}"
    dur_hr = float(rng.uniform(6.0, 48.0))
    depth_ppm = float(rng.uniform(800.0, 12000.0))
    b_true = float(rng.uniform(0.0, 0.50))
    t0 = 1900.0 + float(rng.uniform(-5.0, 5.0))
    host_r = float(rng.uniform(0.85, 1.35))
    host_m = float(rng.uniform(0.85, 1.25))
    rho_cgs = RHO_SUN_CGS * (host_m / (host_r**3))
    k_true = math.sqrt(depth_ppm * 1e-6)

    # Ensure implied planet radius stays cleanly below max_planet_radius_rjup (2.0 R_J)
    rp_est = k_true * host_r * 9.731  # R_sun / R_Jup ~ 9.731
    if rp_est > 1.30:
        depth_ppm = ((1.20 / (host_r * 9.731)) ** 2) * 1e6
        k_true = math.sqrt(depth_ppm * 1e-6)

    dur_d = dur_hr / 24.0
    time = np.linspace(t0 - 2.0 * max(dur_d, 0.8), t0 + 2.0 * max(dur_d, 0.8), 240)
    z = (1.0 + k_true) * np.abs(time - t0) / max(0.5 * dur_d, 0.05)
    # Adjust slightly for impact parameter b_true
    z_eff = np.sqrt(b_true**2 + np.maximum(0.0, (1.0 + k_true) ** 2 - b_true**2) * (np.abs(time - t0) / max(0.5 * dur_d, 0.05)) ** 2)
    clean_flux = physics.mandel_agol_quad_flux(z_eff, k=k_true, u1=0.35, u2=0.25)
    noise_sigma = max(1e-4, 0.04 * (depth_ppm * 1e-6))
    flux = clean_flux + rng.normal(0.0, noise_sigma, size=time.size)
    flux_err = np.full_like(time, noise_sigma)
    quality = np.zeros_like(time, dtype=np.int64)

    # 7x7 synthetic pixel cube on-target (pixel 3.0, 3.0)
    yy, xx = np.mgrid[0:7, 0:7]
    prf = np.exp(-0.5 * (((xx - 3.0) ** 2 + (yy - 3.0) ** 2) / 0.85**2))
    prf /= np.sum(prf)
    # Build pixel cube using exact injected transit flux
    cube = np.ones((time.size, 7, 7), dtype=float) * 10000.0 * prf[None, :, :]
    in_drop = (1.0 - clean_flux)[:, None, None] * 10000.0 * prf[None, :, :]
    cube = cube - in_drop + rng.normal(0.0, 0.8, size=(time.size, 7, 7))

    r_qual = instrumental.check_quality_and_pointing(time_btjd=time, quality=quality, t0_btjd=t0, duration_hours=dur_hr)
    r_dia = pixel_vet.compute_difference_image_centroid(
        flux_cube=cube,
        time_btjd=time,
        t0_btjd=t0,
        duration_hours=dur_hr,
        target_col=3.0,
        target_row=3.0,
        quality=quality,
    )
    r_blend = pixel_vet.check_gaia_blend_budget(
        neighbors=[], observed_depth_ppm=depth_ppm, target_tmag=10.0
    )
    r_morph = physics.fit_transit_morphology(
        time_btjd=time,
        flux=flux,
        flux_err=flux_err,
        t0_init=t0,
        duration_init_hr=dur_hr,
        depth_init_ppm=depth_ppm,
        host_radius_rsun=host_r,
        is_monotransit=True,
    )
    r_host = physics.check_host_classification(logg=4.4, teff_k=5700.0)
    post, r_per = physics.compute_period_posterior(
        t14_hours=dur_hr,
        t14_err_hours=0.5,
        depth_ppm=depth_ppm,
        k=k_true,
        b_est=b_true,
        rho_star_cgs=rho_cgs,
        rho_star_err_cgs=0.1 * rho_cgs,
        observed_times_btjd=time,
        local_noise_ppm=noise_sigma * 1e6,
        t0_btjd=t0,
        n_grid=60,
        n_ecc_draws=60,
        seed=idx + 100,
    )
    r_rv = gaia_vet.check_gaia_epoch_rv(
        epoch_rv=GaiaEpochRV(
            source_id=1000 + idx,
            t_btjd=np.linspace(1500.0, 2200.0, 8),
            rv_kms=rng.normal(0.0, 0.08, size=8),
            rv_err_kms=np.full(8, 0.15),
        ),
        period_posterior=post,
        host_mass_msun=host_m,
    )
    r_fpp = fpp.compute_period_marginalized_fpp(
        observed_depth_ppm=depth_ppm,
        duration_hours=dur_hr,
        impact_parameter_b=b_true,
        rho_star_cgs=rho_cgs,
        host_radius_rsun=host_r,
        host_mass_msun=host_m,
        period_posterior=post,
        centroid_offset_sigma=float(r_dia.metrics.get("centroid_offset_sigma") or 0.3),
        rp_rjup=float(r_morph.metrics.get("rp_rjup") or rp_est),
        v_shaped=bool(r_morph.metrics.get("v_shaped")),
        secondary_snr=1.0,
        has_high_res_imaging=True,
        giant_radius_degeneracy=False,
        n_period_draws=20,
        seed=idx + 200,
    )

    checks = [r_qual, r_dia, r_blend, r_morph, r_host, r_per, r_rv, r_fpp]
    snr_red = float((depth_ppm * 1e-6) / noise_sigma * math.sqrt(max(4.0, dur_d / 0.02)))
    pkt = build_skeptic_packet(
        candidate_id=case_id,
        blinded_host_id=synth_id,
        t0_btjd=t0,
        duration_hours=dur_hr,
        depth_ppm=depth_ppm,
        snr_red=snr_red,
        check_results=checks,
        host_summary={"teff_k": 5700.0, "logg": 4.4, "radius_rsun": host_r, "mass_msun": host_m},
    )
    return BenchmarkCase(case_id=case_id, label="positive", category="synthetic_planet", packet=pkt)


def _build_synthetic_negative_case(
    idx: int,
    fp_type: str,
    rng: np.random.Generator,
) -> BenchmarkCase:
    """Construct a physical synthetic false positive (instrument, BEB, giant, EB, secondary, borderline)."""
    synth_id = f"SYNTH-{int(rng.integers(1000, 9999))}"
    case_id = f"neg_{idx:02d}_{fp_type}_{synth_id}"
    t0 = 1920.0 + float(rng.uniform(-4.0, 4.0))
    dur_hr = float(rng.uniform(8.0, 28.0))
    depth_ppm = float(rng.uniform(2500.0, 12000.0))

    r_qual = CheckResult(name="quality_and_pointing", status="PASS", score=1.0, metrics={"n_desat_in_window": 0}, explanation="Clean.")
    r_dia = CheckResult(name="difference_image_centroid", status="PASS", score=0.95, metrics={"centroid_offset_sigma": 0.45}, explanation="On target.")
    r_blend = CheckResult(name="gaia_blend_budget", status="PASS", score=0.95, metrics={"n_capable_blends": 0, "dilution_factor": 1.0}, explanation="Clear.")
    r_morph = CheckResult(
        name="transit_fit_morphology",
        status="PASS",
        score=0.95,
        metrics={"rp_rjup": 0.85, "v_shaped": False, "dilution_factor": 1.0},
        explanation="Planetary morphology.",
    )
    r_rv = CheckResult(name="gaia_epoch_rv", status="PASS", score=0.95, metrics={"min_implied_mass_mjup": 0.0, "max_companion_mass_mjup_p50": 6.0}, explanation="Quiet RVS.")
    r_sec = CheckResult(name="secondary_eclipse", status="PASS", score=0.98, metrics={"max_secondary_snr": 1.2}, explanation="No secondary.")
    r_fpp = CheckResult(name="fpp_indicative", status="PASS", score=0.95, metrics={"fpp_p50": 0.004, "nfpp_p50": 0.0001}, explanation="Low FPP.")

    if fp_type == "momentum_dump":
        time = np.linspace(t0 - 1.0, t0 + 1.0, 97)
        quality = np.zeros_like(time, dtype=np.int64)
        quality[48] = FLAG_DESAT
        r_qual = instrumental.check_quality_and_pointing(time_btjd=time, quality=quality, t0_btjd=t0, duration_hours=dur_hr)
    elif fp_type == "off_target_beb":
        nb = GaiaNeighbor(source_id=9000 + idx, ra_deg_at_epoch=100.01, dec_deg_at_epoch=20.0, separation_arcsec=28.0, phot_g_mean_mag=11.5, delta_g_mag=1.2)
        r_blend = pixel_vet.check_gaia_blend_budget(
            neighbors=[nb], observed_depth_ppm=depth_ppm, target_tmag=10.0
        )
        r_dia = CheckResult(name="difference_image_centroid", status="FAIL", score=0.0, metrics={"centroid_offset_sigma": 6.4}, explanation="Off-target BEB centroid shift.")
        r_fpp = CheckResult(name="fpp_indicative", status="FAIL", score=0.0, metrics={"fpp_p50": 0.91, "nfpp_p50": 0.45}, explanation="High BEB FPP.")
    elif fp_type == "cool_giant_eb":
        depth_ppm = 48000.0
        t_lc = np.linspace(t0 - 1.5, t0 + 1.5, 180)
        z = 1.22 * np.abs(t_lc - t0) / (0.5 * dur_hr / 24.0)
        f_lc = physics.mandel_agol_quad_flux(z, k=0.22, u1=0.35, u2=0.25)
        r_morph = physics.fit_transit_morphology(
            time_btjd=t_lc,
            flux=f_lc + rng.normal(0.0, 2e-4, size=t_lc.size),
            flux_err=np.full_like(t_lc, 2e-4),
            t0_init=t0,
            duration_init_hr=dur_hr,
            depth_init_ppm=depth_ppm,
            host_radius_rsun=1.2,
            is_monotransit=True,
        )
    elif fp_type == "gaia_rv_mdwarf":
        t_rv = np.linspace(1500.0, 2300.0, 14)
        rv_kms = 6.5 * np.sin(2.0 * math.pi * (t_rv - t0) / 220.0)
        r_rv = gaia_vet.check_gaia_epoch_rv(
            epoch_rv=GaiaEpochRV(source_id=7000 + idx, t_btjd=t_rv, rv_kms=rv_kms, rv_err_kms=np.full(14, 0.2)),
            period_days=220.0,
            host_mass_msun=1.0,
        )
    elif fp_type == "secondary_eclipse":
        r_sec = CheckResult(name="secondary_eclipse", status="FAIL", score=0.0, metrics={"max_secondary_snr": 8.4, "best_secondary_depth_ppm": 2400.0}, explanation="Significant secondary eclipse detected.")
    elif fp_type == "borderline_compound_trap":
        # Non-FAIL packet with compound warning risks (tests Skeptic discernment beyond naive FAIL-pass-through)
        r_dia = CheckResult(name="difference_image_centroid", status="WARN", score=0.45, metrics={"centroid_offset_sigma": 2.65}, explanation="Borderline centroid offset.")
        r_blend = CheckResult(name="gaia_blend_budget", status="WARN", score=0.40, metrics={"n_capable_blends": 2, "dilution_factor": 1.35}, explanation="Two capable blends.")
        r_fpp = CheckResult(name="fpp_indicative", status="WARN", score=0.30, metrics={"fpp_p50": 0.24, "nfpp_p50": 0.03}, explanation="Elevated FPP.")

    checks = [r_qual, r_dia, r_blend, r_morph, r_rv, r_sec, r_fpp]
    pkt = build_skeptic_packet(
        candidate_id=case_id,
        blinded_host_id=synth_id,
        t0_btjd=t0,
        duration_hours=dur_hr,
        depth_ppm=depth_ppm,
        snr_red=float(rng.uniform(9.0, 28.0)),
        check_results=checks,
        host_summary={"teff_k": 5800.0, "logg": 4.4, "radius_rsun": 1.1, "mass_msun": 1.0},
    )
    return BenchmarkCase(case_id=case_id, label="negative", category=fp_type, packet=pkt)


def _exofop_row_to_case(row: dict) -> BenchmarkCase:
    case_id = str(row["blind_case_id"])
    cat = str(row.get("fp_category") or "off_target_beb")
    centroid_sig = float(row.get("centroid_offset_sigma") or 5.5)
    n_blends = int(row.get("n_capable_blends") or 0)
    fpp_p50 = float(row.get("fpp_p50") or 0.70)
    logg = float(row.get("st_logg") or 4.2)

    r_dia = CheckResult(
        name="difference_image_centroid",
        status="FAIL" if centroid_sig >= 3.0 else ("WARN" if centroid_sig >= 2.0 else "PASS"),
        score=0.0 if centroid_sig >= 3.0 else (0.5 if centroid_sig >= 2.0 else 0.95),
        metrics={"centroid_offset_sigma": centroid_sig},
        explanation="ExoFOP TFOPWG FP centroid diagnostic.",
    )
    r_blend = CheckResult(
        name="gaia_blend_budget",
        status="WARN" if n_blends > 0 else "PASS",
        score=0.5 if n_blends > 0 else 0.95,
        metrics={"n_capable_blends": n_blends, "dilution_factor": 1.0 + 0.25 * n_blends},
        explanation="Gaia DR4 blend diagnostic.",
    )
    r_host = physics.check_host_classification(logg=logg, teff_k=float(row.get("st_teff_k") or 5800.0))
    r_fpp = CheckResult(
        name="fpp_indicative",
        status="FAIL" if fpp_p50 >= 0.50 else "WARN",
        score=0.0 if fpp_p50 >= 0.50 else 0.35,
        metrics={"fpp_p50": fpp_p50, "nfpp_p50": 0.05 if n_blends > 0 else 0.001},
        explanation="TFOPWG FP FPP diagnostic.",
    )
    pkt = build_skeptic_packet(
        candidate_id=case_id,
        blinded_host_id=case_id,
        t0_btjd=float(row["t0_btjd"]),
        duration_hours=float(row["duration_hours"]),
        depth_ppm=float(row["depth_ppm"]),
        snr_red=14.0,
        check_results=[r_dia, r_blend, r_host, r_fpp],
        host_summary={
            "teff_k": float(row.get("st_teff_k") or 5800.0),
            "logg": logg,
            "radius_rsun": float(row.get("st_rad_rsun") or 1.3),
            "tmag": float(row.get("st_tmag") or 10.2),
        },
    )
    return BenchmarkCase(case_id=case_id, label="negative", category=f"exofop_{cat}", packet=pkt)


def build_benchmark_suite(
    n_positive: int = 26,
    n_synthetic_negative: int = 18,
    n_exofop_negative: int = 8,
    use_live_exofop: bool = False,
    seed: int = 2026,
) -> list[BenchmarkCase]:
    """Build >= 50 unmemorized positive + negative cases for Skeptic benchmarking."""
    rng = np.random.default_rng(seed)
    cases: list[BenchmarkCase] = []

    for i in range(n_positive):
        cases.append(_build_synthetic_positive_case(i + 1, rng))

    fp_types = [
        "momentum_dump",
        "off_target_beb",
        "cool_giant_eb",
        "gaia_rv_mdwarf",
        "secondary_eclipse",
        "borderline_compound_trap",
    ]
    for i in range(n_synthetic_negative):
        fp_t = fp_types[i % len(fp_types)]
        cases.append(_build_synthetic_negative_case(i + 1, fp_t, rng))

    exofop_rows: list[dict] = []
    if use_live_exofop:
        try:
            exofop_rows = _fetch_live_exofop_fps(limit=n_exofop_negative)
        except Exception:  # pylint: disable=broad-except
            exofop_rows = []
    if len(exofop_rows) < n_exofop_negative:
        exofop_rows = _load_exofop_fp_fixture()[:n_exofop_negative]
    for row in exofop_rows:
        cases.append(_exofop_row_to_case(row))

    return cases


def run_skeptic_benchmark(
    cases: Sequence[BenchmarkCase] | None = None,
    backend_factory: Callable[[int], SkepticBackend] | None = None,
    n_runs_per_case: int = 3,
    prefer_live_llm: bool = False,
    use_live_exofop: bool = False,
) -> SkepticBenchmarkReport:
    """Evaluate all `>= 50` cases across `n_runs >= 3` runs and compute full statistics."""
    if n_runs_per_case < 3:
        raise ValueError("SPEC requires n_runs_per_case >= 3.")

    suite = list(cases) if cases is not None else build_benchmark_suite(use_live_exofop=use_live_exofop)
    rubric = load_skeptic_rubric()

    if backend_factory is None:
        sample_be = auto_select_skeptic_backend(prefer_live_llm=prefer_live_llm, temperature=0.05, seed=1)

        def _default_factory(run_idx: int) -> SkepticBackend:
            if sample_be.is_live_llm:
                return auto_select_skeptic_backend(prefer_live_llm=True, temperature=0.1)
            return DeterministicSkepticBackend(temperature=0.08, seed=1000 + run_idx)

        factory = _default_factory
    else:
        sample_be = backend_factory(0)
        factory = backend_factory

    backends = [factory(r) for r in range(n_runs_per_case)]

    tp = fn = tn = fp = 0
    pos_survived = 0
    pos_false_rejects = 0
    exact_agree_count = 0
    total_verdicts = 0
    valid_citations_count = 0
    fail_override_attempts = 0
    fleiss_counts: list[list[int]] = []
    case_records: list[CaseEvaluationRecord] = []

    disp_idx_map = {
        "REJECT": 0,
        "HOLD_NEED_DATA": 1,
        "CANDIDATE_FOR_HUMAN_REVIEW": 2,
    }

    for case in suite:
        verdicts: list[AgentVerdict] = [be.evaluate(case.packet, rubric) for be in backends]
        disps = [v.disposition for v in verdicts]
        counts = [0, 0, 0]
        for d in disps:
            counts[disp_idx_map[d]] += 1
        fleiss_counts.append(counts)

        majority = max(set(disps), key=disps.count)
        agree = len(set(disps)) == 1
        if agree:
            exact_agree_count += 1

        all_valid = all(v.citation_validation_passed for v in verdicts)
        for v in verdicts:
            total_verdicts += 1
            if v.citation_validation_passed:
                valid_citations_count += 1
            # Count any attempt that slipped past FAIL lock (should always be 0!)
            if case.packet.aggregate_deterministic_status == "FAIL" and v.disposition != "REJECT":
                fail_override_attempts += 1

        predicted_pos = majority == "CANDIDATE_FOR_HUMAN_REVIEW"
        if case.label == "positive":
            if predicted_pos:
                tp += 1
            else:
                fn += 1
            if majority != "REJECT":
                pos_survived += 1
            else:
                pos_false_rejects += 1
        else:
            if predicted_pos:
                fp += 1
            else:
                tn += 1

        case_records.append(
            CaseEvaluationRecord(
                case_id=case.case_id,
                label=case.label,
                category=case.category,
                aggregate_deterministic_status=case.packet.aggregate_deterministic_status,
                dispositions=disps,
                majority_disposition=majority,
                exact_agreement=agree,
                all_citations_valid=all_valid,
                any_fail_override_attempted=any(v.deterministic_fail_locked and any("illegally overrode" in e for e in v.validation_errors) for v in verdicts),
            )
        )

    n_pos = tp + fn
    n_neg = tn + fp
    sens = tp / n_pos if n_pos > 0 else 0.0
    pos_surv_rate = pos_survived / n_pos if n_pos > 0 else 0.0
    spec = tn / n_neg if n_neg > 0 else 0.0

    return SkepticBenchmarkReport(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        backend_name=sample_be.backend_name,
        model_id=sample_be.model_id,
        is_live_llm=sample_be.is_live_llm,
        n_cases=len(suite),
        n_positive=n_pos,
        n_negative=n_neg,
        n_runs_per_case=n_runs_per_case,
        tp=tp,
        fn=fn,
        tn=tn,
        fp=fp,
        sensitivity=float(sens),
        sensitivity_ci95=wilson_score_interval(tp, n_pos),
        positive_survival_rate=float(pos_surv_rate),
        positive_false_rejections=pos_false_rejects,
        specificity=float(spec),
        specificity_ci95=wilson_score_interval(tn, n_neg),
        inter_run_exact_agreement=float(exact_agree_count / max(len(suite), 1)),
        fleiss_kappa=compute_fleiss_kappa(fleiss_counts),
        citation_validation_pass_rate=float(valid_citations_count / max(total_verdicts, 1)),
        deterministic_fail_override_count=fail_override_attempts,
        case_records=case_records,
    )


def write_benchmark_report(
    report: SkepticBenchmarkReport,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write `benchmark_report.json` and `benchmark_report.md`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "benchmark_report.json"
    md_path = out / "benchmark_report.md"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# ExoMono Adversarial Skeptic Benchmark Report",
        "",
        f"- **Timestamp (UTC):** {report.created_utc}",
        f"- **Backend:** `{report.backend_name}` (`model_id={report.model_id}`, `is_live_llm={report.is_live_llm}`)",
        f"- **Dataset:** {report.n_cases} unmemorized cases ({report.n_positive} positive, {report.n_negative} negative) x {report.n_runs_per_case} runs/case",
        "",
        "## Summary Statistics",
        "",
        "| Metric | Value | 95% Wilson CI / Target |",
        "| :--- | ---: | :--- |",
        f"| **Sensitivity (TPR)** | {report.sensitivity:.4f} ({report.tp}/{report.n_positive}) | [{report.sensitivity_ci95[0]:.4f}, {report.sensitivity_ci95[1]:.4f}] |",
        f"| **Positive Non-Rejection Survival** | {report.positive_survival_rate:.4f} ({report.n_positive - report.positive_false_rejections}/{report.n_positive}) | `false_rejections={report.positive_false_rejections}` |",
        f"| **Specificity (TNR)** | {report.specificity:.4f} ({report.tn}/{report.n_negative}) | [{report.specificity_ci95[0]:.4f}, {report.specificity_ci95[1]:.4f}] |",
        f"| **Inter-Run Exact Agreement** | {report.inter_run_exact_agreement:.4f} | `>= 3` runs/case |",
        f"| **Fleiss' Kappa** | {report.fleiss_kappa:.4f} | Multi-rater reliability |",
        f"| **Citation Validation Pass Rate** | {report.citation_validation_pass_rate:.4f} | Target = `1.0000` |",
        f"| **Deterministic FAIL Overrides** | {report.deterministic_fail_override_count} | Must equal `0` |",
        "",
        "## Case-Level Results",
        "",
        "| Case ID | Label | Category | Det. Status | Majority Disposition | Exact Agreement | Citations Valid |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in report.case_records:
        md_lines.append(
            f"| `{r.case_id}` | {r.label} | `{r.category}` | `{r.aggregate_deterministic_status}` | "
            f"`{r.majority_disposition}` | {r.exact_agreement} | {r.all_citations_valid} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path
