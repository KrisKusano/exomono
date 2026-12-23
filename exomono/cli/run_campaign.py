"""Unified CLI entrypoint: Execute Pilot A, Pilot B (Eng+FFI), and Pilot C sweeps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np

from exomono import config
from exomono.campaigns import pilot_a, pilot_b, pilot_c
from exomono.data import tess
from exomono.storage import cache_manager, db

_CAMPAIGN = flags.DEFINE_enum(
    "campaign",
    "all",
    ["pilot_a", "mode_a_v2", "pilot_b", "pilot_c", "all"],
    "Which campaign mode(s) to execute.",
)
_MODE = flags.DEFINE_enum(
    "mode",
    None,
    ["pilot_a", "mode_a_v2", "pilot_b", "pilot_c", "all"],
    "Optional alias for --campaign (e.g. --mode=mode_a_v2); overrides --campaign when set.",
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    "artifacts/campaigns",
    "Directory to write campaign summaries, completeness PNG, and survivor dossiers.",
)
_MAX_TARGETS = flags.DEFINE_integer(
    "max_targets",
    15,
    "Maximum number of targets/orbits per campaign sweep.",
)
_MC_SAMPLES = flags.DEFINE_integer(
    "mc_samples",
    100_000,
    "Number of Monte Carlo draws per Gaia DR4 orbit in Pilot A.",
)
_ENG_TRIALS = flags.DEFINE_integer(
    "eng_trials_per_cell",
    5,
    "Number of injection-recovery trials per duration x depth cell in Pilot B engineering.",
)
_OFFLINE = flags.DEFINE_boolean(
    "offline",
    False,
    "Skip live network queries (use synthetic engineering curves / empty target sets).",
)
_RESUME = flags.DEFINE_boolean(
    "resume",
    False,
    "Resume from campaign checkpoint files, skipping already-completed targets.",
)
_FAST_PREFILTER = flags.DEFINE_boolean(
    "fast_prefilter",
    True,
    "Run zero-network kill-switches before heavy TPF / Gaia DataLink telemetry.",
)
_WORKERS = flags.DEFINE_integer(
    "workers",
    4,
    "Number of concurrent target workers for Mode A, Mode B, and Mode C sweeps (1 = serial).",
    lower_bound=1,
)
_SKIP_DB_TARGETS = flags.DEFINE_boolean(
    "skip_db_targets",
    False,
    "Skip TICs already recorded in ExoMonoDB (avoids re-scanning previously vetted stars).",
)
_INCLUDE_TIER2_BD = flags.DEFINE_boolean(
    "include_tier2_bd",
    True,
    "Retain substellar Tier-2 brown dwarfs (13-80 M_J) alongside Tier-1 planets (<13 M_J) in Mode A v2.",
)


def execute_campaigns(
    campaign: str,
    output_dir: str | Path,
    cfg: config.PipelineConfig,
    max_targets: int = 15,
    mc_samples: int = 100_000,
    eng_trials_per_cell: int = 5,
    eng_durations_hours: tuple[float, ...] = (4.0, 8.0, 16.0, 24.0, 36.0, 48.0),
    eng_depths_ppm: tuple[float, ...] = (500.0, 1500.0, 4000.0, 10000.0, 15000.0),
    offline: bool = False,
    resume: bool = False,
    fast_prefilter: bool = True,
    max_workers: int = 1,
    skip_db_targets: bool = False,
    include_tier2_bd: bool = True,
) -> dict[str, Any]:
    """Execute selected pilot campaign(s) and persist unified summary artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overview_path = out_dir / "campaign_overview.json"
    results: dict[str, Any] = {}
    if overview_path.exists():
        try:
            results = json.loads(overview_path.read_text(encoding="utf-8"))
        except Exception:  # pylint: disable=broad-except
            results = {}
    results.update(
        {
            "campaign": campaign,
            "output_dir": str(out_dir),
            "offline": offline,
        }
    )

    if campaign in ("pilot_a", "mode_a_v2", "all"):
        sub_dir = "mode_a_v2" if campaign == "mode_a_v2" else "pilot_a"
        rep_a = pilot_a.run_pilot_a_sweep(
            output_dir=out_dir / sub_dir,
            cfg=cfg,
            max_targets=max_targets,
            n_mc_samples=mc_samples,
            offline=offline,
            resume=resume,
            fast_prefilter=fast_prefilter,
            max_workers=max_workers,
            include_tier2_bd=include_tier2_bd,
            skip_db_targets=skip_db_targets,
        )
        key_a = "mode_a_v2" if campaign == "mode_a_v2" else "pilot_a"
        results[key_a] = {
            "n_orbits_queried": rep_a.n_orbits_queried,
            "n_tier1_orbits": rep_a.n_tier1_orbits,
            "n_tier2_orbits": rep_a.n_tier2_orbits,
            "n_orbits_passing_prob": rep_a.n_orbits_passing_prob,
            "n_resolved_tic": rep_a.n_resolved_tic,
            "n_lightcurves_scanned": rep_a.n_lightcurves_scanned,
            "n_dip_hits": rep_a.n_dip_hits,
            "n_ccd_coincident_filtered": rep_a.n_ccd_coincident_filtered,
            "n_duotransit_pairs": rep_a.n_duotransit_pairs,
            "n_survivors": rep_a.n_survivors,
            "summary_json": str(out_dir / sub_dir / "pilot_a_summary.json"),
        }

    if campaign in ("pilot_b", "all"):
        targets_b, sel_warns = pilot_b.select_mode_b_targets(
            max_targets=max_targets,
            offline=offline,
        )
        if skip_db_targets and targets_b:
            with db.ExoMonoDB(cfg.db_path) as store:
                scanned_tics = pilot_c._load_db_scanned_tics(store)  # pylint: disable=protected-access
            targets_b = [t for t in targets_b if int(t.tic_id) not in scanned_tics]
        eng_lcs: list[tuple[np.ndarray, np.ndarray]] = []

        if not offline and targets_b:
            with db.ExoMonoDB(cfg.db_path) as store:
                cache = cache_manager.TieredCacheManager(
                    cache_dir=cfg.cache_dir,
                    db=store,
                    max_bytes=int(cfg.cache_max_gb * 1024**3),
                )
                t_cli = tess.TessClient(cache=cache)
                # Stratified sample of up to 20 representative CVZ stars across cones/Tmag
                # for upper-bound engineering FAR/completeness calibration.
                pool_b = targets_b[:max_targets]
                n_eng = min(20, len(pool_b))
                eng_indices = (
                    np.linspace(0, len(pool_b) - 1, num=n_eng, dtype=int).tolist()
                    if n_eng > 0
                    else []
                )
                for idx_e in dict.fromkeys(eng_indices):
                    tgt = pool_b[idx_e]
                    try:
                        lcs = t_cli.fetch_lightcurves(
                            tic_id=tgt.tic_id,
                            authors=("QLP", "TGLC", "TESS-SPOC", "SPOC"),
                            sectors=tgt.sectors[:2] if tgt.sectors else None,
                        )
                        if lcs:
                            for lc in lcs[:2]:
                                arr_t = np.asarray(lc.time_btjd, dtype=float)
                                arr_f = np.asarray(lc.flux, dtype=float)
                                arr_q = (
                                    np.asarray(lc.quality, dtype=np.int64)
                                    if len(lc.quality) == len(arr_t)
                                    else np.zeros_like(arr_t, dtype=np.int64)
                                )
                                good = (
                                    tess.quality_good_mask(arr_q)
                                    & np.isfinite(arr_t)
                                    & np.isfinite(arr_f)
                                    & (arr_f > 0.0)
                                )
                                if int(np.sum(good)) >= 100:
                                    eng_lcs.append((arr_t[good], arr_f[good]))
                    except Exception as exc:  # pylint: disable=broad-except
                        logging.warning("Pilot B TESS fetch error for TIC %d: %s", tgt.tic_id, exc)

        if not offline and not eng_lcs:
            lk_root = Path.home() / ".cache" / "lightkurve" / "mastDownload" / "TESS"
            if lk_root.exists():
                import lightkurve as lk

                for fits_p in sorted(lk_root.glob("*/*lc.fits"))[:6]:
                    try:
                        lk_lc = lk.read(str(fits_p))
                        arr_t = np.asarray(lk_lc.time.value, dtype=float)
                        arr_f = np.asarray(lk_lc.flux.value, dtype=float)
                        arr_q = (
                            np.asarray(lk_lc["quality"].value, dtype=np.int64)
                            if "quality" in lk_lc.colnames
                            else np.zeros_like(arr_t, dtype=np.int64)
                        )
                        good = tess.quality_good_mask(arr_q) & np.isfinite(arr_t) & np.isfinite(arr_f)
                        if int(np.sum(good)) >= 200:
                            eng_lcs.append((arr_t[good], arr_f[good]))
                    except Exception:  # pylint: disable=broad-except
                        continue

        if not eng_lcs:
            rng = np.random.default_rng(42)
            t_syn = np.linspace(1900.0, 1927.0, 1296)
            eng_lcs = [
                (t_syn, 1.0 + rng.normal(0.0, 2.5e-4, size=t_syn.size)),
                (t_syn, 1.0 + rng.normal(0.0, 2.5e-4, size=t_syn.size)),
            ]

        eng_rep = pilot_b.run_engineering_pilot(
            lightcurves=eng_lcs,
            output_dir=out_dir / "pilot_b",
            durations_grid_hours=eng_durations_hours,
            depths_grid_ppm=eng_depths_ppm,
            n_trials_per_cell=eng_trials_per_cell,
        )
        sweep_rep = pilot_b.run_scaled_ffi_sweep(
            targets=targets_b[:max_targets],
            output_dir=out_dir / "pilot_b",
            cfg=cfg,
            min_snr_blind=eng_rep.calibrated_min_snr_blind,
            lc_fetcher=None,
            offline=offline,
            fast_prefilter=fast_prefilter,
            max_workers=max_workers,
        )
        results["pilot_b"] = {
            "n_targets_selected": len(targets_b),
            "selection_warnings": sel_warns,
            "n_lightcurves_audited_engineering": eng_rep.n_lightcurves_audited,
            "empirical_far_inverted_per_star": eng_rep.empirical_far_inverted_per_star,
            "empirical_far_scrambled_per_star": eng_rep.empirical_far_scrambled_per_star,
            "empirical_far_inverted_at_calibrated": eng_rep.empirical_far_inverted_at_calibrated,
            "empirical_far_scrambled_at_calibrated": eng_rep.empirical_far_scrambled_at_calibrated,
            "calibrated_min_snr_blind": eng_rep.calibrated_min_snr_blind,
            "min_snr_used_in_sweep": sweep_rep.min_snr_used,
            "completeness_png": eng_rep.completeness_png_path,
            "n_ffi_lightcurves_scanned": sweep_rep.n_lightcurves_scanned,
            "n_raw_dip_events": sweep_rep.n_raw_dip_events,
            "n_ccd_coincident_filtered": sweep_rep.n_ccd_coincident_filtered,
            "n_survivors": sweep_rep.n_survivors,
        }

    if campaign in ("pilot_c", "all"):
        rep_c = pilot_c.run_pilot_c_sweep(
            output_dir=out_dir / "pilot_c",
            cfg=cfg,
            max_targets=max_targets,
            offline=offline,
            resume=resume,
            fast_prefilter=fast_prefilter,
            max_workers=max_workers,
            skip_db_targets=skip_db_targets,
        )
        results["pilot_c"] = {
            "discovered_accel_tables": rep_c.discovered_accel_tables,
            "n_accel_candidates_ranked": rep_c.n_accel_candidates_ranked,
            "n_resolved_tic": rep_c.n_resolved_tic,
            "n_lightcurves_scanned": rep_c.n_lightcurves_scanned,
            "n_dip_hits": rep_c.n_dip_hits,
            "n_ccd_coincident_filtered": rep_c.n_ccd_coincident_filtered,
            "n_survivors": rep_c.n_survivors,
            "summary_json": str(out_dir / "pilot_c" / "pilot_c_summary.json"),
        }

    overview_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results


def main(argv: list[str]) -> None:
    del argv
    cfg = config.load_config_from_flags()
    active_mode = _MODE.value or _CAMPAIGN.value
    res = execute_campaigns(
        campaign=active_mode,
        output_dir=_OUTPUT_DIR.value,
        cfg=cfg,
        max_targets=int(_MAX_TARGETS.value),
        mc_samples=int(_MC_SAMPLES.value),
        eng_trials_per_cell=int(_ENG_TRIALS.value),
        offline=bool(_OFFLINE.value),
        resume=bool(_RESUME.value),
        fast_prefilter=bool(_FAST_PREFILTER.value),
        max_workers=int(_WORKERS.value),
        skip_db_targets=bool(_SKIP_DB_TARGETS.value),
        include_tier2_bd=bool(_INCLUDE_TIER2_BD.value),
    )
    if cfg.output_format == "json":
        print(json.dumps(res, indent=2))
    else:
        print(f"# ExoMono Campaign Execution Summary (`{active_mode}`)")
        for key in ("mode_a_v2", "pilot_a", "pilot_b", "pilot_c"):
            if key in res:
                print(f"- **{key}:** `{json.dumps(res[key])}`")


if __name__ == "__main__":
    app.run(main)
