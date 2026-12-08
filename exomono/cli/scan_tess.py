"""CLI: Run Mode B blind/targeted TESS single-transit & duotransit scan."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from absl import app
from absl import flags
from absl import logging
import numpy as np

from exomono import config
from exomono.detect import detrend
from exomono.detect import duotransit
from exomono.detect import matched_filter
from exomono.storage import cache_manager
from exomono.storage import db

_TIC_IDS = flags.DEFINE_list(
    "tic_ids",
    [],
    "Comma-separated TIC IDs to scan (e.g., --tic_ids=298663873).",
)
_TARGETS_CSV = flags.DEFINE_string(
    "targets_csv",
    "",
    "Optional CSV file containing a `tic_id` column.",
)
_SECTORS = flags.DEFINE_list(
    "sectors",
    [],
    "Optional comma-separated TESS sector numbers to restrict the scan.",
)
_AUTHORS = flags.DEFINE_list(
    "authors",
    ["SPOC", "TESS-SPOC", "QLP"],
    "TESS light-curve pipeline authors to search.",
)
_MIN_SNR = flags.DEFINE_float(
    "min_snr",
    None,
    "Override red-noise SNR threshold (defaults to PipelineConfig.matched_filter.min_snr_blind).",
)


def _load_tic_ids() -> list[int]:
    ids: list[int] = [int(x.strip()) for x in _TIC_IDS.value if x.strip()]
    if _TARGETS_CSV.value:
        with Path(_TARGETS_CSV.value).open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("tic_id"):
                    ids.append(int(row["tic_id"]))
    return sorted(set(ids))


def main(argv: Sequence[str]) -> None:
    if len(argv) > 1:
        raise app.UsageError("Too many command-line arguments.")

    tic_ids = _load_tic_ids()
    if not tic_ids:
        raise app.UsageError("Provide at least one TIC via --tic_ids or --targets_csv.")

    from exomono.data import tess  # Lazy import avoids heavy lightkurve load in unit tests.

    cfg = config.load_config_from_flags()
    sectors = [int(s) for s in _SECTORS.value if s.strip()] or None
    all_results: list[dict] = []

    with db.ExoMonoDB(cfg.db_path) as store:
        cache = cache_manager.TieredCacheManager(
            cache_dir=cfg.cache_dir,
            db=store,
            max_bytes=int(cfg.cache_max_gb * 1024**3),
        )
        client = tess.TessClient(cache=cache)

        for tic_id in tic_ids:
            lcs = client.fetch_lightcurves(
                tic_id=tic_id, authors=_AUTHORS.value, sectors=sectors
            )
            star_cands: list[matched_filter.SingleTransitCandidate] = []
            obs_times: list[np.ndarray] = []
            scanned_sectors: set[int] = set()

            for lc in lcs:
                t = np.asarray(lc.time_btjd, dtype=float)
                f = np.asarray(lc.flux, dtype=float)
                q = np.asarray(lc.quality, dtype=np.int64)
                good = tess.quality_good_mask(q) & np.isfinite(t) & np.isfinite(f)
                if int(np.sum(good)) < 20:
                    continue
                scanned_sectors.add(lc.sector)
                det = detrend.detrend_lightcurve(t[good], f[good], cfg=cfg.detrend)
                obs_times.append(det.time_btjd)
                hits = matched_filter.scan_single_transits(
                    det.time_btjd,
                    det.detrended_flux,
                    cfg=cfg.matched_filter,
                    tic_id=tic_id,
                    sector=lc.sector,
                    min_snr=_MIN_SNR.value,
                )
                star_cands.extend(hits)

            duo_matches = (
                duotransit.match_duotransits(
                    star_cands,
                    np.concatenate(obs_times) if obs_times else np.array([]),
                )
                if len(star_cands) >= 2
                else []
            )
            all_results.append(
                {
                    "tic_id": tic_id,
                    "sectors_scanned": sorted(scanned_sectors),
                    "single_transits": [c.model_dump(mode="json") for c in star_cands],
                    "duotransits": [d.model_dump(mode="json") for d in duo_matches],
                }
            )
            logging.info(
                "TIC %d: %d single-transit hits, %d duotransit pairs.",
                tic_id,
                len(star_cands),
                len(duo_matches),
            )

    if cfg.output_format == "json":
        print(json.dumps(all_results, indent=2))
    else:
        print(f"# Mode B TESS Monotransit Scan ({len(all_results)} targets)")
        for entry in all_results:
            print(f"## TIC {entry['tic_id']} (sectors: {entry['sectors_scanned']})")
            for c in entry["single_transits"]:
                print(
                    f"- **Sector {c['sector']}** T0={c['t0_btjd']:.4f} BTJD, "
                    f"D={c['duration_hours']:.1f} h, depth={c['depth_ppm']:.0f} ppm, "
                    f"SNR_red={c['snr_red']:.1f}, sym={c['symmetry_score']:.2f}"
                )
            for d in entry["duotransits"]:
                allowed_p = [f"{a['period_days']:.1f}d" for a in d["allowed_aliases"][:5]]
                eb_flag = f" [EB RISK: {d['eccentric_eb_reason']}]" if d["eccentric_eb_risk"] else ""
                print(
                    f"- **Duotransit** dT={d['baseline_days']:.2f} d "
                    f"(T1={d['t1_btjd']:.2f}, T2={d['t2_btjd']:.2f}), "
                    f"allowed aliases={allowed_p}{eb_flag}"
                )


if __name__ == "__main__":
    app.run(main)
