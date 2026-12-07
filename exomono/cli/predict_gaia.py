"""CLI: Run Mode A (Gaia DR4 astrometry -> TESS conjunction window prediction)."""

from __future__ import annotations

import json
from typing import Sequence

from absl import app
from absl import flags
from absl import logging

from exomono import config
from exomono.data import gaia_dr4
from exomono.data import tess
from exomono.detect import astrometry_predict as ap
from exomono.storage import cache_manager
from exomono.storage import db

_MAX_PERIOD_DAYS = flags.DEFINE_float(
    "max_period_days",
    2500.0,
    "Maximum Gaia DR4 orbital period (days) to include.",
)
_MIN_PERIOD_DAYS = flags.DEFINE_float(
    "min_period_days",
    50.0,
    "Minimum Gaia DR4 orbital period (days) to include.",
)
_MIN_TRANSIT_PROB = flags.DEFINE_float(
    "min_transit_prob",
    0.005,
    "Minimum posterior transit probability P_tr,post to keep in output.",
)
_MC_SAMPLES = flags.DEFINE_integer(
    "mc_samples",
    100_000,
    "Number of Monte Carlo draws per orbit for transit-conditioned windows.",
)
_LIMIT = flags.DEFINE_integer(
    "limit",
    50,
    "Maximum number of Gaia DR4 orbital solutions to fetch from TAP.",
)
_MIN_SIGNIFICANCE = flags.DEFINE_float(
    "min_significance",
    5.0,
    "Minimum Gaia NSS astrometric solution significance.",
)


def _row_to_orbit(row: dict) -> ap.GaiaAstrometricOrbit | None:
    required = ("source_id", "ra", "dec", "a_thiele_innes", "b_thiele_innes",
                "f_thiele_innes", "g_thiele_innes", "period", "eccentricity", "t_periastron")
    if any(row.get(k) is None for k in required):
        return None
    errs = [
        float(row.get("a_thiele_innes_error") or 0.0),
        float(row.get("b_thiele_innes_error") or 0.0),
        float(row.get("f_thiele_innes_error") or 0.0),
        float(row.get("g_thiele_innes_error") or 0.0),
        float(row.get("period_error") or 0.0),
        float(row.get("eccentricity_error") or 0.0),
        float(row.get("t_periastron_error") or 0.0),
    ]
    return ap.GaiaAstrometricOrbit(
        source_id=int(row["source_id"]),
        ra_deg=float(row["ra"]),
        dec_deg=float(row["dec"]),
        solution_type=str(row.get("nss_solution_type") or "Orbital"),
        a_thiele_mas=float(row["a_thiele_innes"]),
        b_thiele_mas=float(row["b_thiele_innes"]),
        f_thiele_mas=float(row["f_thiele_innes"]),
        g_thiele_mas=float(row["g_thiele_innes"]),
        c_thiele_au=float(row["c_thiele_innes"]) if row.get("c_thiele_innes") is not None else None,
        h_thiele_au=float(row["h_thiele_innes"]) if row.get("h_thiele_innes") is not None else None,
        period_days=float(row["period"]),
        eccentricity=float(row["eccentricity"]),
        t_periastron_tcb_days=float(row["t_periastron"]),
        param_errors=errs,
        significance=float(row["significance"]) if row.get("significance") is not None else None,
        goodness_of_fit=(
            float(row["goodness_of_fit"]) if row.get("goodness_of_fit") is not None else None
        ),
    )


def main(argv: Sequence[str]) -> None:
    if len(argv) > 1:
        raise app.UsageError("Too many command-line arguments.")

    cfg = config.load_config_from_flags()
    with db.ExoMonoDB(cfg.db_path) as store:
        cache = cache_manager.TieredCacheManager(
            cache_dir=cfg.cache_dir,
            db=store,
            max_bytes=int(cfg.cache_max_gb * 1024**3),
        )
        with gaia_dr4.GaiaDR4Client(cache=cache) as client:
            adql = (
                f"SELECT TOP {_LIMIT.value} "
                "o.source_id, s.ra, s.dec, o.nss_solution_type, "
                "o.a_thiele_innes, o.a_thiele_innes_error, "
                "o.b_thiele_innes, o.b_thiele_innes_error, "
                "o.f_thiele_innes, o.f_thiele_innes_error, "
                "o.g_thiele_innes, o.g_thiele_innes_error, "
                "o.c_thiele_innes, o.h_thiele_innes, "
                "o.period, o.period_error, o.eccentricity, o.eccentricity_error, "
                "o.t_periastron, o.t_periastron_error, o.significance, o.goodness_of_fit "
                "FROM gaiadr4.nss_two_body_orbit AS o "
                "JOIN gaiadr4.gaia_source AS s ON o.source_id = s.source_id "
                f"WHERE o.period BETWEEN {_MIN_PERIOD_DAYS.value} AND {_MAX_PERIOD_DAYS.value} "
                f"AND o.significance >= {_MIN_SIGNIFICANCE.value} "
                "AND o.a_thiele_innes IS NOT NULL"
            )
            rows = client.query_adql(adql)

    predictions: list[dict] = []
    for row in rows:
        orbit = _row_to_orbit(row)
        if orbit is None:
            continue
        pred = ap.predict_transit_windows(orbit, n_samples=_MC_SAMPLES.value)
        if pred.transit_prob_posterior < _MIN_TRANSIT_PROB.value:
            continue
        sectors = [v.sector for v in tess.predict_tess_sectors(orbit.ra_deg, orbit.dec_deg)]
        entry = pred.model_dump(mode="json")
        entry["tess_sectors"] = sectors
        predictions.append(entry)

    predictions.sort(key=lambda p: p["priority_score"], reverse=True)
    logging.info("Mode A produced %d predictions above P_tr >= %.4f.", len(predictions), _MIN_TRANSIT_PROB.value)

    if cfg.output_format == "json":
        print(json.dumps(predictions, indent=2))
    else:
        print(f"# Mode A Gaia DR4 -> TESS Predictions ({len(predictions)} targets)")
        for p in predictions[:20]:
            print(
                f"- **Gaia DR4 {p['source_id']}**: P={p['period_days']:.1f} d, "
                f"i={p['inclination_deg_median']:.2f}±{p['inclination_deg_err']:.2f}°, "
                f"P_tr={p['transit_prob_posterior']:.4f}, "
                f"windows={len(p['windows'])}, TESS sectors={len(p['tess_sectors'])}"
            )


if __name__ == "__main__":
    app.run(main)
