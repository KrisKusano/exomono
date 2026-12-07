"""CLI: Initialize ExoMono's SQLite cache and introspect live Gaia DR4 schemas."""

from __future__ import annotations

import json
from typing import Sequence

from absl import app
from absl import flags
from absl import logging

from exomono import config
from exomono.data import gaia_dr4
from exomono.storage import cache_manager
from exomono.storage import db

_SKIP_GAIA_SCHEMA = flags.DEFINE_bool(
    "skip_gaia_schema",
    False,
    "Skip live ESA Gaia DR4 TAP schema introspection (offline init).",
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
        introspected: dict[str, int] = {}
        dr4_tables: list[str] = []

        if not _SKIP_GAIA_SCHEMA.value:
            with gaia_dr4.GaiaDR4Client(cache=cache) as client:
                dr4_tables = client.list_dr4_tables(use_cache=True)
                for tbl in gaia_dr4.DEFAULT_DR4_TABLES:
                    if tbl in dr4_tables or not dr4_tables:
                        try:
                            schema = client.introspect_table_schema(tbl, use_cache=True)
                            introspected[tbl] = len(schema.columns)
                        except Exception as exc:  # pylint: disable=broad-except
                            logging.warning("Could not introspect %s: %s", tbl, exc)

        stats = cache.stats()
        summary = {
            "db_path": str(cfg.db_path),
            "config_hash": cfg.config_hash(),
            "cache_max_gb": cfg.cache_max_gb,
            "cache_total_bytes": stats.total_bytes,
            "gaia_dr4_tables_discovered": len(dr4_tables),
            "gaia_dr4_schemas_cached": introspected,
        }

    if cfg.output_format == "json":
        print(json.dumps(summary, indent=2))
    else:
        print("# ExoMono Cache Initialized")
        print(f"- **DB Path:** `{summary['db_path']}`")
        print(f"- **Config Hash:** `{summary['config_hash'][:12]}...`")
        print(f"- **Cache Cap:** `{summary['cache_max_gb']:.1f} GB`")
        print(f"- **Gaia DR4 Tables Discovered:** `{summary['gaia_dr4_tables_discovered']}`")
        for tbl, ncols in introspected.items():
            print(f"  - `{tbl}`: {ncols} columns cached")


if __name__ == "__main__":
    app.run(main)
