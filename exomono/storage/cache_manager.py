"""Tiered archival disk cache (Tier 1 pinned, Tier 2 LRU-evictable)."""

from __future__ import annotations

import datetime
import enum
import os
from pathlib import Path
import threading

from absl import logging
from pydantic import BaseModel

from exomono.storage.db import ExoMonoDB


class CacheTier(enum.IntEnum):
    """Storage tier governing eviction policy."""

    TIER1_PINNED = 1  # Catalogs, TAP schemas, light curves (never evicted).
    TIER2_LRU = 2     # Bulky TPFs and FFI cutouts (LRU-evicted over budget).


class CacheStats(BaseModel):
    """Snapshot of disk usage across cache tiers."""

    total_bytes: int
    tier1_bytes: int
    tier2_bytes: int
    tier1_count: int
    tier2_count: int
    max_bytes: int

    @property
    def utilization_fraction(self) -> float:
        return self.total_bytes / self.max_bytes if self.max_bytes > 0 else 0.0


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class TieredCacheManager:
    """Manages local archival files with Tier-2 LRU eviction under a disk cap."""

    def __init__(
        self,
        cache_dir: Path,
        db: ExoMonoDB,
        max_bytes: int = int(50 * 1024**3),
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._db = db
        self._max_bytes = max_bytes
        (self._cache_dir / "tier1").mkdir(parents=True, exist_ok=True)
        (self._cache_dir / "tier2").mkdir(parents=True, exist_ok=True)

    def put_bytes(
        self,
        cache_key: str,
        filename: str,
        data: bytes,
        tier: CacheTier = CacheTier.TIER1_PINNED,
    ) -> Path:
        """Write bytes into the cache, register metadata, and enforce LRU cap."""
        subdir = "tier1" if tier == CacheTier.TIER1_PINNED else "tier2"
        rel_path = Path(subdir) / filename
        abs_path = self._cache_dir / rel_path
        with self._db.lock:
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = abs_path.parent / f".{abs_path.name}.{threading.get_ident()}.tmp"
            tmp_path.write_bytes(data)
            os.replace(tmp_path, abs_path)

            now = _utc_now_iso()
            self._db.connection.execute(
                """
                INSERT INTO cache_entries (
                    cache_key, rel_path, tier, size_bytes,
                    last_accessed_utc, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    rel_path=excluded.rel_path,
                    tier=excluded.tier,
                    size_bytes=excluded.size_bytes,
                    last_accessed_utc=excluded.last_accessed_utc
                """,
                (cache_key, rel_path.as_posix(), int(tier), len(data), now, now),
            )
            self._db.connection.commit()
            self.enforce_budget()
        return abs_path

    def get_path(self, cache_key: str) -> Path | None:
        """Look up a cached file path and refresh its LRU timestamp on hit."""
        with self._db.lock:
            row = self._db.connection.execute(
                "SELECT rel_path FROM cache_entries WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            abs_path = self._cache_dir / row["rel_path"]
            if not abs_path.exists():
                self._db.connection.execute(
                    "DELETE FROM cache_entries WHERE cache_key = ?",
                    (cache_key,),
                )
                self._db.connection.commit()
                return None

            self._db.connection.execute(
                "UPDATE cache_entries SET last_accessed_utc = ? WHERE cache_key = ?",
                (_utc_now_iso(), cache_key),
            )
            self._db.connection.commit()
            return abs_path

    def stats(self) -> CacheStats:
        with self._db.lock:
            rows = self._db.connection.execute(
                """
                SELECT tier, COALESCE(SUM(size_bytes), 0) AS bytes, COUNT(*) AS cnt
                FROM cache_entries
                GROUP BY tier
                """
            ).fetchall()
        tier_bytes = {1: 0, 2: 0}
        tier_counts = {1: 0, 2: 0}
        for row in rows:
            tier_bytes[int(row["tier"])] = int(row["bytes"])
            tier_counts[int(row["tier"])] = int(row["cnt"])
        return CacheStats(
            total_bytes=tier_bytes[1] + tier_bytes[2],
            tier1_bytes=tier_bytes[1],
            tier2_bytes=tier_bytes[2],
            tier1_count=tier_counts[1],
            tier2_count=tier_counts[2],
            max_bytes=self._max_bytes,
        )

    def enforce_budget(self) -> list[str]:
        """Evict least-recently-used Tier-2 files until within max_bytes."""
        evicted: list[str] = []
        with self._db.lock:
            current = self.stats()
            if current.total_bytes <= self._max_bytes:
                return evicted

            rows = self._db.connection.execute(
                """
                SELECT cache_key, rel_path, size_bytes
                FROM cache_entries
                WHERE tier = ?
                ORDER BY last_accessed_utc ASC
                """,
                (int(CacheTier.TIER2_LRU),),
            ).fetchall()

            total = current.total_bytes
            for row in rows:
                if total <= self._max_bytes:
                    break
                abs_path = self._cache_dir / row["rel_path"]
                if abs_path.exists():
                    try:
                        abs_path.unlink()
                    except OSError:
                        # On Windows, a worker thread may still have this Tier-2 FITS open.
                        continue
                self._db.connection.execute(
                    "DELETE FROM cache_entries WHERE cache_key = ?",
                    (row["cache_key"],),
                )
                total -= int(row["size_bytes"])
                evicted.append(row["cache_key"])

            self._db.connection.commit()
        if total > self._max_bytes:
            logging.warning(
                "Tier-1 pinned cache (%d bytes) exceeds configured max_bytes "
                "(%d bytes); no Tier-1 entries were evicted.",
                total,
                self._max_bytes,
            )
        return evicted
