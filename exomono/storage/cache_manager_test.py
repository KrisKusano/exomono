"""Unit tests for exomono.storage.cache_manager."""

from pathlib import Path
import time

from absl.testing import absltest

from exomono.storage import cache_manager
from exomono.storage import db


class TieredCacheManagerTest(absltest.TestCase):

    def setUp(self):
        super().setUp()
        self.root = Path(self.create_tempdir().full_path)
        self.store = db.ExoMonoDB(self.root / "exomono.db")
        self.cache = cache_manager.TieredCacheManager(
            cache_dir=self.root / "cache",
            db=self.store,
            max_bytes=100,
        )

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def test_tier2_lru_eviction_preserves_tier1_pinned(self):
        # Store 40 bytes in Tier 1 (pinned).
        self.cache.put_bytes(
            "gaia_schema", "gaia_schema.json", b"a" * 40, cache_manager.CacheTier.TIER1_PINNED
        )
        # Store two 35-byte Tier 2 files -> 40 + 35 + 35 = 110 > 100 -> evicts oldest Tier 2.
        self.cache.put_bytes(
            "tpf_old", "tpf_old.fits", b"b" * 35, cache_manager.CacheTier.TIER2_LRU
        )
        time.sleep(0.02)
        self.cache.put_bytes(
            "tpf_new", "tpf_new.fits", b"c" * 35, cache_manager.CacheTier.TIER2_LRU
        )

        self.assertIsNotNone(self.cache.get_path("gaia_schema"))
        self.assertIsNone(self.cache.get_path("tpf_old"))
        self.assertIsNotNone(self.cache.get_path("tpf_new"))

        stats = self.cache.stats()
        self.assertEqual(stats.tier1_bytes, 40)
        self.assertEqual(stats.tier2_bytes, 35)
        self.assertLessEqual(stats.total_bytes, 100)

    def test_get_path_refreshes_lru_order(self):
        self.cache.put_bytes(
            "tpf_a", "tpf_a.fits", b"x" * 45, cache_manager.CacheTier.TIER2_LRU
        )
        time.sleep(0.02)
        self.cache.put_bytes(
            "tpf_b", "tpf_b.fits", b"y" * 45, cache_manager.CacheTier.TIER2_LRU
        )
        time.sleep(0.02)
        # Access tpf_a so tpf_b becomes the least-recently-used entry.
        self.assertIsNotNone(self.cache.get_path("tpf_a"))
        time.sleep(0.02)
        self.cache.put_bytes(
            "tpf_c", "tpf_c.fits", b"z" * 45, cache_manager.CacheTier.TIER2_LRU
        )

        self.assertIsNotNone(self.cache.get_path("tpf_a"))
        self.assertIsNone(self.cache.get_path("tpf_b"))
        self.assertIsNotNone(self.cache.get_path("tpf_c"))

    def test_concurrent_put_and_get_is_thread_safe(self):
        from concurrent import futures

        def _worker(i: int) -> bool:
            key = f"tier1_k_{i}"
            self.cache.put_bytes(
                key,
                f"sub/{key}.dat",
                f"payload-{i}".encode("utf-8"),
                cache_manager.CacheTier.TIER1_PINNED,
            )
            p = self.cache.get_path(key)
            return p is not None and p.read_bytes() == f"payload-{i}".encode("utf-8")

        with futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(12)))
        self.assertTrue(all(results))


if __name__ == "__main__":
    absltest.main()
