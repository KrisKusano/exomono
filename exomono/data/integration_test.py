"""Live network integration benchmarks for Phase 1 data connectors.

Run with:
    bazelisk test //exomono/data:integration_test --config=integration
"""

from pathlib import Path

from absl.testing import absltest

from exomono.data import archives
from exomono.data import gaia_dr4
from exomono.data import tess
from exomono.storage import cache_manager
from exomono.storage import db


class DataConnectorsIntegrationTest(absltest.TestCase):

    def test_live_gaia_dr4_schema_introspection(self):
        root = Path(self.create_tempdir().full_path)
        with db.ExoMonoDB(root / "test.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            with gaia_dr4.GaiaDR4Client(cache=cache) as client:
                tables = client.list_dr4_tables(use_cache=False)
                self.assertNotEmpty(tables)
                gaia_source = client.introspect_table_schema(
                    "gaiadr4.gaia_source", use_cache=False
                )
                self.assertTrue(gaia_source.has_column("source_id"))
                self.assertTrue(gaia_source.has_column("ruwe"))

    def test_live_toi2180_novelty_and_tess_sectors(self):
        # TOI-2180 = TIC 298663873 (RA=277.94363, Dec=56.65068, Sector 19 transit).
        vis = tess.predict_tess_sectors(277.94363, 56.6506789)
        sectors = [v.sector for v in vis]
        self.assertIn(19, sectors)

        with archives.ArchiveClient() as client:
            report = client.check_novelty(298663873, 277.94363, 56.6506789)
        self.assertEqual(report.status, "KNOWN_PLANET")


if __name__ == "__main__":
    absltest.main()
