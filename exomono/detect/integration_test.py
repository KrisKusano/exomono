"""Live integration benchmark: Blind Mode B recovery of TOI-2180 b (Sector 19).

Run with:
    bazelisk test //exomono/detect:integration_test --config=integration
or:
    .venv\\Scripts\\python.exe -m exomono.detect.integration_test
"""

from pathlib import Path

from absl.testing import absltest
import numpy as np

from exomono import config
from exomono.data import tess
from exomono.detect import detrend
from exomono.detect import matched_filter
from exomono.storage import cache_manager
from exomono.storage import db


class ModeBIntegrationTest(absltest.TestCase):

    def test_blind_recovery_of_toi2180b_sector19_monotransit(self):
        """Blind Mode B scan on TESS Sector 19 must recover TOI-2180 b (BTJD 1830.7652)."""
        root = Path(self.create_tempdir().full_path)
        with db.ExoMonoDB(root / "test.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            client = tess.TessClient(cache=cache)
            lcs = client.fetch_lightcurves(
                tic_id=298663873,
                authors=("SPOC", "TESS-SPOC", "QLP"),
                sectors=[19],
            )
        self.assertNotEmpty(lcs)
        lc = lcs[0]
        t = np.asarray(lc.time_btjd, dtype=float)
        f = np.asarray(lc.flux, dtype=float)
        q = np.asarray(lc.quality, dtype=np.int64)
        good = tess.quality_good_mask(q) & np.isfinite(t) & np.isfinite(f)

        det = detrend.detrend_lightcurve(t[good], f[good], cfg=config.DetrendConfig())
        hits = matched_filter.scan_single_transits(
            det.time_btjd,
            det.detrended_flux,
            cfg=config.MatchedFilterConfig(),
            tic_id=298663873,
            sector=19,
        )
        self.assertNotEmpty(hits)
        top = hits[0]
        # Dalba et al. (2022): T0 = BJD_TDB 2458830.7652 -> BTJD 1830.7652, T14 ~ 24 h.
        self.assertAlmostEqual(top.t0_btjd, 1830.7652, delta=0.25)
        self.assertGreaterEqual(top.duration_hours, 18.0)
        self.assertLessEqual(top.duration_hours, 32.0)
        self.assertGreater(top.depth_ppm, 3000.0)
        self.assertGreater(top.snr_red, 10.0)


if __name__ == "__main__":
    absltest.main()
