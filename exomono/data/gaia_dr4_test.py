"""Unit tests for exomono.data.gaia_dr4 (offline, mocked HTTP transport)."""

import json
from pathlib import Path

from absl.testing import absltest
from absl.testing import parameterized
import httpx
import numpy as np

from exomono.data import gaia_dr4
from exomono.storage import cache_manager
from exomono.storage import db


class GaiaDR4Test(parameterized.TestCase):

    def test_gaia_tcb_to_btjd_conversion(self):
        # Reference derivation & sources:
        # - Julian year epoch: JD(J2017.5) = 2451545.0 + 17.5 * 365.25 = 2457936.875
        #   (https://docs.astropy.org/en/stable/time/)
        # - TESS BTJD = BJD_TDB - 2457000.0
        #   (TESS Science Data Products Description, EXP-TESS-ARC-ICD-0014:
        #    https://archive.stsci.edu/missions/tess/doc/EXP-TESS-ARC-ICD-0014.pdf)
        # - Relativistic TCB - TDB drift (L_B = 1.550519768e-8 since 1977-01-01,
        #   IAU 2006 Res. B3: https://www.iau.org/static/resolutions/IAU2006_Resol3.pdf)
        #   gives ~19.8 s (~0.00023 d) at J2017.5 -> BTJD ~ 936.87477.
        btjd = gaia_dr4.gaia_tcb_days_to_btjd(0.0, ref_epoch_jyear=2017.5)
        self.assertAlmostEqual(btjd, 936.87477, places=4)
        # Adding 100.0 TCB days advances BTJD by ~100.0 days.
        btjd_plus_100 = gaia_dr4.gaia_tcb_days_to_btjd(100.0, ref_epoch_jyear=2017.5)
        self.assertAlmostEqual(btjd_plus_100 - btjd, 100.0, places=4)

    # Analytical blended-EB magnitude limit:
    #   Delta_m_max = 2.5 * log10(delta_EB_max / delta_obs) + safety_margin
    # Sources:
    # - Ciardi et al. (2015), ApJ 805, 16 (https://ui.adsabs.harvard.edu/abs/2015ApJ...805...16C)
    # - Giacalone et al. (2021), AJ 161, 24 (https://ui.adsabs.harvard.edu/abs/2021AJ....161...24G)
    # Representative depth regimes with delta_EB_max=1.0 and safety_margin=0.5 mag:
    # - 500 ppm (super-Earth scale): 2.5*log10(2000) + 0.5 = 8.7526 mag
    # - 4500 ppm (TOI-2180 b giant scale): 2.5*log10(222.222) + 0.5 = 6.3670 mag
    # - 10000 ppm (1% Jupiter): 2.5*log10(100) + 0.5 = 5.5000 mag
    @parameterized.named_parameters(
        ("shallow_500ppm", 500.0, 8.7526),
        ("toi2180_4500ppm", 4500.0, 6.3670),
        ("deep_10000ppm", 10000.0, 5.5000),
    )
    def test_adaptive_blend_delta_mag(self, depth_ppm, expected_dm):
        dm = gaia_dr4.adaptive_blend_delta_mag(
            depth_ppm, max_eb_depth=1.0, safety_margin_mag=0.5
        )
        self.assertAlmostEqual(dm, expected_dm, places=3)

    def test_unpack_gaia_corr_matrix_with_bit_index(self):
        errors = np.array([2.0, 3.0, 4.0, 5.0])
        # Active parameters: indices 0, 2, 3 -> bit_index = 0b1101 = 13.
        # Lower triangle for (0, 2, 3): (2,0)=0.5, (3,0)=-0.25, (3,2)=0.1.
        corr_vec = np.array([0.5, -0.25, 0.1])
        cov = gaia_dr4.unpack_gaia_corr_matrix(errors, corr_vec, bit_index=0b1101)
        self.assertEqual(cov.shape, (4, 4))
        np.testing.assert_allclose(cov, cov.T)
        self.assertAlmostEqual(cov[0, 0], 4.0)
        self.assertAlmostEqual(cov[1, 1], 9.0)
        self.assertAlmostEqual(cov[1, 0], 0.0)
        self.assertAlmostEqual(cov[2, 0], 0.5 * 2.0 * 4.0)
        self.assertAlmostEqual(cov[3, 0], -0.25 * 2.0 * 5.0)
        self.assertAlmostEqual(cov[3, 2], 0.1 * 4.0 * 5.0)

    def test_schema_introspection_caches_in_tier1(self):
        call_count = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            call_count["n"] += 1
            return httpx.Response(
                200,
                json={
                    "metadata": [
                        {"name": "column_name"},
                        {"name": "datatype"},
                        {"name": "unit"},
                        {"name": "description"},
                    ],
                    "data": [
                        ["source_id", "long", "", "Unique Gaia ID"],
                        ["period", "double", "d", "Orbital period"],
                    ],
                },
            )

        root = Path(self.create_tempdir().full_path)
        with db.ExoMonoDB(root / "test.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            http = httpx.Client(transport=httpx.MockTransport(handler))
            with gaia_dr4.GaiaDR4Client(cache=cache, http_client=http) as client:
                s1 = client.introspect_table_schema("gaiadr4.gaia_exoplanet_candidates")
                s2 = client.introspect_table_schema("gaiadr4.gaia_exoplanet_candidates")
            self.assertEqual(call_count["n"], 1)
            self.assertTrue(s1.has_column("source_id"))
            self.assertEqual(s1.column_names(), s2.column_names())

    def test_query_neighbors_propagates_pm_and_flux_ratio(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "metadata": [
                        {"name": "source_id"},
                        {"name": "ra"},
                        {"name": "dec"},
                        {"name": "pmra"},
                        {"name": "pmdec"},
                        {"name": "phot_g_mean_mag"},
                        {"name": "ruwe"},
                        {"name": "parallax"},
                    ],
                    "data": [
                        [111, 100.0, 0.0, 0.0, 0.0, 10.0, 1.0, 10.0],
                        [222, 100.01, 0.0, 0.0, 0.0, 12.5, 1.1, 5.0],
                    ],
                },
            )

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with gaia_dr4.GaiaDR4Client(http_client=http) as client:
            neighbors = client.query_neighbors(
                ra_deg=100.0,
                dec_deg=0.0,
                radius_arcsec=150.0,
                target_gmag=10.0,
                max_delta_mag=6.0,
            )
        self.assertLen(neighbors, 2)
        self.assertEqual(neighbors[0].source_id, 111)
        self.assertAlmostEqual(neighbors[1].separation_arcsec, 36.0, places=1)
        self.assertAlmostEqual(neighbors[1].flux_ratio_to_target, 0.1, places=3)

    def test_parse_datalink_votable(self):
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
          <RESOURCE type="results">
            <TABLE>
              <FIELD name="ID"/>
              <FIELD name="access_url"/>
              <FIELD name="semantics"/>
              <FIELD name="content_type"/>
              <FIELD name="description"/>
              <DATA><TABLEDATA>
                <TR>
                  <TD>Gaia DR4 12345</TD>
                  <TD>https://gea.esac.esa.int/data-server/data?ID=12345&amp;RETRIEVAL_TYPE=EPOCH_ASTROMETRY</TD>
                  <TD>#epoch_astrometry</TD>
                  <TD>application/x-votable+xml</TD>
                  <TD>Epoch astrometry</TD>
                </TR>
              </TABLEDATA></DATA>
            </TABLE>
          </RESOURCE>
        </VOTABLE>
        """
        products = gaia_dr4.parse_datalink_votable(sample_xml)
        self.assertLen(products, 1)
        self.assertEqual(products[0].semantics, "#epoch_astrometry")
        self.assertIn("EPOCH_ASTROMETRY", products[0].access_url)


if __name__ == "__main__":
    absltest.main()
