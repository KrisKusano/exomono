"""Unit tests for exomono.data.archives (novelty, SkyBoT, saturation limits)."""

from absl.testing import absltest
import httpx

from exomono.data import archives


class ArchivesTest(absltest.TestCase):

    def test_recommended_archives_respects_saturation_limits(self):
        # Bright T=9.0 star (like TOI-2180): ZTF and ASAS-SN are saturated;
        # SuperWASP, KELT, HATNet, NGTS, Kepler/K2, Gaia DR4 are suitable.
        bright = [
            s.name for s in archives.recommended_archives_for_target(9.0, 4500.0)
        ]
        self.assertIn("Gaia_DR4_EpochPhot", bright)
        self.assertIn("SuperWASP", bright)
        self.assertIn("KELT", bright)
        self.assertNotIn("ZTF", bright)
        self.assertNotIn("ASAS-SN", bright)
        self.assertNotIn("DASCH_DR7", bright)

        # Faint M dwarf (T=14.0): ZTF is unsaturated and included.
        faint = [
            s.name for s in archives.recommended_archives_for_target(14.0, 5000.0)
        ]
        self.assertIn("ZTF", faint)
        self.assertIn("NGTS", faint)

    def test_parse_skybot_text_distinguishes_aperture_vs_annulus(self):
        sample = (
            "# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec)\n"
            "433 | Eros | 114.250 | 56.650 | NEA | 12.1 | 0.1 | 22.5\n"
            "1 | Ceres | 114.280 | 56.670 | MB | 8.2 | 0.1 | 115.0\n"
        )
        matches = archives.parse_skybot_text(sample, aperture_radius_arcsec=60.0)
        self.assertLen(matches, 2)
        self.assertEqual(matches[0].name, "Eros")
        self.assertFalse(matches[0].in_background_annulus)
        self.assertEqual(matches[1].name, "Ceres")
        self.assertTrue(matches[1].in_background_annulus)

    def test_check_novelty_classifies_known_planet(self):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "exoplanetarchive" in url and "pscomppars" in url:
                return httpx.Response(200, json=[{"pl_name": "TOI-2180 b", "pl_orbper": 260.8}])
            if "exoplanetarchive" in url and "toi" in url:
                return httpx.Response(200, json=[{"toi": 2180.01, "tfopwg_disp": "CP"}])
            if "simbad" in url:
                return httpx.Response(200, json={"metadata": [{"name": "main_id"}, {"name": "otype"}], "data": [["HD 238894", "Star"]]})
            return httpx.Response(200, json={})

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with archives.ArchiveClient(http_client=http) as client:
            report = client.check_novelty(298663873, 114.249, 56.649)
        self.assertEqual(report.status, "KNOWN_PLANET")
        self.assertLen(report.confirmed_planets, 1)


if __name__ == "__main__":
    absltest.main()
