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

        # Sexagesimal SkyBoT format returned by ssp.imcce.fr
        sexa = (
            "# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec)\n"
            "177387 | 2004 BA74 | 06 00 00.000 | +23 30 00.000 | MB>Inner | 12.6 | 0.04 | 148.650\n"
        )
        m_sexa = archives.parse_skybot_text(sexa, aperture_radius_arcsec=60.0)
        self.assertLen(m_sexa, 1)
        self.assertAlmostEqual(m_sexa[0].ra_deg, 90.0, places=4)
        self.assertAlmostEqual(m_sexa[0].dec_deg, 23.5, places=4)
        self.assertTrue(m_sexa[0].in_background_annulus)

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

    def test_query_vizier_cone_and_exofop_ctois_and_binnenfeld26(self):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "tapvizier" in url:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "TIC"}, {"name": "Per"}],
                        "data": [[298663873, 12.5]],
                    },
                )
            if "exofop.ipac.caltech.edu" in url:
                return httpx.Response(
                    200,
                    json={
                        "ctois": [{"ctoi": "298663873.01", "period": 260.8, "depth": 4500.0}],
                    },
                )
            return httpx.Response(200, json={})

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with archives.ArchiveClient(http_client=http) as client:
            viz_rows = client.query_vizier_cone(
                archives.VIZIER_CATALOGS["tess_eb_prsa2022"],
                ra_deg=277.94,
                dec_deg=56.65,
            )
            self.assertLen(viz_rows, 1)
            self.assertEqual(viz_rows[0]["TIC"], 298663873)

            ctois = client.query_exofop_ctois(298663873)
            self.assertLen(ctois, 1)
            self.assertEqual(ctois[0]["ctoi"], "298663873.01")

            b26 = client.query_binnenfeld26_matches(
                tic_id=298663873,
                local_table=[
                    {"tic_id": 298663873, "source_id": 2151078741786155008, "period": 260.8}
                ],
            )
            self.assertLen(b26, 1)

    def test_fetch_archival_lightcurve_saturation_guard_and_ztf_parse(self):
        ztf_csv = (
            "mjd,mag,magerr\n"
            "58500.0,15.0,0.01\n"
            "58505.0,15.0,0.01\n"
            "58510.0,15.05,0.01\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=ztf_csv)

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with archives.ArchiveClient(http_client=http) as client:
            # Bright T=9.0 star saturates ZTF (>13.0 mag required) -> empty arrays
            t_sat, f_sat, e_sat = client.fetch_archival_lightcurve(
                "ZTF", ra_deg=277.94, dec_deg=56.65, target_mag=9.0
            )
            self.assertEqual(t_sat.size, 0)
            self.assertEqual(f_sat.size, 0)
            self.assertEqual(e_sat.size, 0)

            # Faint T=15.0 star fetches and normalizes ZTF photometry
            t_ok, f_ok, e_ok = client.fetch_archival_lightcurve(
                "ZTF", ra_deg=277.94, dec_deg=56.65, target_mag=15.0
            )
            self.assertEqual(t_ok.size, 3)
            self.assertAlmostEqual(float(t_ok[0]), 58500.0 + 2400000.5 - 2457000.0, places=3)
            self.assertAlmostEqual(float(f_ok[0]), 1.0, places=3)
            self.assertLess(float(f_ok[2]), 1.0)
            self.assertGreater(float(e_ok[0]), 0.0)

    def test_vizier_tap_timeout_fails_over_to_asu_for_session(self):
        tap_calls = 0
        asu_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal tap_calls, asu_calls
            if "tapvizier" in str(request.url):
                tap_calls += 1
                raise httpx.ReadTimeout("TAP timed out")
            asu_calls += 1
            return httpx.Response(200, text="RAJ2000\tDEJ2000\ndeg\tdeg\n---\t---\n277.94\t56.65\n")

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with archives.ArchiveClient(http_client=http) as client:
            r1 = client.query_vizier_cone("J/ApJS/258/16/tess-ebs", 277.94, 56.65)
            r2 = client.query_vizier_cone("B/vsx/vsx", 277.94, 56.65)
            self.assertEqual(len(r1), 1)
            self.assertEqual(len(r2), 1)
            self.assertEqual(tap_calls, 1)
            self.assertEqual(asu_calls, 2)

    def test_star_level_caches_deduplicate_repeated_queries(self):
        counts = {"nasa": 0, "exofop": 0, "vizier": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "exoplanetarchive" in url:
                counts["nasa"] += 1
                return httpx.Response(200, json=[{"pl_name": "TOI-2180 b"}])
            if "exofop" in url:
                counts["exofop"] += 1
                return httpx.Response(200, json={"ctois": [{"ctoi": "1234.01"}]})
            counts["vizier"] += 1
            return httpx.Response(
                200,
                json={"metadata": [{"name": "Type"}], "data": [["EA"]]},
            )

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with archives.ArchiveClient(http_client=http) as client:
            p1 = client.query_confirmed_planets_by_tic(298663873)
            p1[0]["pl_name"] = "MUTATED"
            p2 = client.query_confirmed_planets_by_tic(298663873)
            self.assertEqual(p2[0]["pl_name"], "TOI-2180 b")

            t1 = client.query_tois_by_tic(298663873)
            t2 = client.query_tois_by_tic(298663873)
            self.assertEqual(len(t1), len(t2))

            c1 = client.query_exofop_ctois(298663873)
            c2 = client.query_exofop_ctois(298663873)
            self.assertEqual(len(c1), len(c2))

            v1 = client.query_vizier_cone("B/vsx/vsx", 277.94, 56.65)
            v2 = client.query_vizier_cone("B/vsx/vsx", 277.94, 56.65)
            self.assertEqual(len(v1), len(v2))

            self.assertEqual(counts["nasa"], 2)  # 1 pscomppars + 1 toi
            self.assertEqual(counts["exofop"], 1)
            self.assertEqual(counts["vizier"], 1)


if __name__ == "__main__":
    absltest.main()
