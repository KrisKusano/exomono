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

    def test_parse_datalink_epoch_tables_csv_and_votable(self):
        astro_csv = (
            "transit_time,scan_position_angle,centroid_pos_al,centroid_pos_error_al,parallax_factor_al\n"
            "2000.0,30.0,0.12,0.05,0.4\n"
            "2100.0,120.0,-0.08,0.06,-0.3\n"
        )
        astro = gaia_dr4.parse_datalink_epoch_table(
            astro_csv, product_type="epoch_astrometry", source_id=42
        )
        self.assertIsInstance(astro, gaia_dr4.GaiaEpochAstrometry)
        self.assertLen(astro.t_btjd, 2)
        self.assertAlmostEqual(astro.scan_angle_psi_rad[0], np.radians(30.0), places=5)
        self.assertAlmostEqual(astro.al_pos_mas[1], -0.08, places=5)

        rv_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
          <RESOURCE><TABLE>
            <FIELD name="obs_time_tcb" datatype="double"/>
            <FIELD name="radial_velocity" datatype="double"/>
            <FIELD name="radial_velocity_error" datatype="double"/>
            <DATA><TABLEDATA>
              <TR><TD>100.0</TD><TD>-12.5</TD><TD>0.35</TD></TR>
              <TR><TD>250.0</TD><TD>-12.1</TD><TD>0.40</TD></TR>
            </TABLEDATA></DATA>
          </TABLE></RESOURCE>
        </VOTABLE>"""
        rv = gaia_dr4.parse_datalink_epoch_table(
            rv_xml, product_type="epoch_rv", source_id=42
        )
        self.assertIsInstance(rv, gaia_dr4.GaiaEpochRV)
        self.assertLen(rv.rv_kms, 2)
        self.assertAlmostEqual(rv.rv_kms[0], -12.5, places=4)

        phot_csv = (
            "band,g_transit_time,g_transit_mag,g_transit_flux,g_transit_flux_error\n"
            "G,2500.0,10.0,10000.0,15.0\n"
            "BP,2500.0,10.3,8000.0,20.0\n"
            "G,2600.0,10.05,9550.0,16.0\n"
        )
        phot = gaia_dr4.parse_datalink_epoch_table(
            phot_csv, product_type="epoch_photometry", source_id=42
        )
        self.assertIsInstance(phot, gaia_dr4.GaiaEpochPhotometry)
        self.assertLen(phot.g_mag, 2)
        self.assertAlmostEqual(phot.g_flux[1], 9550.0, places=3)

    def test_fetch_epoch_product_downloads_and_caches(self):
        datalink_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
          <RESOURCE><TABLE>
            <FIELD name="ID"/><FIELD name="access_url"/><FIELD name="semantics"/>
            <DATA><TABLEDATA>
              <TR><TD>Gaia DR4 99</TD><TD>https://gea.esac.esa.int/data?ID=99&amp;RETRIEVAL_TYPE=EPOCH_RV</TD><TD>#epoch_rv</TD></TR>
            </TABLEDATA></DATA>
          </TABLE></RESOURCE>
        </VOTABLE>"""
        rv_csv = "t_btjd,rv_kms,rv_err_kms\n1800.0,5.2,0.3\n1900.0,5.4,0.3\n"
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if "datalink/links" in str(request.url):
                return httpx.Response(200, text=datalink_xml)
            return httpx.Response(200, text=rv_csv)

        root = Path(self.create_tempdir().full_path)
        with db.ExoMonoDB(root / "test.db") as store:
            cache = cache_manager.TieredCacheManager(root / "cache", store)
            http = httpx.Client(transport=httpx.MockTransport(handler))
            with gaia_dr4.GaiaDR4Client(cache=cache, http_client=http) as client:
                rv1 = client.fetch_epoch_product(99, "epoch_rv")
                rv2 = client.fetch_epoch_product(99, "epoch_rv")
        self.assertIsNotNone(rv1)
        self.assertEqual(calls["n"], 2)  # 1 datalink + 1 download, then cached
        self.assertEqual(rv1.rv_kms, rv2.rv_kms)

    def test_resolve_tic_id_exact_and_cone_fallback(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "status": "COMPLETE",
                    "data": [
                        {
                            "ID": 298663873,
                            "ra": 277.9437,
                            "dec": 56.6508,
                            "GAIA": "2151078741786155008",
                            "Tmag": 8.57,
                            "GAIAmag": 9.02,
                        },
                        {
                            "ID": 999999999,
                            "ra": 277.9436,
                            "dec": 56.6507,
                            "GAIA": "111",
                            "Tmag": 17.5,
                            "GAIAmag": 18.0,
                        },
                    ],
                },
            )

        http = httpx.Client(transport=httpx.MockTransport(handler))
        tic_exact = gaia_dr4.resolve_tic_id(
            source_id=2151078741786155008,
            ra_deg=277.94363,
            dec_deg=56.65068,
            http_client=http,
        )
        self.assertEqual(tic_exact, 298663873)

        # Fallback by sky position + magnitude sanity check ignores the 18th-mag star.
        tic_cone = gaia_dr4.resolve_tic_id(
            source_id=None,
            ra_deg=277.94363,
            dec_deg=56.65068,
            target_gmag=9.0,
            http_client=http,
        )
        self.assertEqual(tic_cone, 298663873)

    def test_datalink_links_cache_and_circuit_breaker(self):
        links_calls = {"n": 0}
        empty_votable = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            '<RESOURCE type="results"><TABLE>'
            '<FIELD name="ID"/><FIELD name="access_url"/><FIELD name="semantics"/>'
            '<FIELD name="content_type"/><FIELD name="description"/>'
            '<DATA><TABLEDATA></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>'
        )

        def handler_ok(request: httpx.Request) -> httpx.Response:
            links_calls["n"] += 1
            return httpx.Response(200, text=empty_votable)

        http_ok = httpx.Client(transport=httpx.MockTransport(handler_ok))
        with gaia_dr4.GaiaDR4Client(http_client=http_ok) as client:
            # Querying all 3 epoch product types for the same source_id hits DataLink once.
            self.assertIsNone(client.fetch_epoch_product(123456, "epoch_rv"))
            self.assertIsNone(client.fetch_epoch_product(123456, "epoch_astrometry"))
            self.assertIsNone(client.fetch_epoch_product(123456, "epoch_photometry"))
            self.assertEqual(links_calls["n"], 1)

        # Circuit-breaker trips after 3 consecutive transport timeouts and enters cooldown.
        timeout_calls = {"n": 0}

        def handler_timeout(request: httpx.Request) -> httpx.Response:
            timeout_calls["n"] += 1
            raise httpx.ReadTimeout("simulated ESA DataLink timeout")

        http_to = httpx.Client(transport=httpx.MockTransport(handler_timeout))
        with gaia_dr4.GaiaDR4Client(
            http_client=http_to,
            datalink_error_threshold=3,
            datalink_cooldown_sec=60.0,
        ) as client:
            for sid in (101, 102, 103):
                with self.assertRaises(httpx.ReadTimeout):
                    client.fetch_datalink_products(sid)
            self.assertTrue(client.datalink_circuit_open)
            # Subsequent calls during cooldown short-circuit without network I/O.
            self.assertEqual(client.fetch_datalink_products(104), [])
            self.assertEqual(client.fetch_datalink_products(105), [])
            self.assertEqual(timeout_calls["n"], 3)

    def test_query_adql_retries_503_and_fails_over_to_mirror(self):
        # Case 1: Transient 503 x2 -> 200 on primary ESA TAP.
        attempts = {"primary": 0}

        def handler_retry(request: httpx.Request) -> httpx.Response:
            attempts["primary"] += 1
            if attempts["primary"] <= 2:
                return httpx.Response(503, text="Service Unavailable", request=request)
            return httpx.Response(
                200,
                json={"metadata": [{"name": "source_id"}], "data": [[42]]},
                request=request,
            )

        with httpx.Client(transport=httpx.MockTransport(handler_retry)) as http:
            with gaia_dr4.GaiaDR4Client(
                http_client=http, tap_max_retries=3, tap_retry_backoff_base_sec=0.0
            ) as client:
                rows = client.query_adql("SELECT 42 AS source_id")
        self.assertEqual(rows, [{"source_id": 42}])
        self.assertEqual(attempts["primary"], 3)

        # Case 2: Persistent 503 on ESA primary -> fails over to AIP mirror.
        seen_urls: list[str] = []

        def handler_failover(request: httpx.Request) -> httpx.Response:
            url_s = str(request.url)
            seen_urls.append(url_s)
            if "esac.esa.int" in url_s:
                return httpx.Response(503, text="ESA overloaded", request=request)
            return httpx.Response(
                200,
                json={"metadata": [{"name": "ok"}], "data": [[1]]},
                request=request,
            )

        with httpx.Client(transport=httpx.MockTransport(handler_failover)) as http:
            with gaia_dr4.GaiaDR4Client(
                http_client=http, tap_max_retries=2, tap_retry_backoff_base_sec=0.0
            ) as client:
                rows = client.query_adql("SELECT 1 AS ok")
        self.assertEqual(rows, [{"ok": 1}])
        self.assertEqual(sum("esac.esa.int" in u for u in seen_urls), 3)
        self.assertEqual(sum("gaia.aip.de" in u for u in seen_urls), 1)

        # Case 3: Non-retryable 400 Bad Request raises immediately without retries or mirror failover.
        bad_calls = {"n": 0}

        def handler_400(request: httpx.Request) -> httpx.Response:
            bad_calls["n"] += 1
            return httpx.Response(400, text="Bad ADQL syntax", request=request)

        with httpx.Client(transport=httpx.MockTransport(handler_400)) as http:
            with gaia_dr4.GaiaDR4Client(
                http_client=http, tap_max_retries=3, tap_retry_backoff_base_sec=0.0
            ) as client:
                with self.assertRaises(httpx.HTTPStatusError):
                    client.query_adql("SELECT * FROM nonexistent")
        self.assertEqual(bad_calls["n"], 1)

    def test_fetch_unclaimed_exoplanet_candidates_and_vari_planetary_transit(self):
        captured_queries: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = request.content.decode("utf-8")
            from urllib.parse import parse_qs
            q = parse_qs(body).get("QUERY", [""])[0]
            captured_queries.append(q)
            if "tap_schema.tables" in q:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "table_name"}],
                        "data": [
                            ["gaiadr4.gaia_exoplanet_candidates"],
                            ["gaiadr4.nss_two_body_orbit"],
                            ["gaiadr4.gaia_source"],
                            ["gaiadr4.nss_masses"],
                            ["gaiadr4.nss_orbital_alternative_validation_criteria_k1_a0"],
                            ["gaiadr4.vari_planetary_transit"],
                        ],
                    },
                )
            if "tap_schema.columns" in q:
                if "gaia_exoplanet_candidates" in q:
                    cols = ["source_id", "gaia_candidate_id", "gaia_confirmed_id", "known_system", "origin", "solution_type"]
                elif "nss_two_body_orbit" in q:
                    cols = [
                        "source_id", "solution_id", "ra", "dec", "parallax", "solution_type",
                        "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
                        "semi_major_axis", "inclination", "arg_periastron", "pos_ascending_node",
                        "semi_amplitude_primary", "g_luminosity_ratio", "rv_n_good_obs_secondary",
                        "period", "eccentricity", "t_periastron", "significance", "gof",
                    ]
                elif "gaia_source" in q:
                    cols = [
                        "source_id", "ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "parallax",
                        "ruwe", "radial_velocity_error", "teff", "logg",
                        "rv_assumed_sb2", "fraction_double_lined",
                    ]
                elif "nss_masses" in q:
                    cols = [
                        "solution_id", "source_id", "m1", "m1_lower", "m1_upper",
                        "m2", "m2_lower", "m2_upper", "fluxratio", "combination_method",
                        "flag", "exoplanet_candidate_hrd_proba", "lowmass_candidate_hrd_proba",
                    ]
                elif "validation_criteria" in q:
                    cols = [
                        "source_id", "solution_type", "strict_sample", "gold_sample", "tier",
                        "white_dwarf_candidate", "p_dark", "c_bright", "m2_dark", "m1_g_rp_eem",
                        "dbic_k0", "dbic_k1", "periodogram_log10fap", "reduced_chi2_with_jitter",
                    ]
                else:
                    cols = ["source_id", "transit_period", "transit_depth", "transit_duration"]
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "column_name"}, {"name": "datatype"}, {"name": "unit"}, {"name": "description"}],
                        "data": [[c, "double", "", ""] for c in cols],
                    },
                )
            if "vari_planetary_transit" in q:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "source_id"}, {"name": "transit_period"}, {"name": "phot_g_mean_mag"}],
                        "data": [[777, 12.4, 11.2]],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "metadata": [
                        {"name": "source_id"},
                        {"name": "ra"},
                        {"name": "dec"},
                        {"name": "solution_type"},
                        {"name": "cand_solution_type"},
                        {"name": "m1"},
                        {"name": "m2"},
                        {"name": "fluxratio"},
                        {"name": "m2_dark"},
                        {"name": "p_dark"},
                        {"name": "white_dwarf_candidate"},
                        {"name": "rv_assumed_sb2"},
                        {"name": "phot_g_mean_mag"},
                        {"name": "gaia_candidate_id"},
                    ],
                    "data": [
                        # Valid unclaimed planet with semicolon-delimited cand_solution_type
                        [90001, 290.1, 50.2, "Orbital", "Orbital;OrbitalAlternative", 1.0, 0.004, 0.0, 2.5, 0.95, False, False, 10.2, "Gaia-ASOI-001"],
                        # White dwarf impostor -> filtered out (C1)
                        [90002, 290.2, 50.3, "OrbitalAlternative", "OrbitalAlternative", 1.0, None, None, 3.0, 0.80, True, False, 11.0, "Gaia-ASOI-002"],
                        # Low p_dark luminous impostor -> filtered out (C1)
                        [90003, 290.3, 50.4, "OrbitalAlternative", "OrbitalAlternative", 1.0, None, None, 2.0, 0.05, False, False, 11.1, "Gaia-ASOI-003"],
                        # Luminous SB2 via fluxratio > 0.05 -> filtered out (C3)
                        [90004, 290.4, 50.5, "Orbital", "Orbital", 1.0, 0.005, 0.25, None, None, None, False, 9.8, "Gaia-ASOI-004"],
                        # Luminous SB2 via rv_assumed_sb2 -> filtered out (M6)
                        [90005, 290.5, 50.6, "AstroSpectroSB1", "AstroSpectroSB1", 1.0, 0.005, 0.0, None, None, None, True, 9.9, "Gaia-ASOI-005"],
                    ],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            with gaia_dr4.GaiaDR4Client(http_client=http, tap_retry_backoff_base_sec=0.0) as client:
                rows, warns = client.fetch_unclaimed_exoplanet_candidates()
                vt_rows, vt_warns = client.fetch_vari_planetary_transit(max_gmag=12.5)
        self.assertEqual(warns, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source_id"], 90001)
        self.assertAlmostEqual(rows[0]["m2"], 0.004)
        self.assertAlmostEqual(rows[0]["m2_dark"], 2.5)
        data_q = [q for q in captured_queries if "FROM gaiadr4.gaia_exoplanet_candidates" in q][0]
        self.assertIn("COALESCE(o.ra, g.ra) AS ra", data_q)
        self.assertIn("COALESCE(o.dec, g.dec) AS dec", data_q)
        self.assertIn("c.known_system IS NULL", data_q)
        self.assertIn("c.gaia_confirmed_id IS NULL", data_q)
        self.assertNotIn("o.solution_type = c.solution_type", data_q)
        self.assertIn("o.solution_type IN (", data_q)
        self.assertNotIn("o.solution_id = m.solution_id", data_q)
        self.assertIn("ON c.source_id = m.source_id", data_q)
        self.assertIn("m.fluxratio", data_q)
        self.assertIn("v.white_dwarf_candidate", data_q)
        self.assertIn("v.m2_dark", data_q)
        self.assertIn("g.teff", data_q)
        self.assertIn("g.rv_assumed_sb2", data_q)
        self.assertIn("(o.eccentricity IS NULL OR o.eccentricity <", data_q)
        self.assertIn("(o.significance IS NULL OR o.significance >=", data_q)
        self.assertIn("LEFT JOIN gaiadr4.nss_masses", data_q)
        self.assertIn("LEFT JOIN gaiadr4.nss_orbital_alternative_validation_criteria_k1_a0", data_q)
        self.assertNotIn("ORDER BY o.significance DESC", data_q)

        self.assertEqual(vt_warns, [])
        self.assertEqual(len(vt_rows), 1)
        self.assertEqual(vt_rows[0]["source_id"], 777)

    def test_query_adql_retries_transport_error_and_json_decode_error(self):
        """Regression test for C5: RemoteProtocolError & JSONDecodeError trigger retry/failover."""
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            if len(calls) == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response")
            if len(calls) == 2:
                return httpx.Response(200, text="<html>502 Bad Gateway</html>")
            return httpx.Response(200, json={"metadata": [{"name": "x"}], "data": [[42]]})

        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            with gaia_dr4.GaiaDR4Client(
                http_client=http,
                tap_max_retries=3,
                tap_retry_backoff_base_sec=0.0,
            ) as client:
                rows = client.query_adql("SELECT 42 AS x")
        self.assertEqual(len(calls), 3)
        self.assertEqual(rows, [{"x": 42}])

    def test_fetch_epoch_product_retries_and_trips_circuit_breaker(self):
        """Regression test for C5: fetch_epoch_product retries transient errors & tracks circuit breaker."""
        attempts = {"dl": 0}
        votable = (
            '<?xml version="1.0"?><VOTABLE><RESOURCE><TABLE>'
            '<FIELD name="access_url" datatype="char"/>'
            '<FIELD name="semantics" datatype="char"/>'
            '<DATA><TABLEDATA><TR>'
            '<TD>https://gea.esac.esa.int/data?ID=55&amp;RETRIEVAL_TYPE=EPOCH_RV</TD>'
            '<TD>#epoch_rv</TD>'
            '</TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>'
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if "datalink/links" in str(request.url):
                return httpx.Response(200, text=votable)
            attempts["dl"] += 1
            if attempts["dl"] == 1:
                raise httpx.RemoteProtocolError("Server disconnected")
            return httpx.Response(200, text="transit_id,rv,rv_error\n1,12.3,0.4\n")

        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            with gaia_dr4.GaiaDR4Client(
                http_client=http,
                tap_retry_backoff_base_sec=0.0,
                datalink_error_threshold=2,
            ) as client:
                raw = client.fetch_epoch_product(55, "epoch_rv")
        self.assertIsNotNone(raw)
        self.assertEqual(attempts["dl"], 2)

        # Now verify persistent product download failure trips circuit breaker
        def fail_handler(request: httpx.Request) -> httpx.Response:
            if "datalink/links" in str(request.url):
                return httpx.Response(200, text=votable)
            raise httpx.RemoteProtocolError("down")

        with httpx.Client(transport=httpx.MockTransport(fail_handler)) as http:
            with gaia_dr4.GaiaDR4Client(
                http_client=http,
                tap_retry_backoff_base_sec=0.0,
                datalink_error_threshold=1,
            ) as client:
                with self.assertRaises(httpx.RemoteProtocolError):
                    client.fetch_epoch_product(55, "epoch_rv")
                self.assertTrue(client.datalink_circuit_open)
                self.assertIsNone(client.fetch_epoch_product(55, "epoch_rv"))

    def test_extract_nss_orbit_subcovariance_full_dr4_bit_index(self):
        """Regression test for M1: unpack full DR4 bit_index (>21 corr elements) into PSD 7x7."""
        # Active parameters in bit_index order (9 params -> 36 correlation elements, NOT 21!).
        active_names = [
            "ra", "dec", "period", "t_periastron", "eccentricity",
            "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
        ]
        bit_index = 0
        for nm in active_names:
            bit_index |= 1 << gaia_dr4.NSS_TWO_BODY_CORR_PARAMS.index(nm)
        n_act = len(active_names)
        corr_vec = [0.0] * (n_act * (n_act - 1) // 2)
        # Active indices in bit order: period=2, t_periastron=3 -> lower-triangle index 3*2//2 + 2 = 5
        corr_vec[5] = 0.5
        row = {
            "bit_index": bit_index,
            "corr_vec": corr_vec,
            "ra_error": 0.1,
            "dec_error": 0.1,
            "a_thiele_innes_error": 0.02,
            "b_thiele_innes_error": 0.02,
            "f_thiele_innes_error": 0.02,
            "g_thiele_innes_error": 0.02,
            "period_error": 1.0,
            "eccentricity_error": 0.05,
            "t_periastron_error": 2.0,
        }
        cov7 = gaia_dr4.extract_nss_orbit_subcovariance(
            row,
            target_params=("a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes", "period", "eccentricity", "t_periastron"),
            param_errors=[0.02, 0.02, 0.02, 0.02, 1.0, 0.05, 2.0],
        )
        self.assertIsNotNone(cov7)
        self.assertEqual(cov7.shape, (7, 7))
        # cov(P, T_p) = 0.5 * 1.0 * 2.0 = 1.0
        self.assertAlmostEqual(float(cov7[4, 6]), 1.0, places=5)
        self.assertAlmostEqual(float(cov7[6, 4]), 1.0, places=5)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(cov7))), 0.0)


if __name__ == "__main__":
    absltest.main()
