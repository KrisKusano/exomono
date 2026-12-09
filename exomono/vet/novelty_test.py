"""Unit tests for extended novelty and known-EB cross-match (Phase 3b)."""

from __future__ import annotations

from absl.testing import absltest
import httpx

from exomono.data.archives import ArchiveClient
from exomono.vet import novelty


class NoveltyTest(absltest.TestCase):

    def test_novel_target_passes_when_all_catalogs_clear(self):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "exoplanetarchive" in url:
                return httpx.Response(200, json=[])
            if "simbad" in url:
                return httpx.Response(
                    200,
                    json={"metadata": [{"name": "main_id"}, {"name": "otype"}], "data": [["TYC 1-1", "Star"]]},
                )
            if "exofop" in url:
                return httpx.Response(200, json={"ctois": []})
            return httpx.Response(200, json={"metadata": [], "data": []})

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with ArchiveClient(http_client=http) as client:
            res = novelty.check_novelty_extended(
                tic_id=12345678,
                ra_deg=100.0,
                dec_deg=20.0,
                archive_client=client,
                vizier_rows_by_catalog={},
                binnenfeld26_matches=[],
            )
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["novelty_status"], "NOVEL")
        self.assertTrue(res.metrics["is_novel"])
        self.assertEqual(res.metrics["n_known_ebs"], 0)

    def test_known_planet_with_simbad_var_and_vsx_ep_never_fails(self):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "exoplanetarchive" in url and "pscomppars" in url:
                return httpx.Response(200, json=[{"pl_name": "TOI-2180 b"}])
            if "exoplanetarchive" in url and "toi" in url:
                return httpx.Response(200, json=[{"toi": 2180.01, "tfopwg_disp": "CP"}])
            if "simbad" in url:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "main_id"}, {"name": "otype"}],
                        "data": [["HD 238894", "RotV"]],
                    },
                )
            if "exofop" in url:
                return httpx.Response(200, json={"ctois": []})
            return httpx.Response(200, json={"metadata": [], "data": []})

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with ArchiveClient(http_client=http) as client:
            res = novelty.check_novelty_extended(
                tic_id=298663873,
                ra_deg=277.9436,
                dec_deg=56.6507,
                archive_client=client,
                vizier_rows_by_catalog={
                    "aavso_vsx": [{"Name": "TOI-2180", "Type": "EP"}],
                    "tess_eb_prsa2022": [{"TIC": 298663873}],  # Even if spurious EB cross-match, KNOWN_PLANET wins
                },
            )
        self.assertEqual(res.status, "WARN")
        self.assertEqual(res.metrics["novelty_status"], "KNOWN_PLANET")
        self.assertFalse(res.metrics["is_novel"])
        self.assertEqual(res.metrics["n_confirmed_planets"], 1)

    def test_known_eb_catalogs_fail_candidate(self):
        # 1. TESS EB Catalog -> FAIL
        res_tess_eb = novelty.check_novelty_extended(
            tic_id=999001,
            ra_deg=50.0,
            dec_deg=-20.0,
            vizier_rows_by_catalog={"tess_eb_prsa2022": [{"TIC": 999001, "Per": 45.2}]},
        )
        self.assertEqual(res_tess_eb.status, "FAIL")
        self.assertEqual(res_tess_eb.metrics["novelty_status"], "KNOWN_EB")
        self.assertEqual(res_tess_eb.metrics["n_known_ebs"], 1)

        # 2. Gaia vari_eclipsing_binary -> FAIL
        res_veb = novelty.check_novelty_extended(
            tic_id=999002,
            ra_deg=50.0,
            dec_deg=-20.0,
            vizier_rows_by_catalog={"gaia_veb_mowlavi2023": [{"Source": 55555, "Freq": 0.05}]},
        )
        self.assertEqual(res_veb.status, "FAIL")

        # 3. VSX EA/EW -> FAIL, whereas VSX EP (exoplanet) -> NOT EB
        res_vsx_eb = novelty.check_novelty_extended(
            tic_id=999003,
            ra_deg=50.0,
            dec_deg=-20.0,
            vizier_rows_by_catalog={"aavso_vsx": [{"Name": "V* Foo", "Type": "EA/DSCT"}]},
        )
        self.assertEqual(res_vsx_eb.status, "FAIL")

        res_vsx_ep = novelty.check_novelty_extended(
            tic_id=999004,
            ra_deg=50.0,
            dec_deg=-20.0,
            vizier_rows_by_catalog={"aavso_vsx": [{"Name": "WASP-12", "Type": "EP"}]},
        )
        self.assertEqual(res_vsx_ep.status, "WARN")
        self.assertEqual(res_vsx_ep.metrics["n_known_ebs"], 0)

    def test_ctoi_pht_hawthorn24_and_binnenfeld26_trigger_warn(self):
        res = novelty.check_novelty_extended(
            tic_id=888111,
            ra_deg=120.0,
            dec_deg=30.0,
            ctois_override=[{"ctoi": "888111.01"}],
            vizier_rows_by_catalog={
                "pht_eisner2021": [{"TIC": 888111}],
                "hawthorn2024_duotransits": [{"TIC": 888111}],
            },
            binnenfeld26_matches=[{"tic_id": 888111, "period": 310.0}],
        )
        self.assertEqual(res.status, "WARN")
        self.assertEqual(res.metrics["n_ctois"], 1)
        self.assertEqual(res.metrics["n_pht_matches"], 1)
        self.assertEqual(res.metrics["n_hawthorn24_matches"], 1)
        self.assertEqual(res.metrics["n_binnenfeld26_matches"], 1)


if __name__ == "__main__":
    absltest.main()
