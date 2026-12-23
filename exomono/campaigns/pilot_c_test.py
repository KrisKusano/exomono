"""Offline unit tests for `exomono.campaigns.pilot_c`."""

from __future__ import annotations

from pathlib import Path

from absl.testing import absltest
import httpx
import numpy as np

from exomono import config
from exomono.campaigns.pilot_c import (
    discover_gaia_acceleration_tables,
    fetch_mode_c_accelerators,
    run_pilot_c_sweep,
)
from exomono.data.gaia_dr4 import GaiaDR4Client
from exomono.data.tess import TessLightCurveData, TessSectorVisibility
from exomono.detect import astrometry_predict as ap
from exomono.detect.matched_filter import inject_trapezoid_transit


class PilotCTest(absltest.TestCase):
    def test_dynamic_nss_acceleration_discovery_schema_guard_and_sweep(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")

        def handler(request: httpx.Request) -> httpx.Response:
            if "vizier.cfa.harvard.edu" in str(request.url):
                return httpx.Response(
                    200,
                    text="Gaia\tRA_ICRS\tDE_ICRS\tchi2\n---\t---\t---\t---\n999000111\t291.0\t51.0\t22.5\n",
                )
            q = request.url.params.get("QUERY", "") or request.content.decode("utf-8")
            if "tap_schema.tables" in q:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "table_name"}],
                        "data": [
                            ["gaia_source"],
                            ["nss_acceleration_astro"],
                            ["nss_acceleration_astro_supp"],
                        ],
                    },
                )
            if "tap_schema.columns" in q:
                # Simulate missing `significance` column cleanly
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "column_name"}, {"name": "datatype"}, {"name": "unit"}, {"name": "description"}],
                        "data": [
                            ["source_id", "long", "", ""],
                            ["ra", "double", "", ""],
                            ["dec", "double", "", ""],
                        ],
                    },
                )
            self.assertNotIn("WHERE significance >=", q)
            return httpx.Response(
                200,
                json={
                    "metadata": [{"name": "source_id"}, {"name": "ra"}, {"name": "dec"}],
                    "data": [[111222333, 290.0, 50.0]],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            with GaiaDR4Client(http_client=hcli) as gcli:
                discovered = discover_gaia_acceleration_tables(gcli)
                cands_f, _, _ = fetch_mode_c_accelerators(gcli, max_candidates=5, http_client=hcli)
        self.assertEqual(
            discovered,
            ["gaiadr4.nss_acceleration_astro", "gaiadr4.nss_acceleration_astro_supp"],
        )
        self.assertGreaterEqual(len(cands_f), 1)

        # Synthetic accelerator candidate -> multi-sector TESS dip -> full vet + Skeptic + dossier
        rng = np.random.default_rng(5)
        t = np.linspace(1950.0, 1977.0, 1296)
        f = inject_trapezoid_transit(
            t,
            1.0 + rng.normal(0.0, 2e-4, size=t.size),
            t0_btjd=1964.0,
            duration_hours=18.0,
            depth_ppm=4000.0,
        )
        lc = TessLightCurveData(
            tic_id=445566,
            sector=22,
            author="SPOC",
            cadence_sec=1800.0,
            time_btjd=t.tolist(),
            flux=f.tolist(),
            flux_err=[2e-4] * len(t),
            quality=[0] * len(t),
        )
        cand = ap.AccelerationCandidate(
            source_id=88776655,
            tic_id=445566,
            ra_deg=290.0,
            dec_deg=50.0,
            tmag=9.5,
            accel_significance=12.4,
            hgca_chi2=25.0,
        )
        extra_cand = ap.AccelerationCandidate(
            source_id=88776656,
            tic_id=445567,
            ra_deg=290.5,
            dec_deg=50.5,
            tmag=10.5,
            accel_significance=4.0,
        )

        report = run_pilot_c_sweep(
            output_dir=tmpdir / "pilot_c",
            cfg=cfg,
            candidates=[cand, extra_cand],
            max_targets=1,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=s, camera=1, ccd=1, col_pix=10.0, row_pix=10.0)
                for s in (14, 15, 22)
            ],
            lc_fetcher=lambda tic, secs: [lc] if tic == 445566 else [],
            offline=True,
        )
        self.assertEqual(report.n_accel_candidates_ranked, 1)
        self.assertLessEqual(report.n_resolved_tic, report.n_accel_candidates_ranked)
        self.assertGreaterEqual(report.n_dip_hits, 1)
        self.assertTrue((tmpdir / "pilot_c" / "pilot_c_summary.json").exists())
        self.assertTrue((tmpdir / "pilot_c" / "pilot_c_summary.md").exists())

    def test_pilot_c_parallel_workers_runs_cleanly(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache_par")
        t = np.arange(1950.0, 1977.0, 0.5 / 24.0)
        lcs_by_tic = {}
        cands = []
        for idx, (sid, tic) in enumerate([(7001, 5001), (7002, 5002), (7003, 5003)]):
            rng = np.random.default_rng(200 + idx)
            f = inject_trapezoid_transit(
                t,
                1.0 + rng.normal(0.0, 2e-4, size=t.size),
                t0_btjd=1964.0,
                duration_hours=18.0,
                depth_ppm=4000.0,
            )
            lcs_by_tic[tic] = TessLightCurveData(
                tic_id=tic,
                sector=22,
                author="SPOC",
                cadence_sec=1800.0,
                time_btjd=t.tolist(),
                flux=f.tolist(),
                flux_err=[2e-4] * len(t),
                quality=[0] * len(t),
            )
            cands.append(
                ap.AccelerationCandidate(
                    source_id=sid,
                    tic_id=tic,
                    ra_deg=290.0 + 0.1 * idx,
                    dec_deg=50.0,
                    tmag=9.5,
                    accel_significance=12.0 + idx,
                    hgca_chi2=25.0,
                )
            )

        report = run_pilot_c_sweep(
            output_dir=tmpdir / "pilot_c_par",
            cfg=cfg,
            candidates=cands,
            max_targets=3,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=22, camera=1, ccd=1, col_pix=10.0, row_pix=10.0)
            ],
            lc_fetcher=lambda tic, secs: [lcs_by_tic[tic]],
            offline=True,
            max_workers=3,
        )
        self.assertEqual(report.n_resolved_tic, 3)
        self.assertEqual(report.n_lightcurves_scanned, 3)
        self.assertGreaterEqual(report.n_dip_hits, 3)

    def test_m9_planetary_regime_sql_ccd_before_truncation_skip_db_and_max_targets_zero(self):
        """Regression test for M9: planetary-regime SQL, CCD-before-truncation, skip_db_targets, max_targets=0."""
        from urllib.parse import parse_qs

        seen_sql: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if "vizier.cfa.harvard.edu" in str(request.url):
                return httpx.Response(200, text="Gaia\tRA_ICRS\tDE_ICRS\tchi2\n---\t---\t---\t---\n")
            q = request.url.params.get("QUERY", "") or parse_qs(request.content.decode("utf-8")).get("QUERY", [""])[0]
            seen_sql.append(q)
            if "tap_schema.tables" in q:
                return httpx.Response(
                    200,
                    json={"metadata": [{"name": "table_name"}], "data": [["nss_acceleration_astro"]]},
                )
            if "tap_schema.columns" in q:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "column_name"}, {"name": "datatype"}, {"name": "unit"}, {"name": "description"}],
                        "data": [
                            ["source_id", "long", "", ""],
                            ["ra", "double", "", ""],
                            ["dec", "double", "", ""],
                            ["significance", "double", "", ""],
                            ["ruwe", "double", "", ""],
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "metadata": [{"name": "source_id"}, {"name": "ra"}, {"name": "dec"}, {"name": "significance"}, {"name": "ruwe"}],
                    "data": [[50001, 290.0, 50.0, 14.0, 1.3]],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            with GaiaDR4Client(http_client=hcli) as gcli:
                cands, _, _ = fetch_mode_c_accelerators(gcli, max_candidates=5, http_client=hcli)
        self.assertEqual(len(cands), 1)
        self.assertAlmostEqual(cands[0].ruwe, 1.3)
        data_q = [q for q in seen_sql if "FROM gaiadr4.nss_acceleration_astro" in q][0]
        self.assertNotIn("ORDER BY significance DESC", data_q)
        self.assertIn("ruwe < 4.0", data_q)
        self.assertIn("significance <= 50.0", data_q)
        # ADQL 2.0 compliance: ORDER BY must reference column/alias names only (no ABS(...) expression in ORDER BY).
        self.assertIn("ABS(significance - 15.0) AS sig_dist", data_q)
        order_part = data_q.split("ORDER BY", 1)[1]
        self.assertNotIn("ABS(", order_part)
        self.assertIn("sig_dist ASC", order_part)

        # Verify max_targets=0 scans 0 candidates & skip_db_targets skips previously recorded TICs
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache_m9")
        t = np.arange(1950.0, 1977.0, 0.5 / 24.0)
        rng = np.random.default_rng(77)
        f1 = inject_trapezoid_transit(t, 1.0 + rng.normal(0.0, 2e-4, size=t.size), 1962.0, 12.0, 4000.0)
        lc1 = TessLightCurveData(
            tic_id=9101,
            sector=22,
            author="SPOC",
            cadence_sec=1800.0,
            time_btjd=t.tolist(),
            flux=f1.tolist(),
            flux_err=[2e-4] * t.size,
            quality=[0] * t.size,
        )
        c1 = ap.AccelerationCandidate(
            source_id=91010, tic_id=9101, ra_deg=290.0, dec_deg=50.0, accel_significance=12.0, ruwe=1.2
        )
        rep_zero = run_pilot_c_sweep(
            output_dir=tmpdir / "c_zero",
            cfg=cfg,
            candidates=[c1],
            max_targets=0,
            offline=True,
        )
        self.assertEqual(rep_zero.n_accel_candidates_ranked, 0)
        self.assertEqual(rep_zero.n_lightcurves_scanned, 0)

        rep_first = run_pilot_c_sweep(
            output_dir=tmpdir / "c_first",
            cfg=cfg,
            candidates=[c1],
            max_targets=1,
            sector_predictor=lambda _r, _d: [TessSectorVisibility(sector=22, camera=1, ccd=1, col_pix=10.0, row_pix=10.0)],
            lc_fetcher=lambda tic, secs: [lc1],
            offline=True,
        )
        self.assertEqual(rep_first.n_lightcurves_scanned, 1)

        rep_skip = run_pilot_c_sweep(
            output_dir=tmpdir / "c_skip",
            cfg=cfg,
            candidates=[c1],
            max_targets=1,
            sector_predictor=lambda _r, _d: [TessSectorVisibility(sector=22, camera=1, ccd=1, col_pix=10.0, row_pix=10.0)],
            lc_fetcher=lambda tic, secs: [lc1],
            offline=True,
            skip_db_targets=True,
        )
        self.assertEqual(rep_skip.n_lightcurves_scanned, 0)

        # Verify 5 stars on the same CCD sharing a coincident dip at t0=1964.0 triggers CCD-coincidence FAIL
        # and increments n_ccd_coincident_filtered >= 5.
        ccd_cands = []
        ccd_lcs = {}
        for i in range(5):
            tic_i = 9200 + i
            rng_i = np.random.default_rng(300 + i)
            fi = inject_trapezoid_transit(t, 1.0 + rng_i.normal(0.0, 2e-4, size=t.size), 1964.0, 12.0, 4500.0)
            ccd_lcs[tic_i] = TessLightCurveData(
                tic_id=tic_i, sector=22, author="SPOC", cadence_sec=1800.0,
                time_btjd=t.tolist(), flux=fi.tolist(), flux_err=[2e-4] * t.size, quality=[0] * t.size,
            )
            ccd_cands.append(
                ap.AccelerationCandidate(
                    source_id=92000 + i, tic_id=tic_i, ra_deg=290.0 + 0.05 * i, dec_deg=50.0,
                    accel_significance=12.0, ruwe=1.2,
                )
            )
        rep_ccd = run_pilot_c_sweep(
            output_dir=tmpdir / "c_ccd",
            cfg=cfg,
            candidates=ccd_cands,
            max_targets=5,
            sector_predictor=lambda _r, _d: [TessSectorVisibility(sector=22, camera=1, ccd=1, col_pix=10.0, row_pix=10.0)],
            lc_fetcher=lambda tic, secs: [ccd_lcs[tic]],
            offline=True,
        )
        self.assertGreaterEqual(rep_ccd.n_ccd_coincident_filtered, 5)


if __name__ == "__main__":
    absltest.main()
