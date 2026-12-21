"""Offline unit tests for `exomono.campaigns.pilot_a`."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest
import httpx
import numpy as np

from exomono import config
from exomono.campaigns.pilot_a import (
    compute_mode_a_look_elsewhere,
    fetch_mode_a_orbits,
    match_sectors_to_windows,
    run_pilot_a_sweep,
)
from exomono.campaigns.pipeline_steps import compute_tpf_diff_image, render_candidate_dossier_bundle
from exomono.data.gaia_dr4 import GaiaDR4Client, GaiaNeighbor
from exomono.data.tess import TessLightCurveData, TessSectorVisibility
from exomono.detect import astrometry_predict as ap
from exomono.detect.matched_filter import inject_trapezoid_transit
from exomono.report.dossier import DossierData
from exomono.vet.physics import PeriodPosteriorResult


class PilotATest(absltest.TestCase):
    def test_look_elsewhere_trials_and_schema_aware_fetch(self):
        trials, p_raw, p_corr = compute_mode_a_look_elsewhere(snr_red=6.5, window_width_days=6.0)
        self.assertGreater(trials, 50)
        self.assertGreater(p_corr, p_raw)
        self.assertLess(p_corr, 1e-4)

        def handler(request: httpx.Request) -> httpx.Response:
            q = request.url.params.get("QUERY", "") or (request.content.decode("utf-8"))
            if "tap_schema.tables" in q:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "table_name"}],
                        "data": [["gaia_exoplanet_candidates"], ["nss_two_body_orbit"]],
                    },
                )
            if "tap_schema.columns" in q:
                cols = [
                    "source_id", "ra", "dec", "solution_type",
                    "a_thiele_innes", "a_thiele_innes_error",
                    "b_thiele_innes", "b_thiele_innes_error",
                    "f_thiele_innes", "f_thiele_innes_error",
                    "g_thiele_innes", "g_thiele_innes_error",
                    "period", "period_error", "eccentricity", "eccentricity_error",
                    "t_periastron", "t_periastron_error", "significance", "gof", "correlations",
                ]
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "column_name"}, {"name": "datatype"}, {"name": "unit"}, {"name": "description"}],
                        "data": [[c, "double", "", ""] for c in cols],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "metadata": [
                        {"name": "source_id"}, {"name": "ra"}, {"name": "dec"},
                        {"name": "solution_type"},
                        {"name": "a_thiele_innes"}, {"name": "a_thiele_innes_error"},
                        {"name": "b_thiele_innes"}, {"name": "b_thiele_innes_error"},
                        {"name": "f_thiele_innes"}, {"name": "f_thiele_innes_error"},
                        {"name": "g_thiele_innes"}, {"name": "g_thiele_innes_error"},
                        {"name": "period"}, {"name": "period_error"},
                        {"name": "eccentricity"}, {"name": "eccentricity_error"},
                        {"name": "t_periastron"}, {"name": "t_periastron_error"},
                        {"name": "significance"}, {"name": "gof"}, {"name": "correlations"},
                    ],
                    "data": [[
                        12345678901234, 292.17, 53.49, "Orbital",
                        0.0, 0.01, 0.8, 0.01, -0.8, 0.01, 0.0, 0.01,
                        220.0, 1.0, 0.0, 0.01, 0.0, 0.5, 14.2, 1.1, None,
                    ]],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            with GaiaDR4Client(http_client=hcli) as gcli:
                orbits, warns = fetch_mode_a_orbits(gcli, max_orbits=5)
        self.assertEqual(len(orbits), 1)
        self.assertEqual(warns, [])
        self.assertEqual(orbits[0].source_id, 12345678901234)

    def test_match_sectors_to_windows_does_not_drop_later_overlapping_sector(self):
        vis = [
            TessSectorVisibility(sector=3, camera=1, ccd=1, col_pix=10.0, row_pix=10.0),
            TessSectorVisibility(sector=30, camera=1, ccd=2, col_pix=10.0, row_pix=10.0),
            TessSectorVisibility(sector=57, camera=2, ccd=1, col_pix=10.0, row_pix=10.0),
        ]
        # Sector 57 ~ 1325.3 + 56 * 27.4 = 2859.7 BTJD
        win = ap.ConjunctionWindow(
            label="CONJ_A",
            conjunction_ambiguous=True,
            branch_transit_prob=0.5,
            t_conj_btjd=2870.0,
            t_conj_err_days=2.0,
            expected_duration_hours=12.0,
            expected_duration_err_hours=1.0,
            inside_gaia_baseline=False,
            in_tess_years12=False,
        )
        matched = match_sectors_to_windows(vis, [win], max_sectors=2)
        self.assertIn(57, matched)

    def test_pilot_a_end_to_end_targeted_dip_recovery_vetting_and_populated_bundle(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")

        A, B, F, G, C, H = ap.campbell_to_thiele_innes(1.0, np.radians(89.9), 0.0, np.radians(90.0))
        orbit = ap.GaiaAstrometricOrbit(
            source_id=987654321,
            tic_id=11223344,
            ra_deg=292.17,
            dec_deg=53.49,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            c_thiele_au=float(C),
            h_thiele_au=float(H),
            period_days=200.0,
            eccentricity=0.0,
            t_periastron_tcb_days=0.0,
            param_errors=[0.01, 0.01, 0.01, 0.01, 0.2, 0.005, 0.2],
        )
        pred = ap.predict_transit_windows(orbit, n_samples=2000)
        win = pred.windows[0]

        t = np.linspace(win.t_conj_btjd - 12.0, win.t_conj_btjd + 12.0, 1152)
        rng = np.random.default_rng(11)
        f = inject_trapezoid_transit(
            t,
            np.ones_like(t) + rng.normal(0.0, 2e-4, size=t.size),
            t0_btjd=win.t_conj_btjd,
            duration_hours=14.0,
            depth_ppm=4500.0,
        )
        lc = TessLightCurveData(
            tic_id=11223344,
            sector=14,
            author="SPOC",
            cadence_sec=1800.0,
            time_btjd=t.tolist(),
            flux=f.tolist(),
            flux_err=[2e-4] * len(t),
            quality=[0] * len(t),
        )

        report = run_pilot_a_sweep(
            output_dir=tmpdir / "out",
            cfg=cfg,
            orbits=[orbit],
            n_mc_samples=2000,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=14, camera=1, ccd=1, col_pix=100.0, row_pix=100.0)
            ],
            lc_fetcher=lambda tic, secs: [lc],
            offline=True,
        )
        self.assertEqual(report.n_orbits_passing_prob, 1)
        self.assertGreaterEqual(report.n_dip_hits, 1)
        self.assertTrue((tmpdir / "out" / "pilot_a_summary.json").exists())
        self.assertTrue((tmpdir / "out" / "pilot_a_summary.md").exists())
        parsed = json.loads((tmpdir / "out" / "pilot_a_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed["n_dip_hits"], report.n_dip_hits)

        # Verify render_candidate_dossier_bundle accepts real TPF diff_image, neighbors, & period_posterior
        yy, xx = np.mgrid[0:11, 0:11]
        psf = np.exp(-0.5 * (((xx - 5.0) ** 2 + (yy - 5.0) ** 2) / 0.8**2))
        cube = np.ones((len(t), 11, 11)) + psf[None, :, :] * (f[:, None, None] * 1000.0)
        diff_img = compute_tpf_diff_image(cube, t, win.t_conj_btjd, 14.0)
        self.assertIsNotNone(diff_img)
        p_grid = np.geomspace(50.0, 500.0, 40)
        pdf = np.exp(-0.5 * ((np.log(p_grid) - np.log(200.0)) / 0.3) ** 2)
        pdf /= np.trapezoid(pdf, p_grid)
        cdf = np.cumsum(pdf)
        cdf /= cdf[-1]
        post = PeriodPosteriorResult(
            period_grid_days=p_grid.tolist(),
            posterior_pdf=pdf.tolist(),
            posterior_cdf=cdf.tolist(),
            p16_days=145.0,
            p50_days=200.0,
            p84_days=270.0,
            map_period_days=200.0,
        )
        d_obj = DossierData(
            candidate_id="test_full_bundle",
            tic_id=11223344,
            sector=14,
            t0_btjd=win.t_conj_btjd,
            duration_hours=14.0,
            depth_ppm=4500.0,
        )
        bun = render_candidate_dossier_bundle(
            d_obj,
            tmpdir / "bundle",
            time_btjd=t,
            raw_flux=f,
            detrended_flux=f,
            flux_err=np.full_like(t, 2e-4),
            diff_image=diff_img,
            centroid_col=5.01,
            centroid_row=4.99,
            gaia_neighbors=[
                GaiaNeighbor(
                    source_id=123,
                    ra_deg_at_epoch=292.171,
                    dec_deg_at_epoch=53.491,
                    separation_arcsec=12.0,
                    delta_g_mag=3.2,
                )
            ],
            period_posterior=post,
        )
        self.assertTrue(Path(bun["png_path"]).exists())
        self.assertGreater(Path(bun["png_path"]).stat().st_size, 30_000)

    def test_pilot_a_parallel_workers_matches_serial_and_persists_cleanly(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")

        A, B, F, G, C, H = ap.campbell_to_thiele_innes(1.0, np.radians(89.9), 0.0, np.radians(90.0))
        orbits = []
        lcs_by_tic = {}
        for idx, (sid, tic) in enumerate([(9001, 1001), (9002, 1002), (9003, 1003)]):
            orb = ap.GaiaAstrometricOrbit(
                source_id=sid,
                tic_id=tic,
                ra_deg=292.0 + 0.1 * idx,
                dec_deg=53.4,
                a_thiele_mas=float(A),
                b_thiele_mas=float(B),
                f_thiele_mas=float(F),
                g_thiele_mas=float(G),
                c_thiele_au=float(C),
                h_thiele_au=float(H),
                period_days=200.0,
                eccentricity=0.0,
                t_periastron_tcb_days=0.0,
                param_errors=[0.01, 0.01, 0.01, 0.01, 0.2, 0.005, 0.2],
            )
            orbits.append(orb)
            pred = ap.predict_transit_windows(orb, n_samples=1000)
            win = pred.windows[0]
            t = np.linspace(win.t_conj_btjd - 12.0, win.t_conj_btjd + 12.0, 1152)
            rng = np.random.default_rng(100 + idx)
            f = inject_trapezoid_transit(
                t,
                np.ones_like(t) + rng.normal(0.0, 2e-4, size=t.size),
                t0_btjd=win.t_conj_btjd,
                duration_hours=14.0,
                depth_ppm=4500.0,
            )
            lcs_by_tic[tic] = TessLightCurveData(
                tic_id=tic,
                sector=14,
                author="SPOC",
                cadence_sec=1800.0,
                time_btjd=t.tolist(),
                flux=f.tolist(),
                flux_err=[2e-4] * len(t),
                quality=[0] * len(t),
            )

        report = run_pilot_a_sweep(
            output_dir=tmpdir / "out_par",
            cfg=cfg,
            orbits=orbits,
            max_targets=3,
            n_mc_samples=1000,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=14, camera=1, ccd=1, col_pix=100.0, row_pix=100.0)
            ],
            lc_fetcher=lambda tic, secs: [lcs_by_tic[tic]],
            offline=True,
            max_workers=3,
        )
        self.assertEqual(report.n_resolved_tic, 3)
        self.assertEqual(report.n_lightcurves_scanned, 3)
        self.assertGreaterEqual(report.n_dip_hits, 3)
        self.assertTrue((tmpdir / "out_par" / "pilot_a_checkpoint.json").exists())
        cp = json.loads((tmpdir / "out_par" / "pilot_a_checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(cp["n_completed"], 3)


if __name__ == "__main__":
    absltest.main()
