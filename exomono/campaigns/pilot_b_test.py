"""Offline unit tests for `exomono.campaigns.pilot_b`."""

from __future__ import annotations

from pathlib import Path

from absl.testing import absltest
import httpx
import numpy as np
from PIL import Image

from exomono import config
from exomono.campaigns.pilot_b import (
    MODE_B_SELECTION_BIAS_NOTE,
    ModeBTarget,
    pilot_b_extended_configs,
    run_engineering_pilot,
    run_scaled_ffi_sweep,
    select_mode_b_targets,
)
from exomono.data.tess import TessLightCurveData, TessSectorVisibility
from exomono.detect.matched_filter import inject_trapezoid_transit


class PilotBTest(absltest.TestCase):
    def test_target_selection_tic82_tsv_and_filters(self):
        self.assertIn("logg >= 3.5", MODE_B_SELECTION_BIAS_NOTE)
        tsv_body = "\n".join([
            "# TIC v8.2 mock",
            "TIC\tRAJ2000\tDEJ2000\tTmag\tlogg\tRad\tMass\trho\tTeff\tPlx\tGAIA\tS/G\tDisp",
            "---\t---\t---\t---\t---\t---\t---\t---\t---\t---\t---\t---\t---",
            "1001\t270.0\t66.5\t9.8\t4.4\t1.05\t1.02\t0.88\t5800\t12.5\t1633000001\tSTAR\t",
            "1002\t270.1\t66.5\t9.2\t2.7\t5.0\t1.2\t0.01\t4600\t4.1\t1633000002\tSTAR\t",
            "1003\t270.2\t66.5\t10.1\t4.5\t0.9\t0.95\t1.3\t5500\t8.0\t1633000003\tSTAR\t",
            "1004\t270.3\t66.5\t12.2\t4.5\t0.8\t0.85\t1.6\t5100\t5.0\t1633000004\tSTAR\t",
        ])

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=tsv_body)

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            targets, warns = select_mode_b_targets(
                max_targets=10,
                known_toi_tics={1003},
                sector_predictor=lambda ra, dec: [
                    TessSectorVisibility(sector=s, camera=2, ccd=3, col_pix=10.0, row_pix=10.0)
                    for s in (14, 15, 16)
                ],
                http_client=hcli,
            )
        self.assertEqual(warns, [])
        self.assertEqual([t.tic_id for t in targets], [1001])
        self.assertAlmostEqual(targets[0].radius_rsun, 1.05)
        self.assertAlmostEqual(targets[0].mass_msun, 1.02)
        self.assertEqual(targets[0].gaia_source_id, 1633000001)

    def test_engineering_pilot_gap_guard_and_real_camera_ccd_coincidence(self):
        tmpdir = Path(self.create_tempdir().full_path)
        det_cfg, mf_cfg = pilot_b_extended_configs()
        self.assertEqual(det_cfg.max_duration_hours, 48.0)
        self.assertAlmostEqual(det_cfg.window_length_days, 6.0)
        self.assertEqual(mf_cfg.durations_hours[-1], 48.0)
        ratios = [
            mf_cfg.durations_hours[i + 1] / mf_cfg.durations_hours[i]
            for i in range(len(mf_cfg.durations_hours) - 1)
        ]
        self.assertLessEqual(max(ratios), 1.25)

        # Synthetic TESS sector WITH a 2.5-day mid-sector downlink gap [1912.25, 1914.75]
        rng = np.random.default_rng(77)
        t_full = np.linspace(1900.0, 1927.0, 1296)
        no_gap = (t_full < 1912.25) | (t_full > 1914.75)
        t_gappy = t_full[no_gap]
        lcs = [
            (t_gappy, 1.0 + rng.normal(0.0, 2e-4, size=t_gappy.size)),
            (t_gappy, 1.0 + rng.normal(0.0, 2e-4, size=t_gappy.size)),
        ]
        eng = run_engineering_pilot(
            lightcurves=lcs,
            output_dir=tmpdir / "eng",
            durations_grid_hours=(4.0, 24.0, 48.0),
            depths_grid_ppm=(1500.0, 8000.0),
            n_trials_per_cell=3,
            seed=77,
        )
        self.assertLess(eng.empirical_far_inverted_per_star, 0.5)
        self.assertIsNotNone(eng.completeness_png_path)
        with Image.open(eng.completeness_png_path) as im:  # type: ignore[arg-type]
            self.assertGreater(im.size[0], 600)
        cell_48 = next(
            c for c in eng.completeness_grid if c.duration_hours == 48.0 and c.depth_ppm == 8000.0
        )
        self.assertEqual(cell_48.completeness, 1.0)

        # 1) Same (camera=2, ccd=3) across 5 stars -> all 5 flagged CCD-coincident
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")
        targets = [
            ModeBTarget(tic_id=200 + i, ra_deg=90.0, dec_deg=-66.5, tmag=10.0, logg=4.4, sectors=[1])
            for i in range(5)
        ]

        def _fake_fetcher(tgt: ModeBTarget):
            f_inj = inject_trapezoid_transit(
                t_full,
                1.0 + rng.normal(0.0, 2e-4, size=t_full.size),
                t0_btjd=1910.0,
                duration_hours=12.0,
                depth_ppm=4000.0,
            )
            return [
                TessLightCurveData(
                    tic_id=tgt.tic_id,
                    sector=1,
                    author="QLP",
                    cadence_sec=1800.0,
                    time_btjd=t_full.tolist(),
                    flux=f_inj.tolist(),
                    flux_err=[2e-4] * len(t_full),
                    quality=[0] * len(t_full),
                )
            ]

        sweep_same = run_scaled_ffi_sweep(
            targets=targets,
            output_dir=tmpdir / "sweep_same",
            cfg=cfg,
            lc_fetcher=_fake_fetcher,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=1, camera=2, ccd=3, col_pix=100.0, row_pix=100.0)
            ],
            offline=True,
        )
        self.assertGreaterEqual(sweep_same.n_raw_dip_events, 5)
        self.assertGreaterEqual(sweep_same.n_ccd_coincident_filtered, 5)
        self.assertTrue(all(c.camera == 2 and c.ccd == 3 for c in sweep_same.candidates))
        self.assertEqual(sweep_same.n_survivors, 0)

        # 2) Stars on DIFFERENT (camera, ccd) in same Sector 1 -> zero false CCD coincidences
        diff_targets = [
            ModeBTarget(tic_id=300 + i, ra_deg=90.0 + i * 20.0, dec_deg=-66.5, tmag=10.0, logg=4.4, sectors=[1])
            for i in range(4)
        ]
        sweep_diff = run_scaled_ffi_sweep(
            targets=diff_targets,
            output_dir=tmpdir / "sweep_diff",
            cfg=cfg,
            lc_fetcher=_fake_fetcher,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(
                    sector=1,
                    camera=1 + int(round((ra - 90.0) / 20.0)) // 2,
                    ccd=1 + (int(round((ra - 90.0) / 20.0)) % 4),
                    col_pix=100.0,
                    row_pix=100.0,
                )
            ],
            offline=True,
        )
        self.assertEqual(sweep_diff.n_ccd_coincident_filtered, 0)


if __name__ == "__main__":
    absltest.main()
