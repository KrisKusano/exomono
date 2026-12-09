"""Offline unit tests for `exomono.campaigns.pilot_b`."""

from __future__ import annotations

from pathlib import Path

from absl.testing import absltest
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
    def test_target_selection_filters_and_bias_documentation(self):
        self.assertIn("logg >= 3.5", MODE_B_SELECTION_BIAS_NOTE)
        rows = [
            # Valid bright dwarf with >=3 sectors
            {"ID": 1001, "ra": 90.0, "dec": -66.5, "Tmag": 9.8, "logg": 4.4, "objType": "STAR"},
            # Giant star (logg < 3.5) -> rejected
            {"ID": 1002, "ra": 90.0, "dec": -66.5, "Tmag": 9.2, "logg": 2.7, "objType": "STAR"},
            # Known TOI -> excluded
            {"ID": 1003, "ra": 90.0, "dec": -66.5, "Tmag": 10.1, "logg": 4.5, "objType": "STAR"},
            # Faint Tmag > 11 -> excluded
            {"ID": 1004, "ra": 90.0, "dec": -66.5, "Tmag": 12.2, "logg": 4.5, "objType": "STAR"},
        ]
        targets, warns = select_mode_b_targets(
            max_targets=10,
            supplied_rows=rows,
            known_toi_tics={1003},
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=s, camera=1, ccd=1, col_pix=10.0, row_pix=10.0)
                for s in (1, 2, 3, 4)
            ],
            offline=True,
        )
        self.assertEqual(warns, [])
        self.assertEqual([t.tic_id for t in targets], [1001])

    def test_engineering_pilot_4_to_48h_completeness_far_and_ffi_ccd_sweep(self):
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

        rng = np.random.default_rng(77)
        t = np.linspace(1900.0, 1927.0, 1296)
        lcs = [
            (t, 1.0 + rng.normal(0.0, 2e-4, size=t.size)),
            (t, 1.0 + rng.normal(0.0, 2e-4, size=t.size)),
        ]
        eng = run_engineering_pilot(
            lightcurves=lcs,
            output_dir=tmpdir / "eng",
            durations_grid_hours=(4.0, 24.0, 48.0),
            depths_grid_ppm=(1500.0, 8000.0),
            n_trials_per_cell=1,
            seed=77,
        )
        self.assertLess(eng.empirical_far_inverted_per_star, 0.5)
        self.assertIsNotNone(eng.completeness_png_path)
        with Image.open(eng.completeness_png_path) as im:  # type: ignore[arg-type]
            self.assertGreater(im.size[0], 600)
        # 48h @ 8000ppm should recover 100% cleanly with W=6.0d
        cell_48 = next(
            c for c in eng.completeness_grid if c.duration_hours == 48.0 and c.depth_ppm == 8000.0
        )
        self.assertEqual(cell_48.completeness, 1.0)

        # Scaled FFI sweep with CCD coincidence injection across 5 stars at same t0 (4 others -> FAIL)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")
        targets = [
            ModeBTarget(tic_id=200 + i, ra_deg=90.0, dec_deg=-66.5, tmag=10.0, logg=4.4, sectors=[1])
            for i in range(5)
        ]

        def _fake_fetcher(tgt: ModeBTarget):
            f_inj = inject_trapezoid_transit(
                t,
                1.0 + rng.normal(0.0, 2e-4, size=t.size),
                t0_btjd=1912.0,
                duration_hours=12.0,
                depth_ppm=4000.0,
            )
            return [
                TessLightCurveData(
                    tic_id=tgt.tic_id,
                    sector=1,
                    author="QLP",
                    cadence_sec=1800.0,
                    time_btjd=t.tolist(),
                    flux=f_inj.tolist(),
                    flux_err=[2e-4] * len(t),
                    quality=[0] * len(t),
                )
            ]

        sweep = run_scaled_ffi_sweep(
            targets=targets,
            output_dir=tmpdir / "sweep",
            cfg=cfg,
            lc_fetcher=_fake_fetcher,
            offline=True,
        )
        self.assertGreaterEqual(sweep.n_raw_dip_events, 5)
        self.assertGreaterEqual(sweep.n_ccd_coincident_filtered, 5)
        self.assertEqual(sweep.n_survivors, 0)


if __name__ == "__main__":
    absltest.main()
