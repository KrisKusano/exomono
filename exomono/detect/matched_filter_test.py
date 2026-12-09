"""Unit tests for exomono.detect.matched_filter (injection-recovery & FAR calibration)."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from exomono import config
from exomono.detect import detrend
from exomono.detect import matched_filter


class MatchedFilterTest(parameterized.TestCase):

    @parameterized.named_parameters(
        ("neptune_6h_1200ppm", 6.0, 1200.0),
        ("toi2180_24h_4500ppm", 24.0, 4500.0),
        ("cold_giant_18h_8000ppm", 18.0, 8000.0),
    )
    def test_identical_pipeline_injection_recovery(self, duration_hours, depth_ppm):
        """Inject transit -> run identical iterative detrend -> recover T0 & duration."""
        rng = np.random.default_rng(101)
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        drift = 1.0 + 0.0015 * np.sin(2.0 * np.pi * (t - t[0]) / 19.0)
        flux = drift + rng.normal(0.0, 200e-6, size=t.size)
        t0_true = 1830.7652

        injected = matched_filter.inject_trapezoid_transit(
            t, flux, t0_btjd=t0_true, duration_hours=duration_hours, depth_ppm=depth_ppm
        )
        det = detrend.detrend_lightcurve(t, injected, cfg=config.DetrendConfig())
        hits = matched_filter.scan_single_transits(
            det.time_btjd,
            det.detrended_flux,
            cfg=config.MatchedFilterConfig(),
            tic_id=298663873,
            sector=19,
        )

        self.assertNotEmpty(hits)
        top = hits[0]
        self.assertLess(abs(top.t0_btjd - t0_true), 0.10 * duration_hours / 24.0 + 0.05)
        self.assertLess(abs(top.duration_hours - duration_hours) / duration_hours, 0.25)
        self.assertGreater(top.snr_red, 7.0)
        self.assertGreater(top.symmetry_score, 0.6)

    def test_step_discontinuity_rejected_by_symmetry_and_local_baseline(self):
        """A sudden momentum-dump step-down should not trigger a symmetric transit."""
        rng = np.random.default_rng(202)
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        flux = 1.0 + rng.normal(0.0, 150e-6, size=t.size)
        # Step down at t = 1828.0 that stays low.
        flux[t >= 1828.0] -= 0.003
        hits = matched_filter.scan_single_transits(
            t, flux, cfg=config.MatchedFilterConfig(), min_snr=7.0
        )
        self.assertEmpty(hits)

    def test_inverted_flux_empirical_far_calibration(self):
        rng = np.random.default_rng(303)
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        # Create 5 noisy light curves (no transits) and calibrate threshold.
        lcs = [(t, 1.0 + rng.normal(0.0, 200e-6, size=t.size)) for _ in range(5)]
        fast_cfg = config.MatchedFilterConfig(
            durations_hours=[4.0, 8.0, 16.0],
            ingress_fractions=[0.15],
        )
        thresh = matched_filter.calibrate_empirical_threshold(
            lcs, cfg=fast_cfg, target_far_per_star=0.2, min_floor_snr=5.0
        )
        self.assertGreaterEqual(thresh, 5.0)
        self.assertLess(thresh, 15.0)

    def test_narrow_targeted_search_window_uses_out_of_window_baseline(self):
        """Regression test: a narrow Mode A window must not self-contaminate beta_red."""
        rng = np.random.default_rng(404)
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        flux = 1.0 + rng.normal(0.0, 200e-6, size=t.size)
        t0_true = 1830.7652
        injected = matched_filter.inject_trapezoid_transit(
            t, flux, t0_btjd=t0_true, duration_hours=24.0, depth_ppm=4500.0
        )
        # Narrow 2.5-day window centered right on the 24-hr transit.
        hits = matched_filter.scan_single_transits(
            t,
            injected,
            cfg=config.MatchedFilterConfig(
                durations_hours=[20.6, 25.7], ingress_fractions=[0.15]
            ),
            search_window_btjd=(t0_true - 1.25, t0_true + 1.25),
        )
        self.assertNotEmpty(hits)
        self.assertAlmostEqual(hits[0].t0_btjd, t0_true, delta=0.15)
        self.assertGreater(hits[0].snr_red, 50.0)


if __name__ == "__main__":
    absltest.main()
