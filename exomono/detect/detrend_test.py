"""Unit tests for exomono.detect.detrend (depth preservation & rotator detrending)."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from exomono import config
from exomono.detect import detrend
from exomono.detect import matched_filter


class DetrendTest(parameterized.TestCase):

    @parameterized.named_parameters(
        ("short_4h_1500ppm", 4.0, 1500.0, 0.92),
        ("medium_12h_4500ppm", 12.0, 4500.0, 0.92),
        ("toi2180_24h_4500ppm", 24.0, 4500.0, 0.92),
        ("long_30h_15000ppm", 30.0, 15000.0, 0.92),
    )
    def test_biweight_detrender_preserves_long_transit_depth(
        self, duration_hours, depth_ppm, min_preservation_frac
    ):
        """Verify two-pass iterative biweight (W = 3 * T14_max = 4.5 d) preserves depth."""
        rng = np.random.default_rng(42)
        # 27-day TESS sector at 30-min cadence with 1-day mid-sector downlink gap.
        t1 = np.arange(1816.0, 1829.0, 30.0 / 1440.0)
        t2 = np.arange(1830.0, 1843.0, 30.0 / 1440.0)
        t = np.concatenate([t1, t2])

        # Realistic smooth stellar/instrumental drift (~2000 ppm over 27 d) + 150 ppm white noise.
        drift = 1.0 + 0.002 * np.sin(2.0 * np.pi * (t - t[0]) / 22.0)
        noise = rng.normal(0.0, 150e-6, size=t.size)
        raw_flux = drift + noise

        t0 = 1836.5
        injected = matched_filter.inject_trapezoid_transit(
            t, raw_flux, t0_btjd=t0, duration_hours=duration_hours, depth_ppm=depth_ppm
        )
        res = detrend.detrend_lightcurve(t, injected, cfg=config.DetrendConfig())

        # Measure recovered depth at the flat bottom (|t - t0| < 0.25 * duration).
        flat_mask = np.abs(res.time_btjd - t0) < (0.25 * duration_hours / 24.0)
        recovered_depth_ppm = (1.0 - float(np.median(res.detrended_flux[flat_mask]))) * 1e6
        preservation = recovered_depth_ppm / depth_ppm
        self.assertGreaterEqual(preservation, min_preservation_frac)
        self.assertLessEqual(preservation, 1.08)

    def test_fast_rotator_harmonic_detrender_removes_spots_and_keeps_transit(self):
        rng = np.random.default_rng(7)
        t = np.arange(2000.0, 2027.0, 30.0 / 1440.0)
        p_rot = 3.5
        spots = (
            1.0
            + 0.015 * np.sin(2.0 * np.pi * (t - t[0]) / p_rot)
            + 0.005 * np.cos(4.0 * np.pi * (t - t[0]) / p_rot)
        )
        flux = spots + rng.normal(0.0, 200e-6, size=t.size)
        t0 = 2013.4
        injected = matched_filter.inject_trapezoid_transit(
            t, flux, t0_btjd=t0, duration_hours=8.0, depth_ppm=5000.0
        )

        res = detrend.detrend_fast_rotator(t, injected, rotation_period_days=None)
        # Spot RMS (15,000 ppm) should be knocked down near white-noise floor (~200 ppm).
        self.assertLess(res.rms_mad_ppm, 400.0)
        flat_mask = np.abs(res.time_btjd - t0) < (2.0 / 24.0)
        recovered_ppm = (1.0 - float(np.median(res.detrended_flux[flat_mask]))) * 1e6
        self.assertGreater(recovered_ppm, 4500.0)


if __name__ == "__main__":
    absltest.main()
