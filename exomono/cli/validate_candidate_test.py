"""Unit tests for exomono.cli.validate_candidate helpers."""

from __future__ import annotations

from absl.testing import absltest
import numpy as np

from exomono.cli import validate_candidate as vc
from exomono.vet import deep_validate as dv


class ValidateCandidateTest(absltest.TestCase):
    def test_effective_contratio_for_pipeline_prevents_double_correction(self):
        # SPOC, TESS-SPOC (PDCSAP_FLUX), and TGLC (PSF) are already crowding-corrected -> 0.0
        self.assertEqual(vc.effective_contratio_for_pipeline("SPOC", tic_contratio=1.16), 0.0)
        self.assertEqual(vc.effective_contratio_for_pipeline("TESS-SPOC", tic_contratio=1.16), 0.0)
        self.assertEqual(vc.effective_contratio_for_pipeline("TGLC", tic_contratio=1.16), 0.0)

        # QLP (KSPSAP_FLUX) is aperture photometry -> uses TIC contratio
        self.assertAlmostEqual(vc.effective_contratio_for_pipeline("QLP", tic_contratio=1.16), 1.16)

        # Explicit SAP_FLUX uses CROWDSAP when available
        self.assertAlmostEqual(
            vc.effective_contratio_for_pipeline("SPOC", tic_contratio=1.16, crowdsap=0.8, flux_column="SAP_FLUX"),
            0.25,
            places=6,
        )

    def test_detrend_tess_sector_masked_preserves_deep_transit_and_splits_gaps(self):
        rng = np.random.default_rng(42)
        period = 3.0
        t0 = 3501.5
        dur_d = 1.5 / 24.0
        # Two orbits separated by a 1.5-day downlink gap, intentionally unsorted
        t1 = np.arange(3500.0, 3512.0, 200.0 / 86400.0)
        t2 = np.arange(3513.5, 3526.0, 200.0 / 86400.0)
        t = np.concatenate([t2, t1])
        # Smooth stellar variability + deep 40% eclipse (which old f > 0.7 cut would have dropped!)
        trend = 1.0 + 0.002 * np.sin(2.0 * np.pi * (t - 3500.0) / 8.0)
        f_tr = dv.periodic_transit_model_flux(
            t, t0_btjd=t0, period_days=period, k=0.63, b=0.0, a_over_rs=12.0, u1=0.0, u2=0.0
        )
        f = trend * f_tr + rng.normal(0.0, 5e-4, size=t.size)
        q = np.zeros(t.size, dtype=np.int64)

        td, fd = vc.detrend_tess_sector_masked(t, f, q, period_days=period, t0_btjd_hint=t0, duration_days=dur_d)
        # Must be sorted and preserve the deep ~40% transit without clipping or absorbing it
        self.assertTrue(np.all(np.diff(td) >= 0))
        depth_ppm, sec_snr, oe_sig = vc.compute_post_mcmc_eb_diagnostics(td, fd, t0, period, dur_d)
        self.assertGreater(depth_ppm, 350000.0)
        self.assertLess(abs(sec_snr), 3.0)
        self.assertLess(oe_sig, 3.0)

    def test_post_mcmc_eb_diagnostics_detects_secondary_and_odd_even(self):
        rng = np.random.default_rng(99)
        period = 2.5
        t0 = 3500.5
        dur_d = 2.5 / 24.0
        t = np.arange(3499.0, 3525.0, 200.0 / 86400.0)
        ph = ((t - t0) / period + 0.5) % 1.0 - 0.5
        ep = np.round((t - t0) / period).astype(int)
        f = 1.0 + rng.normal(0.0, 5e-4, size=t.size)
        # Odd transits 1.0%, even transits 0.5%, secondary eclipse 0.3%
        in_p = np.abs(ph) <= 0.4 * (dur_d / period)
        in_s = np.abs(((ph - 0.5 + 0.5) % 1.0) - 0.5) <= 0.4 * (dur_d / period)
        f[in_p & ((ep % 2) != 0)] -= 0.010
        f[in_p & ((ep % 2) == 0)] -= 0.005
        f[in_s] -= 0.003

        depth_ppm, sec_snr, oe_sig = vc.compute_post_mcmc_eb_diagnostics(t, f, t0, period, dur_d)
        self.assertGreater(depth_ppm, 5000.0)
        self.assertGreater(sec_snr, 10.0)
        self.assertGreater(oe_sig, 10.0)


if __name__ == "__main__":
    absltest.main()
