"""Unit tests for exomono.vet.deep_validate."""

from __future__ import annotations

import math
from absl.testing import absltest
import numpy as np

from exomono.vet import deep_validate as dv


class DeepValidateTest(absltest.TestCase):
    def test_mcmc_recovers_injected_diluted_transit(self):
        rng = np.random.default_rng(7)
        period = 2.756
        t0_true = 3500.50
        k_true = 0.11  # Rp ~ 1.44 R_J for R* = 1.35 R_sun
        b_true = 0.30
        a_rs_true = 7.5
        contratio = 1.0  # 50% dilution!

        t = np.arange(3499.0, 3525.0, 200.0 / 86400.0)
        f_clean = dv.periodic_transit_model_flux(
            t, t0_btjd=t0_true, period_days=period, k=k_true, b=b_true,
            a_over_rs=a_rs_true, u1=0.35, u2=0.25, contratio=contratio,
        )
        noise = rng.normal(0.0, 8e-4, size=t.size)
        f_obs = f_clean + noise
        f_err = np.full_like(t, 8e-4)

        res, flat = dv.fit_periodic_transit_mcmc(
            time_btjd=t,
            flux=f_obs,
            flux_err=f_err,
            period_days=period,
            t0_init_btjd=t0_true + 0.002,
            duration_hours_init=3.2,
            r_star_rsun=1.35,
            m_star_msun=1.25,
            contratio=contratio,
            n_walkers=16,
            n_steps=220,
            burn_in=80,
            seed=11,
        )
        self.assertGreater(flat.shape[0], 500)
        self.assertAlmostEqual(res.t0_p50_btjd, t0_true, delta=0.005)
        # Dilution-corrected k should recover ~0.11 (NOT the diluted ~0.078!)
        self.assertAlmostEqual(res.k_p50, k_true, delta=0.015)
        self.assertLess(res.b_p50, 0.70)

    def test_joint_ephemeris_refinement(self):
        # 10-year baseline (~1320 cycles at P=2.756 d)
        p_true = 2.756041
        gaia_tref = 2700.0
        gaia_btjd = gaia_tref - dv.GAIA_TO_BTJD_OFFSET
        tess_t0 = gaia_btjd + 1000 * p_true
        p_joint, p_err, n_cyc = dv.compute_joint_ephemeris(
            gaia_tref_tcb=gaia_tref,
            tess_t0_btjd=tess_t0,
            tess_t0_err_days=0.002,
            gaia_period_days=2.7560,
            gaia_tref_err_days=0.01,
        )
        self.assertEqual(n_cyc, 1000)
        self.assertAlmostEqual(p_joint, p_true, places=6)
        self.assertLess(p_err, 2e-5)

    def test_gaia_epoch_photometry_phase_fold(self):
        rng = np.random.default_rng(42)
        p = 3.0
        t0_btjd = 1000.0
        t_btjd = np.sort(
            np.concatenate([
                rng.uniform(900.0, 2900.0, size=114),
                t0_btjd + np.arange(1, 7) * p + rng.uniform(-0.02, 0.02, size=6),
            ])
        )
        phase = (t_btjd - t0_btjd) / p
        phase = phase - np.round(phase)
        mag = 12.5 + rng.normal(0.0, 0.002, size=t_btjd.size)
        # Inject 10 mmag (~9,168 ppm) transit
        in_tr = np.abs(phase) < 0.02
        mag[in_tr] += 0.010
        n_tot, n_in, dep_ppm, err_ppm, snr = dv.phase_fold_gaia_epoch_photometry(
            g_time_tcb=t_btjd + dv.GAIA_TO_BTJD_OFFSET,
            g_flux_or_mag=mag,
            period_days=p,
            t0_btjd=t0_btjd,
            duration_hours=3.5,
            is_mag=True,
        )
        self.assertEqual(n_tot, 120)
        self.assertGreaterEqual(n_in, 2)
        self.assertIsNotNone(dep_ppm)
        self.assertGreater(dep_ppm, 6000.0)
        self.assertGreater(snr, 3.0)

    def test_disclosure_verdict_gates(self):
        mcmc_clean = dv.McmcTransitFitResult(
            sampler_backend="test", n_walkers=16, n_steps=200, burn_in=50,
            acceptance_fraction=0.35, period_days=3.0, t0_p50_btjd=3500.0,
            t0_err_days=0.001, k_p50=0.09, k_err_minus=0.005, k_err_plus=0.005,
            rp_rjup_p16=1.05, rp_rjup_p50=1.10, rp_rjup_p84=1.15,
            b_p16=0.2, b_p50=0.3, b_p84=0.4, a_over_rs_p50=8.0, a_over_rs_err=0.5,
            rho_star_fit_cgs=0.8, rho_star_obs_cgs=0.8, rho_ratio_fit_to_obs=1.0,
            u1_p50=0.35, u2_p50=0.25, jitter_ppm_p50=200.0, t14_hours_p50=3.1,
            reduced_chi2=1.05, contratio_used=0.05,
        )
        gaia_clean = dv.GaiaEpochValidationResult(source_id=123, ruwe=1.01)
        v1, _ = dv.evaluate_disclosure_verdict(mcmc_clean, gaia_clean, 0.005, 0.0001, 0.5, 0.5, 2.0)
        self.assertEqual(v1, "PASS_FOR_RNAAS")

        # Crowded or high FPP -> CTOI_ONLY_NEEDS_FOLLOWUP
        v2, _ = dv.evaluate_disclosure_verdict(mcmc_clean, gaia_clean, 0.08, 0.0005, 0.5, 0.5, 2.0)
        self.assertEqual(v2, "CTOI_ONLY_NEEDS_FOLLOWUP")

        # NSS binary -> REJECT_FALSE_POSITIVE
        gaia_sb1 = dv.GaiaEpochValidationResult(source_id=123, has_nss_two_body_orbit=True)
        v3, _ = dv.evaluate_disclosure_verdict(mcmc_clean, gaia_sb1, 0.005, 0.0001, 0.5, 0.5, 2.0)
        self.assertEqual(v3, "REJECT_FALSE_POSITIVE")


if __name__ == "__main__":
    absltest.main()
