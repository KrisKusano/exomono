"""Unit tests for exomono.vet.deep_validate."""

from __future__ import annotations

import math
from absl.testing import absltest
import numpy as np

from exomono.vet import deep_validate as dv
from exomono.vet.pixel_vet import BlendNeighborAssessment


class DeepValidateTest(absltest.TestCase):
    def test_kipping_q_to_u_physical_bounds(self):
        for q1 in (0.01, 0.25, 0.5, 0.99):
            for q2 in (0.01, 0.25, 0.5, 0.99):
                u1, u2 = dv.kipping_q_to_u(q1, q2)
                self.assertGreaterEqual(u1, 0.0)
                self.assertLessEqual(u1 + u2, 1.0 + 1e-12)
                self.assertGreaterEqual(u1 + 2.0 * u2, -1e-12)

    def test_mcmc_recovers_injected_diluted_transit_and_propagates_rstar_err(self):
        rng = np.random.default_rng(7)
        period = 2.756
        t0_true = 3500.50
        k_true = 0.11  # Rp ~ 1.44 R_J for R* = 1.35 R_sun
        b_true = 0.30
        a_rs_true = 7.5
        contratio = 1.0  # 50% dilution

        t = np.arange(3499.0, 3525.0, 200.0 / 86400.0)
        f_clean = dv.periodic_transit_model_flux(
            t, t0_btjd=t0_true, period_days=period, k=k_true, b=b_true,
            a_over_rs=a_rs_true, u1=0.35, u2=0.25, contratio=contratio, f0=1.0004,
        )
        f_obs = f_clean + rng.normal(0.0, 8e-4, size=t.size)

        # Exercise flux_err=None path (same as validate_candidate.py) + R*/M* error propagation
        res, flat = dv.fit_periodic_transit_mcmc(
            time_btjd=t,
            flux=f_obs,
            flux_err=None,
            period_days=period,
            t0_init_btjd=t0_true + 0.002,
            duration_hours_init=3.2,
            r_star_rsun=1.35,
            m_star_msun=1.25,
            r_star_err_rsun=0.10,
            m_star_err_msun=0.15,
            contratio=contratio,
            n_walkers=20,
            n_steps=260,
            burn_in=100,
            seed=11,
        )
        self.assertGreater(flat.shape[0], 500)
        self.assertAlmostEqual(res.t0_p50_btjd, t0_true, delta=0.005)
        self.assertAlmostEqual(res.k_p50, k_true, delta=0.018)
        self.assertAlmostEqual(res.f0_p50, 1.0004, delta=0.001)
        self.assertLess(res.b_p50, 0.70)
        self.assertIsNotNone(res.max_rhat)
        self.assertIsNotNone(res.min_ess)
        # Propagating 7.4% R* error must produce >= ~0.08 R_J half-width on Rp
        self.assertGreater(0.5 * (res.rp_rjup_p84 - res.rp_rjup_p16), 0.07)

    def test_joint_ephemeris_refinement_and_aliasing_flag(self):
        p_true = 2.756041
        gaia_tref = 2700.0
        gaia_btjd = dv.gaia_tcb_to_btjd(gaia_tref)
        tess_t0 = gaia_btjd + 1000 * p_true
        p_joint, p_err, n_cyc, ambig = dv.compute_joint_ephemeris(
            gaia_tref_tcb=gaia_tref,
            tess_t0_btjd=tess_t0,
            tess_t0_err_days=0.002,
            gaia_period_days=2.7560,
            gaia_tref_err_days=0.01,
            gaia_period_err_days=1e-4,
        )
        self.assertEqual(n_cyc, 1000)
        self.assertAlmostEqual(p_joint, p_true, places=6)
        self.assertLess(p_err, 2e-5)
        self.assertFalse(ambig)

        # Large Gaia period uncertainty over 1000 cycles -> cycle_ambiguous=True
        _, _, _, ambig_hi = dv.compute_joint_ephemeris(
            gaia_tref_tcb=gaia_tref,
            tess_t0_btjd=tess_t0,
            tess_t0_err_days=0.002,
            gaia_period_days=2.7560,
            gaia_period_err_days=0.001,  # 1000 * 0.001 = 1.0 d >= 0.25 * 2.756
        )
        self.assertTrue(ambig_hi)

    def test_gaia_epoch_photometry_mag_flux_and_edge_cases(self):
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
        in_tr = np.abs(phase) < 0.02

        # 1. Magnitude mode
        mag = 12.5 + rng.normal(0.0, 0.002, size=t_btjd.size)
        mag[in_tr] += 0.010
        n_tot, n_in, dep_ppm, err_ppm, snr = dv.phase_fold_gaia_epoch_photometry(
            g_time_tcb=t_btjd + dv.GAIA_TO_BTJD_APPROX_OFFSET,
            g_flux_or_mag=mag,
            period_days=p,
            t0_btjd=t0_btjd,
            duration_hours=3.5,
            is_mag=True,
        )
        self.assertEqual(n_tot, 120)
        self.assertGreaterEqual(n_in, 5)
        self.assertGreater(dep_ppm, 6000.0)
        self.assertGreater(snr, 3.0)

        # 2. Inverse-variance weighted flux mode (is_mag=False with g_flux_err)
        flux = 10000.0 * np.ones_like(t_btjd) + rng.normal(0.0, 15.0, size=t_btjd.size)
        flux[in_tr] -= 100.0  # 10,000 ppm dip
        flux_err = np.full_like(t_btjd, 15.0)
        _, n_in_f, dep_f, err_f, snr_f = dv.phase_fold_gaia_epoch_photometry(
            g_time_tcb=t_btjd + dv.GAIA_TO_BTJD_APPROX_OFFSET,
            g_flux_or_mag=flux,
            period_days=p,
            t0_btjd=t0_btjd,
            duration_hours=3.5,
            is_mag=False,
            g_flux_err=flux_err,
        )
        self.assertGreaterEqual(n_in_f, 5)
        self.assertAlmostEqual(dep_f, 10000.0, delta=2500.0)
        self.assertGreater(snr_f, 5.0)

        # 3. Edge cases: too few points & non-positive OOT flux
        _, _, d_few, _, _ = dv.phase_fold_gaia_epoch_photometry([1000.0] * 5, [12.0] * 5, p, t0_btjd, 3.5)
        self.assertIsNone(d_few)
        _, _, d_neg, _, _ = dv.phase_fold_gaia_epoch_photometry(
            t_btjd + dv.GAIA_TO_BTJD_APPROX_OFFSET, -np.ones_like(t_btjd), p, t0_btjd, 3.5, is_mag=False
        )
        self.assertIsNone(d_neg)

    def test_compute_periodic_fpp_isolated_vs_blended(self):
        fpp_iso, nfpp_iso, probs_iso = dv.compute_periodic_fpp(
            period_days=5.0,
            observed_depth_ppm=8000.0,
            duration_hours=3.5,
            impact_parameter_b=0.3,
            rho_star_cgs=1.0,
            host_radius_rsun=1.1,
            target_tmag=11.5,
            blend_assessments=[],
            contratio=0.02,
            secondary_snr=0.5,
            centroid_offset_sigma=0.5,
            rp_rjup=0.95,
        )
        self.assertGreaterEqual(fpp_iso, 0.0)
        self.assertLessEqual(fpp_iso, 1.0)
        self.assertAlmostEqual(nfpp_iso, 0.0, places=6)
        self.assertAlmostEqual(sum(probs_iso.values()), 1.0, places=5)

        blend = BlendNeighborAssessment(
            source_id=999,
            separation_arcsec=10.0,
            delta_mag=1.0,
            flux_ratio_to_target=0.4,
            aperture_psf_fraction=0.8,
            flux_fraction_in_aperture=0.25,
            max_apparent_depth_ppm=250000.0,
            required_eb_depth_frac=0.032,
            capable_of_causing_dip=True,
        )
        _, nfpp_bl, _ = dv.compute_periodic_fpp(
            period_days=5.0,
            observed_depth_ppm=8000.0,
            duration_hours=3.5,
            impact_parameter_b=0.3,
            rho_star_cgs=1.0,
            host_radius_rsun=1.1,
            target_tmag=11.5,
            blend_assessments=[blend],
            contratio=0.3,
            secondary_snr=0.5,
            centroid_offset_sigma=4.5,
            rp_rjup=0.95,
        )
        self.assertGreater(nfpp_bl, nfpp_iso)

    def test_disclosure_verdict_all_major_gates(self):
        def _make_mcmc(**kw):
            base = dict(
                sampler_backend="test", n_walkers=16, n_steps=200, burn_in=50,
                acceptance_fraction=0.35, max_rhat=1.02, min_ess=200.0,
                period_days=3.0, t0_p50_btjd=3500.0, t0_err_days=0.001, f0_p50=1.0,
                k_p50=0.03, k_err_minus=0.002, k_err_plus=0.002,
                rp_rjup_p16=0.28, rp_rjup_p50=0.30, rp_rjup_p84=0.32,
                b_p16=0.2, b_p50=0.3, b_p84=0.4, a_over_rs_p50=8.0, a_over_rs_err=0.5,
                rho_star_fit_cgs=0.8, rho_star_obs_cgs=0.8, rho_ratio_fit_to_obs=1.0,
                u1_p50=0.35, u2_p50=0.25, jitter_ppm_p50=200.0, t14_hours_p50=3.1,
                reduced_chi2=1.05, contratio_used=0.05,
            )
            base.update(kw)
            return dv.McmcTransitFitResult(**base)

        gaia_clean = dv.GaiaEpochValidationResult(source_id=123, ruwe=1.01, non_single_star=0, ipd_frac_multi_peak=0.0)

        # Small planet with formal TRICERATOPS + clean diagnostics -> PASS_FOR_RNAAS_VALIDATED
        v_pass, _ = dv.evaluate_disclosure_verdict(
            _make_mcmc(), gaia_clean, 0.005, 0.0001, 0.5, 0.5, 2.0,
            fpp_is_formal_triceratops=True,
        )
        self.assertEqual(v_pass, "PASS_FOR_RNAAS_VALIDATED")

        # Heuristic FPP alone -> CTOI_ONLY_NEEDS_FOLLOWUP (never validated)
        v_heur, r_heur = dv.evaluate_disclosure_verdict(_make_mcmc(), gaia_clean, 0.005, 0.0001, 0.5, 0.5, 2.0)
        self.assertEqual(v_heur, "CTOI_ONLY_NEEDS_FOLLOWUP")
        self.assertTrue(any("indicative" in s.lower() for s in r_heur))

        # Giant planet (>=0.4 R_J) without RV mass -> CTOI_ONLY_NEEDS_FOLLOWUP even with formal FPP
        v_giant, r_giant = dv.evaluate_disclosure_verdict(
            _make_mcmc(rp_rjup_p50=1.2), gaia_clean, 0.005, 0.0001, 0.5, 0.5, 2.0,
            fpp_is_formal_triceratops=True, has_rv_mass_constraint=False,
        )
        self.assertEqual(v_giant, "CTOI_ONLY_NEEDS_FOLLOWUP")
        self.assertTrue(any("degeneracy" in s.lower() for s in r_giant))

        # Missing DIA -> caution
        v_nodia, r_nodia = dv.evaluate_disclosure_verdict(
            _make_mcmc(), gaia_clean, 0.005, 0.0001, 0.5, 0.5, None, fpp_is_formal_triceratops=True
        )
        self.assertEqual(v_nodia, "CTOI_ONLY_NEEDS_FOLLOWUP")
        self.assertTrue(any("dia" in s.lower() for s in r_nodia))

        # Poor density / chi2 / Rhat / Gaia RVS scatter -> cautions
        v_diag, r_diag = dv.evaluate_disclosure_verdict(
            _make_mcmc(rho_ratio_fit_to_obs=5.0, reduced_chi2=3.5, max_rhat=1.3),
            dv.GaiaEpochValidationResult(
                source_id=123, ruwe=1.0, has_nss_acceleration=True, non_single_star=2,
                ipd_frac_multi_peak=25.0, radial_velocity_error_kms=12.0, rv_nb_transits=15,
            ),
            0.005, 0.0001, 0.5, 0.5, 2.0, fpp_is_formal_triceratops=True,
        )
        self.assertEqual(v_diag, "CTOI_ONLY_NEEDS_FOLLOWUP")
        self.assertGreaterEqual(len(r_diag), 6)

        # Hard fails: NSS binary, secondary eclipse, odd-even, stellar Rp > 2 R_J
        for m_bad, g_bad, sec, oe in [
            (_make_mcmc(), dv.GaiaEpochValidationResult(source_id=123, has_nss_two_body_orbit=True), 0.5, 0.5),
            (_make_mcmc(), gaia_clean, 5.0, 0.5),
            (_make_mcmc(), gaia_clean, 0.5, 5.0),
            (_make_mcmc(rp_rjup_p50=2.3), gaia_clean, 0.5, 0.5),
        ]:
            v_rej, _ = dv.evaluate_disclosure_verdict(m_bad, g_bad, 0.005, 0.0001, sec, oe, 2.0)
            self.assertEqual(v_rej, "REJECT_FALSE_POSITIVE")

    def test_filter_blends_by_gaia_localization(self):
        b_close = BlendNeighborAssessment(
            source_id=1, separation_arcsec=1.5, delta_mag=2.0, flux_ratio_to_target=0.16,
            aperture_psf_fraction=1.0, flux_fraction_in_aperture=0.14,
            max_apparent_depth_ppm=140000.0, required_eb_depth_frac=0.05, capable_of_causing_dip=True,
        )
        b_far = BlendNeighborAssessment(
            source_id=2, separation_arcsec=19.2, delta_mag=0.87, flux_ratio_to_target=0.45,
            aperture_psf_fraction=0.7, flux_fraction_in_aperture=0.25,
            max_apparent_depth_ppm=250000.0, required_eb_depth_frac=0.03, capable_of_causing_dip=True,
        )
        # Without Gaia localization, both remain
        self.assertEqual(len(dv.filter_blends_by_gaia_localization([b_close, b_far], None)), 2)
        self.assertEqual(len(dv.filter_blends_by_gaia_localization([b_close, b_far], 2.0)), 2)
        # With strong Gaia DR4 on-target detection (SNR >= 5), >2.1" neighbor is excluded
        kept = dv.filter_blends_by_gaia_localization([b_close, b_far], 26.1)
        self.assertEqual([b.source_id for b in kept], [1])

    def test_fit_joint_tess_gaia_mcmc_recovers_dilution_and_period(self):
        rng = np.random.default_rng(7)
        p_true = 2.75588
        t0_true = 3493.083
        k_true = 0.095
        b_true = 0.35
        a_rs_true = 6.9
        d_tess_true = 0.45

        t_t = np.linspace(3480.0, 3506.0, 1200)
        f_t = dv.periodic_transit_model_flux(
            t_t, t0_true, p_true, k_true, b_true, a_rs_true, 0.35, 0.2,
            contratio=d_tess_true, f0=1.0, exp_time_days=200.0 / 86400.0, n_supersample=3,
        ) + rng.normal(0.0, 0.001, size=t_t.size)

        # Synthetic Gaia DR4 baseline ~3000 d earlier with 6 in-transit points + 40 OOT
        t_g_in = t0_true - 1000 * p_true + np.array([-0.04, -0.025, -0.01, 0.005, 0.02, 0.045])
        t_g_oot = t0_true - 1000 * p_true + rng.uniform(-500.0, 500.0, size=40)
        t_g = np.concatenate([t_g_in, t_g_oot])
        f_g = dv.periodic_transit_model_flux(
            t_g, t0_true, p_true, k_true, b_true, a_rs_true, 0.45, 0.2,
            contratio=0.0, f0=1.0, exp_time_days=0.0, n_supersample=1,
        ) + rng.normal(0.0, 0.0005, size=t_g.size)
        e_g = np.full_like(t_g, 0.0005)

        res, _flat, extras = dv.fit_joint_tess_gaia_mcmc(
            tess_time_btjd=t_t, tess_flux=f_t, tess_flux_err=np.full_like(t_t, 0.001),
            gaia_time_btjd=t_g, gaia_flux_rel=f_g, gaia_flux_err_rel=e_g,
            period_init_days=p_true + 1e-4, t0_init_btjd=t0_true,
            duration_hours_init=3.2, r_star_rsun=1.34, m_star_msun=1.29,
            n_walkers=32, n_steps=400, burn_in=150, seed=7,
        )
        self.assertTrue(res.period_fitted)
        self.assertIsNotNone(res.period_err_days)
        self.assertAlmostEqual(res.period_days, p_true, delta=1e-4)
        self.assertAlmostEqual(res.k_p50, k_true, delta=0.015)
        self.assertAlmostEqual(extras["d_tess_p50"], d_tess_true, delta=0.25)


if __name__ == "__main__":
    absltest.main()
