"""Unit tests for period-marginalized indicative FPP (Phase 3b)."""

from __future__ import annotations

from absl.testing import absltest
import numpy as np

from exomono.constants import RHO_SUN_CGS
from exomono.vet import fpp
from exomono.vet.physics import PeriodPosteriorResult
from exomono.vet.pixel_vet import BlendNeighborAssessment


def _posterior(p_lo: float = 150.0, p_hi: float = 600.0) -> PeriodPosteriorResult:
    p_grid = np.geomspace(p_lo, p_hi, 50)
    pdf = (p_grid ** -1.5)
    pdf /= np.trapezoid(pdf, p_grid)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(p_grid))])
    cdf /= cdf[-1]
    return PeriodPosteriorResult(
        period_grid_days=p_grid.tolist(),
        posterior_pdf=pdf.tolist(),
        posterior_cdf=cdf.tolist(),
        p16_days=float(np.interp(0.16, cdf, p_grid)),
        p50_days=float(np.interp(0.50, cdf, p_grid)),
        p84_days=float(np.interp(0.84, cdf, p_grid)),
        map_period_days=p_lo,
    )


class FppTest(absltest.TestCase):

    def test_fpp_decision_table_and_indicative_policy(self):
        post = _posterior(180.0, 500.0)

        # 1. Small planet with high-res AO contrast curve and clean centroid -> PASS,
        #    while still carrying FPP_INDICATIVE and requires_rv_for_confirmation=True.
        res_small_ao = fpp.compute_period_marginalized_fpp(
            observed_depth_ppm=800.0,
            duration_hours=11.0,
            impact_parameter_b=0.2,
            rho_star_cgs=RHO_SUN_CGS,
            host_radius_rsun=1.0,
            target_tmag=9.5,
            period_posterior=post,
            secondary_snr=0.5,
            has_high_res_imaging=True,
            contrast_curve_sep_arcsec=[0.2, 0.5, 1.0],
            contrast_curve_dmag=[4.0, 6.0, 7.5],
            centroid_offset_sigma=0.4,
            rp_rjup=0.25,
            giant_radius_degeneracy=False,
            n_period_draws=30,
        )
        self.assertEqual(res_small_ao.status, "PASS")
        self.assertEqual(res_small_ao.metrics["validation_tier"], "FPP_INDICATIVE")
        self.assertTrue(res_small_ao.metrics["requires_rv_for_confirmation"])
        self.assertLess(res_small_ao.metrics["fpp_p50"], 0.015)
        self.assertLess(res_small_ao.metrics["nfpp_p50"], 1e-3)
        self.assertLessEqual(res_small_ao.metrics["fpp_p16"], res_small_ao.metrics["fpp_p50"])
        self.assertLessEqual(res_small_ao.metrics["fpp_p50"], res_small_ao.metrics["fpp_p84"])
        self.assertGreaterEqual(res_small_ao.metrics["n_period_draws"], 20)

        # 2. Cool giant (TOI-2180 b-like, Rp=1.0 R_J) without AO -> WARN (not FAIL),
        #    due to giant-planet/BD/M-dwarf degeneracy and missing AO.
        res_giant = fpp.compute_period_marginalized_fpp(
            observed_depth_ppm=4500.0,
            duration_hours=24.0,
            impact_parameter_b=0.2,
            rho_star_cgs=0.254 * RHO_SUN_CGS,
            host_radius_rsun=1.64,
            target_tmag=8.6,
            period_posterior=post,
            secondary_snr=0.4,
            has_high_res_imaging=False,
            centroid_offset_sigma=0.3,
            rp_rjup=1.0,
            n_period_draws=25,
        )
        self.assertEqual(res_giant.status, "WARN")
        self.assertEqual(res_giant.metrics["validation_tier"], "FPP_INDICATIVE")
        self.assertFalse(res_giant.metrics["has_high_res_imaging"])
        self.assertIn("p_ptp_stp", res_giant.metrics)
        self.assertIn("p_peb_seb", res_giant.metrics)

        # 3. Capable bright neighbor + large centroid offset -> NFPP >= 0.10 -> FAIL.
        beb_neighbor = BlendNeighborAssessment(
            source_id=9001,
            separation_arcsec=25.0,
            delta_mag=1.0,
            flux_ratio_to_target=0.4,
            aperture_psf_fraction=0.9,
            flux_fraction_in_aperture=0.30,
            max_apparent_depth_ppm=300000.0,
            required_eb_depth_frac=0.015,
            capable_of_causing_dip=True,
        )
        res_nfpp_fail = fpp.compute_period_marginalized_fpp(
            observed_depth_ppm=4500.0,
            duration_hours=12.0,
            impact_parameter_b=0.4,
            rho_star_cgs=RHO_SUN_CGS,
            host_radius_rsun=1.0,
            period_posterior=post,
            blend_assessments=[beb_neighbor],
            centroid_offset_sigma=6.5,
            rp_rjup=0.9,
        )
        self.assertEqual(res_nfpp_fail.status, "FAIL")
        self.assertGreaterEqual(res_nfpp_fail.metrics["nfpp_p50"], 0.10)

        # 4. Strong secondary eclipse + inflated >2.5 R_J radius -> FPP >= 0.50 -> FAIL.
        res_eb_fail = fpp.compute_period_marginalized_fpp(
            observed_depth_ppm=50000.0,
            duration_hours=12.0,
            impact_parameter_b=0.85,
            rho_star_cgs=RHO_SUN_CGS,
            host_radius_rsun=1.0,
            period_posterior=post,
            secondary_snr=9.0,
            v_shaped=True,
            rp_rjup=2.6,
        )
        self.assertEqual(res_eb_fail.status, "FAIL")
        self.assertGreaterEqual(res_eb_fail.metrics["fpp_p50"], 0.50)

        # 5. Clean isolated on-target planet without AO should have FPP < 0.06 (no structural hold floor).
        res_clean = fpp.compute_period_marginalized_fpp(
            observed_depth_ppm=4500.0,
            duration_hours=12.0,
            impact_parameter_b=0.3,
            rho_star_cgs=RHO_SUN_CGS,
            host_radius_rsun=1.0,
            period_posterior=post,
            secondary_snr=1.0,
            centroid_offset_sigma=0.6,
            rp_rjup=0.75,
        )
        self.assertEqual(res_clean.status, "WARN")
        self.assertLess(res_clean.metrics["fpp_p50"], 0.06)

        # 6. On-target planet with a wide bound companion should WARN (NFPP < 0.10), not FAIL.
        res_wide_comp = fpp.compute_period_marginalized_fpp(
            observed_depth_ppm=10500.0,
            duration_hours=11.6,
            impact_parameter_b=0.4,
            rho_star_cgs=RHO_SUN_CGS,
            host_radius_rsun=1.0,
            period_posterior=post,
            blend_assessments=[beb_neighbor],
            secondary_snr=1.0,
            centroid_offset_sigma=0.7,
            rp_rjup=1.0,
        )
        self.assertEqual(res_wide_comp.status, "WARN")
        self.assertLess(res_wide_comp.metrics["nfpp_p50"], 0.10)

        # 7. EBx2P must NOT be suppressed when phase 0.5 is quiet (secondary_snr < 3.0)
        #    and must NOT be boosted when a phase-0.5 secondary is detected.
        probs_quiet = fpp._scenario_probs_for_period(
            period_days=100.0,
            observed_depth_ppm=30000.0,
            duration_hours=10.0,
            impact_parameter_b=0.3,
            rho_star_cgs=RHO_SUN_CGS,
            host_radius_rsun=1.0,
            target_tmag=10.0,
            blend_assessments=[],
            dilution_factor=1.0,
            secondary_snr=1.0,
            secondary_status="PASS",
            v_shaped=False,
            has_high_res_imaging=False,
            contrast_curve_sep_arcsec=None,
            contrast_curve_dmag=None,
            centroid_offset_sigma=0.5,
            rp_rjup=1.7,
        )
        probs_sec = fpp._scenario_probs_for_period(
            period_days=100.0,
            observed_depth_ppm=30000.0,
            duration_hours=10.0,
            impact_parameter_b=0.3,
            rho_star_cgs=RHO_SUN_CGS,
            host_radius_rsun=1.0,
            target_tmag=10.0,
            blend_assessments=[],
            dilution_factor=1.0,
            secondary_snr=8.0,
            secondary_status="FAIL",
            v_shaped=False,
            has_high_res_imaging=False,
            contrast_curve_sep_arcsec=None,
            contrast_curve_dmag=None,
            centroid_offset_sigma=0.5,
            rp_rjup=1.7,
        )
        self.assertGreater(probs_quiet["EBx2P"], probs_sec["EBx2P"])


if __name__ == "__main__":
    absltest.main()
