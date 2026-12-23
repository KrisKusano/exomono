"""Unit tests for Mode A (Gaia DR4 astrometry) and Mode C (acceleration) predictor."""

import math

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from exomono.data import gaia_dr4
from exomono.detect import astrometry_predict as ap


class AstrometryPredictTest(parameterized.TestCase):

    @parameterized.named_parameters(
        ("circular_edge_on", 0.0, 89.9, 40.0, 120.0, 365.25, 13.417),
        ("retrograde_circular", 0.0, 90.1, 40.0, 120.0, 365.25, 13.417),
        ("eccentric_0p3_q1", 0.3, 89.85, 65.0, 210.0, 500.0, 10.607),
        ("eccentric_0p6_q3", 0.6, 89.95, 225.0, 35.0, 800.0, 24.405),
    )
    def test_3d_forward_model_roundtrip_and_los_sign(
        self, ecc, inc_deg, omega_deg, big_omega_deg, period_days, expected_dur_hr
    ):
        """Forward-model 3D orbit -> Thiele-Innes -> invert -> verify transit geometry.

        Verifies (Householder & Weiss 2022; Halbwachs et al. 2023; Winn 2010):
        1. Exact recovery of (a0, i, omega, Omega) for prograde & retrograde orbits.
        2. Host-star line-of-sight coordinate z_star > 0 (planet z_p < 0, in front
           of the star) at the predicted inferior conjunction.
        3. Predicted conjunction BTJD matches exact Keplerian time to < 0.01 d,
           and expected_duration_hours matches Winn (2010) Eq. 16.
        """
        a0_true = 1.25  # mas (C, H are scale-invariant for sign disambiguation)
        inc_rad = math.radians(inc_deg)
        omega_rad = math.radians(omega_deg)
        big_O_rad = math.radians(big_omega_deg)

        A, B, F, G, C, H = ap.campbell_to_thiele_innes(
            a0_true, inc_rad, omega_rad, big_O_rad
        )
        a0_rec, inc_rec, omega_rec, big_O_rec = ap.thiele_innes_to_campbell(
            A, B, F, G, C=C, H=H
        )

        self.assertAlmostEqual(float(a0_rec), a0_true, places=10)
        self.assertAlmostEqual(float(inc_rec), inc_rad, places=10)
        self.assertAlmostEqual(float(omega_rec), omega_rad, places=10)
        self.assertAlmostEqual(float(big_O_rec), big_O_rad, places=10)

        nu_inf = 0.5 * math.pi - float(omega_rec)
        z_star = float(ap.star_los_z_at_true_anomaly(nu_inf, inc_rec, omega_rec, ecc))
        self.assertGreater(z_star, 0.0)

        tp_tcb = 400.0  # days since J2017.5 -> BTJD ~1336.875
        orbit = ap.GaiaAstrometricOrbit(
            source_id=123456789,
            ra_deg=180.0,
            dec_deg=20.0,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            c_thiele_au=float(C),
            h_thiele_au=float(H),
            period_days=period_days,
            eccentricity=ecc,
            t_periastron_tcb_days=tp_tcb,
        )
        pred = ap.predict_transit_windows(orbit, n_samples=2000)
        self.assertNotEmpty(pred.windows)
        self.assertTrue(all(w.label == "INFERIOR_RESOLVED" for w in pred.windows))
        self.assertTrue(all(not w.conjunction_ambiguous for w in pred.windows))
        self.assertAlmostEqual(pred.windows[0].expected_duration_hours, expected_dur_hr, delta=0.05)

        tp_btjd = gaia_dr4.gaia_tcb_days_to_btjd(tp_tcb)
        M_inf = float(ap.true_anomaly_to_mean_anomaly(nu_inf, ecc))
        t_inf_base = tp_btjd + (M_inf / (2.0 * math.pi)) * period_days
        for w in pred.windows:
            phase_diff = abs(((w.t_conj_btjd - t_inf_base + 0.5 * period_days) % period_days) - 0.5 * period_days)
            self.assertLess(phase_diff, 0.01)

    def test_astrometry_only_emits_asymmetric_dual_conjunctions_for_eccentric_orbit(self):
        # Eccentric orbit (e=0.5, omega=30 deg, P=400 d) without (C, H):
        # Analytical Keplerian separations are dt(A->B) = 309.963 d, dt(B->A) = 90.037 d.
        A, B, F, G, _C, _H = ap.campbell_to_thiele_innes(
            1.0, math.radians(89.9), math.radians(30.0), math.radians(80.0)
        )
        orbit = ap.GaiaAstrometricOrbit(
            source_id=987654321,
            ra_deg=277.94,
            dec_deg=56.65,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            period_days=400.0,
            eccentricity=0.5,
            t_periastron_tcb_days=450.0,
        )
        pred = ap.predict_transit_windows(orbit, n_samples=2000)
        labels = {w.label for w in pred.windows}
        self.assertEqual(labels, {"CONJ_A", "CONJ_B"})
        self.assertTrue(all(w.conjunction_ambiguous for w in pred.windows))
        self.assertIn("light cancellation", pred.caveat)

        conj_a_times = sorted(w.t_conj_btjd for w in pred.windows if w.label == "CONJ_A")
        conj_b_times = sorted(w.t_conj_btjd for w in pred.windows if w.label == "CONJ_B")
        dt_ab = (conj_b_times[0] - conj_a_times[0]) % 400.0
        self.assertAlmostEqual(dt_ab, 309.963, places=2)

    def test_mean_anomaly_unwrapping_at_omega_90_deg_no_period_split(self):
        """Regression test for Bug 1: omega_star = 90 deg puts conjunction at M = 0/2pi."""
        A, B, F, G, C, H = ap.campbell_to_thiele_innes(
            1.0, math.radians(89.9), math.radians(90.0), math.radians(40.0)
        )
        tp_tcb = 500.0
        orbit = ap.GaiaAstrometricOrbit(
            source_id=101010,
            ra_deg=180.0,
            dec_deg=20.0,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            c_thiele_au=float(C),
            h_thiele_au=float(H),
            period_days=400.0,
            eccentricity=0.3,
            t_periastron_tcb_days=tp_tcb,
            param_errors=[0.02, 0.02, 0.02, 0.02, 0.5, 0.02, 0.5],
        )
        pred = ap.predict_transit_windows(orbit, n_samples=20_000, seed=11)
        tp_btjd = gaia_dr4.gaia_tcb_days_to_btjd(tp_tcb)
        first = pred.windows[0]
        # True T_conj == T_p == tp_btjd (+ 400n), sigma_T should be ~1-3 d, NOT ~200 d.
        self.assertAlmostEqual(first.t_conj_btjd, tp_btjd, delta=2.0)
        self.assertLess(first.t_conj_err_days, 10.0)

    def test_astrometry_only_branch_alignment_at_omega_2_deg(self):
        """Regression test for Bug 2: omega_star ~ 0 deg must not swap CONJ_A <-> CONJ_B."""
        A, B, F, G, _C, _H = ap.campbell_to_thiele_innes(
            1.0, math.radians(89.9), math.radians(2.0), math.radians(60.0)
        )
        orbit = ap.GaiaAstrometricOrbit(
            source_id=202020,
            ra_deg=180.0,
            dec_deg=20.0,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            period_days=400.0,
            eccentricity=0.5,
            t_periastron_tcb_days=500.0,
            param_errors=[0.02, 0.02, 0.02, 0.02, 0.5, 0.02, 0.5],
        )
        pred = ap.predict_transit_windows(orbit, n_samples=20_000, seed=13)
        y12_windows = [w for w in pred.windows if w.inside_gaia_baseline]
        self.assertNotEmpty(y12_windows)
        for w in y12_windows:
            self.assertLess(w.t_conj_err_days, 15.0)

    def test_low_draws_fallback_reports_central_transit_duration(self):
        """Regression test for Bug 3: low_draws must not collapse duration to grazing edge."""
        A, B, F, G, C, H = ap.campbell_to_thiele_innes(
            1.0, math.radians(85.0), math.radians(40.0), math.radians(10.0)
        )
        orbit = ap.GaiaAstrometricOrbit(
            source_id=303030,
            ra_deg=180.0,
            dec_deg=20.0,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            c_thiele_au=float(C),
            h_thiele_au=float(H),
            period_days=365.25,
            eccentricity=0.0,
            t_periastron_tcb_days=500.0,
            param_errors=[0.005, 0.005, 0.005, 0.005, 0.5, 0.0, 0.5],
        )
        pred = ap.predict_transit_windows(orbit, n_samples=5000, seed=17)
        self.assertTrue(pred.windows[0].low_transit_draw_count)
        # Central transit for 1 Msun/1 Rsun, P=365.25 d, k=0.1 is ~14.3 hr (NOT ~0.19 hr).
        self.assertAlmostEqual(pred.windows[0].expected_duration_hours, 14.3, delta=0.5)

    def test_covariance_7x7_propagation_and_zero_a0_safe(self):
        # Verify zero-amplitude inversion emits no NaN/warnings.
        a0, inc, _w, _O = ap.thiele_innes_to_campbell(0.0, 0.0, 0.0, 0.0)
        self.assertEqual(float(a0), 0.0)
        self.assertAlmostEqual(float(inc), 0.5 * math.pi)

        # Verify non-diagonal 7x7 covariance runs cleanly.
        A, B, F, G, _C, _H = ap.campbell_to_thiele_innes(
            0.8, math.radians(89.9), math.radians(45.0), math.radians(20.0)
        )
        errs = np.array([0.02, 0.02, 0.02, 0.02, 1.0, 0.02, 1.0])
        cov = np.diag(errs**2)
        cov[4, 6] = cov[6, 4] = 0.5 * errs[4] * errs[6]
        orbit = ap.GaiaAstrometricOrbit(
            source_id=404040,
            ra_deg=180.0,
            dec_deg=20.0,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            period_days=300.0,
            eccentricity=0.2,
            t_periastron_tcb_days=500.0,
            covariance_7x7=cov.tolist(),
        )
        pred = ap.predict_transit_windows(orbit, n_samples=10_000, seed=19)
        self.assertGreater(pred.transit_prob_posterior, 0.0)
        self.assertTrue(all(0.0 <= w.branch_transit_prob <= 1.0 for w in pred.windows))

    def test_transit_conditioned_mc_100k_and_gaia_baseline_priority(self):
        A, B, F, G, _C, _H = ap.campbell_to_thiele_innes(
            0.5, math.radians(90.0), math.radians(45.0), math.radians(10.0)
        )
        orbit = ap.GaiaAstrometricOrbit(
            source_id=555000111,
            ra_deg=277.94,
            dec_deg=56.65,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            period_days=300.0,
            eccentricity=0.2,
            t_periastron_tcb_days=500.0,
            param_errors=[0.02, 0.02, 0.02, 0.02, 2.0, 0.03, 3.0],
        )
        pred = ap.predict_transit_windows(orbit, n_samples=100_000, seed=7)
        self.assertEqual(pred.n_mc_samples, 100_000)
        self.assertGreater(pred.transit_prob_posterior, 0.01)
        self.assertGreater(pred.n_transiting_draws, 1000)

        self.assertTrue(pred.windows[0].inside_gaia_baseline)
        y12_errs = [w.t_conj_err_days for w in pred.windows if w.inside_gaia_baseline]
        late_errs = [w.t_conj_err_days for w in pred.windows if w.t_conj_btjd > 3500.0]
        self.assertNotEmpty(y12_errs)
        self.assertNotEmpty(late_errs)
        self.assertLess(min(y12_errs), max(late_errs))

    def test_mode_c_rank_acceleration_candidates(self):
        cands = [
            ap.AccelerationCandidate(
                source_id=1, ra_deg=10.0, dec_deg=10.0, tmag=13.5, accel_significance=8.0, n_tess_sectors=1
            ),
            ap.AccelerationCandidate(
                source_id=2, ra_deg=20.0, dec_deg=20.0, tmag=9.2, accel_significance=12.0, hgca_chi2=25.0, n_tess_sectors=6
            ),
            ap.AccelerationCandidate(
                source_id=3, ra_deg=30.0, dec_deg=30.0, tmag=10.0, accel_significance=5.0, n_tess_sectors=2
            ),
        ]
        ranked = ap.rank_acceleration_candidates(cands)
        self.assertEqual(ranked[0].source_id, 2)
        self.assertEqual(ranked[-1].source_id, 1)

    def test_estimate_astrometric_companion_mass_globally_convergent_across_mass_ratios(self):
        mjup_per_msun = ap._M_SUN_KG_CONST / ap.M_JUP_KG
        m_star = 1.0
        p_days = 500.0
        p_yr = p_days / 365.25
        plx_mas = 10.0
        # Test planet, brown dwarf, solar-mass binary, and high-mass-ratio (2-10 M_sun)
        # companions where naive Newton-Raphson from the small-mass guess diverges to ~0.
        cases = [
            (0.001, "tier1_planet"),
            (0.010, "tier1_planet"),
            (0.050, "tier2_brown_dwarf"),
            (0.500, "stellar"),
            (1.000, "stellar"),
            (2.000, "stellar"),
            (5.000, "stellar"),
            (10.00, "stellar"),
        ]
        for m_true_msun, expected_tier in cases:
            f_m = (m_true_msun ** 3) / ((m_star + m_true_msun) ** 2)
            a0_au = (f_m * (p_yr ** 2)) ** (1.0 / 3.0)
            a0_mas = a0_au * plx_mas
            adopted, dark = ap.estimate_astrometric_companion_mass_mjup(
                a0_mas=a0_mas,
                parallax_mas=plx_mas,
                period_days=p_days,
                host_mass_msun=m_star,
            )
            self.assertIsNotNone(adopted)
            self.assertIsNotNone(dark)
            expected_mj = m_true_msun * mjup_per_msun
            self.assertAlmostEqual(adopted, expected_mj, delta=1e-4 * expected_mj)
            self.assertEqual(ap.classify_companion_mass_tier(adopted), expected_tier)

    def test_c4_campbell_mc_propagation_m6_sb1_c1_m2_dark_m8_coverage_and_m9_ranking(self):
        """Regression tests for C4, M6, C1, M8, and M9 in astrometry_predict."""
        # C4 + M6: Campbell-only AstroSpectroSB1 with i = 88.5 +/- 4.0 deg must yield
        # non-degenerate 0 < transit_prob_posterior < 1, non-zero timing uncertainty,
        # and INFERIOR_RESOLVED conjunction without C/H Thiele-Innes.
        A, B, F, G, _C, _H = ap.campbell_to_thiele_innes(0.25, math.radians(88.5), math.radians(90.0), math.radians(30.0))
        orb_camp = ap.GaiaAstrometricOrbit(
            source_id=606060,
            ra_deg=270.0,
            dec_deg=66.5,
            solution_type="AstroSpectroSB1",
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            semi_major_axis_mas=0.25,
            inclination_deg=88.5,
            arg_periastron_deg=90.0,
            pos_ascending_node_deg=30.0,
            campbell_errors=[0.02, 4.0, 12.0, 10.0, 2.0, 0.04, 3.0],
            conjunction_resolved=True,
            period_days=250.0,
            eccentricity=0.15,
            t_periastron_tcb_days=10.0,
        )
        pred_camp = ap.predict_transit_windows(
            orb_camp,
            n_samples=20_000,
            seed=11,
            tess_sector_intervals=[(1325.0, 1352.0), (1683.0, 1710.0)],
        )
        self.assertGreater(pred_camp.transit_prob_posterior, 0.001)
        self.assertLess(pred_camp.transit_prob_posterior, 0.99)
        self.assertGreater(len(pred_camp.windows), 0)
        self.assertTrue(all(w.label == "INFERIOR_RESOLVED" for w in pred_camp.windows))
        self.assertTrue(all(w.t_conj_err_days > 0.5 for w in pred_camp.windows))
        self.assertGreaterEqual(pred_camp.tess_coverage_prob, 0.0)
        self.assertLessEqual(pred_camp.tess_coverage_prob, 1.0)

        # C1: val_m2_dark_mjup is already in jupiterMass (do NOT multiply by 1047.56!)
        adopted_mj, _ = ap.estimate_astrometric_companion_mass_mjup(
            a0_mas=0.1, parallax_mas=10.0, period_days=300.0, val_m2_dark_mjup=2.67
        )
        self.assertAlmostEqual(adopted_mj, 2.67, places=5)

        # M9: Planetary-regime RUWE < 4 & moderate significance ranks above extreme RUWE=8.5 binary.
        planet_like = ap.AccelerationCandidate(
            source_id=101, ra_deg=10.0, dec_deg=10.0, tmag=9.5, accel_significance=15.0, ruwe=1.3, n_tess_sectors=4
        )
        binary_like = ap.AccelerationCandidate(
            source_id=102, ra_deg=10.0, dec_deg=10.0, tmag=9.5, accel_significance=450.0, ruwe=8.5, n_tess_sectors=4
        )
        ranked = ap.rank_acceleration_candidates([binary_like, planet_like])
        self.assertEqual(ranked[0].source_id, 101)


if __name__ == "__main__":
    absltest.main()
