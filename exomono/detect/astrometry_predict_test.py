"""Unit tests for Mode A (Gaia DR4 astrometry) and Mode C (acceleration) predictor."""

import math

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from exomono.data import gaia_dr4
from exomono.detect import astrometry_predict as ap


class AstrometryPredictTest(parameterized.TestCase):

    @parameterized.named_parameters(
        ("circular_edge_on", 0.0, 89.9, 40.0, 120.0, 365.25),
        ("eccentric_0p3_q1", 0.3, 89.85, 65.0, 210.0, 500.0),
        ("eccentric_0p6_q3", 0.6, 89.95, 225.0, 35.0, 800.0),
    )
    def test_3d_forward_model_roundtrip_and_los_sign(
        self, ecc, inc_deg, omega_deg, big_omega_deg, period_days
    ):
        """Forward-model 3D orbit -> Thiele-Innes -> invert -> verify transit geometry.

        Verifies (Householder & Weiss 2022; Halbwachs et al. 2023):
        1. Exact recovery of (a0, i, omega, Omega) when (C, H) are provided.
        2. Host-star line-of-sight coordinate z_star > 0 (meaning planet z_p < 0,
           in front of the star) at the predicted inferior conjunction.
        3. Predicted conjunction BTJD matches exact Keplerian time to < 0.01 d.
        """
        a0_true = 1.25  # mas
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

        # At inferior conjunction (nu = pi/2 - omega_star), z_star must be > 0
        # so that the planet (opposite the star) has z_p < 0 (toward observer).
        nu_inf = 0.5 * math.pi - float(omega_rec)
        z_star = float(ap.star_los_z_at_true_anomaly(nu_inf, inc_rec, omega_rec, ecc))
        self.assertGreater(z_star, 0.0)

        # Compare predict_transit_windows (noiseless) against exact analytical timing.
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

        # Analytical expected conjunction epoch (modulo period).
        tp_btjd = gaia_dr4.gaia_tcb_days_to_btjd(tp_tcb)
        M_inf = float(ap.true_anomaly_to_mean_anomaly(nu_inf, ecc))
        t_inf_base = tp_btjd + (M_inf / (2.0 * math.pi)) * period_days
        for w in pred.windows:
            phase_diff = abs(((w.t_conj_btjd - t_inf_base + 0.5 * period_days) % period_days) - 0.5 * period_days)
            self.assertLess(phase_diff, 0.01)

    def test_astrometry_only_emits_asymmetric_dual_conjunctions_for_eccentric_orbit(self):
        # Eccentric orbit (e=0.5, omega=30 deg) without (C, H) must emit BOTH
        # CONJ_A and CONJ_B, and their separation must NOT equal P/2.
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

        # Check time separation between nearest CONJ_A and CONJ_B differs from P/2 = 200 d.
        conj_a_times = sorted(w.t_conj_btjd for w in pred.windows if w.label == "CONJ_A")
        conj_b_times = sorted(w.t_conj_btjd for w in pred.windows if w.label == "CONJ_B")
        sep = abs((conj_b_times[0] - conj_a_times[0]) % 400.0)
        self.assertGreater(abs(sep - 200.0), 30.0)

    def test_transit_conditioned_mc_100k_and_gaia_baseline_priority(self):
        # Edge-on 300 d orbit with realistic Gaia Thiele-Innes & period uncertainties.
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
            t_periastron_tcb_days=500.0,  # BTJD ~ 1436.9 (inside Gaia DR4 + TESS Y1)
            param_errors=[0.02, 0.02, 0.02, 0.02, 2.0, 0.03, 3.0],
        )
        pred = ap.predict_transit_windows(orbit, n_samples=100_000, seed=7)
        self.assertEqual(pred.n_mc_samples, 100_000)
        self.assertGreater(pred.transit_prob_posterior, 0.01)
        self.assertGreater(pred.n_transiting_draws, 1000)

        # First window should be prioritized inside Gaia baseline (TESS Years 1-2)
        # and have smaller timing error than extrapolated 2026+ windows.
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


if __name__ == "__main__":
    absltest.main()
