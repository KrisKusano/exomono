"""Unit tests for Gaia DR4 vetting checks (Phase 3b)."""

from __future__ import annotations

import math

from absl.testing import absltest
import numpy as np

from exomono.constants import M_JUP_KG, M_SUN_KG
from exomono.data.gaia_dr4 import (
    GaiaEpochAstrometry,
    GaiaEpochPhotometry,
    GaiaEpochRV,
)
from exomono.detect.astrometry_predict import true_anomaly_to_mean_anomaly
from exomono.vet import gaia_vet
from exomono.vet.physics import PeriodPosteriorResult


def _mock_period_posterior(p_center: float = 300.0) -> PeriodPosteriorResult:
    p_grid = np.linspace(0.8 * p_center, 1.2 * p_center, 25)
    pdf = np.exp(-0.5 * ((p_grid - p_center) / (0.05 * p_center)) ** 2)
    pdf /= np.trapezoid(pdf, p_grid)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(p_grid))])
    cdf /= cdf[-1]
    return PeriodPosteriorResult(
        period_grid_days=p_grid.tolist(),
        posterior_pdf=pdf.tolist(),
        posterior_cdf=cdf.tolist(),
        p16_days=0.95 * p_center,
        p50_days=p_center,
        p84_days=1.05 * p_center,
        map_period_days=p_center,
    )


def _independent_3d_sky_al(
    t_btjd: np.ndarray,
    tp_btjd: float,
    period_days: float,
    ecc: float,
    inc_rad: float,
    omega_star_rad: float,
    big_omega_rad: float,
    a0_mas: float,
    scan_psi_rad: np.ndarray,
) -> np.ndarray:
    """Non-circular 3D Keplerian sky-plane projection onto Gaia AL scan angle psi.

    Uses direct 3D orbital plane coordinates (r cos nu, r sin nu, 0) rotated by
    (omega, i, Omega) into (+North, +East, +LOS) without calling `gaia_vet` or
    Thiele-Innes helpers.
    """
    m_anom = (2.0 * math.pi * (t_btjd - tp_btjd) / period_days) % (2.0 * math.pi)
    e_anom = m_anom.copy()
    if ecc > 0.0:
        for _ in range(8):
            e_anom = e_anom - (e_anom - ecc * np.sin(e_anom) - m_anom) / (
                1.0 - ecc * np.cos(e_anom)
            )
    nu = 2.0 * np.arctan2(
        math.sqrt(1.0 + ecc) * np.sin(0.5 * e_anom),
        math.sqrt(max(0.0, 1.0 - ecc)) * np.cos(0.5 * e_anom),
    )
    r = a0_mas * (1.0 - ecc * np.cos(e_anom))
    u = nu + omega_star_rad
    cos_O = math.cos(big_omega_rad)
    sin_O = math.sin(big_omega_rad)
    cos_i = math.cos(inc_rad)
    # Standard Murray & Dermott / Halbwachs (2023) sky-plane (+X = North, +Y = East)
    d_north = r * (cos_O * np.cos(u) - sin_O * np.sin(u) * cos_i)
    d_east = r * (sin_O * np.cos(u) + cos_O * np.sin(u) * cos_i)
    return d_east * np.sin(scan_psi_rad) + d_north * np.cos(scan_psi_rad)


class GaiaVetTest(absltest.TestCase):

    def test_photocentre_al_matches_halbwachs_3d_convention(self):
        # 1. Exact cardinal check: i=0, omega=0, Omega=0, t=Tp (E=0) -> star at North (+1, 0).
        al_north = gaia_vet._photocentre_al_unit_a0(
            t_btjd=np.array([1000.0]),
            t_periastron_btjd=1000.0,
            period_days=300.0,
            ecc=0.0,
            inc_rad=0.0,
            omega_star_rad=0.0,
            big_omega_rad=0.0,
            scan_psi_rad=np.array([0.0]),
        )
        al_east = gaia_vet._photocentre_al_unit_a0(
            t_btjd=np.array([1000.0]),
            t_periastron_btjd=1000.0,
            period_days=300.0,
            ecc=0.0,
            inc_rad=0.0,
            omega_star_rad=0.0,
            big_omega_rad=0.0,
            scan_psi_rad=np.array([0.5 * math.pi]),
        )
        self.assertAlmostEqual(float(al_north[0]), 1.0, places=10)
        self.assertAlmostEqual(float(al_east[0]), 0.0, places=10)

        # 2. General inclined, eccentric orbit cross-check against independent 3D rotation.
        t_arr = np.linspace(1000.0, 1400.0, 20)
        psi_arr = np.linspace(0.0, math.pi, 20)
        al_ti = gaia_vet._photocentre_al_unit_a0(
            t_arr, 1050.0, 250.0, 0.35, 1.1, 0.7, 2.2, psi_arr
        )
        al_3d = _independent_3d_sky_al(
            t_arr, 1050.0, 250.0, 0.35, 1.1, 0.7, 2.2, 1.0, psi_arr
        )
        np.testing.assert_allclose(al_ti, al_3d, atol=1e-9)

    def test_gaia_epoch_rv_kills_mdwarf_eb_and_passes_quiet_star(self):
        rng = np.random.default_rng(10)
        t = np.linspace(1000.0, 2900.0, 24)
        post = _mock_period_posterior(300.0)

        # 1. Quiet star (0.3 km/s measurement scatter, no real wobble) -> PASS
        rv_quiet = GaiaEpochRV(
            source_id=1,
            t_jyear=(2014.5 + (t - 1000.0) / 365.25).tolist(),
            t_btjd=t.tolist(),
            rv_kms=rng.normal(10.0, 0.25, size=t.size).tolist(),
            rv_err_kms=np.full_like(t, 0.30).tolist(),
        )
        res_pass = gaia_vet.check_gaia_epoch_rv(
            epoch_rv=rv_quiet, period_posterior=post, host_mass_msun=1.0, grvs_mag=10.5
        )
        self.assertEqual(res_pass.status, "PASS")
        self.assertLess(res_pass.metrics["min_implied_mass_mjup"], 13.0)

        # 2. M-dwarf companion at P=300 d: M=150 M_J -> K ~ 4.5 km/s -> FAIL
        k_kms = 4.5
        rv_eb = GaiaEpochRV(
            source_id=2,
            t_jyear=(2014.5 + (t - 1000.0) / 365.25).tolist(),
            t_btjd=t.tolist(),
            rv_kms=(
                10.0
                + k_kms * np.sin(2.0 * math.pi * t / 300.0)
                + rng.normal(0.0, 0.2, t.size)
            ).tolist(),
            rv_err_kms=np.full_like(t, 0.30).tolist(),
        )
        res_fail = gaia_vet.check_gaia_epoch_rv(
            epoch_rv=rv_eb, period_posterior=post, host_mass_msun=1.0, grvs_mag=11.0
        )
        self.assertEqual(res_fail.status, "FAIL")
        self.assertGreater(res_fail.metrics["min_implied_mass_mjup"], 80.0)

        # 3. Missing RVS data -> WARN
        res_missing = gaia_vet.check_gaia_epoch_rv(
            epoch_rv=None, period_posterior=post, grvs_mag=15.0
        )
        self.assertEqual(res_missing.status, "WARN")

    def test_gaia_epoch_astrometry_injection_limits_and_light_cancellation_caveat(self):
        rng = np.random.default_rng(20)
        n_ep = 40
        t_btjd = np.linspace(900.0, 2800.0, n_ep)  # ~62 months
        t_jy = 2017.5 + (t_btjd - 936.875) / 365.25
        psi = rng.uniform(0.0, math.pi, size=n_ep)
        plx_f = np.sin(2.0 * math.pi * t_jy)
        al_err = np.full(n_ep, 0.08)  # 80 micro-arcsec AL precision

        # 1. Clean star (noise only) at 20 mas (50 pc): dark-companion M_max < 13 M_J.
        astro_clean = GaiaEpochAstrometry(
            source_id=10,
            t_jyear=t_jy.tolist(),
            t_btjd=t_btjd.tolist(),
            scan_angle_psi_rad=psi.tolist(),
            al_pos_mas=rng.normal(0.0, 0.08, size=n_ep).tolist(),
            al_err_mas=al_err.tolist(),
            parallax_factor_al=plx_f.tolist(),
        )
        post = _mock_period_posterior(350.0)

        # Without RV clearance, light-cancellation ambiguity triggers WARN even at low RUWE!
        res_no_rv = gaia_vet.check_gaia_epoch_astrometry(
            epoch_astro=astro_clean,
            period_posterior=post,
            parallax_mas=20.0,
            host_mass_msun=1.0,
            rv_rules_out_sb2=False,
        )
        self.assertEqual(res_no_rv.status, "WARN")
        self.assertTrue(res_no_rv.metrics["light_cancellation_caveat"])
        self.assertIn("beta", res_no_rv.explanation)

        # With RV ruling out SB2, clean astrometry passes!
        res_pass = gaia_vet.check_gaia_epoch_astrometry(
            epoch_astro=astro_clean,
            period_posterior=post,
            parallax_mas=20.0,
            host_mass_msun=1.0,
            rv_rules_out_sb2=True,
        )
        self.assertEqual(res_pass.status, "PASS")
        self.assertFalse(res_pass.metrics["light_cancellation_caveat"])
        self.assertLess(res_pass.metrics["m_max_mjup_p50"], 13.0)

        # 2. Inject massive stellar dark companion (M=150 M_J at P=350 d, plx=20 mas -> a0 ~ 2.5 mas)
        #    using independent 3D orbital projection -> FAIL.
        a0_mas = 2.5
        sig = _independent_3d_sky_al(
            t_btjd, 1200.0, 350.0, 0.0, 0.5 * math.pi, 0.8, 1.2, a0_mas, psi
        )
        astro_wobble = GaiaEpochAstrometry(
            source_id=11,
            t_jyear=t_jy.tolist(),
            t_btjd=t_btjd.tolist(),
            scan_angle_psi_rad=psi.tolist(),
            al_pos_mas=(sig + rng.normal(0.0, 0.08, size=n_ep)).tolist(),
            al_err_mas=al_err.tolist(),
            parallax_factor_al=plx_f.tolist(),
        )
        res_fail = gaia_vet.check_gaia_epoch_astrometry(
            epoch_astro=astro_wobble,
            period_posterior=post,
            parallax_mas=20.0,
            host_mass_msun=1.0,
            rv_rules_out_sb2=True,
        )
        self.assertEqual(res_fail.status, "FAIL")

    def test_scalar_rvs_scatter_subtracts_photon_noise_floor(self):
        post = _mock_period_posterior(80.0)
        # Faint G_RVS=12.5 star with typical photon-noise scatter (3.6 km/s) should PASS.
        res_noise = gaia_vet.check_gaia_epoch_rv(
            epoch_rv=None,
            period_posterior=post,
            host_mass_msun=1.0,
            rv_scatter_kms=3.6,
            grvs_mag=12.5,
        )
        self.assertEqual(res_noise.status, "PASS")
        self.assertEqual(res_noise.metrics["min_implied_mass_mjup"], 0.0)

        # Genuine SB1 binary just above 2.5x floor (7.5 km/s at G_RVS=13.0, floor~2.65)
        # must subtract 1-sigma variance (~7.0 km/s), not 2.5-sigma (~3.5 km/s).
        res_mid_sb1 = gaia_vet.check_gaia_epoch_rv(
            epoch_rv=None,
            period_posterior=post,
            host_mass_msun=1.0,
            rv_scatter_kms=7.5,
            grvs_mag=13.0,
        )
        self.assertEqual(res_mid_sb1.status, "FAIL")
        self.assertGreater(res_mid_sb1.metrics["excess_scatter_kms"], 6.5)

        # High-scatter SB1 binary (25 km/s at G_RVS=12.5) must still FAIL.
        res_sb1 = gaia_vet.check_gaia_epoch_rv(
            epoch_rv=None,
            period_posterior=post,
            host_mass_msun=1.0,
            rv_scatter_kms=25.0,
            grvs_mag=12.5,
        )
        self.assertEqual(res_sb1.status, "FAIL")
        self.assertGreater(res_sb1.metrics["min_implied_mass_mjup"], 80.0)

    def test_gaia_epoch_photometry_conjunction_check(self):
        t = np.linspace(1000.0, 2800.0, 60)
        t0 = 1830.0
        t[10] = t0 - 200.0
        t[25] = t0 + 200.0
        flux = np.full(60, 10000.0)
        flux_err = np.full(60, 20.0)
        flux[10] = 8500.0
        flux[25] = 8500.0
        phot = GaiaEpochPhotometry(
            source_id=50,
            t_jyear=(2017.5 + (t - 936.875) / 365.25).tolist(),
            t_btjd=t.tolist(),
            g_mag=np.full(60, 10.0).tolist(),
            g_flux=flux.tolist(),
            g_flux_err=flux_err.tolist(),
        )
        res = gaia_vet.check_gaia_epoch_photometry(
            epoch_phot=phot,
            t0_btjd=t0,
            duration_hours=12.0,
            depth_ppm=4500.0,
            period_days=200.0,
        )
        self.assertEqual(res.status, "FAIL")
        self.assertGreater(res.metrics["max_conjunction_snr"], 5.0)

    def test_joint_match_combines_astrometry_tess_t0_and_rv(self):
        rng = np.random.default_rng(33)
        period = 260.0
        t0_btjd = 1830.76
        w_star = 1.1
        big_o = 0.7
        ecc = 0.2
        mass_mj = 4.0  # Planetary mass -> PASS
        mc_msun = mass_mj * (M_JUP_KG / M_SUN_KG)
        plx_mas = 25.0
        a0 = (
            plx_mas
            * (mc_msun / (1.0 + mc_msun))
            * (((1.0 + mc_msun) * (period / 365.25) ** 2) ** (1.0 / 3.0))
        )
        m_conj = float(true_anomaly_to_mean_anomaly(0.5 * math.pi - w_star, ecc))
        tp_btjd = t0_btjd - (m_conj / (2.0 * math.pi)) * period

        t_a = np.linspace(1000.0, 2800.0, 45)
        t_jy = 2017.5 + (t_a - 936.875) / 365.25
        dt_yr = t_jy - float(np.median(t_jy))
        psi = rng.uniform(0.0, math.pi, size=t_a.size)
        plx_f = np.sin(2.0 * math.pi * t_jy)
        # Include realistic 5-parameter parallax + proper-motion baseline + independent 3D orbital signal.
        five_param_al = (
            1.5 * np.sin(psi)
            - 0.8 * np.cos(psi)
            + 12.0 * dt_yr * np.sin(psi)
            - 8.0 * dt_yr * np.cos(psi)
            + plx_mas * plx_f
        )
        al_orb = _independent_3d_sky_al(
            t_a, tp_btjd, period, ecc, 0.5 * math.pi, w_star, big_o, a0, psi
        )
        al_pos = five_param_al + al_orb + rng.normal(0.0, 0.05, size=t_a.size)
        astro = GaiaEpochAstrometry(
            source_id=77,
            t_jyear=t_jy.tolist(),
            t_btjd=t_a.tolist(),
            scan_angle_psi_rad=psi.tolist(),
            al_pos_mas=al_pos.tolist(),
            al_err_mas=np.full(t_a.size, 0.05).tolist(),
            parallax_factor_al=plx_f.tolist(),
        )

        # Also supply RV points consistent with M=4 M_J (~128 m/s).
        t_r = np.linspace(1700.0, 2500.0, 15)
        m_r = (2.0 * math.pi * (t_r - tp_btjd) / period) % (2.0 * math.pi)
        e_r_anom = gaia_vet._solve_kepler_e(m_r, ecc)
        nu_r = 2.0 * np.arctan2(
            math.sqrt(1.0 + ecc) * np.sin(0.5 * e_r_anom),
            math.sqrt(1.0 - ecc) * np.cos(0.5 * e_r_anom),
        )
        k_star = (
            28.4329 * mass_mj / math.sqrt(1.0 - ecc**2) * ((period / 365.25) ** (-1.0 / 3.0))
        )
        rv_ms = k_star * (np.cos(nu_r + w_star) + ecc * math.cos(w_star)) + rng.normal(
            0.0, 5.0, size=t_r.size
        )

        res = gaia_vet.check_joint_match(
            epoch_astro=astro,
            t0_btjd=t0_btjd,
            period_init_days=255.0,
            parallax_mas=plx_mas,
            host_mass_msun=1.0,
            rv_times_btjd=t_r,
            rv_ms=rv_ms,
            rv_err_ms=np.full(t_r.size, 5.0),
        )
        self.assertEqual(res.status, "PASS")
        self.assertGreater(res.metrics["joint_delta_bic"], 10.0)
        self.assertAlmostEqual(res.metrics["joint_mass_mjup"], 4.0, delta=1.5)
        self.assertAlmostEqual(res.metrics["joint_period_days"], 260.0, delta=10.0)

    def test_joint_match_pure_five_param_single_star_does_not_false_fail(self):
        """Regression test: raw Gaia AL positions with plx/PM must not falsely FAIL without a companion."""
        rng = np.random.default_rng(101)
        n_ep = 40
        t_a = np.linspace(1000.0, 2800.0, n_ep)
        t_jy = 2017.5 + (t_a - 936.875) / 365.25
        dt_yr = t_jy - float(np.median(t_jy))
        psi = rng.uniform(0.0, math.pi, size=n_ep)
        plx_f = np.sin(2.0 * math.pi * t_jy)
        plx_mas = 20.0
        # Pure 5-parameter single star: offset (2.0, -1.5) mas, PM (15, -10) mas/yr, plx=20 mas, zero companion.
        al_pos = (
            2.0 * np.sin(psi)
            - 1.5 * np.cos(psi)
            + 15.0 * dt_yr * np.sin(psi)
            - 10.0 * dt_yr * np.cos(psi)
            + plx_mas * plx_f
            + rng.normal(0.0, 0.08, size=n_ep)
        )
        astro = GaiaEpochAstrometry(
            source_id=88,
            t_jyear=t_jy.tolist(),
            t_btjd=t_a.tolist(),
            scan_angle_psi_rad=psi.tolist(),
            al_pos_mas=al_pos.tolist(),
            al_err_mas=np.full(n_ep, 0.08).tolist(),
            parallax_factor_al=plx_f.tolist(),
        )
        res = gaia_vet.check_joint_match(
            epoch_astro=astro,
            t0_btjd=1830.0,
            period_init_days=300.0,
            parallax_mas=plx_mas,
            host_mass_msun=1.0,
        )
        self.assertEqual(res.status, "PASS")
        self.assertLessEqual(res.metrics["joint_delta_bic"], 10.0)
        self.assertLessEqual(res.metrics["joint_mass_mjup"], 13.0)

    def test_m8_gaia_epoch_photometry_searches_period_uncertainty_band(self):
        """Regression test for M8: searching +/-sigma_P recovers deep eclipse shifted off nominal period."""
        t = np.linspace(1000.0, 2800.0, 80)
        t0 = 1830.0
        # True eclipses occur at P_true = 201.5 d (3.0 d away from nominal P = 200.0 d after 2 cycles!)
        t[12] = t0 - 2.0 * 201.5
        t[60] = t0 + 2.0 * 201.5
        flux = np.full(80, 10000.0)
        flux_err = np.full(80, 20.0)
        flux[12] = 8200.0
        flux[60] = 8200.0
        phot = GaiaEpochPhotometry(
            source_id=51,
            t_jyear=(2017.5 + (t - 936.875) / 365.25).tolist(),
            t_btjd=t.tolist(),
            g_mag=np.full(80, 10.0).tolist(),
            g_flux=flux.tolist(),
            g_flux_err=flux_err.tolist(),
        )
        # Fixed nominal period 200.0 misses the shifted eclipses, whereas period_err_days=2.0 catches them!
        res_fixed = gaia_vet.check_gaia_epoch_photometry(
            epoch_phot=phot, t0_btjd=t0, duration_hours=10.0, depth_ppm=4500.0, period_days=200.0, period_err_days=0.0
        )
        self.assertNotEqual(res_fixed.status, "FAIL")
        res_grid = gaia_vet.check_gaia_epoch_photometry(
            epoch_phot=phot, t0_btjd=t0, duration_hours=10.0, depth_ppm=4500.0, period_days=200.0, period_err_days=2.0
        )
        self.assertEqual(res_grid.status, "FAIL")
        self.assertGreater(res_grid.metrics["max_conjunction_snr"], 5.0)


if __name__ == "__main__":
    absltest.main()
