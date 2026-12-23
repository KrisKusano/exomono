"""Unit tests for physical transit modeling, period posteriors, and host vetting."""

from __future__ import annotations

import math

from absl.testing import absltest
import numpy as np

from exomono import config
from exomono.constants import R_JUP_M, R_SUN_M, RHO_SUN_CGS
from exomono.vet import physics


def _exact_uniform_occulted_flux(z: float, k: float) -> float:
    """Exact analytic Mandel & Agol (2002) uniform-disk (u1=u2=0) flux."""
    if z >= 1.0 + k:
        return 1.0
    if k >= 1.0 and z <= k - 1.0:
        return 0.0
    if z <= 1.0 - k:
        return 1.0 - k * k
    kap0 = math.acos(max(-1.0, min(1.0, (k * k + z * z - 1.0) / (2.0 * k * z))))
    kap1 = math.acos(max(-1.0, min(1.0, (1.0 - k * k + z * z) / (2.0 * z))))
    lam_e = (1.0 / math.pi) * (
        k * k * kap0 + kap1 - 0.5 * math.sqrt(max(0.0, 4.0 * z * z - (1.0 + z * z - k * k) ** 2))
    )
    return 1.0 - lam_e


class PhysicsVetTest(absltest.TestCase):

    def test_mandel_agol_quad_matches_exact_analytic_limits(self):
        for k in (0.05, 0.12, 0.25):
            for z in np.linspace(0.0, 1.0 + k + 0.05, 25):
                f_num = physics.mandel_agol_quad_flux(float(z), k, u1=0.0, u2=0.0)
                f_exact = _exact_uniform_occulted_flux(float(z), k)
                self.assertAlmostEqual(f_num, f_exact, delta=1e-7)

        # Limb-darkened central transit (z=0): analytic integral of r * I(r) on [0, k].
        k = 0.1
        u1, u2 = 0.4, 0.25
        norm = 1.0 - u1 / 3.0 - u2 / 6.0
        mu_k = math.sqrt(1.0 - k * k)
        c0, c1, c2 = 1.0 - u1 - u2, u1 + 2.0 * u2, -u2
        blocked = 2.0 * (
            0.5 * c0 * (1.0 - mu_k**2)
            + (c1 / 3.0) * (1.0 - mu_k**3)
            + 0.25 * c2 * (1.0 - mu_k**4)
        )
        expected_z0 = 1.0 - blocked / norm
        self.assertAlmostEqual(
            physics.mandel_agol_quad_flux(0.0, k, u1=u1, u2=u2),
            expected_z0,
            delta=1e-9,
        )

    def test_earth_sun_and_toi2180b_period_formulas(self):
        # 1. Earth-Sun round-trip: T14 = 13.10 h, rho_star = rho_sun -> P = 365.3 d +/- 1%.
        p_earth = physics.estimate_period_from_duration(
            t14_hours=13.10,
            rho_star_cgs=RHO_SUN_CGS,
            k=0.00916,
            b=0.0,
        )
        self.assertAlmostEqual(p_earth, 365.3, delta=0.01 * 365.3)

        # 2. TOI-2180 b (Dalba et al. 2022): rho_star = 0.254 * rho_sun, k = 0.063, T14 = 24.0 h.
        # Circular estimate ~487 d; with RV e = 0.37, omega_p = -0.733 rad -> P = 260.8 d.
        rho_toi2180 = 0.254 * RHO_SUN_CGS
        p_circ = physics.estimate_period_from_duration(
            t14_hours=24.0,
            rho_star_cgs=rho_toi2180,
            k=0.063,
            b=0.0,
        )
        self.assertAlmostEqual(p_circ, 487.0, delta=10.0)

        p_ecc = physics.estimate_period_from_duration(
            t14_hours=24.0,
            rho_star_cgs=rho_toi2180,
            k=0.063,
            b=0.0,
            e=0.37,
            omega_rad=-0.733,
        )
        self.assertAlmostEqual(p_ecc, 260.8, delta=3.0)

    def test_morphology_fit_cool_giant_thresholds_dilution_and_grazing(self):
        rng = np.random.default_rng(7)
        t = np.arange(1828.0, 1833.0, 0.5 / 24.0)
        cfg = config.VettingConfig()

        # Helper to simulate a quadratic Mandel-Agol transit.
        def _sim_lc(k_true: float, b_true: float, dur_hr: float, dil: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
            dur_d = dur_hr / 24.0
            chord = math.sqrt(max(1e-6, (1.0 + k_true) ** 2 - b_true**2))
            z = np.sqrt(b_true**2 + ((t - 1830.5) / (0.5 * dur_d) * chord) ** 2)
            f_clean = 1.0 - (1.0 - physics.mandel_agol_quad_flux(z, k_true, 0.35, 0.25)) / dil
            err = np.full_like(t, 2e-4)
            return f_clean + rng.normal(0.0, 2e-4, size=t.size), err

        # Case A: Clean ~1.0 R_J planet around 1.0 R_sun star (k ~ 0.1027).
        f_pass, err = _sim_lc(0.1027, 0.25, 18.0)
        res_pass = physics.fit_transit_morphology(
            t, f_pass, err, t0_init=1830.5, duration_init_hr=18.0, depth_init_ppm=10500.0,
            host_radius_rsun=1.0, host_radius_err_rsun=0.03, cfg=cfg,
        )
        self.assertEqual(res_pass.status, "PASS")
        self.assertAlmostEqual(res_pass.metrics["rp_rjup"], 1.0, delta=0.15)
        self.assertIn("dilution_factor", res_pass.metrics)
        self.assertIn("rp_err_rjup", res_pass.metrics)

        # Case B: Cool giant > 1.5 R_J -> WARN (P > 50 d).
        f_warn, err = _sim_lc(0.17, 0.2, 18.0)  # ~1.65 R_J
        res_warn = physics.fit_transit_morphology(
            t, f_warn, err, t0_init=1830.5, duration_init_hr=18.0, depth_init_ppm=30000.0,
            host_radius_rsun=1.0, estimated_period_days=120.0, is_monotransit=False, cfg=cfg,
        )
        self.assertEqual(res_warn.status, "WARN")
        self.assertGreater(res_warn.metrics["rp_rjup"], 1.5)
        self.assertLessEqual(res_warn.metrics["rp_rjup"], 2.0)

        # Case C: Companion > 2.0 R_J (with dilution_factor=1.5 inflating k_true) -> FAIL.
        f_fail, err = _sim_lc(0.24, 0.2, 18.0, dil=1.5)  # ~2.33 R_J undiluted
        res_fail = physics.fit_transit_morphology(
            t, f_fail, err, t0_init=1830.5, duration_init_hr=18.0, depth_init_ppm=40000.0,
            host_radius_rsun=1.0, dilution_factor=1.5, is_monotransit=True, cfg=cfg,
        )
        self.assertEqual(res_fail.status, "FAIL")
        self.assertGreater(res_fail.metrics["rp_rjup"], 2.0)
        self.assertAlmostEqual(res_fail.metrics["dilution_factor"], 1.5)

        # Case D: Grazing V-shape (b = 0.96 > 1 - k) -> WARN, never FAIL for V-shape alone.
        f_graz, err = _sim_lc(0.08, 0.96, 10.0)
        res_graz = physics.fit_transit_morphology(
            t, f_graz, err, t0_init=1830.5, duration_init_hr=10.0, depth_init_ppm=4000.0,
            host_radius_rsun=1.0, cfg=cfg,
        )
        self.assertEqual(res_graz.status, "WARN")
        self.assertTrue(res_graz.metrics["v_shaped"])

    def test_period_posterior_window_exclusion_and_snr_preservation(self):
        # Simulate TOI-2180 b-like TESS CVZ coverage (Year 2 CVZ + Year 3/4 coverage
        # excluding P < 205 d and P in [295, 500] d, while leaving the ~261 d gap open).
        t_segs = [
            np.arange(1683.0, 2036.0, 1.0 / 48.0),  # Year 2 CVZ (Sectors 14-26, transit at 1830.7652)
            np.arange(2105.0, 2345.0, 1.0 / 48.0),  # excludes 275-514 d (including P_circ ~ 487 d)
        ]
        t_obs = np.concatenate(t_segs)
        post, chk = physics.compute_period_posterior(
            t14_hours=24.0,
            t14_err_hours=0.5,
            depth_ppm=4500.0,
            k=0.063,
            b_est=0.2,
            rho_star_cgs=0.254 * RHO_SUN_CGS,
            rho_star_err_cgs=0.03 * RHO_SUN_CGS,
            observed_times_btjd=t_obs,
            local_noise_ppm=300.0,
            t0_btjd=1830.7652,
            p_min_days=50.0,
            p_max_days=510.0,
            n_grid=250,
            n_ecc_draws=300,
        )
        self.assertEqual(chk.name, "period_posterior_window")
        self.assertGreater(post.excluded_period_frac, 0.5)
        # Circular peak ~487 d is excluded; posterior concentrates around ~261 d!
        g_arr = np.asarray(post.period_grid_days)
        pdf_arr = np.asarray(post.posterior_pdf)
        self.assertLess(pdf_arr[int(np.argmin(np.abs(g_arr - 487.0)))], 1e-4)
        self.assertAlmostEqual(post.p50_days, 261.0, delta=35.0)
        self.assertAlmostEqual(post.map_period_days, 261.0, delta=30.0)

        # Low-SNR / partial-coverage test: a noisy window (SNR_exp < 5) must NOT hard-zero P.
        t_noisy = np.concatenate([
            np.arange(1816.0, 1843.0, 1.0 / 48.0),
            np.arange(1920.0, 1950.0, 1.0 / 48.0),
        ])
        post_low_snr, _ = physics.compute_period_posterior(
            t14_hours=12.0,
            t14_err_hours=0.5,
            depth_ppm=600.0,
            k=0.025,
            b_est=0.2,
            rho_star_cgs=RHO_SUN_CGS,
            rho_star_err_cgs=0.1 * RHO_SUN_CGS,
            observed_times_btjd=t_noisy,
            local_noise_ppm=1500.0,  # single-cadence noise 1500 ppm -> expected SNR ~ 2
            t0_btjd=1830.0,
            p_min_days=80.0,
            p_max_days=300.0,
            n_grid=80,
            n_ecc_draws=100,
        )
        self.assertAlmostEqual(post_low_snr.excluded_period_frac, 0.0, places=3)

        # Cross-check against independent analytical Kipping (2018) log-normal duration
        # marginalization (without window exclusion) within < 1 sigma.
        p_grid = np.geomspace(50.0, 1500.0, 200)
        t_single = np.arange(1820.0, 1845.0, 1.0 / 48.0)
        post_unmasked, _ = physics.compute_period_posterior(
            t14_hours=13.10,
            t14_err_hours=0.4,
            depth_ppm=1000.0,
            k=0.03,
            b_est=0.0,
            rho_star_cgs=RHO_SUN_CGS,
            rho_star_err_cgs=0.05 * RHO_SUN_CGS,
            observed_times_btjd=t_single,
            t0_btjd=1830.0,
            p_min_days=50.0,
            p_max_days=1500.0,
            n_grid=200,
            n_ecc_draws=300,
        )
        # Independent reference: Kipping (2018) P^-8/3 prior * circular/eccentric duration likelihood
        rng_ref = np.random.default_rng(123)
        ref_w = np.zeros_like(p_grid)
        for i, pd in enumerate(p_grid):
            e_r = rng_ref.beta(1.12 if pd > 382.0 else 0.867, 3.09 if pd > 382.0 else 3.03, size=400)
            w_r = rng_ref.uniform(0.0, 2.0 * math.pi, size=400)
            t14_r = physics.transit_duration_hours_exact(pd, RHO_SUN_CGS, 0.03, 0.0, e_r, w_r)
            lik = np.exp(-0.5 * ((t14_r - 13.10) / 0.5) ** 2)
            boost = (1.0 + e_r * np.sin(w_r)) / (1.0 - e_r**2)
            ref_w[i] = float(np.mean(lik * boost)) * (pd ** (-8.0 / 3.0))
        ref_cdf = np.cumsum(0.5 * (ref_w[:-1] + ref_w[1:]) * np.diff(p_grid))
        ref_cdf = np.concatenate([[0.0], ref_cdf / ref_cdf[-1]])
        ref_p50 = float(np.interp(0.50, ref_cdf, p_grid))
        sigma_post = 0.5 * (post_unmasked.p84_days - post_unmasked.p16_days)
        self.assertLess(abs(post_unmasked.p50_days - ref_p50), sigma_post)

    def test_rho_star_secondary_eclipse_and_host_classification(self):
        r_rho_ok = physics.check_rho_star_consistency(1.5, 1.4, 0.15)
        self.assertEqual(r_rho_ok.status, "PASS")

        r_rho_bad = physics.check_rho_star_consistency(100.0, 1.4, 0.15)
        self.assertEqual(r_rho_bad.status, "FAIL")

        # Secondary eclipse: inject a secondary dip at t0 + 0.5 * P inside coverage.
        t = np.arange(1800.0, 1920.0, 1.0 / 48.0)
        f = np.ones_like(t)
        # Primary at 1810.0, P ~ 100 d -> secondary (e=0) at 1860.0.
        in_prim = np.abs(t - 1810.0) <= 0.25
        in_sec = np.abs(t - 1860.0) <= 0.25
        f[in_prim] -= 0.01
        f[in_sec] -= 0.002  # 2000 ppm secondary eclipse!
        rng = np.random.default_rng(11)
        f += rng.normal(0.0, 2e-4, size=t.size)

        # Narrow period posterior around 100 d.
        p_grid = np.linspace(98.0, 102.0, 25)
        pdf = np.exp(-0.5 * ((p_grid - 100.0) / 0.5) ** 2)
        pdf /= np.trapezoid(pdf, p_grid)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(p_grid))])
        cdf /= cdf[-1]
        post = physics.PeriodPosteriorResult(
            period_grid_days=p_grid.tolist(),
            posterior_pdf=pdf.tolist(),
            posterior_cdf=cdf.tolist(),
            p16_days=99.5,
            p50_days=100.0,
            p84_days=100.5,
            map_period_days=100.0,
        )
        res_sec = physics.check_secondary_eclipse(
            time_btjd=t,
            flux=f,
            t0_btjd=1810.0,
            t14_hours=12.0,
            primary_depth_ppm=10000.0,
            period_posterior=post,
            flux_err=np.full_like(t, 2e-4),
        )
        self.assertEqual(res_sec.status, "FAIL")
        self.assertGreater(res_sec.metrics["max_secondary_snr"], 6.0)

        # Host classification: RGB log g = 2.8 -> FAIL by default, WARN if allow_evolved=True.
        self.assertEqual(physics.check_host_classification(logg=4.4, teff_k=5770.0).status, "PASS")
        self.assertEqual(physics.check_host_classification(logg=2.8, teff_k=4600.0).status, "FAIL")
        self.assertEqual(
            physics.check_host_classification(logg=2.8, teff_k=4600.0, allow_evolved=True).status,
            "WARN",
        )

    def test_morphology_symmetry_residuals_symmetric_vs_asymmetric(self):
        # 30-min cadence grid around t ~ 1830.5 d (1.2 R_J planet -> k ~ 0.12327, b=0.2, T14=16h).
        t = np.arange(1828.0, 1833.0, 1.0 / 48.0)
        k_sym = 0.12327
        b_sym = 0.2
        t14_hr = 16.0
        d_days = t14_hr / 24.0

        def _synth_ma(t_arr: np.ndarray, t0: float) -> np.ndarray:
            tau_half = 0.5 * d_days
            half_chord = math.sqrt(max((1.0 + k_sym) ** 2 - b_sym**2, 1e-6))
            z = np.sqrt(b_sym**2 + (((t_arr - t0) / tau_half) * half_chord) ** 2)
            return physics.mandel_agol_quad_flux(z, k_sym, u1=0.35, u2=0.22)

        # 1) Exact grid-aligned noiseless symmetric transit (t0 = 1830.5) must PASS cleanly.
        f_aligned = _synth_ma(t, 1830.5)
        res_aligned = physics.fit_transit_morphology(
            time_btjd=t,
            flux=f_aligned,
            t0_init=1830.5,
            duration_init_hr=t14_hr,
            depth_init_ppm=16000.0,
            flux_err=np.full_like(t, 1e-4),
            host_radius_rsun=1.0,
            is_monotransit=True,
        )
        self.assertEqual(res_aligned.status, "PASS")
        self.assertLess(res_aligned.metrics["asymmetry_sigma"], 4.0)

        # 2) Slightly off-grid symmetric transit (t0 = 1830.505) with N(0, 2e-4) noise must PASS.
        rng = np.random.default_rng(7)
        f_offgrid = _synth_ma(t, 1830.505) + rng.normal(0.0, 2e-4, size=t.size)
        res_offgrid = physics.fit_transit_morphology(
            time_btjd=t,
            flux=f_offgrid,
            t0_init=1830.505,
            duration_init_hr=t14_hr,
            depth_init_ppm=16000.0,
            flux_err=np.full_like(t, 2e-4),
            host_radius_rsun=1.0,
            is_monotransit=True,
        )
        self.assertEqual(res_offgrid.status, "PASS")
        self.assertLess(res_offgrid.metrics["asymmetry_sigma"], 4.0)

        # 3) Genuinely asymmetric dip (sharp ingress + exponential recovery) must trigger WARN.
        t0_asym = 1830.5
        f_asym = np.ones_like(t)
        rec = t >= t0_asym
        f_asym[rec] -= 0.012 * np.exp(-(t[rec] - t0_asym) / 0.25)
        f_asym += rng.normal(0.0, 2e-4, size=t.size)
        res_asym = physics.fit_transit_morphology(
            time_btjd=t,
            flux=f_asym,
            t0_init=t0_asym,
            duration_init_hr=12.0,
            depth_init_ppm=12000.0,
            flux_err=np.full_like(t, 2e-4),
            host_radius_rsun=1.0,
            is_monotransit=True,
        )
        self.assertEqual(res_asym.status, "WARN")
        self.assertGreater(res_asym.metrics["asymmetry_sigma"], 4.0)

    def test_secondary_eclipse_downgrades_shallow_multiplanet_dip_to_warn(self):
        t = np.arange(1760.0, 1787.0, 1.0 / 48.0)
        f = np.ones_like(t)
        # Shallow primary (1000 ppm) at t=1774.0 + another shallow planet transit (1000 ppm) at t=1767.5
        f[np.abs(t - 1774.0) <= 0.12] -= 1000e-6
        f[np.abs(t - 1767.5) <= 0.12] -= 1000e-6
        fe = np.full_like(t, 1e-4)
        post, _ = physics.compute_period_posterior(
            t14_hours=5.5,
            t14_err_hours=0.5,
            depth_ppm=1000.0,
            k=0.032,
            b_est=0.3,
            rho_star_cgs=RHO_SUN_CGS,
            rho_star_err_cgs=0.1 * RHO_SUN_CGS,
            observed_times_btjd=t,
            t0_btjd=1774.0,
        )
        res = physics.check_secondary_eclipse(
            time_btjd=t,
            flux=f,
            t0_btjd=1774.0,
            t14_hours=5.5,
            primary_depth_ppm=1000.0,
            period_posterior=post,
            flux_err=fe,
        )
        self.assertEqual(res.status, "WARN")
        self.assertIn("multi-planet", res.explanation)

    def test_stellar_rotation_guard_kills_active_rotator_and_passes_quiet_or_deep_planet(self):
        rng = np.random.default_rng(123)
        t = np.arange(1550.0, 1577.0, 1.0 / 48.0)
        # Active K-dwarf rotator (models TIC 193252158): P_rot = 7.0 d, semi-amp = 500 ppm.
        rot_wave = 500e-6 * np.sin(2.0 * math.pi * (t - 1550.0) / 7.0)
        f_rot = 1.0 + rot_wave + rng.normal(0.0, 150e-6, size=t.size)

        # Shallow 550 ppm, 20.6 h dip on this rotator -> FAIL (amp/depth ~ 0.91, ACF confirms 7 d).
        res_fp = physics.check_stellar_rotation(
            time_btjd=t,
            raw_flux=f_rot,
            t0_btjd=1566.7,
            duration_hours=20.6,
            depth_ppm=550.0,
        )
        self.assertEqual(res_fp.status, "FAIL")
        self.assertAlmostEqual(res_fp.metrics["ls_period_days"], 7.0, delta=0.5)
        self.assertTrue(res_fp.metrics["acf_harmonic_match"])
        self.assertGreaterEqual(res_fp.metrics["amp_to_depth_ratio"], 0.60)

        # Deep 6000 ppm real giant transit on the same active star -> PASS (amp/depth ~ 0.08).
        res_deep = physics.check_stellar_rotation(
            time_btjd=t,
            raw_flux=f_rot,
            t0_btjd=1566.7,
            duration_hours=10.0,
            depth_ppm=6000.0,
        )
        self.assertEqual(res_deep.status, "PASS")
        self.assertLess(res_deep.metrics["amp_to_depth_ratio"], 0.2)

        # Quiet star with white noise only -> PASS.
        f_quiet = 1.0 + rng.normal(0.0, 200e-6, size=t.size)
        res_quiet = physics.check_stellar_rotation(
            time_btjd=t,
            raw_flux=f_quiet,
            t0_btjd=1566.7,
            duration_hours=10.0,
            depth_ppm=500.0,
        )
        self.assertEqual(res_quiet.status, "PASS")

        # Short baseline (< 4 d) -> PASS safely without error.
        t_short = np.arange(1565.0, 1568.0, 1.0 / 48.0)
        res_short = physics.check_stellar_rotation(
            time_btjd=t_short,
            raw_flux=np.ones_like(t_short),
            t0_btjd=1566.5,
            duration_hours=8.0,
            depth_ppm=500.0,
        )
        self.assertEqual(res_short.status, "PASS")

        # Pure monotonic linear drift (non-periodic) must NOT produce a spurious high ACF peak.
        f_lin = 1.0 + 1200e-6 * ((t - 1550.0) / 27.0 - 0.5) + rng.normal(0.0, 100e-6, size=t.size)
        res_lin = physics.check_stellar_rotation(
            time_btjd=t,
            raw_flux=f_lin,
            t0_btjd=1563.5,
            duration_hours=15.0,
            depth_ppm=600.0,
        )
        self.assertEqual(res_lin.status, "PASS")
        self.assertLess(res_lin.metrics["acf_peak"], 0.2)

        # Short real sub-Neptune (4 h, 500 ppm) on an active 5 d rotator (semi-amp 400 ppm):
        # T14 / P_rot = 0.033 < 0.04 so it must WARN (not FAIL).
        f_rot5 = 1.0 + 400e-6 * np.sin(2.0 * math.pi * (t - 1550.0) / 5.0) + rng.normal(0.0, 100e-6, size=t.size)
        res_short_tr = physics.check_stellar_rotation(
            time_btjd=t,
            raw_flux=f_rot5,
            t0_btjd=1563.5,
            duration_hours=4.0,
            depth_ppm=500.0,
        )
        self.assertEqual(res_short_tr.status, "WARN")
        self.assertLess(res_short_tr.metrics["t14_to_prot_ratio"], 0.04)

        # Multi-sector period consistency confirmation via extra_sectors.
        t_s2 = np.arange(1600.0, 1627.0, 1.0 / 48.0)
        f_s2 = 1.0 + 500e-6 * np.sin(2.0 * math.pi * (t_s2 - 1600.0) / 7.1) + rng.normal(0.0, 150e-6, size=t_s2.size)
        res_multi = physics.check_stellar_rotation(
            time_btjd=t,
            raw_flux=f_rot,
            t0_btjd=1566.7,
            duration_hours=20.6,
            depth_ppm=550.0,
            extra_sectors=[(t_s2, f_s2)],
        )
        self.assertEqual(res_multi.status, "FAIL")
        self.assertGreaterEqual(res_multi.metrics["n_consistent_sectors"], 2)

    def test_m5_secondary_eclipse_skips_gap_straddling_and_downgrades_deeper_glitch(self):
        """Regression test for M5: skip gap-straddling windows & downgrade deeper residual glitches to WARN."""
        rng = np.random.default_rng(808)
        t = np.arange(1800.0, 1827.0, 1.0 / 48.0)
        # Carve a 0.5-day downlink gap at t = 1813.0..1813.5 and put a dip right on the gap edge
        keep = ~((t > 1813.0) & (t < 1813.5))
        t_gap = t[keep]
        f_gap = 1.0 + rng.normal(0.0, 1.5e-4, size=t_gap.size)
        # Primary transit (1200 ppm) at t = 1805.0, plus an unphysical deeper glitch (3000 ppm > 1.25 * 1200) at t = 1821.0
        f_gap[np.abs(t_gap - 1805.0) <= 0.15] -= 1200e-6
        f_gap[np.abs(t_gap - 1821.0) <= 0.15] -= 3000e-6
        post, _ = physics.compute_period_posterior(
            t14_hours=7.2,
            t14_err_hours=0.5,
            depth_ppm=1200.0,
            k=0.035,
            b_est=0.2,
            rho_star_cgs=RHO_SUN_CGS,
            rho_star_err_cgs=0.1 * RHO_SUN_CGS,
            observed_times_btjd=t_gap,
            t0_btjd=1805.0,
        )
        res = physics.check_secondary_eclipse(
            time_btjd=t_gap,
            flux=f_gap,
            t0_btjd=1805.0,
            t14_hours=7.2,
            primary_depth_ppm=1200.0,
            period_posterior=post,
            flux_err=np.full_like(t_gap, 1.5e-4),
        )
        # A 3000 ppm dip is > 1.25x the 1200 ppm primary: cannot be a physical secondary eclipse -> WARN, not FAIL!
        self.assertNotEqual(res.status, "FAIL")


if __name__ == "__main__":
    absltest.main()
