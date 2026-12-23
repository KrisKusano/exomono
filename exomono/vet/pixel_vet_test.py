"""Unit, parameterized BEB, and on-target false-kill tests for pixel_vet."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from exomono import config
from exomono.data.gaia_dr4 import GaiaNeighbor
from exomono.vet import pixel_vet


def _simulate_tpf_cube(
    rng: np.random.Generator,
    n_times: int = 240,
    n_rows: int = 11,
    n_cols: int = 11,
    target_col: float = 5.2,
    target_row: float = 5.1,
    eclipse_col: float = 5.2,
    eclipse_row: float = 5.1,
    target_flux: float = 1e5,
    neighbor_flux_ratio: float = 0.0,
    dip_amp_flux: float = 500.0,
    pixel_noise_sigma: float = 12.0,
    t0_btjd: float = 1830.0,
    duration_hours: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic 3D TPF cube with either an on-target or off-target dip."""
    t = np.linspace(t0_btjd - 2.5, t0_btjd + 2.5, n_times)
    cols, rows = np.meshgrid(
        np.arange(n_cols, dtype=float), np.arange(n_rows, dtype=float)
    )
    prf = pixel_vet.GaussianPrfModel()
    base_img = target_flux * prf.evaluate(cols, rows, target_col, target_row)
    if neighbor_flux_ratio > 0.0:
        base_img = base_img + (target_flux * neighbor_flux_ratio) * prf.evaluate(
            cols, rows, eclipse_col, eclipse_row
        )
    dip_img = dip_amp_flux * prf.evaluate(cols, rows, eclipse_col, eclipse_row)

    in_tr = np.abs(t - t0_btjd) <= 0.5 * (duration_hours / 24.0)
    cube = np.broadcast_to(base_img, (n_times, n_rows, n_cols)).copy()
    cube[in_tr] -= dip_img
    cube += rng.normal(0.0, pixel_noise_sigma, size=cube.shape)
    return t, cube


class PixelVetTest(parameterized.TestCase):
    @parameterized.named_parameters(
        ("high_snr_close_beb", 30.0, 2.0, 0.75),
        ("med_snr_1px_beb", 15.0, 3.0, 1.0),
        ("low_snr_2px_beb", 10.0, 4.0, 2.0),
        ("faint_far_beb", 20.0, 5.0, 2.5),
    )
    def test_off_target_beb_killed_across_snr_dmag_sep(
        self, target_diff_snr: float, delta_mag: float, sep_pix: float
    ):
        rng = np.random.default_rng(1000 + int(sep_pix * 100))
        # Set dip amplitude so difference-image SNR matches target_diff_snr.
        n_in_approx = 24
        pixel_noise = 10.0
        sigma_diff_peak = pixel_noise * np.sqrt(1.0 / n_in_approx + 1.0 / 160.0)
        # Integrated PRF norm factor = sqrt(4 * pi * sigma^2) (~3.01 for sigma=0.85).
        prf_norm = float(np.sqrt(4.0 * np.pi * (pixel_vet.DEFAULT_TESS_PRF_SIGMA_PIX ** 2)))
        dip_amp = target_diff_snr * sigma_diff_peak * prf_norm
        t, cube = _simulate_tpf_cube(
            rng=rng,
            target_col=5.2,
            target_row=5.1,
            eclipse_col=5.2 + sep_pix,
            eclipse_row=5.1,
            neighbor_flux_ratio=10.0 ** (-0.4 * delta_mag),
            dip_amp_flux=dip_amp,
            pixel_noise_sigma=pixel_noise,
        )
        res = pixel_vet.compute_difference_image_centroid(
            flux_cube=cube,
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=12.0,
            target_col=5.2,
            target_row=5.1,
        )
        self.assertEqual(res.status, "FAIL")
        self.assertGreaterEqual(res.metrics["centroid_offset_sigma"], 3.0)
        self.assertAlmostEqual(
            res.metrics["centroid_offset_pix"], sep_pix, delta=0.25
        )

    def test_on_target_false_kill_rate_at_most_one_percent(self):
        """Complementary on-target test: false-kill rate must be <= 1% over 200 trials."""
        rng = np.random.default_rng(2026)
        n_trials = 200
        n_false_kills = 0
        for _ in range(n_trials):
            t, cube = _simulate_tpf_cube(
                rng=rng,
                n_times=120,
                n_rows=9,
                n_cols=9,
                target_col=4.3,
                target_row=4.2,
                eclipse_col=4.3,
                eclipse_row=4.2,
                dip_amp_flux=450.0,
                pixel_noise_sigma=12.0,
            )
            res = pixel_vet.compute_difference_image_centroid(
                flux_cube=cube,
                time_btjd=t,
                t0_btjd=1830.0,
                duration_hours=12.0,
                target_col=4.3,
                target_row=4.2,
            )
            if res.status == "FAIL":
                n_false_kills += 1

        false_kill_rate = n_false_kills / float(n_trials)
        self.assertLessEqual(
            false_kill_rate,
            0.01,
            msg=f"On-target false-kill rate {false_kill_rate:.3%} exceeded 1% ({n_false_kills}/{n_trials}).",
        )

    def test_on_target_moderate_snr_zero_floor_false_kill_rate_at_most_one_percent(self):
        """Regression test: 2D chi2_2 -> 1D Gaussian sigma keeps FPR <= 1% even at SNR~8 and floor=0."""
        rng = np.random.default_rng(3030)
        n_trials = 200
        n_false_kills = 0
        for _ in range(n_trials):
            t, cube = _simulate_tpf_cube(
                rng=rng,
                n_times=120,
                n_rows=9,
                n_cols=9,
                target_col=4.3,
                target_row=4.2,
                eclipse_col=4.3,
                eclipse_row=4.2,
                dip_amp_flux=110.0,
                pixel_noise_sigma=12.0,
            )
            res = pixel_vet.compute_difference_image_centroid(
                flux_cube=cube,
                time_btjd=t,
                t0_btjd=1830.0,
                duration_hours=12.0,
                target_col=4.3,
                target_row=4.2,
                systematic_floor_pix=0.0,
            )
            if res.status == "FAIL":
                n_false_kills += 1

        false_kill_rate = n_false_kills / float(n_trials)
        self.assertLessEqual(
            false_kill_rate,
            0.01,
            msg=(
                f"Moderate-SNR zero-floor on-target false-kill rate "
                f"{false_kill_rate:.3%} exceeded 1% ({n_false_kills}/{n_trials})."
            ),
        )

    def test_lkprf_model_wrapper_has_zero_centroid_bias(self):
        """Regression test: LkPrfModel evaluates directly on integer TPF grid."""
        g_prf = pixel_vet.GaussianPrfModel()

        class _MockLkPrf:
            def evaluate(self, targets, origin, shape):
                cy, cx = targets[0]
                row0, col0 = origin
                n_rows, n_cols = shape
                cols, rows = np.meshgrid(
                    col0 + np.arange(n_cols, dtype=float),
                    row0 + np.arange(n_rows, dtype=float),
                )
                return g_prf.evaluate(cols, rows, cx, cy)[None, :, :]

        lk_model = pixel_vet.LkPrfModel(_MockLkPrf())
        rng = np.random.default_rng(99)
        t, cube = _simulate_tpf_cube(
            rng=rng,
            target_col=5.3,
            target_row=4.8,
            eclipse_col=5.3,
            eclipse_row=4.8,
            dip_amp_flux=600.0,
            pixel_noise_sigma=10.0,
        )
        res = pixel_vet.compute_difference_image_centroid(
            flux_cube=cube,
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=12.0,
            target_col=5.3,
            target_row=4.8,
            prf_model=lk_model,
        )
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["prf_model_type"], "tess_prf")
        self.assertLess(res.metrics["centroid_offset_pix"], 0.1)

    def test_saturated_star_downgrades_centroid_fail_to_warn(self):
        rng = np.random.default_rng(77)
        t, cube = _simulate_tpf_cube(
            rng=rng,
            target_col=5.0,
            target_row=5.0,
            eclipse_col=6.5,
            eclipse_row=5.0,
            dip_amp_flux=800.0,
            pixel_noise_sigma=10.0,
        )
        res = pixel_vet.compute_difference_image_centroid(
            flux_cube=cube,
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=12.0,
            target_col=5.0,
            target_row=5.0,
            is_saturated=True,
        )
        self.assertEqual(res.status, "WARN")
        self.assertTrue(res.metrics["is_saturated"])

    def test_tabulated_prf_model_evaluation(self):
        offsets = np.linspace(-5.0, 5.0, 41)
        xx, yy = np.meshgrid(offsets, offsets)
        g_prf = pixel_vet.GaussianPrfModel()
        tab_prf = pixel_vet.TabulatedPrfModel(
            offsets, offsets, g_prf.evaluate(xx, yy, 0.0, 0.0)
        )
        rng = np.random.default_rng(88)
        t, cube = _simulate_tpf_cube(
            rng=rng,
            target_col=5.0,
            target_row=5.0,
            eclipse_col=5.0,
            eclipse_row=5.0,
            dip_amp_flux=600.0,
            pixel_noise_sigma=10.0,
        )
        res = pixel_vet.compute_difference_image_centroid(
            flux_cube=cube,
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=12.0,
            target_col=5.0,
            target_row=5.0,
            prf_model=tab_prf,
        )
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["prf_model_type"], "tess_prf")

    def test_adaptive_gaia_blend_budget_flags_capable_neighbor_and_clears_faint(self):
        faint_distant = GaiaNeighbor(
            source_id=1001,
            ra_deg_at_epoch=277.96,
            dec_deg_at_epoch=56.66,
            separation_arcsec=75.0,
            delta_g_mag=6.0,
            flux_ratio_to_target=10.0 ** (-0.4 * 6.0),
        )
        res_pass = pixel_vet.check_gaia_blend_budget(
            target_tmag=10.5,
            observed_depth_ppm=4500.0,
            neighbors=[faint_distant],
        )
        self.assertEqual(res_pass.status, "PASS")
        self.assertEqual(res_pass.metrics["n_capable_blends"], 0)
        self.assertEqual(res_pass.metrics["required_cone_arcsec"], 150.0)

        bright_close = GaiaNeighbor(
            source_id=1002,
            ra_deg_at_epoch=277.945,
            dec_deg_at_epoch=56.652,
            separation_arcsec=20.0,
            delta_g_mag=2.0,
            flux_ratio_to_target=10.0 ** (-0.4 * 2.0),
        )
        res_warn = pixel_vet.check_gaia_blend_budget(
            target_tmag=7.2,  # Bright star -> 210" cone
            observed_depth_ppm=4500.0,
            neighbors=[faint_distant, bright_close],
        )
        self.assertEqual(res_warn.status, "WARN")
        self.assertEqual(res_warn.metrics["n_capable_blends"], 1)
        self.assertEqual(res_warn.metrics["required_cone_arcsec"], 210.0)
        self.assertEqual(res_warn.metrics["aperture_radius_arcsec"], 84.0)
        self.assertEqual(res_warn.metrics["top_neighbor_source_id"], 1002)
        self.assertGreater(res_warn.metrics["dilution_factor"], 1.05)

        # Narrow queried cone downgrades empty-neighbor PASS to WARN.
        res_narrow = pixel_vet.check_gaia_blend_budget(
            target_tmag=7.2,
            observed_depth_ppm=4500.0,
            neighbors=[],
            queried_cone_arcsec=60.0,
        )
        self.assertEqual(res_narrow.status, "WARN")

    def test_multi_aperture_and_sky_ring_pass_dipole_and_sky_drop(self):
        rng = np.random.default_rng(404)
        # 1. Clean on-target PSF transit -> PASS.
        t, cube_clean = _simulate_tpf_cube(
            rng=rng,
            n_times=240,
            n_rows=11,
            n_cols=11,
            target_col=5.0,
            target_row=5.0,
            eclipse_col=5.0,
            eclipse_row=5.0,
            target_flux=1e5,
            dip_amp_flux=400.0,
            pixel_noise_sigma=2.0,
            t0_btjd=1830.0,
            duration_hours=10.0,
        )
        res_clean = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube_clean,
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=10.0,
            target_col=5.0,
            target_row=5.0,
        )
        self.assertEqual(res_clean.status, "PASS")
        self.assertGreater(res_clean.metrics["depth_1x1_ppm"], 2000.0)
        self.assertGreater(res_clean.metrics["depth_3x3_ppm"], 2000.0)
        self.assertLess(res_clean.metrics["outer_ring_snr_drop"], 2.5)

        # 2. Core pointing-jitter dipole (TIC 232612846): center pixel drops while
        # adjacent pixel rises equally so 3x3 sum is <= 0 -> FAIL.
        cube_dip = cube_clean.copy()
        in_m = np.abs(t - 1830.0) <= 0.5 * (10.0 / 24.0)
        # Reset cube to constant baseline + noise, then inject pure dipole in core.
        t2, base_cube = _simulate_tpf_cube(
            rng=rng,
            n_times=240,
            n_rows=11,
            n_cols=11,
            target_col=5.0,
            target_row=5.0,
            dip_amp_flux=0.0,
            pixel_noise_sigma=2.0,
            t0_btjd=1830.0,
            duration_hours=10.0,
        )
        cube_dip = base_cube.copy()
        cube_dip[in_m, 5, 5] -= 120.0
        cube_dip[in_m, 6, 5] += 130.0  # net 3x3 flux rises slightly -> depth_3x3 <= 0
        res_dip = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube_dip,
            time_btjd=t2,
            t0_btjd=1830.0,
            duration_hours=10.0,
            target_col=5.0,
            target_row=5.0,
        )
        self.assertEqual(res_dip.status, "FAIL")
        self.assertGreater(res_dip.metrics["depth_1x1_ppm"], 500.0)
        self.assertLessEqual(res_dip.metrics["depth_3x3_ppm"], 0.0)

        # 3. Uniform sky-background drop (TIC 174196657): all pixels drop uniformly -> FAIL.
        cube_sky = base_cube.copy()
        cube_sky += 200.0  # positive sky floor
        cube_sky[in_m, :, :] -= 20.0  # uniform -20 e-/s sky drop everywhere
        res_sky = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube_sky,
            time_btjd=t2,
            t0_btjd=1830.0,
            duration_hours=10.0,
            target_col=5.0,
            target_row=5.0,
        )
        self.assertEqual(res_sky.status, "FAIL")
        self.assertGreater(res_sky.metrics["ratio_5x5_to_1x1"], 4.0)
        self.assertGreaterEqual(res_sky.metrics["outer_ring_snr_drop"], 3.0)

        # Saturated star downgrades FAIL to WARN.
        res_sat = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube_sky,
            time_btjd=t2,
            t0_btjd=1830.0,
            duration_hours=10.0,
            target_col=5.0,
            target_row=5.0,
            is_saturated=True,
        )
        self.assertEqual(res_sat.status, "WARN")

    def test_comoving_field_centroid_pass_static_field_and_fail_global_drift(self):
        rng = np.random.default_rng(505)
        n_times, n_rows, n_cols = 240, 11, 11
        t0, dur_h = 1830.0, 12.0
        t = np.linspace(t0 - 2.5, t0 + 2.5, n_times)
        in_m = np.abs(t - t0) <= 0.5 * (dur_h / 24.0)
        cols, rows = np.meshgrid(np.arange(n_cols, dtype=float), np.arange(n_rows, dtype=float))
        prf = pixel_vet.GaussianPrfModel()

        # Case 1: Target shifts slightly while bright field star at (9, 8) stays static -> PASS.
        cube_static = np.zeros((n_times, n_rows, n_cols), dtype=float)
        base_tgt = 5e4 * prf.evaluate(cols, rows, 5.1, 5.0)
        shifted_tgt = 5e4 * prf.evaluate(cols, rows, 5.1 + 0.012, 5.0)
        field_star = 3e4 * prf.evaluate(cols, rows, 9.0, 8.0)
        for i in range(n_times):
            cube_static[i] = (shifted_tgt if in_m[i] else base_tgt) + field_star + 50.0
        cube_static += rng.normal(0.0, 1.5, size=cube_static.shape)

        res_static = pixel_vet.check_comoving_field_centroid(
            flux_cube=cube_static,
            time_btjd=t,
            t0_btjd=t0,
            duration_hours=dur_h,
            target_col=5.1,
            target_row=5.0,
        )
        self.assertEqual(res_static.status, "PASS")
        self.assertGreaterEqual(res_static.metrics["n_field_stars"], 1)

        # Case 2: Global spacecraft attitude drift (TIC 236062374): BOTH target and field star
        # shift by the exact same vector (-0.010, +0.004) pix during the event -> FAIL.
        cube_drift = np.zeros((n_times, n_rows, n_cols), dtype=float)
        dx_d, dy_d = -0.010, 0.004
        for i in range(n_times):
            sx = dx_d if in_m[i] else 0.0
            sy = dy_d if in_m[i] else 0.0
            cube_drift[i] = (
                5e4 * prf.evaluate(cols, rows, 5.1 + sx, 5.0 + sy)
                + 3e4 * prf.evaluate(cols, rows, 9.0 + sx, 8.0 + sy)
                + 50.0
            )
        cube_drift += rng.normal(0.0, 1.5, size=cube_drift.shape)

        res_drift = pixel_vet.check_comoving_field_centroid(
            flux_cube=cube_drift,
            time_btjd=t,
            t0_btjd=t0,
            duration_hours=dur_h,
            target_col=5.1,
            target_row=5.0,
        )
        self.assertEqual(res_drift.status, "FAIL")
        self.assertGreater(res_drift.metrics["target_shift_pix"], 0.004)
        self.assertGreater(res_drift.metrics["cosine_similarity"], 0.85)
        self.assertBetween(res_drift.metrics["magnitude_ratio"], 0.5, 2.0)

    def test_multi_aperture_ignores_transient_cosmic_ray_nans_and_dead_corners(self):
        rng = np.random.default_rng(515)
        t, cube = _simulate_tpf_cube(
            rng=rng,
            n_times=240,
            n_rows=11,
            n_cols=11,
            target_col=5.0,
            target_row=5.0,
            eclipse_col=5.0,
            eclipse_row=5.0,
            target_flux=1e5,
            dip_amp_flux=1000.0,  # 10,000 ppm transit
            pixel_noise_sigma=1.5,
            t0_btjd=1830.0,
            duration_hours=10.0,
        )
        # Permanently dead SPOC border pixel inside 5x5 box (corner [3, 3]).
        cube[:, 3, 3] = np.nan
        # Transient cosmic-ray NaNs on the bright central star pixel during mid-transit.
        mid_idx = np.where(np.abs(t - 1830.0) <= 0.1)[0][:3]
        cube[mid_idx, 5, 5] = np.nan

        res = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube,
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=10.0,
            target_col=5.0,
            target_row=5.0,
        )
        self.assertEqual(res.status, "PASS")
        # 3x3 and 5x5 depths must stay close to 1x1 (~10,000 ppm), NOT inflated by treating NaN as 0.
        self.assertAlmostEqual(
            res.metrics["depth_3x3_ppm"],
            res.metrics["depth_1x1_ppm"],
            delta=0.15 * res.metrics["depth_1x1_ppm"],
        )
        self.assertAlmostEqual(
            res.metrics["depth_5x5_ppm"],
            res.metrics["depth_1x1_ppm"],
            delta=0.15 * res.metrics["depth_1x1_ppm"],
        )

    def test_m3_low_depth_dipole_core_brightening_lc_tpf_mismatch_and_red_noise_flexure(self):
        """Regression tests for M3: 3 multi-aperture FP blind spots + red-noise DVA flexure calibration."""
        rng = np.random.default_rng(707)
        t0, dur_h = 1830.0, 10.0
        t, base_cube = _simulate_tpf_cube(
            rng=rng,
            n_times=240,
            n_rows=11,
            n_cols=11,
            target_col=5.0,
            target_row=5.0,
            target_flux=1e5,
            dip_amp_flux=0.0,
            pixel_noise_sigma=1.5,
            t0_btjd=t0,
            duration_hours=dur_h,
        )
        in_m = np.abs(t - t0) <= 0.5 * (dur_h / 24.0)

        # 1) Low-depth core dipole (models TIC 470017283 S24: depth_1x1 ~ +350 ppm < 500, depth_3x3 < 0) -> FAIL.
        cube_low_dip = base_cube.copy()
        cube_low_dip[in_m, 5, 5] -= 10.0   # ~350 ppm drop in 1x1
        cube_low_dip[in_m, 6, 5] += 80.0   # net 3x3 brightens -> depth_3x3 < 0
        res_low_dip = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube_low_dip, time_btjd=t, t0_btjd=t0, duration_hours=dur_h, target_col=5.0, target_row=5.0
        )
        self.assertEqual(res_low_dip.status, "FAIL")

        # 2) Core brightening (models TIC 193252158 S36: depth_1x1 <= 0 and depth_3x3 <= 0) -> FAIL.
        cube_bright = base_cube.copy()
        cube_bright[in_m, 5, 5] += 50.0
        res_bright = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube_bright, time_btjd=t, t0_btjd=t0, duration_hours=dur_h, target_col=5.0, target_row=5.0
        )
        self.assertEqual(res_bright.status, "FAIL")

        # 3) LC-vs-TPF >5x depth mismatch (models TIC 232612846 S16 t1757.54: reported 12000 ppm vs TPF 3x3 ~ 350 ppm) -> FAIL.
        t_tiny, cube_tiny = _simulate_tpf_cube(
            rng=rng,
            n_times=240,
            n_rows=11,
            n_cols=11,
            target_col=5.0,
            target_row=5.0,
            eclipse_col=5.0,
            eclipse_row=5.0,
            target_flux=1e5,
            dip_amp_flux=35.0,  # ~350 ppm in TPF
            pixel_noise_sigma=1.5,
            t0_btjd=t0,
            duration_hours=dur_h,
        )
        res_mismatch = pixel_vet.check_multi_aperture_and_sky_ring(
            flux_cube=cube_tiny,
            time_btjd=t_tiny,
            t0_btjd=t0,
            duration_hours=dur_h,
            target_col=5.0,
            target_row=5.0,
            reported_depth_ppm=12000.0,
        )
        self.assertEqual(res_mismatch.status, "FAIL")

        # 4) Smooth thermal/DVA sinusoidal flexure over 5 days (small amplitude 0.0007 px)
        # must PASS under red-noise-aware block SE (no false kill on bright real planets).
        cols, rows = np.meshgrid(np.arange(11, dtype=float), np.arange(11, dtype=float))
        prf = pixel_vet.GaussianPrfModel()
        cube_dva = np.zeros((240, 11, 11), dtype=float)
        for i, ti in enumerate(t):
            dva = 0.0007 * np.sin(2.0 * np.pi * (ti - t[0]) / 4.0)
            cube_dva[i] = (
                5e4 * prf.evaluate(cols, rows, 5.0 + dva, 5.0)
                + 3e4 * prf.evaluate(cols, rows, 9.0 + dva, 8.0)
                + 50.0
            )
        cube_dva += rng.normal(0.0, 1.0, size=cube_dva.shape)
        res_dva = pixel_vet.check_comoving_field_centroid(
            flux_cube=cube_dva, time_btjd=t, t0_btjd=t0, duration_hours=dur_h, target_col=5.0, target_row=5.0
        )
        self.assertNotEqual(res_dva.status, "FAIL")

    def test_multi_aperture_noisy_shallow_transit_and_all_nan_cadences(self):
        """Shallow noisy real transits must not false-kill on noise-induced <=0 depths; all-NaN cadences emit zero warnings."""
        import warnings

        prf = pixel_vet.GaussianPrfModel()
        cols, rows = np.meshgrid(np.arange(11, dtype=float), np.arange(11, dtype=float))
        stamp = prf.evaluate(cols, rows, 5.0, 5.0)
        t = np.arange(1900.0, 1927.0, 0.5 / 24.0)
        in_m = np.abs(t - 1913.0) <= 0.15

        n_fails = 0
        for seed in range(25):
            rng_s = np.random.default_rng(seed)
            cube = 100.0 + 5000.0 * stamp[None, :, :] + rng_s.normal(0.0, 2.5, size=(t.size, 11, 11))
            cube[in_m] -= 0.0003 * 5000.0 * stamp[None, :, :]
            res = pixel_vet.check_multi_aperture_and_sky_ring(
                flux_cube=cube,
                time_btjd=t,
                t0_btjd=1913.0,
                duration_hours=7.2,
                target_col=5.0,
                target_row=5.0,
                reported_depth_ppm=300.0,
            )
            if res.status == "FAIL":
                n_fails += 1
        self.assertEqual(n_fails, 0)

        # All-NaN cadences must not emit RuntimeWarning ("Mean of empty slice" / "All-NaN slice").
        cube_nan = 100.0 + 5000.0 * stamp[None, :, :] + np.random.default_rng(3).normal(0.0, 1.0, size=(t.size, 11, 11))
        cube_nan[10:20, :, :] = np.nan
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", RuntimeWarning)
            pixel_vet.check_multi_aperture_and_sky_ring(cube_nan, t, 1913.0, 7.2, 5.0, 5.0)
            pixel_vet.check_comoving_field_centroid(cube_nan, t, 1913.0, 7.2, 5.0, 5.0)
        self.assertEqual(len(rec), 0)


if __name__ == "__main__":
    absltest.main()
