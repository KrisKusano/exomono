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


if __name__ == "__main__":
    absltest.main()
