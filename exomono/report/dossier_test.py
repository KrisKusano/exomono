"""Offline unit tests for `exomono.report.dossier`."""

from __future__ import annotations

from pathlib import Path

from absl.testing import absltest
import numpy as np
from PIL import Image

from exomono.constants import FLAG_DESAT
from exomono.data.gaia_dr4 import GaiaNeighbor
from exomono.vet.physics import compute_period_posterior, mandel_agol_quad_flux
from exomono.vet.schema import CheckResult
from exomono.report.dossier import (
    BANDPASS_EFFECTIVE_NM,
    DossierData,
    _quad_ld_band_coeffs,
    build_candidate_dossier,
    build_triage_index_html,
    compute_chromaticity_predictions,
    compute_companion_mass_limit_curve,
    render_four_panel_png,
)


class DossierTest(absltest.TestCase):
    def test_chromaticity_planet_near_achromatic_vs_blended_eb_strong_color(self):
        preds = compute_chromaticity_predictions(
            depth_ppm=4000.0,
            host_teff_k=5800.0,
            companion_teff_k=3500.0,
            blend_flux_fraction_tess=0.30,
            impact_parameter_b=0.3,
        )
        by_band = {p.band_name: p for p in preds}
        self.assertEqual(set(by_band.keys()), {"g'", "r'", "i'", "z'", "T"})

        # Non-circular check against Mandel-Agol (2002) central transit physics:
        # At b=0.3 (central), stronger limb darkening in g' yields DEEPER planet transit in g'
        # than in TESS T, and shallower in z' (g' > T > z').
        self.assertGreater(by_band["g'"].planet_depth_ppm, by_band["T"].planet_depth_ppm)
        self.assertGreater(by_band["T"].planet_depth_ppm, by_band["z'"].planet_depth_ppm)
        k_ref = float(np.sqrt(4000.0 * 1e-6))
        u1_g, u2_g = _quad_ld_band_coeffs(BANDPASS_EFFECTIVE_NM["g'"], 5800.0)
        u1_t, u2_t = _quad_ld_band_coeffs(BANDPASS_EFFECTIVE_NM["T"], 5800.0)
        expected_ratio = (1.0 - float(mandel_agol_quad_flux(np.array([0.3]), k_ref, u1_g, u2_g)[0])) / (
            1.0 - float(mandel_agol_quad_flux(np.array([0.3]), k_ref, u1_t, u2_t)[0])
        )
        self.assertAlmostEqual(
            by_band["g'"].planet_depth_ppm / by_band["T"].planet_depth_ppm,
            expected_ratio,
            places=6,
        )

        # Planet depth varies smoothly (~5-10%) across g' -> z' (limb darkening only)
        pl_span_pct = abs(
            by_band["z'"].planet_rel_change_pct - by_band["g'"].planet_rel_change_pct
        )
        self.assertLess(pl_span_pct, 12.0)

        # Blended cooler EB shifts strongly redward from g' to z' (> 25% span)
        eb_span_pct = abs(by_band["z'"].eb_rel_change_pct - by_band["g'"].eb_rel_change_pct)
        self.assertGreater(eb_span_pct, 25.0)
        self.assertLess(by_band["g'"].delta_depth_over_depth, -0.20)
        self.assertGreater(by_band["z'"].delta_depth_over_depth, 0.05)

    def test_render_four_panel_png_dossier_html_md_and_triage_index(self):
        tmpdir = Path(self.create_tempdir().full_path)

        t0 = 1900.0
        dur_h = 20.0
        depth_ppm = 4000.0
        time = np.linspace(1896.0, 1904.0, 200)
        z = np.abs(time - t0) / (0.5 * dur_h / 24.0)
        model = mandel_agol_quad_flux(z, k=np.sqrt(depth_ppm * 1e-6), u1=0.35, u2=0.25)
        rng = np.random.default_rng(7)
        detrended = model + rng.normal(0.0, 2e-4, size=time.size)
        raw = detrended * (1.0 + 0.003 * np.sin(0.6 * (time - t0)))
        err = np.full_like(time, 2e-4)
        quality = np.zeros_like(time, dtype=np.int64)
        quality[10] = FLAG_DESAT

        yy, xx = np.mgrid[0:11, 0:11]
        diff_img = 120.0 * np.exp(-0.5 * (((xx - 5.05) ** 2 + (yy - 4.95) ** 2) / 0.9**2))
        diff_img += rng.normal(0.0, 0.5, size=diff_img.shape)

        post, _ = compute_period_posterior(
            t14_hours=dur_h,
            t14_err_hours=0.5,
            depth_ppm=depth_ppm,
            k=np.sqrt(depth_ppm * 1e-6),
            b_est=0.3,
            rho_star_cgs=0.5,
            rho_star_err_cgs=0.05,
            observed_times_btjd=np.linspace(1885.0, 1912.0, 500),
            local_noise_ppm=200.0,
            t0_btjd=t0,
            n_grid=120,
            n_ecc_draws=100,
        )
        mass_curve = compute_companion_mass_limit_curve(
            host_mass_msun=1.0,
            parallax_mas=8.0,
            rv_upper_semi_amp_ms=150.0,
            astro_upper_a0_mas=0.2,
            archival_summary="ZTF+ASAS-SN exclude P < 120 d",
        )
        neighbors = [
            GaiaNeighbor(
                source_id=101,
                ra_deg=292.17,
                dec_deg=53.49,
                ra_deg_at_epoch=292.17,
                dec_deg_at_epoch=53.49,
                phot_g_mean_mag=12.5,
                delta_g_mag=2.1,
                separation_arcsec=24.0,
            )
        ]

        png_path = tmpdir / "cand1_4panel.png"
        render_four_panel_png(
            output_path=png_path,
            candidate_id="cand1",
            t0_btjd=t0,
            duration_hours=dur_h,
            depth_ppm=depth_ppm,
            time_btjd=time,
            raw_flux=raw,
            detrended_flux=detrended,
            flux_err=err,
            model_flux=model,
            quality=quality,
            momentum_dump_times=[float(time[10])],
            diff_image=diff_img,
            target_col=5.0,
            target_row=5.0,
            centroid_col=5.05,
            centroid_row=4.95,
            centroid_err_col=0.04,
            centroid_err_row=0.04,
            gaia_neighbors=neighbors,
            period_posterior=post,
            p_circular_days=410.0,
            duotransit_aliases=[240.0, 480.0],
            mass_limit_curve=mass_curve,
        )
        self.assertTrue(png_path.exists())
        with Image.open(png_path) as im:
            w, h = im.size
            self.assertGreaterEqual(w, 1200)
            self.assertGreaterEqual(h, 800)

        checks = [
            CheckResult(
                name="difference_image_centroid",
                status="PASS",
                score=0.98,
                metrics={"centroid_offset_sigma": 0.42, "n_in_cadences": 14},
                explanation="On-target centroid.",
            ),
            CheckResult(
                name="fpp_indicative",
                status="WARN",
                score=0.75,
                metrics={
                    "fpp_p50": 0.008,
                    "nfpp_p50": 0.0002,
                    "validation_tier": "FPP_INDICATIVE",
                },
                explanation="Requires RV mass confirmation.",
            ),
        ]

        d1 = DossierData(
            candidate_id="cand1",
            tic_id=298663873,
            gaia_dr4_source_id=12345678901234,
            sector=20,
            discovery_mode="mode_b_blind",
            ra_deg=292.167,
            dec_deg=53.487,
            t0_btjd=t0,
            duration_hours=dur_h,
            depth_ppm=depth_ppm,
            snr_red=18.5,
            period_p16_days=post.p16_days,
            period_p50_days=post.p50_days,
            period_p84_days=post.p84_days,
            predicted_followup_windows=[(t0 + post.p16_days, t0 + post.p84_days)],
            checks=checks,
            four_panel_png_path=png_path.name,
        )
        res = build_candidate_dossier(d1, tmpdir)
        html_text = Path(res.html_path).read_text(encoding="utf-8")
        md_text = Path(res.markdown_path).read_text(encoding="utf-8")
        self.assertIn("metrics.difference_image_centroid.centroid_offset_sigma", html_text)
        self.assertIn("metrics.fpp_indicative.fpp_p50", html_text)
        self.assertIn("FPP_INDICATIVE", html_text)
        self.assertIn("light-cancellation", html_text.lower())
        self.assertIn("cand1_4panel.png", html_text)
        self.assertIn("metrics.difference_image_centroid.centroid_offset_sigma=0.42", md_text)

        d2 = DossierData(
            candidate_id="cand2_fail",
            tic_id=999,
            t0_btjd=1910.0,
            duration_hours=12.0,
            depth_ppm=25000.0,
            snr_red=30.0,
            checks=[
                CheckResult(
                    name="transit_fit_morphology",
                    status="FAIL",
                    score=0.0,
                    metrics={"rp_rjup": 3.1},
                    explanation="Too big.",
                )
            ],
            aggregate_status="FAIL",
        )
        idx_path = build_triage_index_html(
            [(d2, "cand2_fail_dossier.html"), (d1, "cand1_dossier.html")],
            tmpdir / "index.html",
        )
        idx_html = idx_path.read_text(encoding="utf-8")
        # WARN candidate must rank before FAIL candidate even though FAIL has higher snr_red
        self.assertLess(idx_html.index("cand1_dossier.html"), idx_html.index("cand2_fail_dossier.html"))

    def test_html_xss_autoescaping_for_dossier_and_triage_index(self):
        tmpdir = Path(self.create_tempdir().full_path)
        xss_cand = "cand_<script>alert(1)</script>"
        d_xss = DossierData(
            candidate_id=xss_cand,
            tic_id=111222,
            t0_btjd=1900.0,
            duration_hours=10.0,
            depth_ppm=2000.0,
            checks=[
                CheckResult(
                    name="host_classification",
                    status="WARN",
                    score=0.5,
                    metrics={"logg": 3.8},
                    explanation='Unsafe <img src=x onerror="alert(2)"> text.',
                )
            ],
            aggregate_status="WARN",
        )
        # Note: Windows filenames cannot contain '<' or '>' so render into safe filename?
        # Wait: build_candidate_dossier uses f"{candidate_id}_dossier.html", so pass XSS inside explanation
        # for filesystem write and verify XSS candidate_id in build_triage_index_html!
        d_safe_name = d_xss.model_copy(update={"candidate_id": "cand_xss_expl"})
        res = build_candidate_dossier(d_safe_name, tmpdir)
        html_text = Path(res.html_path).read_text(encoding="utf-8")
        self.assertNotIn("<img src=x", html_text)
        self.assertIn("&lt;img src=x", html_text)

        idx_path = build_triage_index_html([(d_xss, "cand_xss_expl_dossier.html")], tmpdir / "index.html")
        idx_html = idx_path.read_text(encoding="utf-8")
        self.assertNotIn("<script>alert(1)</script>", idx_html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", idx_html)

    def test_render_four_panel_png_blinded_title_override(self):
        tmpdir = Path(self.create_tempdir().full_path)
        png_out = render_four_panel_png(
            output_path=tmpdir / "blind_0001_4panel.png",
            candidate_id="modea_tic298663873_s14_t1812.00",
            t0_btjd=1812.0,
            duration_hours=12.0,
            depth_ppm=3000.0,
            title_override="Blinded Candidate Diagnostic: BLIND-CAND-0001",
            dpi=72,
        )
        self.assertTrue(png_out.is_file())
        raw_bytes = png_out.read_bytes()
        self.assertTrue(raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(raw_bytes), 5000)


if __name__ == "__main__":
    absltest.main()
