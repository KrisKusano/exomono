"""Unit tests for instrumental and systematic vetting checks (Phase 3a)."""

from __future__ import annotations

from absl.testing import absltest
import numpy as np

from exomono import config
from exomono import constants
from exomono.data.archives import SkyBoTMatch
from exomono.vet import instrumental
from exomono.vet.schema import aggregate_status


class InstrumentalVetTest(absltest.TestCase):
    def test_clean_transit_passes_all_instrumental_checks(self):
        rng = np.random.default_rng(101)
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        q = np.zeros(t.size, dtype=np.int64)
        bkg = 100.0 + rng.normal(0.0, 2.0, size=t.size)
        pos1 = rng.normal(0.0, 0.01, size=t.size)
        pos2 = rng.normal(0.0, 0.01, size=t.size)

        r_ccd = instrumental.check_ccd_coincidence(
            t0_btjd=1830.76,
            sector=19,
            camera=2,
            ccd=3,
            batch_events=[
                instrumental.CcdEvent(
                    tic_id=298663873, sector=19, camera=2, ccd=3, t0_btjd=1830.76
                ),
                instrumental.CcdEvent(
                    tic_id=111111, sector=19, camera=2, ccd=3, t0_btjd=1822.10
                ),
            ],
            target_tic_id=298663873,
        )
        r_ast = instrumental.check_asteroid_crossing(
            t0_btjd=1830.76, target_tmag=8.5, matches=[]
        )
        r_qual = instrumental.check_quality_and_pointing(
            time_btjd=t,
            t0_btjd=1830.76,
            duration_hours=24.0,
            quality=q,
            sap_bkg=bkg,
            pos_corr1=pos1,
            pos_corr2=pos2,
        )
        r_sat = instrumental.check_saturated_star_guard(tmag=8.5)
        r_ap = instrumental.check_multi_aperture_depth(
            {
                "PDCSAP": (4500.0, 150.0),
                "SAP": (4420.0, 180.0),
                "QLP": (4610.0, 220.0),
            }
        )

        self.assertEqual(r_ccd.status, "PASS")
        self.assertEqual(r_ast.status, "PASS")
        self.assertEqual(r_qual.status, "PASS")
        self.assertEqual(r_sat.status, "PASS")
        self.assertEqual(r_ap.status, "PASS")
        self.assertEqual(aggregate_status([r_ccd, r_ast, r_qual, r_sat, r_ap]), "PASS")

    def test_ccd_wide_systematic_kills_candidate(self):
        events = [
            instrumental.CcdEvent(
                tic_id=100 + i,
                sector=19,
                camera=1,
                ccd=4,
                t0_btjd=1825.0 + 0.03 * i,
            )
            for i in range(6)
        ]
        hist = instrumental.build_ccd_coincidence_histogram(events, bin_width_days=0.25)
        self.assertNotEmpty(hist)
        self.assertGreaterEqual(max(b.distinct_tic_count for b in hist), 5)

        res = instrumental.check_ccd_coincidence(
            t0_btjd=1825.05,
            sector=19,
            camera=1,
            ccd=4,
            batch_events=events,
            target_tic_id=100,
        )
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.metrics["coincident_other_stars"], 5)

    def test_background_annulus_asteroid_kills_candidate(self):
        bright_bkg_ast = SkyBoTMatch(
            name="(4) Vesta",
            object_class="MB>Inner",
            ra_deg=277.95,
            dec_deg=56.66,
            separation_arcsec=110.0,
            vmag=7.5,
            in_background_annulus=True,
        )
        res = instrumental.check_asteroid_crossing(
            t0_btjd=1830.76, target_tmag=9.5, matches=[bright_bkg_ast]
        )
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.metrics["n_background_matches"], 1)

        faint_ap_ast = SkyBoTMatch(
            name="(99999) Faint",
            object_class="MB>Outer",
            ra_deg=277.94,
            dec_deg=56.65,
            separation_arcsec=35.0,
            vmag=17.5,
            in_background_annulus=False,
        )
        res_warn = instrumental.check_asteroid_crossing(
            t0_btjd=1830.76, target_tmag=9.5, matches=[faint_ap_ast]
        )
        self.assertEqual(res_warn.status, "WARN")

    def test_multi_epoch_asteroid_preserves_background_annulus_hit(self):
        """Regression test: aperture hit at midpoint must not overwrite ingress annulus hit."""

        class _FakeArchiveClient:
            def query_skybot_asteroids(
                self,
                ra_deg: float,
                dec_deg: float,
                epoch_jd: float,
                aperture_radius_arcsec: float,
                background_annulus_arcsec: float,
            ) -> list[SkyBoTMatch]:
                if epoch_jd < constants.BTJD_OFFSET + 1830.0:
                    return [
                        SkyBoTMatch(
                            name="(1) Ceres",
                            object_class="MB",
                            ra_deg=ra_deg,
                            dec_deg=dec_deg,
                            separation_arcsec=90.0,
                            vmag=12.0,
                            in_background_annulus=True,
                        )
                    ]
                return [
                    SkyBoTMatch(
                        name="(1) Ceres",
                        object_class="MB",
                        ra_deg=ra_deg,
                        dec_deg=dec_deg,
                        separation_arcsec=20.0,
                        vmag=12.0,
                        in_background_annulus=False,
                    )
                ]

        res = instrumental.check_asteroid_crossing(
            t0_btjd=1830.0,
            target_tmag=9.5,
            archive_client=_FakeArchiveClient(),  # type: ignore[arg-type]
            ra_deg=277.94,
            dec_deg=56.65,
            duration_hours=6.0,
        )
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.metrics["n_background_matches"], 1)
        self.assertEqual(res.metrics["n_aperture_matches"], 1)

    def test_momentum_dump_bit6_kills_candidate(self):
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        q = np.zeros(t.size, dtype=np.int64)
        # Inject Bit 6 (Desat = 32) 30 minutes before ingress of a 6-hr dip at 1830.0.
        dump_idx = int(np.argmin(np.abs(t - (1830.0 - 0.14))))
        q[dump_idx] = instrumental.FLAG_DESAT

        res = instrumental.check_quality_and_pointing(
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=6.0,
            quality=q,
            cfg=config.VettingConfig(momentum_dump_buffer_hours=2.0),
        )
        self.assertEqual(res.status, "FAIL")
        self.assertLessEqual(res.metrics["nearest_desat_hours"], 2.0)

    def test_background_spike_and_pointing_excursion_kill_candidate(self):
        rng = np.random.default_rng(202)
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        bkg = 100.0 + rng.normal(0.0, 1.5, size=t.size)
        in_tr = np.abs(t - 1830.0) <= 0.25
        bkg[in_tr] += 25.0  # >10-sigma scattered-light / Earth-glint spike

        res_bkg = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1830.0, duration_hours=12.0, sap_bkg=bkg
        )
        self.assertEqual(res_bkg.status, "FAIL")
        self.assertGreater(res_bkg.metrics["sap_bkg_zscore"], 5.0)

        # Pointing excursion during transit produces FAIL.
        pos1 = rng.normal(0.0, 0.01, size=t.size)
        pos2 = rng.normal(0.0, 0.01, size=t.size)
        pos1[in_tr] += 0.25
        res_pt = instrumental.check_quality_and_pointing(
            time_btjd=t,
            t0_btjd=1830.0,
            duration_hours=12.0,
            pos_corr1=pos1,
            pos_corr2=pos2,
        )
        self.assertEqual(res_pt.status, "FAIL")
        self.assertGreater(res_pt.metrics["pointing_zscore"], 5.0)

        # Orbit-edge proximity WITH full ingress/egress coverage produces WARN.
        res_edge = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1816.3, duration_hours=6.0
        )
        self.assertEqual(res_edge.status, "WARN")
        self.assertLess(res_edge.metrics["min_orbit_edge_days"], 0.5)

        # Extreme orbit-edge dip truncated by boundary (< 0.0 d) produces hard FAIL.
        res_trunc = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1816.05, duration_hours=6.0
        )
        self.assertEqual(res_trunc.status, "FAIL")
        self.assertLess(res_trunc.metrics["min_orbit_edge_days"], 0.0)

        # Extreme orbit-edge dip (< 0.25 d) missing ingress coverage produces hard FAIL.
        t_partial = t[~((t >= 1816.17) & (t <= 1816.25))]
        res_edge_gap = instrumental.check_quality_and_pointing(
            time_btjd=t_partial, t0_btjd=1816.30, duration_hours=6.0
        )
        self.assertEqual(res_edge_gap.status, "FAIL")
        self.assertLess(res_edge_gap.metrics["min_orbit_edge_days"], 0.25)

    def test_coarse_point_and_continuous_straylight_fail_while_partial_straylight_warns(self):
        t = np.arange(1816.0, 1843.0, 30.0 / 1440.0)
        in_tr = np.abs(t - 1830.0) <= 0.25

        q_coarse = np.zeros(t.size, dtype=np.int64)
        q_coarse[in_tr] = constants.FLAG_COARSE_POINT
        res_coarse = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1830.0, duration_hours=12.0, quality=q_coarse
        )
        self.assertEqual(res_coarse.status, "FAIL")

        # Continuous straylight (>= 90% in-transit) is now a hard FAIL (Campaign 3 Phase 0).
        q_stray_full = np.zeros(t.size, dtype=np.int64)
        q_stray_full[in_tr] = constants.FLAG_STRAYLIGHT
        res_stray_full = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1830.0, duration_hours=12.0, quality=q_stray_full
        )
        self.assertEqual(res_stray_full.status, "FAIL")
        self.assertGreaterEqual(res_stray_full.metrics["straylight_frac"], 0.9)

        # Partial straylight (50%-89% in-transit) remains WARN.
        in_idx = np.flatnonzero(in_tr)
        q_stray_part = np.zeros(t.size, dtype=np.int64)
        q_stray_part[in_idx[: int(0.65 * in_idx.size)]] = constants.FLAG_STRAYLIGHT
        res_stray_part = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1830.0, duration_hours=12.0, quality=q_stray_part
        )
        self.assertEqual(res_stray_part.status, "WARN")

        # Continuous QLP Bit 30 (LowPrecision / straylight >= 75%) produces hard FAIL.
        q_qlp = np.zeros(t.size, dtype=np.int64)
        q_qlp[in_idx[: int(0.85 * in_idx.size)]] = constants.FLAG_QLP_LOW_PRECISION
        res_qlp = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1830.0, duration_hours=12.0, quality=q_qlp
        )
        self.assertEqual(res_qlp.status, "FAIL")
        self.assertGreaterEqual(res_qlp.metrics["qlp_low_precision_frac"], 0.75)

    def test_saturated_star_guard_and_multi_aperture_depth(self):
        # T = 7.2 is saturated per TESS Instrument Handbook (onset ~7.5).
        res_sat = instrumental.check_saturated_star_guard(tmag=7.2)
        self.assertEqual(res_sat.status, "WARN")
        self.assertTrue(res_sat.metrics["is_saturated"])

        res_vanished = instrumental.check_multi_aperture_depth(
            {
                "PDCSAP": (3500.0, 120.0),
                "SAP": (-50.0, 140.0),
            }
        )
        self.assertEqual(res_vanished.status, "FAIL")

        # Crowding-corrected comparison: PDCSAP=5000 ppm vs raw SAP=3000 ppm at CROWDSAP=0.6.
        res_crowded = instrumental.check_multi_aperture_depth(
            {
                "PDCSAP": (5000.0, 120.0),
                "SAP": (3000.0, 100.0),
            },
            crowdsap=0.6,
        )
        self.assertEqual(res_crowded.status, "PASS")
        self.assertAlmostEqual(res_crowded.metrics["crowdsap_applied"], 0.6)

    def test_gap_and_ramp_kills_egress_gap_desat_and_post_downlink_ramp(self):
        # Model TIC 400062984 S57: 3-day downlink gap ending 0.7 d before t0,
        # steep downward thermal ramp, and a 0.22-day gap overlapping egress
        # with Bit 6 momentum dumps at the gap boundary.
        t1 = np.arange(2855.0, 2863.3, 1.0 / 48.0)
        t2 = np.arange(2866.42, 2878.0, 1.0 / 48.0)
        t_raw = np.concatenate([t1, t2])
        q_raw = np.zeros(t_raw.size, dtype=np.int64)
        # Drop egress [2867.25, 2867.47] and fire Bit 6 desat at 2867.465.
        egress_gap = (t_raw >= 2867.25) & (t_raw <= 2867.47)
        q_raw[np.argmin(np.abs(t_raw - 2867.465))] = instrumental.FLAG_DESAT
        t_good = t_raw[~egress_gap]
        # Downward thermal ramp of -600 ppm/day on a 500 ppm dip (dur = 8.5 h).
        f_raw = 1.0 - 600e-6 * (t_good - 2866.42)
        res = instrumental.check_gap_and_ramp(
            time_btjd=t_good,
            t0_btjd=2867.12,
            duration_hours=8.5,
            depth_ppm=500.0,
            raw_flux=f_raw,
            raw_time_btjd=t_raw,
            raw_quality=q_raw,
        )
        self.assertEqual(res.status, "FAIL")
        self.assertGreaterEqual(res.metrics["max_intransit_gap_frac"], 0.35)
        self.assertTrue(res.metrics["desat_on_gap"])
        self.assertLessEqual(res.metrics["post_downlink_days"], 1.0)
        self.assertGreaterEqual(res.metrics["ramp_to_depth_ratio"], 0.25)

    def test_gap_and_ramp_passes_clean_and_flat_post_downlink_transit(self):
        # Clean continuous transit far from gaps -> PASS.
        t_clean = np.arange(1800.0, 1827.0, 1.0 / 48.0)
        f_clean = np.ones_like(t_clean)
        res_clean = instrumental.check_gap_and_ramp(
            time_btjd=t_clean,
            t0_btjd=1813.0,
            duration_hours=8.0,
            depth_ppm=2000.0,
            raw_flux=f_clean,
        )
        self.assertEqual(res_clean.status, "PASS")

        # Flat real transit sitting 0.15 d after a 2-day downlink gap (like TOI-5678 b)
        # with NO in-transit gap and flat baseline -> PASS.
        t_a = np.arange(1410.0, 1420.0, 1.0 / 48.0)
        t_b = np.arange(1422.0, 1435.0, 1.0 / 48.0)
        t_dl = np.concatenate([t_a, t_b])
        f_dl = np.ones_like(t_dl)
        res_dl = instrumental.check_gap_and_ramp(
            time_btjd=t_dl,
            t0_btjd=1422.25,
            duration_hours=4.5,
            depth_ppm=2000.0,
            raw_flux=f_dl,
        )
        self.assertEqual(res_dl.status, "PASS")

        # Inter-orbit flux step offset across a 1.1 d downlink gap with completely flat Orbit 2
        # (plus a single 5% flare in loc_oot) MUST stay within Orbit 2 and PASS with ~0 ramp.
        t_o1 = np.arange(1410.0, 1420.0, 1.0 / 48.0)
        t_o2 = np.arange(1421.1, 1434.0, 1.0 / 48.0)
        t_step = np.concatenate([t_o1, t_o2])
        f_step = np.concatenate([np.ones_like(t_o1), np.full_like(t_o2, 1.005)])
        f_step[np.argmin(np.abs(t_step - 1422.8))] = 1.055  # isolated flare at edge of loc_oot
        res_step = instrumental.check_gap_and_ramp(
            time_btjd=t_step,
            t0_btjd=1421.40,
            duration_hours=6.0,
            depth_ppm=1000.0,
            raw_flux=f_step,
        )
        self.assertEqual(res_step.status, "PASS")
        self.assertLess(res_step.metrics["ramp_to_depth_ratio"], 0.05)

        # Empty/tiny input -> WARN gracefully.
        res_empty = instrumental.check_gap_and_ramp(
            time_btjd=[], t0_btjd=1800.0, duration_hours=6.0, depth_ppm=1000.0
        )
        self.assertEqual(res_empty.status, "WARN")

    def test_red_noise_snr_kills_marginal_dip_and_is_scale_invariant(self):
        rng = np.random.default_rng(77)
        t = np.arange(1950.0, 1977.0, 1.0 / 48.0)
        noise = rng.normal(0.0, 300e-6, size=t.size)
        # Strong clean transit (3000 ppm, 8.5 h) -> PASS even if flux_err is underestimated 5x!
        f_strong = 1.0 + noise
        f_strong[np.abs(t - 1964.0) <= 0.5 * (8.5 / 24.0)] -= 3000e-6
        res_strong = instrumental.check_red_noise_snr(
            time_btjd=t,
            detrended_flux=f_strong,
            t0_btjd=1964.0,
            duration_hours=8.5,
            flux_err=np.full_like(t, 60e-6),  # 5x underestimated photometric error
            reported_snr_red=25.0,
        )
        self.assertEqual(res_strong.status, "PASS")
        self.assertGreater(res_strong.metrics["local_snr_red"], 15.0)

        # Exact scale-invariance for BOTH under- and over-estimated flux_err (0.2x, 1x, 5x).
        f_med = 1.0 + noise
        f_med[np.abs(t - 1964.0) <= 0.5 * (8.5 / 24.0)] -= 1000e-6
        res_1x = instrumental.check_red_noise_snr(
            time_btjd=t, detrended_flux=f_med, t0_btjd=1964.0, duration_hours=8.5,
            flux_err=np.full_like(t, 300e-6),
        )
        res_02x = instrumental.check_red_noise_snr(
            time_btjd=t, detrended_flux=f_med, t0_btjd=1964.0, duration_hours=8.5,
            flux_err=np.full_like(t, 60e-6),
        )
        res_5x = instrumental.check_red_noise_snr(
            time_btjd=t, detrended_flux=f_med, t0_btjd=1964.0, duration_hours=8.5,
            flux_err=np.full_like(t, 1500e-6),
        )
        self.assertEqual(res_1x.status, "PASS")
        self.assertEqual(res_02x.status, "PASS")
        self.assertEqual(res_5x.status, "PASS")
        self.assertAlmostEqual(
            res_1x.metrics["local_snr_red"], res_02x.metrics["local_snr_red"], places=5
        )
        self.assertAlmostEqual(
            res_1x.metrics["local_snr_red"], res_5x.metrics["local_snr_red"], places=5
        )

        # Marginal 5.3-sigma dip (models TIC 470017283 S24) -> FAIL.
        f_weak = 1.0 + noise
        f_weak[np.abs(t - 1964.0) <= 0.5 * (8.5 / 24.0)] -= 250e-6
        res_weak = instrumental.check_red_noise_snr(
            time_btjd=t,
            detrended_flux=f_weak,
            t0_btjd=1964.0,
            duration_hours=8.5,
            flux_err=np.full_like(t, 300e-6),
            reported_snr_red=5.3,
        )
        self.assertEqual(res_weak.status, "FAIL")
        self.assertLess(res_weak.metrics["effective_snr_red"], 6.5)

    def test_cross_pipeline_consistency_pass_and_pipeline_only_fail(self):
        rng = np.random.default_rng(606)
        t = np.arange(1900.0, 1927.0, 10.0 / 1440.0)
        in_tr = np.abs(t - 1913.0) <= 0.5 * (8.0 / 24.0)

        # Case 1: Independent QLP pipeline confirms the 3000 ppm dip -> PASS.
        f_confirm = 1.0 + rng.normal(0.0, 300e-6, size=t.size)
        f_confirm[in_tr] -= 2950e-6
        res_pass = instrumental.check_cross_pipeline_consistency(
            t0_btjd=1913.0,
            duration_hours=8.0,
            primary_depth_ppm=3000.0,
            primary_depth_err_ppm=150.0,
            primary_author="SPOC",
            secondary_time_btjd=t,
            secondary_flux=f_confirm,
            secondary_author="QLP",
        )
        self.assertEqual(res_pass.status, "PASS")
        self.assertGreater(res_pass.metrics["secondary_snr"], 10.0)
        self.assertLess(res_pass.metrics["depth_delta_sigma"], 2.0)

        # Case 2: Clean flat second pipeline with zero dip -> pipeline-only artifact FAIL.
        f_flat = 1.0 + rng.normal(0.0, 300e-6, size=t.size)
        res_fail = instrumental.check_cross_pipeline_consistency(
            t0_btjd=1913.0,
            duration_hours=8.0,
            primary_depth_ppm=3000.0,
            primary_depth_err_ppm=150.0,
            primary_author="QLP",
            secondary_time_btjd=t,
            secondary_flux=f_flat,
            secondary_author="SPOC",
        )
        self.assertEqual(res_fail.status, "FAIL")
        self.assertLess(res_fail.metrics["secondary_snr"], 2.0)
        self.assertGreaterEqual(res_fail.metrics["expected_secondary_snr"], 4.0)

        # Case 3: Missing second pipeline -> graceful WARN.
        res_na = instrumental.check_cross_pipeline_consistency(
            t0_btjd=1913.0,
            duration_hours=8.0,
            primary_depth_ppm=3000.0,
            primary_author="SPOC",
        )
        self.assertEqual(res_na.status, "WARN")
        self.assertFalse(res_na.metrics["secondary_available"])

        # Case 4: Crowded real planet (CROWDSAP=0.35: SPOC=10000 ppm vs QLP=3500 ppm at high SNR)
        # must WARN (not falsely hard-FAIL) without crowdsap, and PASS when crowdsap is provided.
        f_crowd_qlp = 1.0 + rng.normal(0.0, 200e-6, size=t.size)
        f_crowd_qlp[in_tr] -= 3500e-6
        res_crowd_warn = instrumental.check_cross_pipeline_consistency(
            t0_btjd=1913.0,
            duration_hours=8.0,
            primary_depth_ppm=10000.0,
            primary_author="SPOC",
            secondary_time_btjd=t,
            secondary_flux=f_crowd_qlp,
            secondary_author="QLP",
        )
        self.assertEqual(res_crowd_warn.status, "WARN")
        self.assertGreater(res_crowd_warn.metrics["secondary_snr"], 20.0)

        res_crowd_pass = instrumental.check_cross_pipeline_consistency(
            t0_btjd=1913.0,
            duration_hours=8.0,
            primary_depth_ppm=10000.0,
            primary_author="SPOC",
            secondary_time_btjd=t,
            secondary_flux=f_crowd_qlp,
            secondary_author="QLP",
            crowdsap=0.35,
        )
        self.assertEqual(res_crowd_pass.status, "PASS")
        self.assertAlmostEqual(res_crowd_pass.metrics["crowdsap_applied"], 0.35)

        # Case 5: Independent pipeline family preference (SPOC queries QLP/TGLC ahead of TESS-SPOC).
        requested_authors: list[tuple[str, ...]] = []

        class _FakeTessClient:
            def fetch_lightcurves(self, tic_id, authors, sectors):
                del tic_id, sectors
                requested_authors.append(tuple(authors))
                return []

        instrumental.check_cross_pipeline_consistency(
            t0_btjd=1913.0,
            duration_hours=8.0,
            primary_depth_ppm=3000.0,
            primary_author="SPOC",
            tess_client=_FakeTessClient(),
            tic_id=12345,
            sector=1,
        )
        self.assertEqual(requested_authors[0], ("QLP", "TGLC"))
        self.assertEqual(requested_authors[1], ("TESS-SPOC",))

    def test_c6a_c6b_nan_orbit_edge_and_em2_perigee_downlink_gap_ramp(self):
        """Regression tests for C6a (NaN/bad-quality trailing cadences) and C6b (0.218 d EM2 downlink gap)."""
        # C6a (models TIC 331507855 S17): trailing 2.2 d of NaN flux + severe quality must NOT mask real orbit end.
        t = np.arange(1765.0, 1789.7, 1.0 / 48.0)
        f = np.ones_like(t)
        q = np.zeros(t.size, dtype=np.int64)
        bad_tail = t > 1787.45
        f[bad_tail] = np.nan
        q[bad_tail] = constants.FLAG_SEVERE_MASK
        res_q = instrumental.check_quality_and_pointing(
            time_btjd=t, t0_btjd=1786.83, duration_hours=8.5, quality=q, flux=f
        )
        # True distance from egress (1787.01) to last valid cadence (1787.45) is ~0.44 d < 0.5 d -> WARN.
        self.assertLess(res_q.metrics["min_orbit_edge_days"], 0.5)
        self.assertIn(res_q.status, ("WARN", "FAIL"))

        # C6b (models TIC 5849443 S62/S63): 0.218 d EM2 perigee downlink gap starting 0.08 d after egress
        # with a steep pre-gap ramp (r/d >= 0.15) MUST hard-FAIL even with full ingress/egress coverage.
        t_left = np.arange(2995.0, 3007.54, 1.0 / 48.0)
        t_right = np.arange(3007.76, 3020.0, 1.0 / 48.0)  # 0.22 d perigee gap
        t_em2 = np.concatenate([t_left, t_right])
        f_em2 = np.ones_like(t_em2)
        # Downward ramp approaching the gap: -350 ppm/d over a 1500 ppm dip -> r/d ~ 0.20 >= 0.15
        ramp_mask = (t_em2 >= 3005.0) & (t_em2 <= 3007.54)
        f_em2[ramp_mask] = 1.0 - 400e-6 * (t_em2[ramp_mask] - 3005.0)
        res_em2_fail = instrumental.check_gap_and_ramp(
            time_btjd=t_em2,
            t0_btjd=3007.03,
            duration_hours=20.6,
            depth_ppm=1500.0,
            raw_flux=f_em2,
        )
        self.assertEqual(res_em2_fail.status, "FAIL")
        self.assertLess(res_em2_fail.metrics["min_downlink_days"], 0.25)

        # Flat real transit at the exact same distance from a 0.22 d gap must still PASS (no false kills!).
        res_em2_flat = instrumental.check_gap_and_ramp(
            time_btjd=t_em2,
            t0_btjd=3007.03,
            duration_hours=20.6,
            depth_ppm=1500.0,
            raw_flux=np.ones_like(t_em2),
        )
        self.assertEqual(res_em2_flat.status, "PASS")


if __name__ == "__main__":
    absltest.main()
