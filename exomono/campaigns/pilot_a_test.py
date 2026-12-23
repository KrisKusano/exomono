"""Offline unit tests for `exomono.campaigns.pilot_a`."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest
import httpx
import numpy as np

from exomono import config
from exomono.campaigns.pilot_a import (
    _deduplicate_dr4_candidate_rows,
    _orbit_matches_known_toi,
    compute_mode_a_look_elsewhere,
    compute_tess_window_coverage_prob,
    fetch_mode_a_orbits,
    match_sectors_to_windows,
    row_to_gaia_orbit,
    run_pilot_a_sweep,
    tess_sector_btjd_interval,
)
from exomono.campaigns.pipeline_steps import compute_tpf_diff_image, render_candidate_dossier_bundle
from exomono.data.gaia_dr4 import GaiaDR4Client, GaiaNeighbor
from exomono.data.tess import TessLightCurveData, TessSectorVisibility
from exomono.detect import astrometry_predict as ap
from exomono.detect.matched_filter import inject_trapezoid_transit
from exomono.report.dossier import DossierData
from exomono.vet.physics import PeriodPosteriorResult


class PilotATest(absltest.TestCase):
    def test_look_elsewhere_trials_and_schema_aware_fetch(self):
        trials, p_raw, p_corr = compute_mode_a_look_elsewhere(snr_red=6.5, window_width_days=6.0)
        self.assertGreater(trials, 50)
        self.assertGreater(p_corr, p_raw)
        self.assertLess(p_corr, 1e-4)

        def handler(request: httpx.Request) -> httpx.Response:
            q = request.url.params.get("QUERY", "") or (request.content.decode("utf-8"))
            if "tap_schema.tables" in q:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "table_name"}],
                        "data": [["gaia_exoplanet_candidates"], ["nss_two_body_orbit"]],
                    },
                )
            if "tap_schema.columns" in q:
                cols = [
                    "source_id", "ra", "dec", "solution_type",
                    "a_thiele_innes", "a_thiele_innes_error",
                    "b_thiele_innes", "b_thiele_innes_error",
                    "f_thiele_innes", "f_thiele_innes_error",
                    "g_thiele_innes", "g_thiele_innes_error",
                    "period", "period_error", "eccentricity", "eccentricity_error",
                    "t_periastron", "t_periastron_error", "significance", "gof", "correlations",
                ]
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "column_name"}, {"name": "datatype"}, {"name": "unit"}, {"name": "description"}],
                        "data": [[c, "double", "", ""] for c in cols],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "metadata": [
                        {"name": "source_id"}, {"name": "ra"}, {"name": "dec"},
                        {"name": "solution_type"},
                        {"name": "a_thiele_innes"}, {"name": "a_thiele_innes_error"},
                        {"name": "b_thiele_innes"}, {"name": "b_thiele_innes_error"},
                        {"name": "f_thiele_innes"}, {"name": "f_thiele_innes_error"},
                        {"name": "g_thiele_innes"}, {"name": "g_thiele_innes_error"},
                        {"name": "period"}, {"name": "period_error"},
                        {"name": "eccentricity"}, {"name": "eccentricity_error"},
                        {"name": "t_periastron"}, {"name": "t_periastron_error"},
                        {"name": "significance"}, {"name": "gof"}, {"name": "correlations"},
                    ],
                    "data": [[
                        12345678901234, 292.17, 53.49, "Orbital",
                        0.0, 0.01, 0.8, 0.01, -0.8, 0.01, 0.0, 0.01,
                        220.0, 1.0, 0.0, 0.01, 0.0, 0.5, 14.2, 1.1, None,
                    ]],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            with GaiaDR4Client(http_client=hcli) as gcli:
                orbits, warns = fetch_mode_a_orbits(gcli, max_orbits=5)
        self.assertEqual(len(orbits), 1)
        self.assertEqual(warns, [])
        self.assertEqual(orbits[0].source_id, 12345678901234)

    def test_match_sectors_to_windows_does_not_drop_later_overlapping_sector(self):
        vis = [
            TessSectorVisibility(sector=3, camera=1, ccd=1, col_pix=10.0, row_pix=10.0),
            TessSectorVisibility(sector=30, camera=1, ccd=2, col_pix=10.0, row_pix=10.0),
            TessSectorVisibility(sector=57, camera=2, ccd=1, col_pix=10.0, row_pix=10.0),
        ]
        # Sector 57 ~ 1325.3 + 56 * 27.4 = 2859.7 BTJD
        win = ap.ConjunctionWindow(
            label="CONJ_A",
            conjunction_ambiguous=True,
            branch_transit_prob=0.5,
            t_conj_btjd=2870.0,
            t_conj_err_days=2.0,
            expected_duration_hours=12.0,
            expected_duration_err_hours=1.0,
            inside_gaia_baseline=False,
            in_tess_years12=False,
        )
        matched = match_sectors_to_windows(vis, [win], max_sectors=2)
        self.assertIn(57, matched)

    def test_pilot_a_end_to_end_targeted_dip_recovery_vetting_and_populated_bundle(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")

        A, B, F, G, C, H = ap.campbell_to_thiele_innes(1.0, np.radians(89.9), 0.0, np.radians(90.0))
        orbit = ap.GaiaAstrometricOrbit(
            source_id=987654321,
            tic_id=11223344,
            ra_deg=292.17,
            dec_deg=53.49,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            c_thiele_au=float(C),
            h_thiele_au=float(H),
            period_days=200.0,
            eccentricity=0.0,
            t_periastron_tcb_days=0.0,
            param_errors=[0.01, 0.01, 0.01, 0.01, 0.2, 0.005, 0.2],
        )
        pred = ap.predict_transit_windows(orbit, n_samples=2000)
        win = pred.windows[0]
        # Pick the actual TESS sector covering win.t_conj_btjd
        match_sec = next(
            s for s in range(1, 100)
            if tess_sector_btjd_interval(s)[0] <= win.t_conj_btjd <= tess_sector_btjd_interval(s)[1]
        )

        t = np.linspace(win.t_conj_btjd - 12.0, win.t_conj_btjd + 12.0, 1152)
        rng = np.random.default_rng(11)
        f = inject_trapezoid_transit(
            t,
            np.ones_like(t) + rng.normal(0.0, 2e-4, size=t.size),
            t0_btjd=win.t_conj_btjd,
            duration_hours=14.0,
            depth_ppm=4500.0,
        )
        lc = TessLightCurveData(
            tic_id=11223344,
            sector=match_sec,
            author="SPOC",
            cadence_sec=1800.0,
            time_btjd=t.tolist(),
            flux=f.tolist(),
            flux_err=[2e-4] * len(t),
            quality=[0] * len(t),
        )

        report = run_pilot_a_sweep(
            output_dir=tmpdir / "out",
            cfg=cfg,
            orbits=[orbit],
            n_mc_samples=2000,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=match_sec, camera=1, ccd=1, col_pix=100.0, row_pix=100.0)
            ],
            lc_fetcher=lambda tic, secs: [lc],
            offline=True,
        )
        self.assertEqual(report.n_orbits_passing_prob, 1)
        self.assertGreaterEqual(report.n_dip_hits, 1)
        self.assertTrue((tmpdir / "out" / "pilot_a_summary.json").exists())
        self.assertTrue((tmpdir / "out" / "pilot_a_summary.md").exists())
        parsed = json.loads((tmpdir / "out" / "pilot_a_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed["n_dip_hits"], report.n_dip_hits)
        # Verify M8: Gaia DR4 orbit metadata populated in survivor packets
        pkts_path = tmpdir / "out" / "pilot_a_survivor_packets.json"
        if pkts_path.exists():
            pkts = json.loads(pkts_path.read_text(encoding="utf-8"))
            if pkts:
                self.assertIn("gaia_orbit_period_days", pkts[0]["host_summary"])

        # Verify render_candidate_dossier_bundle accepts real TPF diff_image, neighbors, & period_posterior
        yy, xx = np.mgrid[0:11, 0:11]
        psf = np.exp(-0.5 * (((xx - 5.0) ** 2 + (yy - 5.0) ** 2) / 0.8**2))
        cube = np.ones((len(t), 11, 11)) + psf[None, :, :] * (f[:, None, None] * 1000.0)
        diff_img = compute_tpf_diff_image(cube, t, win.t_conj_btjd, 14.0)
        self.assertIsNotNone(diff_img)
        p_grid = np.geomspace(50.0, 500.0, 40)
        pdf = np.exp(-0.5 * ((np.log(p_grid) - np.log(200.0)) / 0.3) ** 2)
        pdf /= np.trapezoid(pdf, p_grid)
        cdf = np.cumsum(pdf)
        cdf /= cdf[-1]
        post = PeriodPosteriorResult(
            period_grid_days=p_grid.tolist(),
            posterior_pdf=pdf.tolist(),
            posterior_cdf=cdf.tolist(),
            p16_days=145.0,
            p50_days=200.0,
            p84_days=270.0,
            map_period_days=200.0,
        )
        d_obj = DossierData(
            candidate_id="test_full_bundle",
            tic_id=11223344,
            sector=14,
            t0_btjd=win.t_conj_btjd,
            duration_hours=14.0,
            depth_ppm=4500.0,
        )
        bun = render_candidate_dossier_bundle(
            d_obj,
            tmpdir / "bundle",
            time_btjd=t,
            raw_flux=f,
            detrended_flux=f,
            flux_err=np.full_like(t, 2e-4),
            diff_image=diff_img,
            centroid_col=5.01,
            centroid_row=4.99,
            gaia_neighbors=[
                GaiaNeighbor(
                    source_id=123,
                    ra_deg_at_epoch=292.171,
                    dec_deg_at_epoch=53.491,
                    separation_arcsec=12.0,
                    delta_g_mag=3.2,
                )
            ],
            period_posterior=post,
        )
        self.assertTrue(Path(bun["png_path"]).exists())
        self.assertGreater(Path(bun["png_path"]).stat().st_size, 30_000)

    def test_pilot_a_parallel_workers_matches_serial_and_persists_cleanly(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")

        A, B, F, G, C, H = ap.campbell_to_thiele_innes(1.0, np.radians(89.9), 0.0, np.radians(90.0))
        orbits = []
        lcs_by_tic = {}
        match_sec_par = 4
        for idx, (sid, tic) in enumerate([(9001, 1001), (9002, 1002), (9003, 1003)]):
            orb = ap.GaiaAstrometricOrbit(
                source_id=sid,
                tic_id=tic,
                ra_deg=292.0 + 0.1 * idx,
                dec_deg=53.4,
                a_thiele_mas=float(A),
                b_thiele_mas=float(B),
                f_thiele_mas=float(F),
                g_thiele_mas=float(G),
                c_thiele_au=float(C),
                h_thiele_au=float(H),
                period_days=200.0,
                eccentricity=0.0,
                t_periastron_tcb_days=0.0,
                param_errors=[0.01, 0.01, 0.01, 0.01, 0.2, 0.005, 0.2],
            )
            orbits.append(orb)
            pred = ap.predict_transit_windows(orb, n_samples=1000)
            win = pred.windows[0]
            match_sec_par = next(
                s for s in range(1, 100)
                if tess_sector_btjd_interval(s)[0] <= win.t_conj_btjd <= tess_sector_btjd_interval(s)[1]
            )
            t = np.linspace(win.t_conj_btjd - 12.0, win.t_conj_btjd + 12.0, 1152)
            rng = np.random.default_rng(100 + idx)
            f = inject_trapezoid_transit(
                t,
                np.ones_like(t) + rng.normal(0.0, 2e-4, size=t.size),
                t0_btjd=win.t_conj_btjd,
                duration_hours=14.0,
                depth_ppm=4500.0,
            )
            lcs_by_tic[tic] = TessLightCurveData(
                tic_id=tic,
                sector=match_sec_par,
                author="SPOC",
                cadence_sec=1800.0,
                time_btjd=t.tolist(),
                flux=f.tolist(),
                flux_err=[2e-4] * len(t),
                quality=[0] * len(t),
            )

        report = run_pilot_a_sweep(
            output_dir=tmpdir / "out_par",
            cfg=cfg,
            orbits=orbits,
            max_targets=3,
            n_mc_samples=1000,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=match_sec_par, camera=1, ccd=1, col_pix=100.0, row_pix=100.0)
            ],
            lc_fetcher=lambda tic, secs: [lcs_by_tic[tic]],
            offline=True,
            max_workers=3,
        )
        self.assertEqual(report.n_resolved_tic, 3)
        self.assertEqual(report.n_lightcurves_scanned, 3)
        self.assertGreaterEqual(report.n_dip_hits, 3)
        self.assertTrue((tmpdir / "out_par" / "pilot_a_checkpoint.json").exists())
        cp = json.loads((tmpdir / "out_par" / "pilot_a_checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(cp["n_completed"], 3)

    def test_mode_a_v2_mass_tier_filtering_no_binary_fallback_and_all_sectors(self):
        # Verify exact companion mass solver & tier classification.
        # 5 M_J planet around 1 M_sun star at P = 365.25 d (a = 1 AU), parallax = 20 mas:
        # a0_au = 1.0 * (5 / 1047.56) / (1 + 5/1047.56) = 0.004750 AU -> a0_mas = 0.0950 mas.
        m_adopted, m_dark = ap.estimate_astrometric_companion_mass_mjup(
            a0_mas=0.0950, parallax_mas=20.0, period_days=365.25, host_mass_msun=1.0
        )
        self.assertIsNotNone(m_adopted)
        self.assertAlmostEqual(m_adopted, 5.0, delta=0.15)
        self.assertEqual(ap.classify_companion_mass_tier(m_adopted), "tier1_planet")
        self.assertEqual(ap.classify_companion_mass_tier(45.0), "tier2_brown_dwarf")
        self.assertEqual(ap.classify_companion_mass_tier(150.0), "stellar")

        # Mock Gaia DR4 TAP returning 1 Tier-1 planet (4 M_J), 1 Tier-2 BD (35 M_J),
        # and 1 stellar binary (180 M_J). Verify NO fallback query is issued and stellar is excluded.
        queries_seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            from urllib.parse import parse_qs
            q = parse_qs(request.content.decode("utf-8")).get("QUERY", [""])[0]
            queries_seen.append(q)
            if "tap_schema.tables" in q:
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "table_name"}],
                        "data": [
                            ["gaiadr4.gaia_exoplanet_candidates"],
                            ["gaiadr4.nss_two_body_orbit"],
                            ["gaiadr4.nss_masses"],
                        ],
                    },
                )
            if "tap_schema.columns" in q:
                if "gaia_exoplanet_candidates" in q:
                    cols = ["source_id", "gaia_candidate_id", "gaia_confirmed_id", "known_system"]
                elif "nss_masses" in q:
                    cols = ["source_id", "mass_primary", "mass_secondary"]
                else:
                    cols = [
                        "source_id", "ra", "dec", "parallax", "solution_type",
                        "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
                        "inclination", "period", "eccentricity", "t_periastron", "significance",
                    ]
                return httpx.Response(
                    200,
                    json={
                        "metadata": [{"name": "column_name"}, {"name": "datatype"}, {"name": "unit"}, {"name": "description"}],
                        "data": [[c, "double", "", ""] for c in cols],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "metadata": [
                        {"name": "source_id"}, {"name": "ra"}, {"name": "dec"}, {"name": "parallax"},
                        {"name": "solution_type"}, {"name": "a_thiele_innes"}, {"name": "b_thiele_innes"},
                        {"name": "f_thiele_innes"}, {"name": "g_thiele_innes"}, {"name": "inclination"},
                        {"name": "period"}, {"name": "eccentricity"}, {"name": "t_periastron"},
                        {"name": "significance"}, {"name": "mass_primary"}, {"name": "mass_secondary"},
                    ],
                    "data": [
                        [101, 270.0, 66.5, 20.0, "Orbital", 0.0, 0.1, 0.0, 0.0, 89.5, 300.0, 0.1, 0.0, 12.0, 1.0, 0.0038],  # ~4 M_J (edge-on)
                        [102, 271.0, 66.5, 20.0, "Orbital", 0.0, 0.7, 0.0, 0.0, 89.0, 300.0, 0.1, 0.0, 25.0, 1.0, 0.0334],  # ~35 M_J (edge-on)
                        [103, 272.0, 66.5, 20.0, "Orbital", 0.0, 3.5, 0.0, 0.0, 89.0, 300.0, 0.1, 0.0, 99.0, 1.0, 0.1720],  # ~180 M_J (stellar)
                    ],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            with GaiaDR4Client(http_client=hcli, tap_retry_backoff_base_sec=0.0) as gcli:
                orbs_both, _ = fetch_mode_a_orbits(gcli, include_tier2_bd=True)
                orbs_t1_only, _ = fetch_mode_a_orbits(gcli, include_tier2_bd=False)

        self.assertEqual([o.source_id for o in orbs_both], [101, 102])
        self.assertEqual(orbs_both[0].mass_tier, "tier1_planet")
        self.assertEqual(orbs_both[1].mass_tier, "tier2_brown_dwarf")
        self.assertEqual([o.source_id for o in orbs_t1_only], [101])
        # Verify NO raw nss_two_body_orbit fallback query was executed.
        self.assertFalse(any("FROM gaiadr4.nss_two_body_orbit" in q for q in queries_seen))

        # Verify 6-sector cap is removed: 12 overlapping sectors on a CVZ star are ALL returned.
        cvz_vis = [
            TessSectorVisibility(sector=s, camera=4, ccd=1, col_pix=100.0, row_pix=100.0)
            for s in range(14, 26)
        ]
        wide_win = ap.ConjunctionWindow(
            label="CONJ_A",
            conjunction_ambiguous=True,
            branch_transit_prob=0.5,
            t_conj_btjd=1830.0,
            t_conj_err_days=80.0,  # +/-240 d spans all 12 sectors
            expected_duration_hours=10.0,
            expected_duration_err_hours=1.0,
            inside_gaia_baseline=True,
            in_tess_years12=True,
        )
        matched_all = match_sectors_to_windows(cvz_vis, [wide_win])
        self.assertEqual(len(matched_all), 12)
        p_cov = compute_tess_window_coverage_prob(cvz_vis, [wide_win])
        self.assertGreater(p_cov, 0.5)

        # Verify empirical TESS Sector 97-109 epoch bounds (where linear 27.4 d/sec drifts by 36 d):
        # BTJD 4095.0 sits squarely inside real Sector 100 [4073.99, 4100.47].
        s100_vis = [TessSectorVisibility(sector=100, camera=1, ccd=1, col_pix=100.0, row_pix=100.0)]
        s100_win = ap.ConjunctionWindow(
            label="INFERIOR_RESOLVED",
            conjunction_ambiguous=False,
            branch_transit_prob=0.5,
            t_conj_btjd=4095.0,
            t_conj_err_days=1.5,
            expected_duration_hours=10.0,
            expected_duration_err_hours=1.0,
            inside_gaia_baseline=False,
            in_tess_years12=False,
        )
        self.assertEqual(match_sectors_to_windows(s100_vis, [s100_win]), [100])
        self.assertGreater(compute_tess_window_coverage_prob(s100_vis, [s100_win]), 0.95)

    def test_mode_a_v2_duotransit_pairing_toi_exclusion_and_skip_db_targets(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")

        A, B, F, G, C, H = ap.campbell_to_thiele_innes(1.0, np.radians(89.9), 0.0, np.radians(90.0))
        orbit = ap.GaiaAstrometricOrbit(
            source_id=555001,
            tic_id=778899,
            ra_deg=270.0,
            dec_deg=66.5,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            c_thiele_au=float(C),
            h_thiele_au=float(H),
            period_days=120.0,
            eccentricity=0.0,
            t_periastron_tcb_days=0.0,
            param_errors=[0.01, 0.01, 0.01, 0.01, 0.1, 0.005, 0.1],
            companion_mass_mjup=3.2,
            mass_tier="tier1_planet",
        )
        pred = ap.predict_transit_windows(orbit, n_samples=2000)
        self.assertGreaterEqual(len(pred.windows), 2)
        w1, w2 = pred.windows[0], pred.windows[1]

        rng = np.random.default_rng(77)
        lcs = []
        for sec, win in [(14, w1), (19, w2)]:
            t = np.linspace(win.t_conj_btjd - 12.0, win.t_conj_btjd + 12.0, 1152)
            f = inject_trapezoid_transit(
                t,
                np.ones_like(t) + rng.normal(0.0, 2e-4, size=t.size),
                t0_btjd=win.t_conj_btjd,
                duration_hours=10.0,
                depth_ppm=4000.0,
            )
            lcs.append(
                TessLightCurveData(
                    tic_id=778899,
                    sector=sec,
                    author="SPOC",
                    cadence_sec=1800.0,
                    time_btjd=t.tolist(),
                    flux=f.tolist(),
                    flux_err=[2e-4] * len(t),
                    quality=[0] * len(t),
                )
            )

        # 1. Run with two transits across 2 sectors -> pairs duotransit aliases!
        rep1 = run_pilot_a_sweep(
            output_dir=tmpdir / "out_duo",
            cfg=cfg,
            orbits=[orbit],
            n_mc_samples=2000,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=14, camera=4, ccd=1, col_pix=100.0, row_pix=100.0),
                TessSectorVisibility(sector=19, camera=4, ccd=1, col_pix=100.0, row_pix=100.0),
            ],
            lc_fetcher=lambda tic, secs: lcs,
            offline=True,
        )
        self.assertGreaterEqual(rep1.n_duotransit_pairs, 1)
        self.assertGreaterEqual(rep1.n_dip_hits, 2)
        self.assertTrue(any(len(h.duotransit_aliases_days) > 0 for h in rep1.hits))

        # 2. Re-run with skip_db_targets=True -> TIC 778899 is skipped (0 LCs scanned)!
        rep_skip = run_pilot_a_sweep(
            output_dir=tmpdir / "out_skip",
            cfg=cfg,
            orbits=[orbit],
            n_mc_samples=2000,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=14, camera=4, ccd=1, col_pix=100.0, row_pix=100.0),
            ],
            lc_fetcher=lambda tic, secs: lcs,
            offline=True,
            skip_db_targets=True,
        )
        self.assertEqual(rep_skip.n_lightcurves_scanned, 0)

        # 3. Run with known_toi_tics={778899} -> TIC 778899 is excluded!
        rep_toi = run_pilot_a_sweep(
            output_dir=tmpdir / "out_toi",
            cfg=cfg,
            orbits=[orbit],
            n_mc_samples=2000,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=14, camera=4, ccd=1, col_pix=100.0, row_pix=100.0),
            ],
            lc_fetcher=lambda tic, secs: lcs,
            offline=True,
            known_toi_tics={778899},
        )
        self.assertEqual(rep_toi.n_lightcurves_scanned, 0)

    def test_c1_c2_c3_m2_m4_m8_regressions(self):
        """Regression tests for C1 (m2_dark jupiterMass), C2/C3 dedup, M2 TOI matching, M4 overlap/checkpoint/counters/max_targets=0."""
        # C1: m2_dark is in jupiterMass (2.67 M_J), NOT solMass (must NOT be 2.67 * 1047.56 = 2797 M_J!)
        orb_alt = row_to_gaia_orbit(
            {
                "source_id": 88001,
                "ra": 270.0,
                "dec": 66.5,
                "parallax": 15.0,
                "solution_type": "OrbitalAlternative",
                "semi_major_axis": 0.15,
                "inclination": 88.5,
                "arg_periastron": 90.0,
                "pos_ascending_node": 45.0,
                "semi_major_axis_error": 0.02,
                "inclination_error": 4.0,
                "arg_periastron_error": 10.0,
                "pos_ascending_node_error": 10.0,
                "period": 250.0,
                "period_error": 2.0,
                "eccentricity": 0.1,
                "eccentricity_error": 0.05,
                "t_periastron": 10.0,
                "t_periastron_error": 3.0,
                "m2_dark": 2.67,
                "m1_g_rp_eem": 0.95,
                "logg": 4.45,
            }
        )
        self.assertIsNotNone(orb_alt)
        self.assertAlmostEqual(orb_alt.companion_mass_mjup, 2.67, places=2)
        self.assertEqual(orb_alt.mass_tier, "tier1_planet")
        self.assertIsNotNone(orb_alt.campbell_errors)

        # C2/C3: Deduplication priority AstroSpectroSB1 > Orbital > OrbitalAlternative > OrbitalPoorlyConstrained
        dedup = _deduplicate_dr4_candidate_rows(
            [
                {"source_id": 10, "solution_type": "OrbitalAlternative", "significance": 20.0},
                {"source_id": 10, "solution_type": "AstroSpectroSB1", "significance": 10.0, "m2": 0.004},
                {"source_id": 10, "solution_type": "Orbital", "significance": 15.0},
                {"source_id": 20, "solution_type": "OrbitalPoorlyConstrained", "significance": 8.0},
                {"source_id": 20, "solution_type": "Orbital", "significance": 12.0, "m2": 0.003},
            ]
        )
        by_sid = {r["source_id"]: r for r in dedup}
        self.assertEqual(by_sid[10]["solution_type"], "AstroSpectroSB1")
        self.assertEqual(by_sid[20]["solution_type"], "Orbital")

        # M2: Inner short-period TOI & FP/FA do NOT exclude an outer 300-day DR4 orbit; matching outer TOI DOES.
        pred_300 = ap.ModeAPrediction(
            source_id=55,
            tic_id=555,
            ra_deg=270.0,
            dec_deg=66.5,
            period_days=300.0,
            eccentricity=0.1,
            inclination_deg_median=89.5,
            inclination_deg_err=0.5,
            transit_prob_posterior=0.5,
            transit_prob_binomial_err=0.01,
            n_mc_samples=1000,
            n_transiting_draws=500,
            windows=[
                ap.ConjunctionWindow(
                    label="INFERIOR_RESOLVED",
                    conjunction_ambiguous=False,
                    branch_transit_prob=0.5,
                    t_conj_btjd=1900.0,
                    t_conj_err_days=3.0,
                    expected_duration_hours=12.0,
                    expected_duration_err_hours=1.0,
                    inside_gaia_baseline=True,
                    in_tess_years12=True,
                )
            ],
        )
        self.assertFalse(
            _orbit_matches_known_toi(
                pred_300,
                [
                    {"period": 4.2, "t0_btjd": 1700.0, "disp": "CP"},   # inner short-period planet
                    {"period": 300.0, "t0_btjd": 1900.0, "disp": "FP"},  # false positive
                    {"period": 300.0, "t0_btjd": 1900.0, "disp": "FA"},  # false alarm
                ],
            )
        )
        self.assertTrue(
            _orbit_matches_known_toi(
                pred_300,
                [{"period": 310.0, "t0_btjd": 1901.0, "disp": "PC"}],  # matching outer PC
            )
        )

        # M4: match_sectors_to_windows returns [] when require_window_overlap=True and zero sectors overlap.
        vis_s1 = [TessSectorVisibility(sector=1, camera=1, ccd=1, col_pix=100.0, row_pix=100.0)]
        far_win = ap.ConjunctionWindow(
            label="INFERIOR_RESOLVED",
            conjunction_ambiguous=False,
            branch_transit_prob=0.5,
            t_conj_btjd=3000.0,
            t_conj_err_days=1.0,
            expected_duration_hours=10.0,
            expected_duration_err_hours=1.0,
            inside_gaia_baseline=False,
            in_tess_years12=False,
        )
        self.assertEqual(match_sectors_to_windows(vis_s1, [far_win], require_window_overlap=True), [])

        # M4: max_targets=0 scans 0 targets; failed sector_predictor not marked done; failed lc_fetcher does not inflate n_resolved_tic.
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache_m4")
        A, B, F, G, C, H = ap.campbell_to_thiele_innes(1.0, np.radians(89.9), 0.0, np.radians(90.0))
        orb_m4 = ap.GaiaAstrometricOrbit(
            source_id=777001,
            tic_id=777001,
            ra_deg=270.0,
            dec_deg=66.5,
            a_thiele_mas=float(A),
            b_thiele_mas=float(B),
            f_thiele_mas=float(F),
            g_thiele_mas=float(G),
            c_thiele_au=float(C),
            h_thiele_au=float(H),
            period_days=200.0,
            eccentricity=0.0,
            t_periastron_tcb_days=0.0,
            param_errors=[0.01, 0.01, 0.01, 0.01, 0.2, 0.005, 0.2],
        )
        rep_zero = run_pilot_a_sweep(
            output_dir=tmpdir / "out_zero",
            cfg=cfg,
            orbits=[orb_m4],
            max_targets=0,
            n_mc_samples=500,
            offline=True,
        )
        self.assertEqual(rep_zero.n_orbits_queried, 0)
        self.assertEqual(rep_zero.n_resolved_tic, 0)

        def _boom_vis(_ra, _dec):
            raise RuntimeError("transient tess-point error")

        rep_vis_err = run_pilot_a_sweep(
            output_dir=tmpdir / "out_vis_err",
            cfg=cfg,
            orbits=[orb_m4],
            max_targets=1,
            n_mc_samples=500,
            sector_predictor=_boom_vis,
            offline=True,
        )
        cp_vis = json.loads((tmpdir / "out_vis_err" / "pilot_a_checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(cp_vis["n_completed"], 0)
        self.assertEqual(rep_vis_err.n_resolved_tic, 0)

        pred_m4 = ap.predict_transit_windows(orb_m4, n_samples=500)
        sec_m4 = next(
            s for s in range(1, 100)
            if tess_sector_btjd_interval(s)[0] <= pred_m4.windows[0].t_conj_btjd <= tess_sector_btjd_interval(s)[1]
        )

        def _boom_lc(_tic, _secs):
            raise RuntimeError("MAST 503")

        rep_lc_err = run_pilot_a_sweep(
            output_dir=tmpdir / "out_lc_err",
            cfg=cfg,
            orbits=[orb_m4],
            max_targets=1,
            n_mc_samples=500,
            sector_predictor=lambda _r, _d: [TessSectorVisibility(sector=sec_m4, camera=1, ccd=1, col_pix=50.0, row_pix=50.0)],
            lc_fetcher=_boom_lc,
            offline=True,
        )
        self.assertEqual(rep_lc_err.n_resolved_tic, 0)

    def test_c4_ti_present_with_null_errors_falls_back_to_campbell_uncertainties(self):
        """When Thiele-Innes values exist with NULL/0 errors and Campbell errors are populated, propagate Campbell MC."""
        a_ti, b_ti, f_ti, g_ti, _, _ = ap.campbell_to_thiele_innes(
            0.20, np.radians(88.5), np.radians(40.0), np.radians(120.0)
        )
        row = {
            "source_id": 777001,
            "ra": 120.0,
            "dec": -30.0,
            "solution_type": "Orbital",
            "a_thiele_innes": float(a_ti),
            "b_thiele_innes": float(b_ti),
            "f_thiele_innes": float(f_ti),
            "g_thiele_innes": float(g_ti),
            "a_thiele_innes_error": None,
            "b_thiele_innes_error": None,
            "f_thiele_innes_error": None,
            "g_thiele_innes_error": None,
            "semi_major_axis": 0.20,
            "semi_major_axis_error": 0.02,
            "inclination": 88.5,
            "inclination_error": 4.0,
            "arg_periastron": 40.0,
            "arg_periastron_error": 15.0,
            "pos_ascending_node": 120.0,
            "pos_ascending_node_error": 10.0,
            "period": 200.0,
            "period_error": 1.0,
            "eccentricity": 0.25,
            "eccentricity_error": 0.04,
            "t_periastron": 10.0,
            "t_periastron_error": 1.5,
            "parallax": 15.0,
        }
        orb = row_to_gaia_orbit(row)
        self.assertIsNotNone(orb)
        assert orb is not None
        self.assertIsNotNone(orb.campbell_errors)
        pred = ap.predict_transit_windows(orb, n_samples=5000, seed=11)
        self.assertGreater(pred.transit_prob_posterior, 0.01)
        self.assertLess(pred.transit_prob_posterior, 0.99)
        self.assertGreater(pred.inclination_deg_err, 1.0)


if __name__ == "__main__":
    absltest.main()
