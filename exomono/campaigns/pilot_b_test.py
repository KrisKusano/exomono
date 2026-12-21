"""Offline unit tests for `exomono.campaigns.pilot_b`."""

from __future__ import annotations

from pathlib import Path

from absl.testing import absltest
import httpx
import numpy as np
from PIL import Image

from exomono import config
from exomono.campaigns.pilot_b import (
    MODE_B_SELECTION_BIAS_NOTE,
    ModeBTarget,
    pilot_b_extended_configs,
    run_engineering_pilot,
    run_scaled_ffi_sweep,
    select_mode_b_targets,
)
from exomono.data.tess import TessLightCurveData, TessSectorVisibility
from exomono.detect.matched_filter import inject_trapezoid_transit


class PilotBTest(absltest.TestCase):
    def test_target_selection_tic82_tsv_and_filters(self):
        self.assertIn("logg >= 3.5", MODE_B_SELECTION_BIAS_NOTE)
        tsv_body = "\n".join([
            "# TIC v8.2 mock",
            "TIC\tRAJ2000\tDEJ2000\tTmag\tlogg\tRad\tMass\trho\tTeff\tPlx\tGAIA\tS/G\tDisp",
            "---\t---\t---\t---\t---\t---\t---\t---\t---\t---\t---\t---\t---",
            "1001\t270.0\t66.5\t9.8\t4.4\t1.05\t1.02\t0.88\t5800\t12.5\t1633000001\tSTAR\t",
            "1002\t270.1\t66.5\t9.2\t2.7\t5.0\t1.2\t0.01\t4600\t4.1\t1633000002\tSTAR\t",
            "1003\t270.2\t66.5\t10.1\t4.5\t0.9\t0.95\t1.3\t5500\t8.0\t1633000003\tSTAR\t",
            "1004\t270.3\t66.5\t12.2\t4.5\t0.8\t0.85\t1.6\t5100\t5.0\t1633000004\tSTAR\t",
        ])

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=tsv_body)

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            targets, warns = select_mode_b_targets(
                max_targets=10,
                known_toi_tics={1003},
                sector_predictor=lambda ra, dec: [
                    TessSectorVisibility(sector=s, camera=2, ccd=3, col_pix=10.0, row_pix=10.0)
                    for s in (14, 15, 16)
                ],
                http_client=hcli,
            )
        self.assertEqual(warns, [])
        self.assertEqual([t.tic_id for t in targets], [1001])
        self.assertAlmostEqual(targets[0].radius_rsun, 1.05)
        self.assertAlmostEqual(targets[0].mass_msun, 1.02)
        self.assertEqual(targets[0].gaia_source_id, 1633000001)

    def test_engineering_pilot_gap_guard_and_real_camera_ccd_coincidence(self):
        tmpdir = Path(self.create_tempdir().full_path)
        det_cfg, mf_cfg = pilot_b_extended_configs()
        self.assertEqual(det_cfg.max_duration_hours, 48.0)
        self.assertAlmostEqual(det_cfg.window_length_days, 6.0)
        self.assertEqual(mf_cfg.durations_hours[-1], 48.0)
        ratios = [
            mf_cfg.durations_hours[i + 1] / mf_cfg.durations_hours[i]
            for i in range(len(mf_cfg.durations_hours) - 1)
        ]
        self.assertLessEqual(max(ratios), 1.25)

        # Synthetic TESS sector WITH a 2.5-day mid-sector downlink gap [1912.25, 1914.75]
        rng = np.random.default_rng(77)
        t_full = np.linspace(1900.0, 1927.0, 1296)
        no_gap = (t_full < 1912.25) | (t_full > 1914.75)
        t_gappy = t_full[no_gap]
        lcs = [
            (t_gappy, 1.0 + rng.normal(0.0, 2e-4, size=t_gappy.size)),
            (t_gappy, 1.0 + rng.normal(0.0, 2e-4, size=t_gappy.size)),
        ]
        eng = run_engineering_pilot(
            lightcurves=lcs,
            output_dir=tmpdir / "eng",
            durations_grid_hours=(4.0, 24.0, 48.0),
            depths_grid_ppm=(1500.0, 8000.0),
            n_trials_per_cell=3,
            seed=77,
        )
        self.assertLess(eng.empirical_far_inverted_per_star, 0.5)
        self.assertIsNotNone(eng.completeness_png_path)
        with Image.open(eng.completeness_png_path) as im:  # type: ignore[arg-type]
            self.assertGreater(im.size[0], 600)
        cell_48 = next(
            c for c in eng.completeness_grid if c.duration_hours == 48.0 and c.depth_ppm == 8000.0
        )
        self.assertEqual(cell_48.completeness, 1.0)

        # 1) Same (camera=2, ccd=3) across 5 stars -> all 5 flagged CCD-coincident
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")
        targets = [
            ModeBTarget(tic_id=200 + i, ra_deg=90.0, dec_deg=-66.5, tmag=10.0, logg=4.4, sectors=[1])
            for i in range(5)
        ]

        def _fake_fetcher(tgt: ModeBTarget):
            f_inj = inject_trapezoid_transit(
                t_full,
                1.0 + rng.normal(0.0, 2e-4, size=t_full.size),
                t0_btjd=1910.0,
                duration_hours=12.0,
                depth_ppm=4000.0,
            )
            return [
                TessLightCurveData(
                    tic_id=tgt.tic_id,
                    sector=1,
                    author="QLP",
                    cadence_sec=1800.0,
                    time_btjd=t_full.tolist(),
                    flux=f_inj.tolist(),
                    flux_err=[2e-4] * len(t_full),
                    quality=[0] * len(t_full),
                )
            ]

        sweep_same = run_scaled_ffi_sweep(
            targets=targets,
            output_dir=tmpdir / "sweep_same",
            cfg=cfg,
            lc_fetcher=_fake_fetcher,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(sector=1, camera=2, ccd=3, col_pix=100.0, row_pix=100.0)
            ],
            offline=True,
        )
        self.assertGreaterEqual(sweep_same.n_raw_dip_events, 5)
        self.assertGreaterEqual(sweep_same.n_ccd_coincident_filtered, 5)
        self.assertTrue(all(c.camera == 2 and c.ccd == 3 for c in sweep_same.candidates))
        self.assertEqual(sweep_same.n_survivors, 0)

        # 2) Stars on DIFFERENT (camera, ccd) in same Sector 1 -> zero false CCD coincidences
        diff_targets = [
            ModeBTarget(tic_id=300 + i, ra_deg=90.0 + i * 20.0, dec_deg=-66.5, tmag=10.0, logg=4.4, sectors=[1])
            for i in range(4)
        ]
        sweep_diff = run_scaled_ffi_sweep(
            targets=diff_targets,
            output_dir=tmpdir / "sweep_diff",
            cfg=cfg,
            lc_fetcher=_fake_fetcher,
            sector_predictor=lambda ra, dec: [
                TessSectorVisibility(
                    sector=1,
                    camera=1 + int(round((ra - 90.0) / 20.0)) // 2,
                    ccd=1 + (int(round((ra - 90.0) / 20.0)) % 4),
                    col_pix=100.0,
                    row_pix=100.0,
                )
            ],
            offline=True,
        )
        self.assertEqual(sweep_diff.n_ccd_coincident_filtered, 0)

    def test_parallel_parity_fast_prefilter_survivor_packets_and_resilience(self):
        import json
        from exomono.cli import triage_survivors
        from exomono.data import tess

        tmpdir = Path(self.create_tempdir().full_path)
        rng = np.random.default_rng(7)
        t = np.linspace(1900.0, 1927.0, 1296)

        def _make_lc(
            tic_id: int,
            t0: float,
            depth: float = 0.004,
            add_desat: bool = False,
            add_bkg_spike: bool = False,
        ) -> tess.TessLightCurveData:
            flux = 1.0 + rng.normal(0.0, 1.5e-4, size=t.size)
            in_tr = np.abs(t - t0) <= 0.25
            flux[in_tr] -= depth
            qual = np.zeros(t.size, dtype=np.int64)
            # Flag a distant cadence so len(good) < len(raw_t), exercising Finding #1.
            qual[5] = tess.FLAG_ARGABRIGHTENING
            if add_desat:
                idx_d = int(np.argmin(np.abs(t - t0)))
                qual[idx_d] = tess.FLAG_DESAT
            sap_bkg = 100.0 + rng.normal(0.0, 1.0, size=t.size)
            if add_bkg_spike:
                sap_bkg[in_tr] = 5000.0
            return tess.TessLightCurveData(
                tic_id=tic_id,
                sector=1,
                author="QLP",
                cadence_sec=1800.0,
                time_btjd=t.tolist(),
                flux=flux.tolist(),
                flux_err=np.full(t.size, 1.5e-4).tolist(),
                quality=qual.tolist(),
                sap_bkg=sap_bkg.tolist(),
            )

        targets = [
            ModeBTarget(
                tic_id=7001, ra_deg=100.0, dec_deg=-60.0, tmag=9.5, logg=4.4,
                radius_rsun=1.0, radius_is_measured=True, n_sectors=4, sectors=[1],
            ),
            ModeBTarget(
                tic_id=7002, ra_deg=140.0, dec_deg=-60.0, tmag=9.5, logg=4.4,
                radius_rsun=1.0, radius_is_measured=True, n_sectors=4, sectors=[1],
            ),
            ModeBTarget(
                tic_id=7003, ra_deg=180.0, dec_deg=-60.0, tmag=9.5, logg=4.4,
                radius_rsun=1.0, radius_is_measured=True, n_sectors=4, sectors=[1],
            ),
            # Defaulted (unmeasured) radius with deep 15% M-dwarf giant transit: must NOT be killed by prefilter
            ModeBTarget(
                tic_id=7004, ra_deg=220.0, dec_deg=-60.0, tmag=10.5, logg=4.8,
                radius_rsun=1.0, radius_is_measured=False, n_sectors=4, sectors=[1],
            ),
            # Failing target to test exception resilience
            ModeBTarget(
                tic_id=7005, ra_deg=260.0, dec_deg=-60.0, tmag=9.5, logg=4.4,
                radius_rsun=1.0, radius_is_measured=True, n_sectors=4, sectors=[1],
            ),
        ]

        lc_map = {
            7001: [_make_lc(7001, 1912.0, depth=0.004)],
            7002: [_make_lc(7002, 1914.0, depth=0.004, add_desat=True)],
            7003: [_make_lc(7003, 1916.0, depth=0.004, add_bkg_spike=True)],
            7004: [_make_lc(7004, 1918.0, depth=0.15)],
        }

        def _fetcher(tgt: ModeBTarget):
            if tgt.tic_id == 7005:
                raise RuntimeError("simulated transient fetch error")
            return lc_map[tgt.tic_id]

        def _pred(ra: float, _dec: float):
            idx = int(round((ra - 100.0) / 40.0))
            return [
                tess.TessSectorVisibility(
                    sector=1, camera=1 + idx // 2, ccd=1 + (idx % 4), col_pix=100.0, row_pix=100.0
                )
            ]

        cfg1 = config.PipelineConfig(
            db_path=tmpdir / "s1.db", cache_dir=tmpdir / "c1", output_dir=tmpdir / "o1"
        )
        cfg3 = config.PipelineConfig(
            db_path=tmpdir / "s3.db", cache_dir=tmpdir / "c3", output_dir=tmpdir / "o3"
        )

        rep1 = run_scaled_ffi_sweep(
            targets=targets, output_dir=tmpdir / "o1", cfg=cfg1, min_snr_blind=6.0,
            lc_fetcher=_fetcher, sector_predictor=_pred, offline=True,
            fast_prefilter=True, max_workers=1,
        )
        rep3 = run_scaled_ffi_sweep(
            targets=targets, output_dir=tmpdir / "o3", cfg=cfg3, min_snr_blind=6.0,
            lc_fetcher=_fetcher, sector_predictor=_pred, offline=True,
            fast_prefilter=True, max_workers=3,
        )

        # 1. Exact serial vs parallel parity + deterministic ordering
        self.assertEqual(rep1.n_lightcurves_scanned, 4)
        self.assertEqual(rep3.n_lightcurves_scanned, 4)
        self.assertEqual([c.candidate_id for c in rep1.candidates], [c.candidate_id for c in rep3.candidates])
        self.assertEqual([c.aggregate_vetting_status for c in rep1.candidates], [c.aggregate_vetting_status for c in rep3.candidates])
        self.assertTrue(any("simulated transient fetch error" in w for w in rep3.warnings))

        by_tic = {c.tic_id: c for c in rep3.candidates}
        # 2. Clean candidate survives with rendered dossier
        self.assertNotEqual(by_tic[7001].aggregate_vetting_status, "FAIL")
        self.assertIsNotNone(by_tic[7001].dossier_html_path)
        # 3. Momentum dump (7002) and SAP_BKG spike on partially masked LC (7003) killed by fast_prefilter (no dossier)
        self.assertEqual(by_tic[7002].aggregate_vetting_status, "FAIL")
        self.assertIsNone(by_tic[7002].dossier_html_path)
        self.assertEqual(by_tic[7003].aggregate_vetting_status, "FAIL")
        self.assertIsNone(by_tic[7003].dossier_html_path)
        # 4. Unmeasured-radius 15% transit (7004) is NOT killed by fast_prefilter (reaches full vetting & dossier)
        self.assertIsNotNone(by_tic[7004].dossier_html_path)

        # 5. pilot_b_survivor_packets.json round-trips cleanly through triage_survivors.merge_survivor_packets
        surv_path = tmpdir / "o3" / "pilot_b_survivor_packets.json"
        self.assertTrue(surv_path.exists())
        raw_pkts = json.loads(surv_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(raw_pkts), 1)
        merged = triage_survivors.merge_survivor_packets(tmpdir / "o3", tmpdir / "triage")
        self.assertEqual(len(merged), len(raw_pkts))


if __name__ == "__main__":
    absltest.main()
