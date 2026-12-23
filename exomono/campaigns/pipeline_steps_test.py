"""Offline unit tests for `exomono.campaigns.pipeline_steps` Phase 0 hardening."""

from __future__ import annotations

from absl.testing import absltest
import httpx
import numpy as np

from exomono import config
from exomono.campaigns import pipeline_steps
from exomono.data.gaia_dr4 import GaiaDR4Client
from exomono.data.tess import TessLightCurveData
from exomono.detect.matched_filter import inject_trapezoid_transit
from exomono.vet import pixel_vet
from exomono.vet.schema import aggregate_status


class PipelineStepsPhase0Test(absltest.TestCase):
    def test_gauntlet_wires_pixel_gates_and_cross_pipeline_pre_skeptic(self):
        rng = np.random.default_rng(707)
        t = np.arange(1900.0, 1927.0, 30.0 / 1440.0)
        f = inject_trapezoid_transit(
            t,
            1.0 + rng.normal(0.0, 2e-4, size=t.size),
            t0_btjd=1913.0,
            duration_hours=10.0,
            depth_ppm=3500.0,
        )
        # Build a clean synthetic TPF cube with a sky-background drop artifact.
        t_tpf = np.linspace(1910.5, 1915.5, 200)
        cols, rows = np.meshgrid(np.arange(11, dtype=float), np.arange(11, dtype=float))
        prf = pixel_vet.GaussianPrfModel()
        base_img = 1e5 * prf.evaluate(cols, rows, 5.0, 5.0) + 200.0
        cube = np.broadcast_to(base_img, (t_tpf.size, 11, 11)).copy()
        in_m = np.abs(t_tpf - 1913.0) <= 0.5 * (10.0 / 24.0)
        cube[in_m, :, :] -= 20.0  # uniform sky-ring drop
        cube += rng.normal(0.0, 1.5, size=cube.shape)

        # Clean flat secondary pipeline -> pipeline-only artifact.
        sec_lc = TessLightCurveData(
            tic_id=12345,
            sector=1,
            author="QLP",
            cadence_sec=1800.0,
            time_btjd=t.tolist(),
            flux=(1.0 + rng.normal(0.0, 2e-4, size=t.size)).tolist(),
            flux_err=[2e-4] * t.size,
            quality=[0] * t.size,
        )

        checks, _post = pipeline_steps.run_vetting_gauntlet_for_candidate(
            tic_id=12345,
            t0_btjd=1913.0,
            duration_hours=10.0,
            depth_ppm=3500.0,
            sector=1,
            time_btjd=t,
            flux=f,
            flux_err=np.full_like(t, 2e-4),
            raw_flux=f,
            raw_time_btjd=t,
            reported_snr_red=18.0,
            tpf_cube=cube,
            tpf_time_btjd=t_tpf,
            target_col=5.0,
            target_row=5.0,
            gaia_neighbors=[],
            vizier_rows_by_catalog={},
            primary_author="SPOC",
            secondary_lc=sec_lc,
        )
        by_name = {c.name: c for c in checks}
        self.assertIn("multi_aperture_sky_ring", by_name)
        self.assertIn("comoving_field_centroid", by_name)
        self.assertIn("cross_pipeline_consistency", by_name)
        self.assertEqual(by_name["multi_aperture_sky_ring"].status, "FAIL")
        self.assertEqual(by_name["cross_pipeline_consistency"].status, "FAIL")
        self.assertEqual(aggregate_status(checks), "FAIL")

    def test_full_chain_injection_recovery_recovers_clean_transits(self):
        rng = np.random.default_rng(808)
        t = np.arange(1900.0, 1927.0, 30.0 / 1440.0)
        lcs = [
            (t, 1.0 + rng.normal(0.0, 2.0e-4, size=t.size)),
            (t, 1.0 + rng.normal(0.0, 2.5e-4, size=t.size)),
        ]
        report = pipeline_steps.run_full_chain_injection_recovery(
            lightcurves=lcs,
            n_injections=10,
            duration_range_hours=(5.0, 18.0),
            depth_range_ppm=(1500.0, 5000.0),
            cfg=config.PipelineConfig(),
            seed=2026,
        )
        self.assertEqual(report.n_injections, 10)
        self.assertGreaterEqual(report.mf_recall, 0.80)
        self.assertGreaterEqual(report.end_to_end_recall, 0.80)
        self.assertGreaterEqual(report.snr_gt_10_recall, 0.80)

    def test_datalink_http_503_sets_unavailable_reason_and_stops_retry_hammering(self):
        """HTTP 503 on Gaia DataLink must record datalink_unavailable_reason and exit product loop early."""
        dl_calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "datalink" in url:
                dl_calls["count"] += 1
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(200, json={"metadata": [], "data": []})

        with httpx.Client(transport=httpx.MockTransport(handler)) as hcli:
            with GaiaDR4Client(http_client=hcli, tap_retry_backoff_base_sec=0.0) as gcli:
                tel = pipeline_steps.gather_candidate_telemetry(
                    tic_id=555123,
                    ra_deg=120.0,
                    dec_deg=-30.0,
                    t0_btjd=1913.0,
                    duration_hours=8.0,
                    depth_ppm=3000.0,
                    sector=0,
                    gaia_source_id=987654321,
                    gaia_client=gcli,
                    http_client=hcli,
                    fetch_tpf=False,
                    offline=False,
                )
        self.assertEqual(dl_calls["count"], 1)
        self.assertIsNotNone(tel.datalink_unavailable_reason)
        self.assertIn("503", tel.datalink_unavailable_reason or "")


if __name__ == "__main__":
    absltest.main()
