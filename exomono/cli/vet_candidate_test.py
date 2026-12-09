"""Unit tests for exomono.cli.vet_candidate gauntlet & FK-safe DB persistence."""

from __future__ import annotations

import math
from pathlib import Path

from absl.testing import absltest
import numpy as np

from exomono.cli import vet_candidate
from exomono.constants import RHO_SUN_CGS
from exomono.storage import db
from exomono.vet import physics
from exomono.vet.schema import aggregate_status


class VetCandidateTest(absltest.TestCase):

    def test_gauntlet_flat_metrics_and_fk_safe_persistence(self):
        rng = np.random.default_rng(7)
        t0 = 1830.7652
        t = np.arange(1816.0, 1843.0, 0.5 / 24.0)
        k = 0.063
        dur_d = 24.0 / 24.0
        b = 0.2
        chord = math.sqrt((1.0 + k) ** 2 - b**2)
        z = np.sqrt(b**2 + ((t - t0) / (0.5 * dur_d) * chord) ** 2)
        f = physics.mandel_agol_quad_flux(z, k, 0.35, 0.25) + rng.normal(0.0, 2e-4, size=t.size)
        ferr = np.full_like(t, 2e-4)

        results, post = vet_candidate.run_vetting_gauntlet(
            tic_id=298663873,
            t0_btjd=t0,
            duration_hours=24.0,
            depth_ppm=4500.0,
            sector=19,
            ra_deg=277.9436,
            dec_deg=56.6507,
            tmag=8.57,
            host_radius_rsun=1.64,
            host_mass_msun=1.13,
            host_logg=4.05,
            rho_star_cgs=0.254 * RHO_SUN_CGS,
            rho_star_err_cgs=0.03 * RHO_SUN_CGS,
            time_btjd=t,
            flux=f,
            flux_err=ferr,
            vizier_rows_by_catalog={},
        )
        self.assertGreaterEqual(len(results), 12)
        self.assertNotEqual(aggregate_status(results), "FAIL")
        self.assertGreater(post.p50_days, 100.0)

        # Verify strict flat metrics invariant for Phase 4b SkepticPacket citations.
        for res in results:
            for key, val in res.metrics.items():
                self.assertIsInstance(key, str)
                self.assertNotIsInstance(val, (dict, list, tuple, set))

        # Verify FK-safe persistence on an empty DB + idempotency on second write.
        root = Path(self.create_tempdir().full_path)
        with db.ExoMonoDB(root / "test.db") as store:
            agg1 = vet_candidate.persist_vetting_results(
                store=store,
                candidate_id="cand_toi2180b",
                tic_id=298663873,
                t0_btjd=t0,
                duration_hours=24.0,
                depth_ppm=4500.0,
                sector=19,
                results=results,
                ra_deg=277.9436,
                dec_deg=56.6507,
            )
            agg2 = vet_candidate.persist_vetting_results(
                store=store,
                candidate_id="cand_toi2180b",
                tic_id=298663873,
                t0_btjd=t0,
                duration_hours=24.0,
                depth_ppm=4500.0,
                sector=19,
                results=results,
            )
            self.assertEqual(agg1, agg2)
            rows = store.get_vetting_results("cand_toi2180b")
            self.assertLen(rows, len(results))
            cands = store.list_candidates()
            self.assertLen(cands, 1)
            self.assertEqual(cands[0].status, "VETTED")

    def test_evolved_host_fails_unless_allow_evolved_true(self):
        results_fail, _ = vet_candidate.run_vetting_gauntlet(
            tic_id=111222,
            t0_btjd=1900.0,
            duration_hours=20.0,
            depth_ppm=2000.0,
            host_logg=2.8,
            vizier_rows_by_catalog={},
            allow_evolved=False,
        )
        self.assertEqual(aggregate_status(results_fail), "FAIL")

        results_warn, _ = vet_candidate.run_vetting_gauntlet(
            tic_id=111222,
            t0_btjd=1900.0,
            duration_hours=20.0,
            depth_ppm=2000.0,
            host_logg=2.8,
            vizier_rows_by_catalog={},
            allow_evolved=True,
        )
        host_chk = next(r for r in results_warn if r.name == "host_classification")
        self.assertEqual(host_chk.status, "WARN")
        morph_chk = next(r for r in results_warn if r.name == "transit_fit_morphology")
        self.assertEqual(morph_chk.status, "WARN")
        self.assertIsNone(morph_chk.metrics["chi2_reduced"])


if __name__ == "__main__":
    absltest.main()
