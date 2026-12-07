"""Unit tests for exomono.storage.db."""

from pathlib import Path

from absl.testing import absltest

from exomono.storage import db


class ExoMonoDBTest(absltest.TestCase):

    def setUp(self):
        super().setUp()
        self.db_path = Path(self.create_tempdir().full_path) / "test.db"
        self.store = db.ExoMonoDB(self.db_path)

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def test_target_upsert_and_fetch(self):
        toi_2180 = db.TargetRecord(
            tic_id=298663873,
            gaia_dr4_source_id=1052398921749218560,
            ra_deg=114.249,
            dec_deg=56.649,
            tmag=8.6,
            radius_rsun=1.636,
            mass_msun=1.111,
            teff_k=5695.0,
            ruwe=0.98,
            sectors_observed=[19, 20, 47],
        )
        self.store.upsert_target(toi_2180)
        fetched = self.store.get_target(298663873)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.tic_id, 298663873)
        self.assertEqual(fetched.sectors_observed, [19, 20, 47])

        # Upsert updates fields cleanly.
        updated = toi_2180.model_copy(update={"sectors_observed": [19, 20, 47, 73]})
        self.store.upsert_target(updated)
        self.assertEqual(
            self.store.get_target(298663873).sectors_observed,
            [19, 20, 47, 73],
        )

    def test_candidate_and_vetting_lifecycle(self):
        self.store.upsert_target(
            db.TargetRecord(tic_id=298663873, ra_deg=114.249, dec_deg=56.649)
        )
        self.store.create_run(
            run_id="run_001",
            mode="mode_b_blind",
            config_hash="abc123",
            git_commit="deadbeef",
        )
        cand = db.CandidateRecord(
            candidate_id="cand_toi2180_s19",
            run_id="run_001",
            tic_id=298663873,
            discovery_mode="mode_b_blind",
            t0_btjd=1830.7652,
            duration_hours=24.0,
            depth_ppm=4500.0,
            snr=28.5,
            sector=19,
        )
        self.store.insert_candidate(cand)
        listed = self.store.list_candidates()
        self.assertLen(listed, 1)
        self.assertEqual(listed[0].candidate_id, "cand_toi2180_s19")

        self.store.record_vetting_result(
            db.VettingResultRecord(
                candidate_id="cand_toi2180_s19",
                check_name="momentum_dump",
                status="PASS",
                score=1.0,
                metrics={"nearest_dump_hours": 18.4},
                explanation="No momentum dump within 2.0 hours.",
            )
        )
        results = self.store.get_vetting_results("cand_toi2180_s19")
        self.assertLen(results, 1)
        self.assertEqual(results[0].status, "PASS")
        self.assertEqual(results[0].metrics["nearest_dump_hours"], 18.4)


if __name__ == "__main__":
    absltest.main()
