"""Unit tests for production campaign scaling: fast pre-filter, checkpoints, and survivor triage."""

from __future__ import annotations

import json
from pathlib import Path
import re

from absl.testing import absltest
import numpy as np

from exomono.agent.protocol import AgentVerdict, NumericCitation, build_skeptic_packet
from exomono.campaigns.pipeline_steps import CampaignCheckpoint, run_fast_prefilter_checks
from exomono.cli.triage_survivors import ingest_llm_verdicts, merge_survivor_packets
from exomono.constants import FLAG_DESAT
from exomono.storage import db
from exomono.vet.schema import CheckResult


class TriageSurvivorsTest(absltest.TestCase):

    def test_fast_prefilter_catches_momentum_dump_on_unfiltered_raw_quality(self):
        raw_t = np.arange(1800.0, 1827.0, 1.0 / 48.0)
        raw_f = np.ones_like(raw_t)
        raw_q = np.zeros(raw_t.size, dtype=np.int64)
        dump_idx = int(np.argmin(np.abs(raw_t - 1812.0)))
        raw_q[dump_idx] = FLAG_DESAT

        # Simulate filtered detrended arrays where FLAG_DESAT cadence was already removed
        good = raw_q == 0
        checks, status = run_fast_prefilter_checks(
            tic_id=123456,
            t0_btjd=1812.0,
            duration_hours=6.0,
            depth_ppm=5000.0,
            sector=14,
            time_btjd=raw_t[good],
            flux=raw_f[good],
            quality=raw_q[good],
            raw_time_btjd=raw_t,
            raw_quality=raw_q,
            host_radius_rsun=None,
        )
        self.assertEqual(status, "FAIL")
        self.assertEqual(checks[0].name, "quality_and_pointing")

    def test_fast_prefilter_does_not_kill_mdwarf_giant_when_host_radius_unknown(self):
        t = np.arange(1800.0, 1827.0, 1.0 / 48.0)
        f = np.ones_like(t)
        # 17% dip = 1.0 R_J planet around a 0.25 R_sun M4 dwarf!
        f[np.abs(t - 1812.0) <= 0.15] -= 0.17
        checks, status = run_fast_prefilter_checks(
            tic_id=999111,
            t0_btjd=1812.0,
            duration_hours=7.2,
            depth_ppm=170000.0,
            sector=14,
            time_btjd=t,
            flux=f,
            host_radius_rsun=None,
        )
        self.assertNotEqual(status, "FAIL")
        self.assertNotIn("transit_fit_morphology", [c.name for c in checks])
        self.assertEqual(
            [c.name for c in checks],
            ["quality_and_pointing", "gap_and_ramp", "red_noise_snr", "stellar_rotation"],
        )

        # When host_radius_rsun=1.0 IS explicitly known, a 17% dip (> 4 R_J) MUST FAIL.
        checks_solar, status_solar = run_fast_prefilter_checks(
            tic_id=999111,
            t0_btjd=1812.0,
            duration_hours=7.2,
            depth_ppm=170000.0,
            sector=14,
            time_btjd=t,
            flux=f,
            host_radius_rsun=1.0,
        )
        self.assertEqual(status_solar, "FAIL")
        self.assertIn("transit_fit_morphology", [c.name for c in checks_solar])

    def test_checkpoint_strict_blinding_and_quarantine_and_idempotent_db_ingest(self):
        root = Path(self.create_tempdir().full_path)
        cp = CampaignCheckpoint(
            root / "pilot_a" / "pilot_a_checkpoint.json",
            root / "pilot_a" / "pilot_a_survivor_packets.json",
        )
        pkt_warn = build_skeptic_packet(
            candidate_id="modea_tic298663873_s14_t1812.00",
            tic_id_for_blinding=298663873,
            discovery_mode="mode_a_gaia",
            t0_btjd=1812.0,
            duration_hours=8.0,
            depth_ppm=3000.0,
            snr_red=12.5,
            check_results=[
                CheckResult(
                    name="fpp_indicative",
                    status="WARN",
                    score=0.65,
                    metrics={"fpp_p50": 0.02},
                    explanation="Indicative FPP for TIC 298663873.",
                ),
                CheckResult(
                    name="novelty_crossmatch",
                    status="PASS",
                    score=1.0,
                    metrics={"novelty_status": "KNOWN_PLANET"},
                    explanation="Matches confirmed planet TOI-2180 b in NEA.",
                ),
            ],
            four_panel_png_path="artifacts/pilot_a_dossiers/modea_tic298663873_s14_t1812.00_4panel.png",
        )
        cp.mark_done("999001")
        cp.counters["n_resolved_tic"] = 5
        cp.add_hit({"candidate_id": "modea_tic298663873_s14_t1812.00", "snr_red": 12.5})
        cp.add_survivor_packet(pkt_warn.model_dump(mode="json"))
        cp.flush()

        cp2 = CampaignCheckpoint(cp.checkpoint_path, cp.survivor_packets_path)
        cp2.load()
        self.assertTrue(cp2.is_done("999001"))
        self.assertEqual(cp2.counters["n_resolved_tic"], 5)
        self.assertEqual(len(cp2.hits), 1)

        # Merge & verify strict blinding (no TIC IDs or TOI-2180 b leaked!)
        out_dir = root / "triage"
        merged_path = out_dir / "blinded_survivors.json"
        merged = merge_survivor_packets(root, merged_path)
        self.assertEqual(len(merged), 1)
        blinded_txt = merged_path.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"298663873|TOI-2180", blinded_txt))
        blind_cid = merged[0]["candidate_id"]
        self.assertEqual(blind_cid, "BLIND-CAND-0001")

        # 1) Unvalidated hallucinated verdict (ungrounded number 99.9) must be quarantined to HOLD
        bad_verdict = AgentVerdict(
            candidate_id=blind_cid,
            disposition="CANDIDATE_FOR_HUMAN_REVIEW",
            summary="Hallucinated score 99.9 with fpp_p50=0.02.",
            key_risks=["fpp_indicative WARN: metrics.fpp_indicative.fpp_p50=0.02."],
            citations=[
                NumericCitation(field_id="metrics.fpp_indicative.fpp_p50", cited_value=0.02),
            ],
        )
        verdicts_path = out_dir / "llm_verdicts.json"
        # Include a duplicate and an unmatched ID to verify dedup & accounting
        verdicts_path.write_text(
            json.dumps([
                bad_verdict.model_dump(mode="json"),
                bad_verdict.model_dump(mode="json"),
                {**bad_verdict.model_dump(mode="json"), "candidate_id": "BLIND-CAND-9999"},
            ]),
            encoding="utf-8",
        )
        rep_bad = ingest_llm_verdicts(merged_path, verdicts_path, out_dir, llm_model_label="test-llm")
        self.assertEqual(rep_bad["n_candidates_for_human_review"], 0)
        self.assertEqual(rep_bad["n_hold_need_data"], 1)
        self.assertEqual(rep_bad["n_citation_quarantined"], 1)
        self.assertEqual(rep_bad["n_duplicate_verdicts"], 1)
        self.assertEqual(rep_bad["n_unmatched_verdicts"], 1)
        self.assertEqual(rep_bad["records"][0]["candidate_id"], "modea_tic298663873_s14_t1812.00")

        # 2) Validated verdict + idempotent DB persistence
        db_path = root / "test.db"
        with db.ExoMonoDB(db_path) as store:
            store.upsert_target(db.TargetRecord(tic_id=298663873, ra_deg=10.0, dec_deg=20.0))
            store.create_run("pilot_a", "mode_a_gaia", "hash")
            store.insert_candidate(
                db.CandidateRecord(
                    candidate_id="modea_tic298663873_s14_t1812.00",
                    run_id="pilot_a",
                    tic_id=298663873,
                    discovery_mode="mode_a_gaia",
                    t0_btjd=1812.0,
                    duration_hours=8.0,
                    depth_ppm=3000.0,
                    snr=12.5,
                    sector=14,
                    status="VETTED",
                )
            )
        good_verdict = AgentVerdict(
            candidate_id=blind_cid,
            disposition="CANDIDATE_FOR_HUMAN_REVIEW",
            summary="Clean candidate with fpp_p50=0.02 and snr_red=12.5.",
            key_risks=["fpp_indicative WARN: metrics.fpp_indicative.fpp_p50=0.02."],
            citations=[
                NumericCitation(field_id="metrics.fpp_indicative.fpp_p50", cited_value=0.02),
                NumericCitation(field_id="snr_red", cited_value=12.5),
            ],
        )
        verdicts_path.write_text(json.dumps([good_verdict.model_dump(mode="json")]), encoding="utf-8")
        rep_ok1 = ingest_llm_verdicts(merged_path, verdicts_path, out_dir, db_path=db_path)
        rep_ok2 = ingest_llm_verdicts(merged_path, verdicts_path, out_dir, db_path=db_path)
        self.assertEqual(rep_ok1["n_candidates_for_human_review"], 1)
        self.assertEqual(rep_ok2["n_db_persisted"], 1)
        with db.ExoMonoDB(db_path) as store:
            rows = store.connection.execute(
                "SELECT COUNT(*) FROM agent_reviews WHERE candidate_id = ? AND reviewer_role = ?",
                ("modea_tic298663873_s14_t1812.00", "skeptic_llm"),
            ).fetchone()
            self.assertEqual(int(rows[0]), 1)


if __name__ == "__main__":
    absltest.main()
