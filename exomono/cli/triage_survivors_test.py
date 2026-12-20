"""Unit tests for production campaign scaling: fast pre-filter, checkpoints, and survivor triage."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest
import numpy as np

from exomono.agent.protocol import AgentVerdict, NumericCitation, build_skeptic_packet
from exomono.campaigns.pipeline_steps import CampaignCheckpoint, run_fast_prefilter_checks
from exomono.cli.triage_survivors import ingest_llm_verdicts, merge_survivor_packets
from exomono.constants import FLAG_DESAT
from exomono.vet.schema import CheckResult


class TriageSurvivorsTest(absltest.TestCase):

    def test_fast_prefilter_catches_momentum_dump_without_network(self):
        t = np.arange(1800.0, 1827.0, 1.0 / 48.0)
        f = np.ones_like(t)
        q = np.zeros(t.size, dtype=np.int64)
        # Put a momentum dump right on the candidate epoch t0=1812.0
        q[np.argmin(np.abs(t - 1812.0))] = FLAG_DESAT
        checks, status = run_fast_prefilter_checks(
            tic_id=123456,
            t0_btjd=1812.0,
            duration_hours=6.0,
            depth_ppm=5000.0,
            sector=14,
            time_btjd=t,
            flux=f,
            quality=q,
        )
        self.assertEqual(status, "FAIL")
        self.assertEqual(checks[0].name, "quality_and_pointing")

    def test_checkpoint_and_survivor_merge_and_ingest(self):
        root = Path(self.create_tempdir().full_path)
        cp = CampaignCheckpoint(
            root / "pilot_a" / "pilot_a_checkpoint.json",
            root / "pilot_a" / "pilot_a_survivor_packets.json",
        )
        pkt_warn = build_skeptic_packet(
            candidate_id="modea_tic100_s14_t1812.00",
            tic_id_for_blinding=100,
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
                    explanation="Indicative FPP.",
                )
            ],
        )
        cp.mark_done("999001")
        cp.add_survivor_packet(pkt_warn.model_dump(mode="json"))
        cp.flush()

        cp2 = CampaignCheckpoint(cp.checkpoint_path, cp.survivor_packets_path)
        cp2.load()
        self.assertTrue(cp2.is_done("999001"))
        self.assertEqual(len(cp2.survivor_packets), 1)

        out_dir = root / "triage"
        merged_path = out_dir / "blinded_survivors.json"
        merged = merge_survivor_packets(root, merged_path)
        self.assertEqual(len(merged), 1)

        verdicts_path = out_dir / "llm_verdicts.json"
        verdict = AgentVerdict(
            candidate_id="modea_tic100_s14_t1812.00",
            disposition="CANDIDATE_FOR_HUMAN_REVIEW",
            summary="Clean candidate with fpp_p50=0.02 and snr_red=12.5.",
            key_risks=["fpp_indicative WARN: metrics.fpp_indicative.fpp_p50=0.02."],
            citations=[
                NumericCitation(field_id="metrics.fpp_indicative.fpp_p50", cited_value=0.02),
                NumericCitation(field_id="snr_red", cited_value=12.5),
            ],
        )
        verdicts_path.write_text(
            json.dumps([verdict.model_dump(mode="json")]), encoding="utf-8"
        )

        rep = ingest_llm_verdicts(merged_path, verdicts_path, out_dir)
        self.assertEqual(rep["n_candidates_for_human_review"], 1)
        self.assertEqual(rep["citation_validation_pass_count"], 1)
        self.assertTrue((out_dir / "llm_triage_report.md").exists())


if __name__ == "__main__":
    absltest.main()
