"""Offline unit tests for `exomono.agent.skeptic`."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest
import httpx

from exomono.agent.protocol import build_skeptic_packet
from exomono.agent.skeptic import (
    DeterministicSkepticBackend,
    HttpLlmSkepticBackend,
    load_skeptic_rubric,
    run_skeptic_review,
)
from exomono.storage import db
from exomono.vet.schema import CheckResult


class SkepticTest(absltest.TestCase):
    def _clean_packet(self):
        checks = [
            CheckResult(
                name="difference_image_centroid",
                status="PASS",
                score=0.98,
                metrics={"centroid_offset_sigma": 0.4},
                explanation="On-target.",
            ),
            CheckResult(
                name="transit_fit_morphology",
                status="PASS",
                score=0.95,
                metrics={"rp_rjup": 0.82},
                explanation="Planetary.",
            ),
            CheckResult(
                name="fpp_indicative",
                status="WARN",
                score=0.75,
                metrics={"fpp_p50": 0.005, "nfpp_p50": 0.0001},
                explanation="Indicative FPP without AO.",
            ),
        ]
        return build_skeptic_packet(
            candidate_id="cand_sk_1",
            tic_id_for_blinding=298663873,
            t0_btjd=1978.12,
            duration_hours=24.0,
            depth_ppm=4200.0,
            snr_red=20.0,
            check_results=checks,
        )

    def test_deterministic_skeptic_review_and_fk_safe_db_persistence(self):
        tmpdir = Path(self.create_tempdir().full_path)
        db_path = tmpdir / "exomono.sqlite"
        pkt = self._clean_packet()

        with db.ExoMonoDB(db_path) as store:
            verdict = run_skeptic_review(
                packet=pkt,
                backend=DeterministicSkepticBackend(),
                store=store,
                tic_id=298663873,
                sector=20,
            )
            row = store.connection.execute(
                "SELECT reviewer_role, disposition FROM agent_reviews WHERE candidate_id = ?",
                ("cand_sk_1",),
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["reviewer_role"], "skeptic")
            self.assertEqual(row["disposition"], verdict.disposition)

        self.assertTrue(verdict.citation_validation_passed, verdict.validation_errors)
        self.assertEqual(verdict.disposition, "CANDIDATE_FOR_HUMAN_REVIEW")

    def test_http_llm_skeptic_backend_gates_illegal_fail_override(self):
        checks = [
            CheckResult(
                name="difference_image_centroid",
                status="FAIL",
                score=0.0,
                metrics={"centroid_offset_sigma": 6.2},
                explanation="Off-target BEB.",
            )
        ]
        pkt_fail = build_skeptic_packet(
            candidate_id="cand_sk_fail",
            tic_id_for_blinding=111222,
            t0_btjd=1900.0,
            duration_hours=12.0,
            depth_ppm=5000.0,
            snr_red=15.0,
            check_results=checks,
        )

        # Mock an LLM trying to override a deterministic FAIL -> machine check MUST lock REJECT
        llm_reply = {
            "candidate_id": "cand_sk_fail",
            "reviewer_role": "skeptic",
            "disposition": "CANDIDATE_FOR_HUMAN_REVIEW",
            "summary": "Centroid offset is 6.2 sigma.",
            "key_risks": ["difference_image_centroid exceeded 3.0 sigma."],
            "citations": [
                {"field_id": "metrics.difference_image_centroid.centroid_offset_sigma", "cited_value": 6.2},
                {"field_id": "thresholds.max_centroid_offset_sigma", "cited_value": 3.0},
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(llm_reply)}}]},
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            be = HttpLlmSkepticBackend("openai", api_key="test-key", http_client=client)
            verdict = be.evaluate(pkt_fail, load_skeptic_rubric())

        self.assertEqual(verdict.disposition, "REJECT")
        self.assertTrue(verdict.deterministic_fail_locked)
        self.assertFalse(verdict.citation_validation_passed)


if __name__ == "__main__":
    absltest.main()
