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

    def test_http_llm_skeptic_backend_anthropic_and_gemini_paths(self):
        pkt = self._clean_packet()
        valid_reply = {
            "candidate_id": "cand_sk_1",
            "reviewer_role": "skeptic",
            "disposition": "CANDIDATE_FOR_HUMAN_REVIEW",
            "summary": "Clean centroid 0.4 sigma with fpp_indicative FPP=0.005.",
            "key_risks": ["fpp_indicative WARN requires RV follow-up."],
            "citations": [
                {"field_id": "metrics.difference_image_centroid.centroid_offset_sigma", "cited_value": 0.4},
                {"field_id": "metrics.fpp_indicative.fpp_p50", "cited_value": 0.005},
            ],
        }
        rubric = load_skeptic_rubric()

        def anthropic_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["x-api-key"], "ant-key")
            return httpx.Response(200, json={"content": [{"text": json.dumps(valid_reply)}]})

        with httpx.Client(transport=httpx.MockTransport(anthropic_handler)) as client:
            v_ant = HttpLlmSkepticBackend("anthropic", api_key="ant-key", http_client=client).evaluate(pkt, rubric)
        self.assertTrue(v_ant.citation_validation_passed, v_ant.validation_errors)
        self.assertEqual(v_ant.disposition, "CANDIDATE_FOR_HUMAN_REVIEW")

        def gemini_handler(request: httpx.Request) -> httpx.Response:
            self.assertIn("key=gem-key", str(request.url))
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": json.dumps(valid_reply)}]}}]},
            )

        with httpx.Client(transport=httpx.MockTransport(gemini_handler)) as client:
            v_gem = HttpLlmSkepticBackend("gemini", api_key="gem-key", http_client=client).evaluate(pkt, rubric)
        self.assertTrue(v_gem.citation_validation_passed, v_gem.validation_errors)
        self.assertEqual(v_gem.disposition, "CANDIDATE_FOR_HUMAN_REVIEW")

    def test_http_llm_skeptic_backend_multimodal_png_all_providers(self):
        tmpdir = Path(self.create_tempdir().full_path)
        png_path = tmpdir / "BLIND-CAND-0001_4panel.png"
        # Minimal valid 1x1 PNG bytes.
        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
            b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        png_path.write_bytes(png_bytes)

        pkt = self._clean_packet()
        valid_reply = {
            "candidate_id": "cand_sk_1",
            "reviewer_role": "skeptic",
            "disposition": "CANDIDATE_FOR_HUMAN_REVIEW",
            "summary": "Clean centroid 0.4 sigma with fpp_indicative FPP=0.005.",
            "key_risks": ["fpp_indicative WARN requires RV follow-up."],
            "citations": [
                {"field_id": "metrics.difference_image_centroid.centroid_offset_sigma", "cited_value": 0.4},
                {"field_id": "metrics.fpp_indicative.fpp_p50", "cited_value": 0.005},
            ],
        }
        rubric = load_skeptic_rubric()

        def openai_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            user_content = body["messages"][1]["content"]
            self.assertIsInstance(user_content, list)
            self.assertEqual(user_content[1]["type"], "image_url")
            self.assertTrue(user_content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            # Ensure local file path is excluded from the text prompt.
            self.assertNotIn("BLIND-CAND-0001_4panel.png", user_content[0]["text"])
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(valid_reply)}}]})

        with httpx.Client(transport=httpx.MockTransport(openai_handler)) as client:
            be_oai = HttpLlmSkepticBackend("openai", api_key="oai-key", http_client=client)
            v_oai = run_skeptic_review(pkt, backend=be_oai, image_path=png_path)
        self.assertTrue(v_oai.citation_validation_passed, v_oai.validation_errors)

        def anthropic_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            ant_content = body["messages"][0]["content"]
            self.assertIsInstance(ant_content, list)
            self.assertEqual(ant_content[0]["type"], "image")
            self.assertEqual(ant_content[0]["source"]["media_type"], "image/png")
            return httpx.Response(200, json={"content": [{"text": json.dumps(valid_reply)}]})

        with httpx.Client(transport=httpx.MockTransport(anthropic_handler)) as client:
            be_ant = HttpLlmSkepticBackend("anthropic", api_key="ant-key", http_client=client)
            v_ant = be_ant.evaluate(pkt, rubric, image_path=png_path)
        self.assertTrue(v_ant.citation_validation_passed, v_ant.validation_errors)

        def gemini_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            parts = body["contents"][0]["parts"]
            self.assertEqual(len(parts), 2)
            self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/png")
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": json.dumps(valid_reply)}]}}]},
            )

        with httpx.Client(transport=httpx.MockTransport(gemini_handler)) as client:
            be_gem = HttpLlmSkepticBackend("gemini", api_key="gem-key", http_client=client)
            v_gem = be_gem.evaluate(pkt, rubric, image_path=png_path)
        self.assertTrue(v_gem.citation_validation_passed, v_gem.validation_errors)


if __name__ == "__main__":
    absltest.main()
