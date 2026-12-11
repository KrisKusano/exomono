"""Offline unit tests for `exomono.agent.protocol`."""

from __future__ import annotations

from absl.testing import absltest

from exomono.agent.protocol import (
    AgentVerdict,
    NumericCitation,
    build_skeptic_packet,
    extract_numeric_tokens,
    resolve_packet_field,
    validate_and_gate_verdict,
)
from exomono.vet.schema import CheckResult


class ProtocolTest(absltest.TestCase):
    def _sample_packet(self, centroid_status: str = "PASS", centroid_val: float = 0.85):
        checks = [
            CheckResult(
                name="difference_image_centroid",
                status=centroid_status,  # type: ignore[arg-type]
                score=0.95 if centroid_status == "PASS" else 0.0,
                metrics={"centroid_offset_sigma": centroid_val},
                explanation="Centroid diagnostic.",
            ),
            CheckResult(
                name="fpp_indicative",
                status="WARN",
                score=0.75,
                metrics={"fpp_p50": 0.008, "nfpp_p50": 0.0002},
                explanation="Requires RV confirmation.",
            ),
        ]
        return build_skeptic_packet(
            candidate_id="cand_proto",
            tic_id_for_blinding=298663873,
            t0_btjd=1978.12,
            duration_hours=24.0,
            depth_ppm=4200.0,
            snr_red=18.5,
            check_results=checks,
        )

    def test_resolve_fields_and_valid_citations_pass(self):
        pkt = self._sample_packet()
        self.assertTrue(pkt.blinded_host_id.startswith("BLIND-"))
        ok, val = resolve_packet_field(pkt, "thresholds.max_centroid_offset_sigma")
        self.assertTrue(ok)
        self.assertAlmostEqual(float(val), 3.0)  # type: ignore[arg-type]

        verdict = AgentVerdict(
            candidate_id="cand_proto",
            disposition="CANDIDATE_FOR_HUMAN_REVIEW",
            summary="Clean centroid 0.85sigma (< 3.0) with fpp_indicative 0.008.",
            key_risks=["fpp_indicative WARN: FPP=0.008 requires RV mass confirmation."],
            citations=[
                NumericCitation(field_id="metrics.difference_image_centroid.centroid_offset_sigma", cited_value=0.85),
                NumericCitation(field_id="thresholds.max_centroid_offset_sigma", cited_value=3.0),
                NumericCitation(field_id="metrics.fpp_indicative.fpp_p50", cited_value=0.008),
            ],
        )
        gated = validate_and_gate_verdict(pkt, verdict)
        self.assertTrue(gated.citation_validation_passed, gated.validation_errors)
        self.assertEqual(gated.disposition, "CANDIDATE_FOR_HUMAN_REVIEW")
        self.assertFalse(gated.deterministic_fail_locked)

    def test_deterministic_fail_cannot_be_overridden_and_ungrounded_numbers_caught(self):
        pkt_fail = self._sample_packet(centroid_status="FAIL", centroid_val=5.4)
        bad_override = AgentVerdict(
            candidate_id="cand_proto",
            disposition="CANDIDATE_FOR_HUMAN_REVIEW",
            summary="Centroid is 5.4 sigma, and secret hallucination is 99.9.",
            key_risks=["fpp_indicative checked."],
            citations=[
                NumericCitation(field_id="metrics.difference_image_centroid.centroid_offset_sigma", cited_value=5.4),
                NumericCitation(field_id="metrics.difference_image_centroid.nonexistent", cited_value=1.0),
                NumericCitation(field_id="metrics.fpp_indicative.fpp_p50", cited_value=0.25),
            ],
        )
        gated = validate_and_gate_verdict(pkt_fail, bad_override)
        self.assertEqual(gated.disposition, "REJECT")
        self.assertTrue(gated.deterministic_fail_locked)
        self.assertFalse(gated.citation_validation_passed)
        blob = "\n".join(gated.validation_errors)
        self.assertIn("illegally overrode", blob)
        self.assertIn("not found", blob)
        self.assertIn("mismatch", blob)
        self.assertIn("99.9", blob)

    def test_extract_numeric_tokens_ignores_identifiers_dates_and_bullets(self):
        prose = (
            "1) Review DR4 SB2 T0=1978.12 on 2026-12-09 for SYNTH-8665, pos_01_SYNTH-8665, "
            "neg_02_off_target_beb_SYNTH-5986, EXOFOP_FP_01, and metrics.fpp_indicative.fpp_p50:\n"
            "(2) offset=\"-0.25\" sigma, depth=4200ppm, FPP=1.5e-3 (band 16-84%)."
        )
        nums = extract_numeric_tokens(prose)
        self.assertIn(1978.12, nums)
        self.assertIn(-0.25, nums)
        self.assertIn(4200.0, nums)
        self.assertIn(1.5e-3, nums)
        self.assertNotIn(1.0, nums)
        self.assertNotIn(2.0, nums)
        self.assertNotIn(4.0, nums)
        self.assertNotIn(2026.0, nums)
        self.assertNotIn(8665.0, nums)
        self.assertNotIn(5986.0, nums)
        self.assertNotIn(50.0, nums)
        self.assertNotIn(-84.0, nums)

    def test_ungrounded_scanner_catches_tricky_hyphen_dot_paren_and_quoted_signs(self):
        self.assertEqual(extract_numeric_tokens("foo-99.9 bar"), [99.9])
        self.assertEqual(extract_numeric_tokens("check.99.9"), [99.9])
        self.assertEqual(extract_numeric_tokens("there were (12) candidates"), [12.0])
        self.assertEqual(extract_numeric_tokens("(count 12) is high"), [12.0])
        self.assertEqual(extract_numeric_tokens('offset="-0.25" sigma'), [-0.25])

        pkt = self._sample_packet()
        for bad_prose in (
            "Suspicious foo-99.9 bar artifact.",
            "Metric check.99.9 anomaly.",
            "there were (12) candidates",
            "(count 12) is high",
            'offset="-0.25" sigma',
        ):
            verdict = AgentVerdict(
                candidate_id="cand_proto",
                disposition="HOLD_NEED_DATA",
                summary=bad_prose,
                key_risks=["fpp_indicative WARN reviewed."],
                citations=[
                    NumericCitation(
                        field_id="metrics.fpp_indicative.fpp_p50",
                        cited_value=0.008,
                    )
                ],
            )
            gated = validate_and_gate_verdict(pkt, verdict)
            self.assertFalse(gated.citation_validation_passed, f"Missed: {bad_prose}")
            self.assertIn("Ungrounded quantitative number", "\n".join(gated.validation_errors))

    def test_campaign_candidate_id_stripped_verbatim_and_bool_strings_accepted(self):
        checks = [
            CheckResult(
                name="fpp_indicative",
                status="WARN",
                score=0.75,
                metrics={"fpp_p50": 0.025, "requires_rv_for_confirmation": True},
                explanation="Requires RV confirmation.",
            ),
        ]
        pkt = build_skeptic_packet(
            candidate_id="modec_tic236062374_s15_t1731.69",
            tic_id_for_blinding=236062374,
            t0_btjd=1731.69,
            duration_hours=18.0,
            depth_ppm=3200.0,
            snr_red=15.0,
            check_results=checks,
        )
        ok_hold, hold_val = resolve_packet_field(pkt, "thresholds.fpp_hold_threshold")
        self.assertTrue(ok_hold)
        self.assertAlmostEqual(float(hold_val), 0.06)

        verdict = AgentVerdict(
            candidate_id="modec_tic236062374_s15_t1731.69",
            disposition="CANDIDATE_FOR_HUMAN_REVIEW",
            summary=(
                "Candidate modec_tic236062374_s15_t1731.69 has fpp_p50=0.025 "
                "below thresholds.fpp_hold_threshold=0.06."
            ),
            key_risks=["fpp_indicative WARN reviewed; RV follow-up required."],
            citations=[
                NumericCitation(field_id="metrics.fpp_indicative.fpp_p50", cited_value=0.025),
                NumericCitation(field_id="thresholds.fpp_hold_threshold", cited_value=0.06),
                NumericCitation(
                    field_id="metrics.fpp_indicative.requires_rv_for_confirmation",
                    cited_value="true",
                ),
            ],
        )
        gated = validate_and_gate_verdict(pkt, verdict)
        self.assertTrue(gated.citation_validation_passed, msg=str(gated.validation_errors))

        # Wrong boolean string must still fail.
        bad_bool = verdict.model_copy(
            update={
                "citations": [
                    NumericCitation(field_id="metrics.fpp_indicative.fpp_p50", cited_value=0.025),
                    NumericCitation(field_id="thresholds.fpp_hold_threshold", cited_value=0.06),
                    NumericCitation(
                        field_id="metrics.fpp_indicative.requires_rv_for_confirmation",
                        cited_value="false",
                    ),
                ]
            }
        )
        gated_bad = validate_and_gate_verdict(pkt, bad_bool)
        self.assertFalse(gated_bad.citation_validation_passed)


if __name__ == "__main__":
    absltest.main()
