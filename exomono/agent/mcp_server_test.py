"""In-process JSON-RPC 2.0 unit tests for `exomono.agent.mcp_server`."""

from __future__ import annotations

import io
import json

from absl.testing import absltest

from exomono.agent.mcp_server import handle_jsonrpc_message, serve_stdio
from exomono.agent.protocol import build_skeptic_packet
from exomono.vet.schema import CheckResult


class McpServerTest(absltest.TestCase):
    def test_initialize_notifications_silently_ignored_tools_list_and_call(self):
        pkt = build_skeptic_packet(
            candidate_id="cand_mcp",
            tic_id_for_blinding=123456,
            t0_btjd=2000.0,
            duration_hours=18.0,
            depth_ppm=3500.0,
            snr_red=16.0,
            check_results=[
                CheckResult(
                    name="difference_image_centroid",
                    status="PASS",
                    score=0.95,
                    metrics={"centroid_offset_sigma": 0.4},
                    explanation="On target.",
                )
            ],
        )

        # Mix requests AND a JSON-RPC notification (`notifications/initialized`, no `id`)
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": None, "method": "notifications/cancelled"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "run_skeptic_audit",
                    "arguments": {"packet": pkt.model_dump(mode="json")},
                },
            },
        ]
        in_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        out_buf = io.StringIO()
        serve_stdio(in_stream=in_buf, out_stream=out_buf)

        out_lines = [line for line in out_buf.getvalue().splitlines() if line.strip()]
        # Only the 3 non-notification requests should produce responses; notifications emit ZERO output
        self.assertEqual(len(out_lines), 3)

        r_init, r_list, r_call = [json.loads(line) for line in out_lines]
        self.assertEqual(r_init["id"], 1)
        self.assertEqual(r_init["result"]["serverInfo"]["name"], "exomono-mcp")

        self.assertEqual(r_list["id"], 2)
        tool_names = {t["name"] for t in r_list["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "predict_gaia_windows",
                "scan_tess_lightcurve",
                "vet_candidate",
                "build_dossier",
                "run_skeptic_audit",
                "preregister_candidate",
            },
        )

        self.assertEqual(r_call["id"], 3)
        self.assertFalse(r_call["result"]["isError"])
        verdict = json.loads(r_call["result"]["content"][0]["text"])
        self.assertEqual(verdict["disposition"], "CANDIDATE_FOR_HUMAN_REVIEW")
        self.assertTrue(verdict["citation_validation_passed"])

    def test_unknown_method_parse_error_and_invalid_param_types(self):
        err_parse = handle_jsonrpc_message("{bad json")
        self.assertIsNotNone(err_parse)
        self.assertEqual(err_parse["error"]["code"], -32700)  # type: ignore[index]

        err_meth = handle_jsonrpc_message(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "foo/bar"}))
        self.assertIsNotNone(err_meth)
        self.assertEqual(err_meth["error"]["code"], -32601)  # type: ignore[index]

        # Non-dict params & non-dict arguments must return -32602 cleanly without crashing
        for bad_req in (
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": ["bad"]},
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": "bad"},
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "run_skeptic_audit", "arguments": ["bad"]},
            },
        ):
            resp = handle_jsonrpc_message(json.dumps(bad_req))
            self.assertIsNotNone(resp)
            self.assertEqual(resp["error"]["code"], -32602)  # type: ignore[index]


if __name__ == "__main__":
    absltest.main()
