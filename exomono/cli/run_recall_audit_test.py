"""Offline unit tests for `exomono.cli.run_recall_audit`."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest

from exomono import config
from exomono.cli.run_recall_audit import execute_recall_audit


class RunRecallAuditTest(absltest.TestCase):
    def test_offline_synthetic_recall_audit_with_tpf_and_cross_pipeline(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")
        out_dir = tmpdir / "audit_out"

        rep = execute_recall_audit(
            output_dir=out_dir,
            cfg=cfg,
            n_injections=6,
            offline=True,
            seed=7,
        )
        self.assertEqual(rep.n_injections, 6)
        self.assertGreaterEqual(rep.n_mf_detected, 4)
        self.assertGreaterEqual(rep.snr_gt_10_recall, 0.75)

        json_path = out_dir / "full_chain_recall_audit.json"
        md_path = out_dir / "full_chain_recall_audit.md"
        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["host_source"], "synthetic")
        self.assertGreaterEqual(payload["n_hosts_with_tpf"], 1)
        self.assertGreaterEqual(payload["n_hosts_with_secondary_pipeline"], 1)
        self.assertGreaterEqual(payload["n_hosts_with_quality"], 1)


if __name__ == "__main__":
    absltest.main()
