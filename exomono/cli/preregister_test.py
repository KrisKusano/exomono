"""Offline unit tests for `exomono.cli.preregister`."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest

from exomono import config
from exomono.cli import preregister
from exomono.report.preregister import PreregistrationManifest, verify_manifest_sha256
from exomono.storage import db


class PreregisterCliTest(absltest.TestCase):
    def test_execute_preregistration_persists_manifest_zenodo_and_db_row(self):
        tmpdir = Path(self.create_tempdir().full_path)
        out_dir = tmpdir / "prereg"
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")

        summary = preregister.execute_preregistration(
            candidate_id="cand_cli_1",
            tic_id=777888,
            t0_btjd=2222.5,
            duration_hours=18.0,
            depth_ppm=3600.0,
            period_p16_days=140.0,
            period_p50_days=200.0,
            period_p84_days=290.0,
            output_dir=out_dir,
            cfg=cfg,
            export_zenodo=True,
        )

        self.assertEqual(summary["candidate_id"], "cand_cli_1")
        self.assertEqual(len(summary["sha256"]), 64)
        self.assertTrue(Path(summary["manifest_path"]).exists())
        self.assertTrue(Path(summary["zenodo_metadata_path"]).exists())

        loaded = PreregistrationManifest.model_validate(
            json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
        )
        self.assertTrue(verify_manifest_sha256(loaded))

        with db.ExoMonoDB(cfg.db_path) as store:
            row = store.connection.execute(
                "SELECT reviewer_role, disposition, preregistration_sha256 FROM agent_reviews WHERE candidate_id = ?",
                ("cand_cli_1",),
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["reviewer_role"], "preregister")
            self.assertEqual(row["disposition"], "PREREGISTERED")
            self.assertEqual(row["preregistration_sha256"], loaded.sha256)


if __name__ == "__main__":
    absltest.main()
