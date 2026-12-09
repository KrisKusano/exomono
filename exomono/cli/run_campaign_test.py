"""Offline unit tests for `exomono.cli.run_campaign`."""

from __future__ import annotations

import json
from pathlib import Path

from absl.testing import absltest

from exomono import config
from exomono.cli import run_campaign


class RunCampaignCliTest(absltest.TestCase):
    def test_execute_campaigns_offline_all_writes_artifacts(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")
        out_dir = tmpdir / "campaigns"

        res = run_campaign.execute_campaigns(
            campaign="all",
            output_dir=out_dir,
            cfg=cfg,
            max_targets=3,
            mc_samples=1000,
            eng_trials_per_cell=1,
            eng_durations_hours=(4.0, 48.0),
            eng_depths_ppm=(1500.0, 8000.0),
            offline=True,
        )
        self.assertIn("pilot_a", res)
        self.assertIn("pilot_b", res)
        self.assertIn("pilot_c", res)
        self.assertTrue((out_dir / "campaign_overview.json").exists())
        self.assertTrue((out_dir / "pilot_a" / "pilot_a_summary.json").exists())
        self.assertTrue((out_dir / "pilot_b" / "pilot_b_engineering.json").exists())
        self.assertTrue((out_dir / "pilot_b" / "pilot_b_completeness.png").exists())
        self.assertTrue((out_dir / "pilot_b" / "pilot_b_sweep_summary.json").exists())
        self.assertTrue((out_dir / "pilot_c" / "pilot_c_summary.json").exists())
        parsed = json.loads((out_dir / "campaign_overview.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed["campaign"], "all")


if __name__ == "__main__":
    absltest.main()
