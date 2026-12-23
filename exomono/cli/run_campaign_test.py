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

    def test_execute_campaigns_mode_a_v2_offline(self):
        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache")
        out_dir = tmpdir / "campaigns_v2"
        res = run_campaign.execute_campaigns(
            campaign="mode_a_v2",
            output_dir=out_dir,
            cfg=cfg,
            max_targets=5,
            mc_samples=1000,
            offline=True,
            skip_db_targets=True,
            include_tier2_bd=True,
        )
        self.assertIn("mode_a_v2", res)
        self.assertTrue((out_dir / "mode_a_v2" / "pilot_a_summary.json").exists())

    def test_m9_skip_db_targets_forwarded_to_pilot_c_and_ccd_counter_exposed(self):
        from unittest import mock

        tmpdir = Path(self.create_tempdir().full_path)
        cfg = config.PipelineConfig(cache_dir=tmpdir / "cache_m9")
        out_dir = tmpdir / "campaigns_m9"
        with mock.patch(
            "exomono.campaigns.pilot_c.run_pilot_c_sweep",
            wraps=run_campaign.pilot_c.run_pilot_c_sweep,
        ) as spy_c:
            res = run_campaign.execute_campaigns(
                campaign="pilot_c",
                output_dir=out_dir,
                cfg=cfg,
                max_targets=2,
                offline=True,
                skip_db_targets=True,
            )
        spy_c.assert_called_once()
        self.assertTrue(spy_c.call_args.kwargs["skip_db_targets"])
        self.assertIn("n_ccd_coincident_filtered", res["pilot_c"])


if __name__ == "__main__":
    absltest.main()
