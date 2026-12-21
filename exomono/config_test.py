"""Unit tests for exomono.config."""

from pathlib import Path

from absl.testing import absltest
from absl.testing import parameterized

from exomono import config


class ConfigTest(parameterized.TestCase):

    def test_default_config_values(self):
        cfg = config.PipelineConfig()
        self.assertEqual(cfg.cache_max_gb, 50.0)
        self.assertEqual(cfg.db_path, Path("cache/exomono.db"))
        # W = 3 * T14_max = 3 * 36 h = 4.5 days.
        self.assertAlmostEqual(cfg.detrend.window_length_days, 4.5, places=6)
        self.assertGreater(
            cfg.matched_filter.min_snr_blind, cfg.matched_filter.min_snr_targeted
        )
        self.assertEqual(cfg.matched_filter.min_snr_targeted, 6.5)
        self.assertEqual(cfg.vetting.min_vetting_snr_red, 6.5)
        self.assertLess(
            cfg.vetting.rotation_amp_to_depth_warn, cfg.vetting.rotation_amp_to_depth_fail
        )
        self.assertLess(
            cfg.vetting.max_intransit_gap_frac_warn, cfg.vetting.max_intransit_gap_frac_fail
        )
        # Duration bank spacing ratio must stay <= 1.25.
        durations = cfg.matched_filter.durations_hours
        for prev_d, next_d in zip(durations, durations[1:]):
            self.assertLessEqual(next_d / prev_d, 1.255)
        self.assertGreaterEqual(cfg.vetting.gaia_neighbor_search_arcsec, 150.0)
        self.assertLess(
            cfg.vetting.warn_planet_radius_rjup, cfg.vetting.max_planet_radius_rjup
        )

    def test_config_hash_ignores_runtime_paths(self):
        cfg_a = config.PipelineConfig(cache_dir=Path("cache_a"), cache_max_gb=10.0)
        cfg_b = config.PipelineConfig(cache_dir=Path("cache_b"), cache_max_gb=100.0)
        self.assertEqual(cfg_a.config_hash(), cfg_b.config_hash())

    @parameterized.named_parameters(
        ("detrend_duration_change", {"detrend": config.DetrendConfig(max_duration_hours=72.0)}),
        ("snr_threshold_change", {"matched_filter": config.MatchedFilterConfig(min_snr_blind=8.0)}),
        ("vetting_radius_change", {"vetting": config.VettingConfig(max_planet_radius_rjup=1.8)}),
    )
    def test_config_hash_changes_on_scientific_param_update(self, overrides):
        base = config.PipelineConfig()
        modified = config.PipelineConfig(**overrides)
        self.assertNotEqual(base.config_hash(), modified.config_hash())


if __name__ == "__main__":
    absltest.main()
