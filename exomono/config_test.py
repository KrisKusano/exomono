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
        self.assertGreaterEqual(cfg.detrend.window_length_days, 3.5)
        self.assertGreater(cfg.matched_filter.min_snr_blind, cfg.matched_filter.min_snr_targeted)

    def test_config_hash_ignores_runtime_paths(self):
        cfg_a = config.PipelineConfig(cache_dir=Path("cache_a"), cache_max_gb=10.0)
        cfg_b = config.PipelineConfig(cache_dir=Path("cache_b"), cache_max_gb=100.0)
        self.assertEqual(cfg_a.config_hash(), cfg_b.config_hash())

    @parameterized.named_parameters(
        ("detrend_window_change", {"detrend": config.DetrendConfig(window_length_days=5.0)}),
        ("snr_threshold_change", {"matched_filter": config.MatchedFilterConfig(min_snr_blind=8.0)}),
        ("vetting_radius_change", {"vetting": config.VettingConfig(max_planet_radius_rjup=1.8)}),
    )
    def test_config_hash_changes_on_scientific_param_update(self, overrides):
        base = config.PipelineConfig()
        modified = config.PipelineConfig(**overrides)
        self.assertNotEqual(base.config_hash(), modified.config_hash())


if __name__ == "__main__":
    absltest.main()
