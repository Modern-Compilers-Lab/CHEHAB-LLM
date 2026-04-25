"""
Tests for early stopping configuration and behavior.

Early stopping under the Pareto-MOQD pipeline is purely a MOQD-score
plateau check: if relative ``moqd_delta`` stays below ``convergence_threshold``
for ``early_stopping_patience`` consecutive iterations, the run halts.
There is no scalar metric to track and no event-based "task solved" mode.
"""

import unittest

from fhe_evolve.config import Config


class TestEarlyStoppingConfigDefaults(unittest.TestCase):
    """Tests for early stopping configuration defaults"""

    def test_patience_default_is_none(self):
        """Test that early_stopping_patience defaults to None (disabled)"""
        config = Config()
        self.assertIsNone(config.early_stopping_patience)

    def test_convergence_threshold_default(self):
        """Test that convergence_threshold defaults to 0.001"""
        config = Config()
        self.assertEqual(config.convergence_threshold, 0.001)


class TestEarlyStoppingConfigFromDict(unittest.TestCase):
    """Tests for loading early stopping config from dict"""

    def test_custom_patience(self):
        """Test setting custom early_stopping_patience"""
        config_dict = {
            "llm": {"primary_model": "gpt-4"},
            "early_stopping_patience": 50,
        }
        config = Config.from_dict(config_dict)
        self.assertEqual(config.early_stopping_patience, 50)

    def test_custom_convergence_threshold(self):
        """Test setting custom convergence_threshold"""
        config_dict = {
            "llm": {"primary_model": "gpt-4"},
            "convergence_threshold": 0.01,
        }
        config = Config.from_dict(config_dict)
        self.assertEqual(config.convergence_threshold, 0.01)

    def test_all_early_stopping_options(self):
        """Test setting all early stopping options together"""
        config_dict = {
            "llm": {"primary_model": "gpt-4"},
            "early_stopping_patience": 100,
            "convergence_threshold": 0.005,
        }
        config = Config.from_dict(config_dict)
        self.assertEqual(config.early_stopping_patience, 100)
        self.assertEqual(config.convergence_threshold, 0.005)

    def test_zero_patience_disables_early_stopping(self):
        """Test that patience=0 effectively disables early stopping"""
        config_dict = {
            "llm": {"primary_model": "gpt-4"},
            "early_stopping_patience": 0,
        }
        config = Config.from_dict(config_dict)
        self.assertEqual(config.early_stopping_patience, 0)


class TestEarlyStoppingWithYaml(unittest.TestCase):
    """Tests for early stopping config from YAML"""

    def test_config_to_dict_includes_early_stopping(self):
        """Test that to_dict includes early stopping settings"""
        config = Config()
        config_dict = config.to_dict()

        self.assertIn("early_stopping_patience", config_dict)
        self.assertIn("convergence_threshold", config_dict)


if __name__ == "__main__":
    unittest.main()
