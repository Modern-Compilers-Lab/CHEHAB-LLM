"""
Tests for MAP-Elites feature behaviour in fhe_evolve.database.

The diversity-cache and complexity-bin feature-dimension dispatch was
removed. The remaining tests exercise the generic metric-driven feature
coordinate path that drives all real runs.
"""

import logging
import unittest

from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase


class TestMapElitesFeatures(unittest.TestCase):
    def setUp(self):
        config = Config()
        config.database.in_memory = True
        config.database.feature_dimensions = ["score"]
        config.database.feature_bins = 10
        self.db = ProgramDatabase(config.database)

    def test_feature_stats_update(self):
        """Feature statistics accumulate min/max/values on update."""
        self.assertEqual(len(self.db.feature_stats), 0)

        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        for val in values:
            self.db._update_feature_stats("test_feature", val)

        stats = self.db.feature_stats["test_feature"]
        self.assertEqual(stats["min"], 10.0)
        self.assertEqual(stats["max"], 50.0)
        self.assertEqual(stats["values"], values)

    def test_feature_scaling_minmax(self):
        """Min-max scaling maps values into [0, 1]."""
        for val in (10.0, 30.0, 50.0, 70.0, 90.0):
            self.db._update_feature_stats("metric", val)

        self.assertAlmostEqual(self.db._scale_feature_value("metric", 10.0), 0.0, places=5)
        self.assertAlmostEqual(self.db._scale_feature_value("metric", 90.0), 1.0, places=5)
        self.assertAlmostEqual(self.db._scale_feature_value("metric", 50.0), 0.5, places=5)

    def test_feature_scaling_with_identical_values(self):
        """Scaler returns 0.5 when min == max (degenerate range)."""
        self.db._update_feature_stats("metric", 100.0)
        self.assertEqual(self.db._scale_feature_value("metric", 100.0), 0.5)

    def test_default_feature_dimensions(self):
        """The default descriptors are vectorization_ratio and rotation_share."""
        config = Config()
        self.assertEqual(
            config.database.feature_dimensions,
            ["vectorization_ratio", "rotation_share"],
        )

    def test_missing_feature_dimension_warns_and_defaults_to_bin_zero(self):
        """A program missing a configured feature dim warns and falls into bin 0."""
        config = Config()
        config.database.in_memory = True
        config.database.feature_dimensions = ["nonexistent_metric"]
        db = ProgramDatabase(config.database)

        program = Program(
            id="test_error",
            code="def test(): pass",
            language="python",
            metrics={"score": 0.5},
        )

        with self.assertLogs("fhe_evolve.database", level=logging.WARNING) as cm:
            db.add(program)

        warning_messages = " ".join(cm.output)
        self.assertIn("nonexistent_metric", warning_messages)

    def test_per_dimension_bins(self):
        """Per-dimension bin counts override the global feature_bins."""
        config = Config()
        config.database.in_memory = True
        config.database.feature_dimensions = ["alpha", "beta", "score"]
        config.database.feature_bins = {"alpha": 20, "beta": 10, "score": 5}
        db = ProgramDatabase(config.database)

        self.assertEqual(db.feature_bins_per_dim["alpha"], 20)
        self.assertEqual(db.feature_bins_per_dim["beta"], 10)
        self.assertEqual(db.feature_bins_per_dim["score"], 5)

        program = Program(
            id="test_bins",
            code="def test():\n    return 42",
            language="python",
            metrics={"alpha": 0.4, "beta": 0.7, "score": 0.8},
        )
        db.add(program)
        coords = db._calculate_feature_coords(program)

        self.assertLess(coords[0], 20)
        self.assertLess(coords[1], 10)
        self.assertLess(coords[2], 5)


if __name__ == "__main__":
    unittest.main()
