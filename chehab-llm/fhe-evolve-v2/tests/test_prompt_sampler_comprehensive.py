"""
Comprehensive tests for PromptSampler including inspirations and feature_dimensions
"""

import unittest
from fhe_evolve.config import Config
from fhe_evolve.prompt.sampler import PromptSampler


class TestPromptSamplerComprehensive(unittest.TestCase):
    """Comprehensive tests for prompt sampler edge cases"""

    def setUp(self):
        """Set up test prompt sampler"""
        config = Config()
        # Add feature dimensions to config for testing
        config.database.feature_dimensions = ["complexity", "memory_usage"]
        self.prompt_sampler = PromptSampler(config.prompt)
        self.feature_dimensions = config.database.feature_dimensions

    def test_build_prompt_with_inspirations(self):
        """Test building a prompt with inspiration programs"""
        current_program = "def optimized(): pass"
        parent_program = "def original(): pass"
        program_metrics = {
            "raw_mul_depth": 5,
            "raw_weighted_cost": 120,
            "accuracy": 0.9,
            "speed": 0.8,
            "complexity": 5,
            "memory_usage": 100,
        }

        # Create inspirations with diverse characteristics
        inspirations = [
            {
                "id": "insp1",
                "code": "def fast_implementation(): pass",
                "metrics": {
                    "raw_mul_depth": 3,
                    "raw_weighted_cost": 200,
                    "accuracy": 0.7,
                    "speed": 0.95,
                    "complexity": 3,
                    "memory_usage": 50,
                },
                "metadata": {"diverse": True},
            },
            {
                "id": "insp2",
                "code": "def memory_efficient(): pass",
                "metrics": {
                    "raw_mul_depth": 7,
                    "raw_weighted_cost": 80,
                    "accuracy": 0.8,
                    "speed": 0.5,
                    "complexity": 7,
                    "memory_usage": 20,
                },
                "metadata": {"migrant": True},
            },
        ]

        # Build prompt with inspirations and feature_dimensions
        prompt = self.prompt_sampler.build_prompt(
            current_program=current_program,
            parent_program=parent_program,
            program_metrics=program_metrics,
            inspirations=inspirations,
            feature_dimensions=self.feature_dimensions,
        )

        # Verify prompt was built successfully
        self.assertIn("system", prompt)
        self.assertIn("user", prompt)

        # Check that inspirations are included
        self.assertIn("fast_implementation", prompt["user"])
        self.assertIn("memory_efficient", prompt["user"])

        # Pareto-MOQD per-program metric block is rendered for each program.
        self.assertIn("mul_depth: 3", prompt["user"])
        self.assertIn("weighted_cost: 200", prompt["user"])
        self.assertIn("mul_depth: 7", prompt["user"])
        self.assertIn("weighted_cost: 80", prompt["user"])
        self.assertIn("pareto:", prompt["user"])

    def test_format_inspirations_section_with_feature_dimensions(self):
        """Test _format_inspirations_section directly with feature_dimensions"""
        inspirations = [
            {
                "id": "test1",
                "code": "def test_func(): return 42",
                "metrics": {
                    "raw_mul_depth": 4,
                    "raw_weighted_cost": 150,
                    "accuracy": 0.95,
                    "complexity": 10,  # Feature dimension
                    "memory_usage": 200,  # Feature dimension
                },
                "metadata": {"diverse": True},
            }
        ]

        # Call the method directly
        result = self.prompt_sampler._format_inspirations_section(
            inspirations, "python", feature_dimensions=["complexity", "memory_usage"]
        )

        self.assertIsInstance(result, str)
        self.assertIn("test_func", result)
        # Per-objective display block is rendered for each inspiration.
        self.assertIn("mul_depth: 4", result)
        self.assertIn("weighted_cost: 150", result)

    def test_format_inspirations_section_without_feature_dimensions(self):
        """Test _format_inspirations_section works without feature_dimensions"""
        inspirations = [
            {
                "id": "test2",
                "code": "def another_func(): pass",
                "metrics": {"score": 0.7, "time": 1.2},
                "metadata": {},
            }
        ]

        # Call without feature_dimensions (should use default of None)
        result = self.prompt_sampler._format_inspirations_section(inspirations, "python")

        self.assertIsInstance(result, str)
        self.assertIn("another_func", result)

    def test_determine_program_type_with_feature_dimensions(self):
        """Test _determine_program_type returns Pareto-aware labels.

        With a comparison pool, the method labels programs as Pareto-front
        members or dominated archive members based on (raw_mul_depth,
        raw_weighted_cost). Without a pool, it returns the generic
        ``Archive sample`` label. Metadata flags (diverse/migrant/random)
        still short-circuit the decision.
        """
        program = {
            "metrics": {"raw_mul_depth": 2.0, "raw_weighted_cost": 50.0,
                        "complexity": 5, "memory_usage": 100},
            "metadata": {},
        }

        # Without a comparison pool: generic label.
        no_pool_label = self.prompt_sampler._determine_program_type(
            program, feature_dimensions=["complexity", "memory_usage"]
        )
        self.assertEqual(no_pool_label, "Archive sample")

        # With a Pareto pool that this program dominates: non-dominated.
        front_label = self.prompt_sampler._determine_program_type(
            program,
            feature_dimensions=["complexity", "memory_usage"],
            comparison_pool=[{"raw_mul_depth": 5.0, "raw_weighted_cost": 200.0}],
        )
        self.assertEqual(front_label, "Pareto-front member")

        # With a Pareto pool that dominates this program.
        dominated_label = self.prompt_sampler._determine_program_type(
            program,
            feature_dimensions=["complexity", "memory_usage"],
            comparison_pool=[{"raw_mul_depth": 1.0, "raw_weighted_cost": 25.0}],
        )
        self.assertEqual(dominated_label, "Dominated archive member")

        # Metadata flag still wins.
        program_diverse = {**program, "metadata": {"diverse": True}}
        diverse_label = self.prompt_sampler._determine_program_type(
            program_diverse,
            feature_dimensions=[],
            comparison_pool=[{"raw_mul_depth": 1.0, "raw_weighted_cost": 25.0}],
        )
        self.assertEqual(diverse_label, "Diverse approach")

    def test_extract_unique_features_calls_determine_program_type(self):
        """Test that _extract_unique_features correctly handles program_type determination"""
        program = {
            "code": "",  # Empty code to trigger default features
            "metrics": {"score": 0.5},
            "metadata": {},
        }

        # This should not raise NameError when calling _determine_program_type
        features = self.prompt_sampler._extract_unique_features(program)

        self.assertIsInstance(features, str)
        self.assertIn("approach to the problem", features)

    def test_build_prompt_with_all_optional_parameters(self):
        """Test build_prompt with all optional parameters including inspirations"""
        current_program = "def main(): pass"

        # Comprehensive test data
        previous_programs = [{"id": "prev1", "code": "def v1(): pass", "metrics": {"score": 0.3}}]
        top_programs = [
            {"id": "top1", "code": "def best(): pass", "metrics": {"combined_score": 0.95}}
        ]
        inspirations = [{"id": "insp1", "code": "def creative(): pass", "metrics": {"score": 0.6}}]

        prompt = self.prompt_sampler.build_prompt(
            current_program=current_program,
            parent_program="def parent(): pass",
            program_metrics={"correctness": 1.0, "combined_score": 0.7, "feature1": 10},
            previous_programs=previous_programs,
            top_programs=top_programs,
            inspirations=inspirations,
            language="python",
            evolution_round=5,
            feature_dimensions=["feature1"],
            program_artifacts={"output": "test output"},
        )

        self.assertIn("system", prompt)
        self.assertIn("user", prompt)
        # Verify all components are included
        self.assertIn("main", prompt["user"])
        self.assertIn("best", prompt["user"])
        self.assertIn("creative", prompt["user"])

    def test_metrics_block_renders_pareto_objectives(self):
        """Test that the per-program metric block surfaces the two Pareto
        objectives (raw_mul_depth, raw_weighted_cost) instead of any scalar
        score, even when normalised metrics are also present."""
        metrics = {
            "raw_mul_depth": 4,
            "raw_weighted_cost": 175,
            "accuracy": 0.9,
            "speed": 0.7,
            "complexity": 5,
            "memory_usage": 100,
        }
        feature_dimensions = ["complexity", "memory_usage"]

        prompt = self.prompt_sampler.build_prompt(
            current_program="def test(): pass",
            program_metrics=metrics,
            inspirations=[{"id": "i1", "code": "pass", "metrics": metrics}],
            feature_dimensions=feature_dimensions,
        )

        self.assertIn("mul_depth: 4", prompt["user"])
        self.assertIn("weighted_cost: 175", prompt["user"])

    def test_empty_inspirations_list(self):
        """Test that empty inspirations list doesn't break anything"""
        prompt = self.prompt_sampler.build_prompt(
            current_program="def empty(): pass",
            inspirations=[],  # Empty list
            feature_dimensions=["test_feature"],
        )

        self.assertIn("system", prompt)
        self.assertIn("user", prompt)
        # Should complete without errors

    def test_inspirations_with_missing_metrics(self):
        """Test handling of inspirations with missing or invalid metrics"""
        inspirations = [
            {
                "id": "bad1",
                "code": "def bad(): pass",
                "metrics": {},  # Empty metrics
            },
            {
                "id": "bad2",
                "code": "def worse(): pass",
                # No metrics key at all
            },
        ]

        # Should handle gracefully without errors
        result = self.prompt_sampler._format_inspirations_section(
            inspirations, "python", feature_dimensions=["test"]
        )

        self.assertIsInstance(result, str)

    def test_feature_dimensions_none_vs_empty_list(self):
        """Test that None and empty list for feature_dimensions are handled correctly"""
        program = {"metrics": {"score": 0.5}}

        # Test with None
        type_none = self.prompt_sampler._determine_program_type(program, None)

        # Test with empty list
        type_empty = self.prompt_sampler._determine_program_type(program, [])

        # Both should work and give same result
        self.assertEqual(type_none, type_empty)

    def test_feature_coordinates_formatting_in_prompt(self):
        """Test that feature coordinates are formatted correctly in the prompt"""
        metrics = {"combined_score": 0.75, "complexity": 8, "memory_usage": 150, "cpu_usage": 0.3}

        prompt = self.prompt_sampler.build_prompt(
            current_program="def test(): pass",
            program_metrics=metrics,
            feature_dimensions=["complexity", "memory_usage", "cpu_usage"],
        )

        # Check that feature coordinates are included
        user_msg = prompt["user"]
        self.assertIn("complexity", user_msg)
        self.assertIn("memory_usage", user_msg)
        self.assertIn("cpu_usage", user_msg)


class TestCrossCellFlagging(unittest.TestCase):
    """3b: cross-cell donor descriptor on inspirations.

    An inspiration is "cross-cell" when it sits in a different
    low/mid/high bucket than the parent on at least one feature dimension.
    """

    def setUp(self):
        config = Config()
        config.database.feature_dimensions = ["vectorization_ratio", "rotation_share"]
        self.sampler = PromptSampler(config.prompt)
        self.feature_dimensions = ["vectorization_ratio", "rotation_share"]

    def _build(self, parent_metrics, inspirations):
        return self.sampler.build_prompt(
            current_program="(+ a b)",
            program_metrics=parent_metrics,
            inspirations=inspirations,
            feature_dimensions=self.feature_dimensions,
        )

    def test_cross_cell_inspiration_gets_descriptor(self):
        parent = {"raw_mul_depth": 5, "raw_weighted_cost": 100,
                  "vectorization_ratio": 0.1, "rotation_share": 0.05}
        cross = {
            "id": "cross", "code": "(VecMulRot a b 1)",
            "metrics": {"raw_mul_depth": 7, "raw_weighted_cost": 80,
                        "vectorization_ratio": 0.9, "rotation_share": 0.7},
        }
        prompt = self._build(parent, [cross])
        self.assertIn("Cross-cell donor", prompt["user"])
        self.assertIn("vec: low", prompt["user"])
        self.assertIn("rot: low", prompt["user"])

    def test_same_cell_inspiration_no_descriptor(self):
        parent = {"raw_mul_depth": 5, "raw_weighted_cost": 100,
                  "vectorization_ratio": 0.1, "rotation_share": 0.05}
        same = {
            "id": "same", "code": "(+ c d)",
            "metrics": {"raw_mul_depth": 6, "raw_weighted_cost": 90,
                        "vectorization_ratio": 0.15, "rotation_share": 0.1},
        }
        prompt = self._build(parent, [same])
        self.assertNotIn("Cross-cell donor", prompt["user"])

    def test_cross_cell_descriptor_flags_only_diverging_dimensions(self):
        # vec stays in the same bucket, rot moves: descriptor should
        # mention rot and NOT vec.
        parent = {"raw_mul_depth": 5, "raw_weighted_cost": 100,
                  "vectorization_ratio": 0.5, "rotation_share": 0.05}
        cross = {
            "id": "cross", "code": "(<< a 3)",
            "metrics": {"raw_mul_depth": 4, "raw_weighted_cost": 110,
                        "vectorization_ratio": 0.55, "rotation_share": 0.85},
        }
        prompt = self._build(parent, [cross])
        self.assertIn("Cross-cell donor", prompt["user"])
        self.assertIn("rot: low", prompt["user"])
        # Specifically: no "vec:" appears inside the cross-cell tag itself.
        # We probe the tag region directly to avoid matching unrelated
        # mentions of "vectorization_ratio" elsewhere in the prompt.
        import re
        tag = re.search(r"Cross-cell donor \(([^)]+)\)", prompt["user"])
        self.assertIsNotNone(tag)
        self.assertNotIn("vec:", tag.group(1))

    def test_no_descriptor_when_feature_dimensions_missing(self):
        parent = {"raw_mul_depth": 5, "raw_weighted_cost": 100,
                  "vectorization_ratio": 0.1, "rotation_share": 0.05}
        cross = {
            "id": "cross", "code": "(VecMulRot a b 1)",
            "metrics": {"raw_mul_depth": 7, "raw_weighted_cost": 80,
                        "vectorization_ratio": 0.9, "rotation_share": 0.7},
        }
        prompt = self.sampler.build_prompt(
            current_program="(+ a b)",
            program_metrics=parent,
            inspirations=[cross],
            feature_dimensions=[],
        )
        self.assertNotIn("Cross-cell donor", prompt["user"])

    def test_descriptor_leads_unique_features(self):
        # The cross-cell descriptor should appear *before* other
        # unique-feature entries so the LLM reads it first.
        parent = {"raw_mul_depth": 5, "raw_weighted_cost": 100,
                  "vectorization_ratio": 0.1, "rotation_share": 0.05}
        cross = {
            "id": "cross", "code": "(rotate a 1)",
            "metrics": {"raw_mul_depth": 7, "raw_weighted_cost": 80,
                        "vectorization_ratio": 0.9, "rotation_share": 0.7,
                        "accuracy": 0.95},
        }
        prompt = self._build(parent, [cross])
        text = prompt["user"]
        cross_idx = text.find("Cross-cell donor")
        # Any other unique-feature is appended after the cross-cell tag.
        for tail in ("Uses rotation operations", "Excellent accuracy"):
            tail_idx = text.find(tail)
            if tail_idx == -1:
                continue
            self.assertLess(cross_idx, tail_idx)


if __name__ == "__main__":
    unittest.main()
