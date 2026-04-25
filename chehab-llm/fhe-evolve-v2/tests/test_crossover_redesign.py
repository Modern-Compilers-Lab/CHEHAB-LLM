"""Tests for the unified crossover redesign.

Coverage:
  * α derivation + 4-mode dispatch on
    :meth:`AdaptiveController.select_mode`.
  * Per-mode parent selection in
    :meth:`ProgramDatabase.sample_crossover_partner` (same-island
    quality vs. cross-island structural-max-min).
  * Crossover branches inside ``build_exploit_prompt`` and
    ``build_explore_prompt``.
  * Helper renderers ``_format_per_metric_delta`` /
    ``_crossover_cell_flag`` / ``_crossover_cell_context`` /
    ``_format_structural_diff``.

The old separate ``build_crossover_prompt`` method has been deleted —
the tests that probed it (``TestCrossoverPromptVariants``) have been
replaced by the in-place crossover-branch tests below.
"""

from __future__ import annotations

import unittest
from collections import Counter

from fhe_evolve.adaptive import AdaptiveConfig, AdaptiveController
from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase
from fhe_evolve.prompt.sampler import (
    PromptSampler,
    _crossover_cell_context,
    _crossover_cell_flag,
    _format_per_metric_delta,
    _format_structural_diff,
)


def _ok_metrics(**overrides):
    metrics = {
        "correctness": 1.0,
        "raw_mul_depth": 2.0,
        "raw_weighted_cost": 50.0,
        "raw_rotation_count": 0.0,
        "raw_total_ops": 4.0,
        "raw_expression_depth": 3.0,
        "vectorization_ratio": 0.2,
        "rotation_share": 0.0,
        "operation_counts": {"+": 4},
        "compiler_evaluated": True,
    }
    metrics.update(overrides)
    return metrics


class TestAlphaAndModeSelection(unittest.TestCase):
    def setUp(self):
        self.cfg = AdaptiveConfig()
        self.ac = AdaptiveController(self.cfg, num_islands=2)

    def test_alpha_one_at_full_exploit(self):
        self.ac.islands[0].last_i_t = self.cfg.i_min
        self.assertAlmostEqual(self.ac.compute_alpha(0), 1.0, places=6)

    def test_alpha_zero_at_full_explore(self):
        self.ac.islands[0].last_i_t = self.cfg.i_max
        self.assertAlmostEqual(self.ac.compute_alpha(0), 0.0, places=6)

    def test_alpha_midpoint(self):
        mid = (self.cfg.i_min + self.cfg.i_max) / 2.0
        self.ac.islands[0].last_i_t = mid
        self.assertAlmostEqual(self.ac.compute_alpha(0), 0.5, places=6)

    def test_alpha_zero_range_is_safe(self):
        cfg = AdaptiveConfig(i_min=0.5, i_max=0.5)
        ac = AdaptiveController(cfg, num_islands=1)
        self.assertEqual(ac.compute_alpha(0), 0.5)

    def test_select_mode_full_exploit_collapses_to_exploit(self):
        self.ac.islands[0].last_i_t = self.cfg.i_min
        for _ in range(50):
            self.assertEqual(self.ac.select_mode(0), "exploit")

    def test_select_mode_full_explore_only_explore_modes(self):
        self.ac.islands[0].last_i_t = self.cfg.i_max
        seen = Counter(self.ac.select_mode(0) for _ in range(2000))
        self.assertEqual(set(seen), {"explore", "crossover_explore"})
        # Explore-mode crossover dominates by design (weight ratio
        # 1 : 1 → roughly equal here, but with α=0 weights are
        # explore=1 and crossover_explore=1, so 50/50).
        self.assertGreater(seen["crossover_explore"], 0)
        self.assertGreater(seen["explore"], 0)

    def test_select_mode_midpoint_covers_all_four_modes(self):
        mid = (self.cfg.i_min + self.cfg.i_max) / 2.0
        self.ac.islands[0].last_i_t = mid
        seen = set(self.ac.select_mode(0) for _ in range(4000))
        self.assertEqual(
            seen,
            {"exploit", "crossover_exploit", "explore", "crossover_explore"},
        )


class TestSampleCrossoverPartner(unittest.TestCase):
    """Mode-aware parent-2 selection."""

    def setUp(self):
        cfg = Config()
        cfg.database.num_islands = 3
        cfg.database.feature_dimensions = ["vectorization_ratio", "rotation_share"]
        cfg.database.objectives = ["raw_mul_depth", "raw_weighted_cost"]
        cfg.database.population_size = 200
        cfg.database.archive_size = 200
        self.db = ProgramDatabase(cfg.database)

        # Island 0: scalar-add basin (current). Two members in different
        # MAP-Elites cells so neither evicts the other.
        self.p1 = Program(
            id="i0_a", code="(+ a b)",
            metrics=_ok_metrics(
                operation_counts={"+": 16}, raw_expression_depth=4.0,
                vectorization_ratio=0.05, rotation_share=0.0,
                raw_mul_depth=1.0, raw_weighted_cost=16.0,
            ),
        )
        self.db.add(self.p1, target_island=0)
        self.db.add(Program(
            id="i0_b", code="(+ c d)",
            metrics=_ok_metrics(
                operation_counts={"+": 12}, raw_expression_depth=3.0,
                vectorization_ratio=0.25, rotation_share=0.0,
                raw_mul_depth=1.0, raw_weighted_cost=12.0,
            ),
        ), target_island=0)

        # Island 1: same shape as island 0 (close in op-signature).
        self.db.add(Program(
            id="i1_a", code="(+ a b)",
            metrics=_ok_metrics(
                operation_counts={"+": 14}, raw_expression_depth=4.0,
                vectorization_ratio=0.05, rotation_share=0.0,
                raw_mul_depth=1.0, raw_weighted_cost=14.0,
            ),
        ), target_island=1)

        # Island 2: vector-rotation basin (orthogonal to island 0).
        self.db.add(Program(
            id="i2_a", code="(VecMulRot a b 1)",
            metrics=_ok_metrics(
                operation_counts={"VecMulRot": 4, "VecAddRot": 2},
                raw_expression_depth=15.0,
                vectorization_ratio=0.95, rotation_share=0.85,
                raw_mul_depth=4.0, raw_weighted_cost=8.0,
            ),
        ), target_island=2)

    def test_alpha_high_keeps_partner_on_same_island(self):
        for _ in range(5):
            partner = self.db.sample_crossover_partner(
                island_idx=0, parent1=self.p1, alpha=0.9,
            )
            self.assertIsNotNone(partner)
            self.assertEqual(partner.metadata["island"], 0)
            self.assertNotEqual(partner.id, self.p1.id)

    def test_alpha_low_pulls_partner_from_distant_island(self):
        # α=0 → cross-island structural-max-min. Island 2 is orthogonal
        # in op-count signature so it should be the donor.
        for _ in range(5):
            partner = self.db.sample_crossover_partner(
                island_idx=0, parent1=self.p1, alpha=0.0, basin=[],
            )
            self.assertIsNotNone(partner)
            self.assertEqual(partner.metadata["island"], 2)
            self.assertNotEqual(partner.id, self.p1.id)

    def test_low_alpha_falls_back_when_no_other_island(self):
        cfg = Config()
        cfg.database.num_islands = 1
        cfg.database.feature_dimensions = ["vectorization_ratio", "rotation_share"]
        cfg.database.objectives = ["raw_mul_depth", "raw_weighted_cost"]
        small = ProgramDatabase(cfg.database)
        for i in range(3):
            small.add(Program(
                id=f"solo_{i}", code=f"(op{i} a b)",
                metrics=_ok_metrics(
                    operation_counts={"+": 4 + i, "VecAdd": i},
                    raw_mul_depth=1.0 + i, raw_weighted_cost=20.0 - 2 * i,
                ),
            ), target_island=0)
        anchor = small.programs["solo_0"]
        partner = small.sample_crossover_partner(
            island_idx=0, parent1=anchor, alpha=0.0,
        )
        self.assertIsNotNone(partner)
        self.assertEqual(partner.metadata["island"], 0)
        self.assertNotEqual(partner.id, anchor.id)

    def test_returns_none_when_island_holds_only_parent1(self):
        cfg = Config()
        cfg.database.num_islands = 1
        cfg.database.feature_dimensions = ["vectorization_ratio", "rotation_share"]
        cfg.database.objectives = ["raw_mul_depth", "raw_weighted_cost"]
        tiny = ProgramDatabase(cfg.database)
        tiny.add(Program(id="solo", code="(+ a b)", metrics=_ok_metrics()), target_island=0)
        self.assertIsNone(tiny.sample_crossover_partner(
            island_idx=0, parent1=tiny.programs["solo"], alpha=0.9,
        ))


class TestCrossoverBranchesInsideRegimeMethods(unittest.TestCase):
    """``build_exploit_prompt`` and ``build_explore_prompt`` flip into
    the crossover variant when ``partner_*`` is supplied."""

    def setUp(self):
        cfg = Config()
        self.sampler = PromptSampler(cfg.prompt)
        self.parent_code = "(+ a b)"
        self.parent_metrics = {
            "id": "p1",
            "raw_mul_depth": 5, "raw_weighted_cost": 100,
            "raw_expression_depth": 5.0,
            "operation_counts": {"+": 16, "VecAdd": 1},
            "rotation_share": 0.0,
            "vectorization_ratio": 0.05,
        }
        self.partner_code = "(VecMulRot a b 1)"
        self.partner_metrics = {
            "id": "p2",
            "raw_mul_depth": 4, "raw_weighted_cost": 80,
            "raw_expression_depth": 15.0,
            "operation_counts": {"VecMulRot": 4, "VecAddRot": 2},
            "rotation_share": 0.85,
            "vectorization_ratio": 0.9,
        }

    def test_exploit_single_parent_has_no_partner_section(self):
        prompt = self.sampler.build_exploit_prompt(
            current_program=self.parent_code,
            program_metrics=self.parent_metrics,
        )
        self.assertNotIn("Crossover Partner", prompt["user"])
        self.assertNotIn("P1 vs P2:", prompt["user"])

    def test_exploit_crossover_renders_partner_metric_delta_and_guidance(self):
        prompt = self.sampler.build_exploit_prompt(
            current_program=self.parent_code,
            program_metrics=self.parent_metrics,
            partner_code=self.partner_code,
            partner_metrics=self.partner_metrics,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
        )
        text = prompt["user"]
        self.assertIn("## Crossover Partner (Parent 2)", text)
        self.assertIn("P1 vs P2:", text)
        self.assertIn("mul_depth: 5 → 4", text)
        self.assertIn("Combine the best features of both parents", text)
        # No structural diff — that's the explore variant.
        self.assertNotIn("Op-count delta (Parent 1 / Parent 2)", text)

    def test_explore_crossover_renders_structural_diff_and_synthesis_framing(self):
        prompt = self.sampler.build_explore_prompt(
            current_program=self.parent_code,
            program_metrics=self.parent_metrics,
            partner_code=self.partner_code,
            partner_metrics=self.partner_metrics,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
        )
        text = prompt["user"]
        self.assertIn("## Crossover Partner (Parent 2)", text)
        self.assertIn("Op-count delta (Parent 1 / Parent 2):", text)
        self.assertIn("Synthesise a novel structure", text)
        # No exploit-mode "stay structurally conservative" framing.
        self.assertNotIn("structurally conservative", text)
        # Parents straddle different cells — context block is present.
        self.assertIn("different structural regimes", text)

    def test_explore_crossover_omits_failed_children(self):
        prompt = self.sampler.build_explore_prompt(
            current_program=self.parent_code,
            program_metrics=self.parent_metrics,
            partner_code=self.partner_code,
            partner_metrics=self.partner_metrics,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
            failed_children=[
                {"code": "(broken x)",
                 "metrics": {"error": "parse error", "error_category": "parse"}}
            ],
        )
        self.assertNotIn("Recent Failed Mutations", prompt["user"])

    def test_exploit_crossover_keeps_failed_children(self):
        prompt = self.sampler.build_exploit_prompt(
            current_program=self.parent_code,
            program_metrics=self.parent_metrics,
            partner_code=self.partner_code,
            partner_metrics=self.partner_metrics,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
            failed_children=[
                {"code": "(broken x)",
                 "metrics": {"error": "parse error", "error_category": "parse"}}
            ],
        )
        self.assertIn("Recent Failed Mutations", prompt["user"])


class TestStructuralDiffHelpers(unittest.TestCase):
    def test_format_structural_diff_lists_top_differences(self):
        m1 = {"operation_counts": {"+": 20, "VecAdd": 1}}
        m2 = {"operation_counts": {"VecMul": 15, "VecAddRot": 5, "+": 1}}
        rendered = _format_structural_diff(m1, m2)
        self.assertIn("+: 20 / 1", rendered)
        self.assertIn("VecMul: 0 / 15", rendered)
        self.assertIn("Composite structural distance:", rendered)

    def test_format_structural_diff_identical_signatures(self):
        m1 = {"operation_counts": {"+": 4}}
        m2 = {"operation_counts": {"+": 4}}
        rendered = _format_structural_diff(m1, m2)
        self.assertIn("parents share the same op signature", rendered)

    def test_format_per_metric_delta(self):
        m1 = {"raw_mul_depth": 5, "raw_weighted_cost": 100, "execution_time_ms": 1.0}
        m2 = {"raw_mul_depth": 3, "raw_weighted_cost": 145, "execution_time_ms": 2.5}
        rendered = _format_per_metric_delta(m1, m2)
        self.assertIn("mul_depth: 5 → 3  (P2 -2)", rendered)
        self.assertIn("weighted_cost: 100 → 145  (P2 +45)", rendered)
        self.assertIn("execution_time_ms:", rendered)

    def test_crossover_cell_flag_only_when_parents_differ(self):
        m_low = {"vectorization_ratio": 0.1, "rotation_share": 0.05}
        m_high = {"vectorization_ratio": 0.9, "rotation_share": 0.85}
        m_low_2 = {"vectorization_ratio": 0.15, "rotation_share": 0.1}
        dims = ["vectorization_ratio", "rotation_share"]
        flag = _crossover_cell_flag(m_low, m_high, dims)
        self.assertIn("Cell flag", flag)
        self.assertEqual(_crossover_cell_flag(m_low, m_low_2, dims), "")

    def test_crossover_cell_context_describes_regimes(self):
        m_low = {"vectorization_ratio": 0.1, "rotation_share": 0.05}
        m_high = {"vectorization_ratio": 0.9, "rotation_share": 0.85}
        ctx = _crossover_cell_context(m_low, m_high, ["vectorization_ratio", "rotation_share"])
        self.assertIn("different structural regimes", ctx)
        self.assertIn("vec=low", ctx)
        self.assertIn("vec=high", ctx)


if __name__ == "__main__":
    unittest.main()
