"""Tests for the mode-aware prompt slot tables.

Verifies:
  * ``PromptConfig.mode_slot_counts`` carries per-regime slot budgets
    keyed by ``exploit`` / ``explore``.
  * ``PromptSampler.build_prompt(mode=...)`` honours those budgets for
    top / diverse / inspirations / failed-children sections.
  * Crossover variants (``mode="exploit"`` /
    ``mode="explore"`` with ``partner_*`` set) collapse the
    inspiration slot to ≤2 and (for explore) suppress diversity /
    failure context entirely.
  * Unknown / missing modes fall back to the legacy ``num_top_programs``
    / ``num_diverse_programs`` configuration.
  * ``_failed_slot_budget_for_mode`` agrees with the renderer.
"""

from __future__ import annotations

import re
import unittest

from fhe_evolve.config import Config
from fhe_evolve.process_parallel import _failed_slot_budget_for_mode
from fhe_evolve.prompt.sampler import PromptSampler


def _make_inspiration(i: int, **m):
    metrics = {
        "raw_mul_depth": 2 + i,
        "raw_weighted_cost": 50 + 10 * i,
        "vectorization_ratio": 0.1 + 0.1 * i,
        "rotation_share": 0.05,
        "operation_counts": {"+": 4 + i},
    }
    metrics.update(m)
    return {"id": f"i{i}", "code": f"(op{i} a b)", "metrics": metrics}


def _make_top(i: int, **m):
    metrics = {
        "raw_mul_depth": 1 + i,
        "raw_weighted_cost": 20 + 5 * i,
        "vectorization_ratio": 0.5,
        "rotation_share": 0.0,
        "operation_counts": {"+": 4 + i, "VecAdd": i},
    }
    metrics.update(m)
    return {"id": f"t{i}", "code": f"(top{i} a b)", "metrics": metrics}


def _make_failure(i: int):
    return {
        "code": f"(bad{i} x y)",
        "metrics": {"error": f"parse error {i}", "error_category": "parse"},
    }


def _count_sections(user_msg: str):
    return {
        "top": len(re.findall(r"### Program (?!D)\d+", user_msg)),
        "diverse": len(re.findall(r"### Program D\d+", user_msg)),
        "inspirations": len(re.findall(r"### Inspiration \d+", user_msg)),
        "failed": len(re.findall(r"### Failed attempt \d+", user_msg)),
    }


class TestModeSlotTableDefaults(unittest.TestCase):
    """The default config carries the two regimes with the documented
    exploit/explore budget shapes."""

    def test_default_mode_slot_counts_exist(self):
        cfg = Config()
        table = cfg.prompt.mode_slot_counts
        for name in ("exploit", "explore"):
            self.assertIn(name, table)
            slots = table[name]
            self.assertIn("top", slots)
            self.assertIn("diverse", slots)
            self.assertIn("inspirations", slots)
            self.assertIn("failed", slots)

    def test_explore_has_more_diverse_than_exploit(self):
        slots = Config().prompt.mode_slot_counts
        self.assertGreater(slots["explore"]["diverse"], slots["exploit"]["diverse"])
        self.assertLess(slots["explore"]["top"], slots["exploit"]["top"])
        # Failed-children budget shrinks in explore mode (less avoidance).
        self.assertLess(slots["explore"]["failed"], slots["exploit"]["failed"])


class TestBuildPromptHonoursSlotCounts(unittest.TestCase):
    """Per-regime slot counts gate every single-parent section."""

    def setUp(self):
        cfg = Config()
        self.sampler = PromptSampler(cfg.prompt)
        self.top = [_make_top(i) for i in range(8)]
        self.inspirations = [_make_inspiration(i) for i in range(8)]
        self.failed = [_make_failure(i) for i in range(5)]
        self.parent_metrics = {
            "raw_mul_depth": 5, "raw_weighted_cost": 100,
            "vectorization_ratio": 0.5, "rotation_share": 0.05,
        }

    def _build(self, mode, **extras):
        return self.sampler.build_prompt(
            current_program="(+ a b)",
            program_metrics=self.parent_metrics,
            top_programs=self.top,
            inspirations=self.inspirations,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
            failed_children=self.failed,
            mode=mode,
            **extras,
        )

    def test_exploit_slot_counts(self):
        sections = _count_sections(self._build("exploit")["user"])
        # 3-full-code cap: parent + 2 top = 3 codes. Failed slot is
        # truncated, doesn't count toward the cap.
        self.assertEqual(sections, {"top": 2, "diverse": 0, "inspirations": 0, "failed": 3})

    def test_explore_slot_counts(self):
        sections = _count_sections(self._build("explore")["user"])
        # 3-full-code cap: parent + 1 diverse + 1 inspiration = 3 codes.
        self.assertEqual(sections, {"top": 0, "diverse": 1, "inspirations": 1, "failed": 1})

    def test_none_mode_uses_legacy_caller_supplied_counts(self):
        sections = _count_sections(self._build(None)["user"])
        self.assertEqual(sections["top"], 3)
        self.assertEqual(sections["diverse"], 2)
        self.assertEqual(sections["inspirations"], 8)
        self.assertEqual(sections["failed"], 5)

    def test_unknown_mode_falls_back_to_legacy(self):
        sections = _count_sections(self._build("frobnicate")["user"])
        self.assertEqual(sections["top"], 3)
        self.assertEqual(sections["diverse"], 2)
        self.assertEqual(sections["inspirations"], 8)
        self.assertEqual(sections["failed"], 5)

    def test_misconfigured_slot_table_falls_back_to_legacy(self):
        sampler = PromptSampler(Config().prompt)
        sampler.config.mode_slot_counts = {
            "exploit": {"top": 4, "diverse": 1, "inspirations": 2},  # no "failed"
        }
        prompt = sampler.build_prompt(
            current_program="(+ a b)",
            program_metrics=self.parent_metrics,
            top_programs=self.top,
            inspirations=self.inspirations,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
            failed_children=self.failed,
            mode="exploit",
        )
        sections = _count_sections(prompt["user"])
        self.assertEqual(sections["top"], 3)
        self.assertEqual(sections["diverse"], 2)


class TestCrossoverSlotOverrides(unittest.TestCase):
    """Crossover prompts override slot counts beyond the regime defaults."""

    def setUp(self):
        cfg = Config()
        self.sampler = PromptSampler(cfg.prompt)
        self.top = [_make_top(i) for i in range(8)]
        self.inspirations = [_make_inspiration(i) for i in range(8)]
        self.failed = [_make_failure(i) for i in range(5)]
        self.parent_metrics = {
            "raw_mul_depth": 5, "raw_weighted_cost": 100,
            "vectorization_ratio": 0.5, "rotation_share": 0.05,
            "operation_counts": {"+": 12, "VecAdd": 1},
            "raw_expression_depth": 5.0,
        }
        self.partner_metrics = {
            "raw_mul_depth": 4, "raw_weighted_cost": 80,
            "vectorization_ratio": 0.85, "rotation_share": 0.7,
            "operation_counts": {"VecMulRot": 4, "VecAddRot": 2},
            "raw_expression_depth": 12.0,
        }

    def test_exploit_crossover_caps_to_3_full_codes(self):
        sections = _count_sections(self.sampler.build_prompt(
            current_program="(+ a b)",
            program_metrics=self.parent_metrics,
            top_programs=self.top,
            inspirations=self.inspirations,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
            failed_children=self.failed,
            mode="exploit",
            partner_code="(VecMulRot a b 1)",
            partner_metrics=self.partner_metrics,
        )["user"])
        # Exploit-crossover: parent + partner + 1 top = 3 full codes.
        # Failed children (truncated) preserved as avoidance signal.
        self.assertEqual(sections["top"], 1)
        self.assertEqual(sections["diverse"], 0)
        self.assertEqual(sections["inspirations"], 0)
        self.assertEqual(sections["failed"], 3)

    def test_explore_crossover_caps_to_2_full_codes(self):
        sections = _count_sections(self.sampler.build_prompt(
            current_program="(+ a b)",
            program_metrics=self.parent_metrics,
            top_programs=self.top,
            inspirations=self.inspirations,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
            failed_children=self.failed,
            mode="explore",
            partner_code="(VecMulRot a b 1)",
            partner_metrics=self.partner_metrics,
        )["user"])
        # Explore-crossover: synthesis from {P1, P2} only. Every
        # auxiliary slot (top, diverse, inspirations, failed) zeroed —
        # total full codes = parent + partner = 2 (under the 3 cap).
        self.assertEqual(sections["top"], 0)
        self.assertEqual(sections["diverse"], 0)
        self.assertEqual(sections["inspirations"], 0)
        self.assertEqual(sections["failed"], 0)


class TestFailedSlotBudgetHelper(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()

    def test_known_modes_match_table(self):
        for name in ("exploit", "explore"):
            self.assertEqual(
                _failed_slot_budget_for_mode(self.cfg.prompt, name),
                self.cfg.prompt.mode_slot_counts[name]["failed"],
            )

    def test_unknown_mode_falls_back_to_three(self):
        self.assertEqual(_failed_slot_budget_for_mode(self.cfg.prompt, "frobnicate"), 3)
        self.assertEqual(_failed_slot_budget_for_mode(self.cfg.prompt, ""), 3)
        self.assertEqual(_failed_slot_budget_for_mode(self.cfg.prompt, None), 3)

    def test_missing_failed_key_falls_back_to_three(self):
        cfg = Config()
        cfg.prompt.mode_slot_counts = {
            "exploit": {"top": 4, "diverse": 1, "inspirations": 2},  # no "failed"
        }
        self.assertEqual(_failed_slot_budget_for_mode(cfg.prompt, "exploit"), 3)


if __name__ == "__main__":
    unittest.main()
