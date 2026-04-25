"""Tests for the 3c failed-children prompt slot.

Covers four layers:
  * ``ProgramDatabase.get_recent_failed_children`` — diagnostic-only
    programs are returned and recency is respected.
  * ``_collect_recent_failed_children`` (worker-side) — same shape, but
    works against the snapshot's reconstructed ``programs`` dict so the
    worker process never needs the live database.
  * ``_format_failed_children_section`` — renders the prompt block with
    error-category labels.
  * ``PromptSampler.build_prompt`` — wires the failed_children kwarg
    through to the user message.
"""

from __future__ import annotations

import unittest

from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase
from fhe_evolve.process_parallel import _collect_recent_failed_children
from fhe_evolve.prompt.sampler import (
    PromptSampler,
    _format_failed_children_section,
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


def _failed_metrics(error: str, category: str):
    return {
        "correctness": 0.0,
        "error": error,
        "error_category": category,
    }


class TestDatabaseGetRecentFailedChildren(unittest.TestCase):
    def setUp(self):
        cfg = Config()
        cfg.database.num_islands = 1
        cfg.database.feature_dimensions = ["vectorization_ratio", "rotation_share"]
        cfg.database.objectives = ["raw_mul_depth", "raw_weighted_cost"]
        cfg.database.population_size = 50
        cfg.database.archive_size = 50
        self.db = ProgramDatabase(cfg.database)

        self.parent = Program(
            id="parent",
            code="(+ a b)",
            metrics=_ok_metrics(),
            metadata={"island": 0},
            iteration_found=1,
        )
        self.db.add(self.parent)

        # Three failed children, one correct child, all sharing parent_id.
        self.bad_parse = Program(
            id="bad_parse", code="(Frobnicate x)",
            metrics=_failed_metrics("parse error: unknown op Frobnicate", "parse"),
            parent_id="parent", iteration_found=2,
        )
        self.bad_noise = Program(
            id="bad_noise", code="(VecMulRot a b 1)",
            metrics=_failed_metrics("noise budget exceeded", "noise"),
            parent_id="parent", iteration_found=3,
        )
        self.bad_sem = Program(
            id="bad_sem", code="(* a b)",
            metrics=_failed_metrics("output mismatch", "semantic"),
            parent_id="parent", iteration_found=5,
        )
        self.good_child = Program(
            id="good_child", code="(VecAdd a b)",
            metrics=_ok_metrics(raw_mul_depth=1.0, raw_weighted_cost=20.0,
                                vectorization_ratio=0.6),
            parent_id="parent", iteration_found=4,
            metadata={"island": 0},
        )
        # A failed child of a *different* parent — must not be returned.
        self.bad_other = Program(
            id="bad_other", code="(/ a b)",
            metrics=_failed_metrics("type error", "type"),
            parent_id="someone_else", iteration_found=99,
        )
        for prog in (self.bad_parse, self.bad_noise, self.bad_sem,
                     self.good_child, self.bad_other):
            self.db.add(prog)

    def test_returns_only_failures_of_named_parent(self):
        result = self.db.get_recent_failed_children("parent", limit=5)
        ids = [p.id for p in result]
        self.assertEqual(set(ids), {"bad_parse", "bad_noise", "bad_sem"})

    def test_orders_by_recency_descending(self):
        result = self.db.get_recent_failed_children("parent", limit=5)
        self.assertEqual([p.id for p in result], ["bad_sem", "bad_noise", "bad_parse"])

    def test_respects_limit(self):
        result = self.db.get_recent_failed_children("parent", limit=2)
        self.assertEqual([p.id for p in result], ["bad_sem", "bad_noise"])

    def test_unknown_parent_returns_empty(self):
        self.assertEqual(self.db.get_recent_failed_children("ghost", limit=3), [])

    def test_zero_limit_returns_empty(self):
        self.assertEqual(self.db.get_recent_failed_children("parent", limit=0), [])


class TestWorkerCollector(unittest.TestCase):
    """The worker re-uses the same logic against a flat dict of programs."""

    def setUp(self):
        self.programs = {
            "parent": Program(
                id="parent", code="(+ a b)", metrics=_ok_metrics(),
                iteration_found=1,
            ),
            "bad_a": Program(
                id="bad_a", code="(Frobnicate x)",
                metrics=_failed_metrics("parse error", "parse"),
                parent_id="parent", iteration_found=2,
            ),
            "bad_b": Program(
                id="bad_b", code="(VecMulRot a b 1)",
                metrics=_failed_metrics("noise overflow", "noise"),
                parent_id="parent", iteration_found=4,
            ),
            "good_kid": Program(
                id="good_kid", code="(VecAdd a b)",
                metrics=_ok_metrics(),
                parent_id="parent", iteration_found=3,
            ),
        }

    def test_collector_returns_dicts_with_code_and_metrics(self):
        result = _collect_recent_failed_children(self.programs, "parent", limit=5)
        self.assertEqual([r["code"] for r in result], ["(VecMulRot a b 1)", "(Frobnicate x)"])
        self.assertEqual(result[0]["metrics"]["error_category"], "noise")
        self.assertEqual(result[1]["metrics"]["error_category"], "parse")

    def test_collector_handles_missing_parent_id_gracefully(self):
        self.assertEqual(_collect_recent_failed_children(self.programs, "", limit=3), [])
        self.assertEqual(_collect_recent_failed_children({}, "parent", limit=3), [])


class TestFailedChildrenSection(unittest.TestCase):
    """Direct tests of the renderer."""

    def test_empty_input_produces_empty_string(self):
        self.assertEqual(_format_failed_children_section([], "veclang"), "")

    def test_renders_header_and_per_attempt_blocks(self):
        rendered = _format_failed_children_section(
            [
                {"code": "(BadOp a b)",
                 "metrics": {"error": "parse error: bad op", "error_category": "parse"}},
                {"code": "(* x y)",
                 "metrics": {"error": "output mismatch", "error_category": "semantic"}},
            ],
            "veclang",
        )
        self.assertIn("## Recent Failed Mutations from This Parent", rendered)
        self.assertIn("Failed attempt 1 (parse error)", rendered)
        self.assertIn("Failed attempt 2 (semantic mismatch)", rendered)
        self.assertIn("(BadOp a b)", rendered)
        self.assertIn("(* x y)", rendered)
        self.assertIn("```veclang", rendered)

    def test_unknown_category_uses_fallback_label(self):
        rendered = _format_failed_children_section(
            [{"code": "(? a)", "metrics": {"error": "boom", "error_category": "alien"}}],
            "veclang",
        )
        # Category label falls back to the raw key when not in the known map.
        self.assertIn("Failed attempt 1 (alien)", rendered)

    def test_skips_entries_without_code_or_error(self):
        rendered = _format_failed_children_section(
            [
                {"metrics": {"error_category": "parse"}},   # no code, no error
                {"code": "(+ a b)",
                 "metrics": {"error": "real error", "error_category": "type"}},
            ],
            "veclang",
        )
        self.assertIn("Failed attempt 1 (type error)", rendered)
        self.assertNotIn("Failed attempt 2", rendered)

    def test_long_code_is_truncated(self):
        long_code = "(+ " + ("a " * 1000).rstrip() + ")"
        rendered = _format_failed_children_section(
            [{"code": long_code, "metrics": {"error": "x", "error_category": "type"}}],
            "veclang",
        )
        self.assertIn("chars truncated", rendered)


class TestBuildPromptThreadsFailedChildren(unittest.TestCase):
    """End-to-end: failed_children kwarg surfaces in the user prompt."""

    def setUp(self):
        cfg = Config()
        cfg.database.feature_dimensions = ["vectorization_ratio", "rotation_share"]
        self.sampler = PromptSampler(cfg.prompt)

    def _build(self, failed_children):
        return self.sampler.build_prompt(
            current_program="(+ a b)",
            program_metrics={"raw_mul_depth": 5, "raw_weighted_cost": 100},
            failed_children=failed_children,
            feature_dimensions=["vectorization_ratio", "rotation_share"],
        )

    def test_failed_children_appear_in_user_message(self):
        prompt = self._build([
            {"code": "(BadOp a b)",
             "metrics": {"error": "parse error: bad op", "error_category": "parse"}},
        ])
        self.assertIn("## Recent Failed Mutations from This Parent", prompt["user"])
        self.assertIn("(BadOp a b)", prompt["user"])
        self.assertIn("parse error", prompt["user"])

    def test_no_failed_children_no_section(self):
        prompt = self._build([])
        self.assertNotIn("Recent Failed Mutations", prompt["user"])

    def test_section_sits_between_evolution_history_and_current_expression(self):
        prompt = self._build([
            {"code": "(BadOp a b)",
             "metrics": {"error": "type error: x", "error_category": "type"}},
        ])
        text = prompt["user"]
        history_idx = text.find("# Evolution History")
        failed_idx = text.find("## Recent Failed Mutations")
        current_idx = text.find("# Current Expression")
        self.assertLess(history_idx, failed_idx)
        self.assertLess(failed_idx, current_idx)


if __name__ == "__main__":
    unittest.main()
