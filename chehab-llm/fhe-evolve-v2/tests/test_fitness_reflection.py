"""
Tests for Phase 4 fitness reflection / reward alignment.

Covers:
- FitnessWeights dataclass + copy_with delta math + adaptive_field_names.
- recompute_combined_score parity with evaluate_veclang's formula.
- Spearman rank correlation (canonical + ties + degenerate inputs).
- Reflection response parser (clean YAML, wrapped fences, fallback lines).
- Engine gating: enabled/disabled, interval, min_programs, last-fired guard.
- Eligibility filter: correctness, exec_time, raw_weighted_cost.
- Validation flow: delta clamping, correlation gain threshold, apply_mid_run.
- Proposal.to_dict roundtrip.
"""

from __future__ import annotations

import textwrap
import unittest
from typing import Any, Dict, List

from fhe_evolve.fitness_reflection import (
    FitnessReflectionConfig,
    FitnessReflectionEngine,
    FitnessWeightProposal,
    FitnessWeights,
    _filter_eligible_programs,
    _parse_reflection_response,
    _score_correlation,
    _split_eligible,
    recompute_combined_score,
    spearman_rank_correlation,
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestFitnessWeights(unittest.TestCase):
    def test_defaults_match_evaluate_veclang_constants(self):
        w = FitnessWeights()
        # Values must mirror the evaluate_veclang.py constants exactly so
        # recomputation reproduces the live score for unchanged weights.
        self.assertAlmostEqual(w.mul_depth_alpha, 0.30)
        self.assertAlmostEqual(w.structural_weight, 0.90)
        self.assertAlmostEqual(w.time_weight, 0.10)
        self.assertAlmostEqual(w.time_relative_scale, 0.05)
        self.assertAlmostEqual(w.time_cv_scale, 0.05)

    def test_adaptive_field_names_is_stable_order(self):
        names = FitnessWeights.adaptive_field_names()
        self.assertEqual(
            names,
            (
                "mul_depth_alpha",
                "structural_weight",
                "time_weight",
                "time_relative_scale",
                "time_cv_scale",
            ),
        )

    def test_copy_with_applies_deltas_immutably(self):
        w = FitnessWeights()
        w2 = w.copy_with({"mul_depth_alpha": 0.05, "unknown_key": 99.0})
        # Original untouched.
        self.assertAlmostEqual(w.mul_depth_alpha, 0.30)
        # Only known keys applied.
        self.assertAlmostEqual(w2.mul_depth_alpha, 0.35)
        self.assertAlmostEqual(w2.structural_weight, 0.90)


class TestRecomputeScore(unittest.TestCase):
    def test_returns_none_on_missing_inputs(self):
        self.assertIsNone(
            recompute_combined_score({"raw_mul_depth": 3}, FitnessWeights(), {})
        )
        self.assertIsNone(
            recompute_combined_score(
                {"raw_weighted_cost": None}, FitnessWeights(), {"raw_weighted_cost": 10}
            )
        )

    def test_identity_program_vs_reference_gives_mid_range_score(self):
        # With raw==ref and same mul_depth, cost_ratio=1, md_penalty=1.
        # structural = 100 / (1 + 1 + 0.3) = 100/2.3 ~= 43.48
        # no time signal -> time_component = 0 -> blended = 0.9 * 43.48 = 39.13
        raw = {
            "raw_weighted_cost": 400.0,
            "raw_mul_depth": 3.0,
        }
        ref = {
            "raw_weighted_cost": 400.0,
            "raw_mul_depth": 3.0,
        }
        score = recompute_combined_score(raw, FitnessWeights(), ref)
        self.assertAlmostEqual(score, 39.13, places=1)

    def test_cheaper_program_scores_higher(self):
        raw_cheap = {"raw_weighted_cost": 100.0, "raw_mul_depth": 3.0}
        raw_eq = {"raw_weighted_cost": 400.0, "raw_mul_depth": 3.0}
        ref = {"raw_weighted_cost": 400.0, "raw_mul_depth": 3.0}
        w = FitnessWeights()
        s_cheap = recompute_combined_score(raw_cheap, w, ref)
        s_eq = recompute_combined_score(raw_eq, w, ref)
        self.assertGreater(s_cheap, s_eq)

    def test_time_component_contributes_when_weights_nonzero(self):
        raw = {
            "raw_weighted_cost": 400.0,
            "raw_mul_depth": 3.0,
            "robust_execution_time_ms": 50.0,
            "runtime_cv": 0.02,
        }
        ref = {
            "raw_weighted_cost": 400.0,
            "raw_mul_depth": 3.0,
            "robust_execution_time_ms": 100.0,
        }
        w = FitnessWeights()
        score = recompute_combined_score(raw, w, ref)
        # Cheaper runtime should boost score above the "no time info" baseline.
        baseline = recompute_combined_score(
            {"raw_weighted_cost": 400.0, "raw_mul_depth": 3.0}, w, ref
        )
        self.assertGreater(score, baseline)

    def test_zero_reference_cost_does_not_divide_by_zero(self):
        raw = {"raw_weighted_cost": 5.0, "raw_mul_depth": 2.0}
        ref = {"raw_weighted_cost": 0.0, "raw_mul_depth": 0.0}
        score = recompute_combined_score(raw, FitnessWeights(), ref)
        self.assertIsNotNone(score)
        self.assertGreaterEqual(score, 0.0)


class TestSpearman(unittest.TestCase):
    def test_perfect_positive(self):
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6
        )

    def test_perfect_negative(self):
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=6
        )

    def test_ties_handled_via_average_rank(self):
        # Identical ordering with ties -> still +1.
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 1, 2, 2], [1, 1, 2, 2]), 1.0, places=6
        )

    def test_degenerate_inputs_return_zero(self):
        self.assertEqual(spearman_rank_correlation([1], [2]), 0.0)
        self.assertEqual(spearman_rank_correlation([1, 2], [1, 2, 3]), 0.0)
        # Constant ranks on either side -> division by zero guard
        self.assertEqual(spearman_rank_correlation([5, 5, 5], [1, 2, 3]), 0.0)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class TestReflectionParser(unittest.TestCase):
    def test_clean_yaml_response(self):
        resp = textwrap.dedent(
            """\
            reasoning: time weight is under-penalising slow programs
            deltas:
              mul_depth_alpha: -0.05
              time_weight: 0.02
              structural_weight: -0.02
              unknown_key: 1.0
            """
        )
        reasoning, deltas = _parse_reflection_response(resp)
        self.assertIn("time weight", reasoning)
        # Unknown key stripped; floats preserved.
        self.assertAlmostEqual(deltas["mul_depth_alpha"], -0.05)
        self.assertAlmostEqual(deltas["time_weight"], 0.02)
        # Unknown keys ALLOWED through the parser; they are filtered by the
        # engine's delta-vetting step — test that here.
        self.assertIn("unknown_key", deltas)

    def test_wrapped_fences_stripped(self):
        resp = "```yaml\nreasoning: x\ndeltas:\n  time_weight: 0.01\n```"
        reasoning, deltas = _parse_reflection_response(resp)
        self.assertEqual(reasoning, "x")
        self.assertAlmostEqual(deltas["time_weight"], 0.01)

    def test_fallback_line_scan_for_broken_yaml(self):
        # Broken YAML but still has recognisable key: value lines.
        resp = textwrap.dedent(
            """\
            This is prose, not YAML.
            mul_depth_alpha: -0.01
            time_weight: +0.03
            time_relative_scale: 0.0
            gibberish: not_a_number
            """
        )
        _, deltas = _parse_reflection_response(resp)
        self.assertAlmostEqual(deltas["mul_depth_alpha"], -0.01)
        self.assertAlmostEqual(deltas["time_weight"], 0.03)

    def test_empty_returns_empty(self):
        self.assertEqual(_parse_reflection_response(""), ("", {}))
        self.assertEqual(_parse_reflection_response("   "), ("", {}))


# ---------------------------------------------------------------------------
# Eligibility + split
# ---------------------------------------------------------------------------


class TestEligibility(unittest.TestCase):
    def test_filters_incorrect_and_no_time(self):
        programs = [
            {"correctness": 1.0, "robust_execution_time_ms": 10.0, "raw_weighted_cost": 100},
            {"correctness": 0.0, "robust_execution_time_ms": 10.0, "raw_weighted_cost": 100},  # incorrect
            {"correctness": 1.0, "robust_execution_time_ms": None, "raw_weighted_cost": 100},  # no time
            {"correctness": 1.0, "robust_execution_time_ms": 0.0, "raw_weighted_cost": 100},   # time <= 0
            {"correctness": 1.0, "robust_execution_time_ms": 10.0, "raw_weighted_cost": None}, # no cost
        ]
        eligible = _filter_eligible_programs(programs)
        self.assertEqual(len(eligible), 1)

    def test_split_is_deterministic_and_tail_biased(self):
        programs = [{"i": i} for i in range(10)]
        train, val = _split_eligible(programs, validation_fraction=0.3)
        self.assertEqual(len(val), 3)
        # Validation comes from the END of the list (tail), not a random shuffle.
        self.assertEqual([p["i"] for p in val], [7, 8, 9])
        self.assertEqual([p["i"] for p in train], [0, 1, 2, 3, 4, 5, 6])

    def test_split_with_tiny_list(self):
        train, val = _split_eligible([{"i": 0}], 0.5)
        self.assertEqual(len(train) + len(val), 1)
        self.assertEqual(val, [])


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class _NoLLM:
    """Sentinel LLM object that explodes if any method is called."""

    async def generate_with_context(self, **kwargs):  # pragma: no cover
        raise AssertionError("LLM must not be called")


class TestEngineGating(unittest.TestCase):
    def _engine(self, **kwargs) -> FitnessReflectionEngine:
        cfg = FitnessReflectionConfig(
            enabled=True, interval=50, min_programs=3, timeout=1.0, **kwargs
        )
        return FitnessReflectionEngine(_NoLLM(), cfg)

    def test_disabled_never_fires(self):
        cfg = FitnessReflectionConfig(enabled=False, interval=10, min_programs=1)
        engine = FitnessReflectionEngine(_NoLLM(), cfg)
        self.assertFalse(engine.should_reflect(10, 100))

    def test_interval_and_min_programs(self):
        engine = self._engine()
        self.assertFalse(engine.should_reflect(0, 100))
        self.assertFalse(engine.should_reflect(49, 100))
        self.assertTrue(engine.should_reflect(50, 100))
        # Not enough programs -> no fire.
        self.assertFalse(engine.should_reflect(50, 2))

    def test_last_fired_guard_prevents_double_fire(self):
        engine = self._engine()
        self.assertTrue(engine.should_reflect(50, 10))
        engine._last_fired_iteration = 50
        self.assertFalse(engine.should_reflect(50, 10))


class _StubLLM:
    """Deterministic LLM stub for end-to-end engine tests.

    Returns a canned YAML response on each call. Records all call args for
    inspection in tests.
    """

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: List[Dict[str, Any]] = []

    async def generate_with_context(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class TestEngineReflection(unittest.TestCase):
    def _programs(self) -> List[Dict[str, Any]]:
        # 6 programs: mix of fast-low-score and slow-high-score to produce a
        # measurable correlation gap.
        return [
            {"combined_score": 60.0, "raw_weighted_cost": 100, "raw_mul_depth": 2,
             "robust_execution_time_ms": 10.0, "runtime_cv": 0.02, "correctness": 1.0},
            {"combined_score": 55.0, "raw_weighted_cost": 120, "raw_mul_depth": 2,
             "robust_execution_time_ms": 15.0, "runtime_cv": 0.02, "correctness": 1.0},
            {"combined_score": 50.0, "raw_weighted_cost": 140, "raw_mul_depth": 2,
             "robust_execution_time_ms": 20.0, "runtime_cv": 0.02, "correctness": 1.0},
            {"combined_score": 45.0, "raw_weighted_cost": 160, "raw_mul_depth": 2,
             "robust_execution_time_ms": 25.0, "runtime_cv": 0.02, "correctness": 1.0},
            {"combined_score": 40.0, "raw_weighted_cost": 180, "raw_mul_depth": 3,
             "robust_execution_time_ms": 30.0, "runtime_cv": 0.03, "correctness": 1.0},
            {"combined_score": 35.0, "raw_weighted_cost": 200, "raw_mul_depth": 3,
             "robust_execution_time_ms": 35.0, "runtime_cv": 0.03, "correctness": 1.0},
            # Disqualified row - no exec time
            {"combined_score": 70.0, "raw_weighted_cost": 90, "raw_mul_depth": 1,
             "correctness": 1.0},
        ]

    def _reference(self) -> Dict[str, Any]:
        return {
            "raw_weighted_cost": 150.0,
            "raw_mul_depth": 2.0,
            "robust_execution_time_ms": 22.0,
        }

    def test_delta_clamping_respects_max_fraction(self):
        cfg = FitnessReflectionConfig(
            enabled=True, interval=1, min_programs=3,
            max_weight_change_fraction=0.10,  # tight cap
            min_correlation_gain=-99.0,  # auto-validate
        )
        # Response asks for a huge delta that the vetter should clamp.
        response = textwrap.dedent(
            """\
            reasoning: test
            deltas:
              mul_depth_alpha: 1.0
              structural_weight: -0.5
            """
        )
        engine = FitnessReflectionEngine(_StubLLM(response), cfg)
        proposal = engine.reflect_sync(
            iteration=10, programs=self._programs(), reference=self._reference()
        )
        self.assertIsNotNone(proposal)
        # 10% of 0.3 == 0.03 -> positive delta clamped to +0.03
        self.assertAlmostEqual(proposal.proposed_deltas["mul_depth_alpha"], 0.03, places=5)
        # 10% of 0.9 == 0.09 -> negative delta clamped to -0.09
        self.assertAlmostEqual(proposal.proposed_deltas["structural_weight"], -0.09, places=5)
        self.assertIn("clamped", proposal.rejected_reason)

    def test_unknown_keys_rejected_not_propagated(self):
        cfg = FitnessReflectionConfig(
            enabled=True, interval=1, min_programs=3, min_correlation_gain=-99.0
        )
        response = "reasoning: x\ndeltas:\n  bogus_weight: 0.5\n  time_weight: 0.001\n"
        engine = FitnessReflectionEngine(_StubLLM(response), cfg)
        proposal = engine.reflect_sync(
            iteration=5, programs=self._programs(), reference=self._reference()
        )
        self.assertIsNotNone(proposal)
        self.assertIn("time_weight", proposal.proposed_deltas)
        self.assertNotIn("bogus_weight", proposal.proposed_deltas)
        self.assertIn("bogus_weight=unknown", proposal.rejected_reason)

    def test_insufficient_correlation_gain_keeps_unvalidated(self):
        cfg = FitnessReflectionConfig(
            enabled=True, interval=1, min_programs=3,
            min_correlation_gain=0.50,  # unrealistic threshold
            apply_mid_run=True,
        )
        response = "reasoning: nudge\ndeltas:\n  time_weight: 0.001\n"
        engine = FitnessReflectionEngine(_StubLLM(response), cfg)
        before = engine.current_weights.to_dict()
        proposal = engine.reflect_sync(
            iteration=5, programs=self._programs(), reference=self._reference()
        )
        self.assertIsNotNone(proposal)
        self.assertFalse(proposal.validated)
        self.assertFalse(proposal.applied)
        # Weights untouched since not validated.
        self.assertEqual(engine.current_weights.to_dict(), before)

    def test_apply_mid_run_updates_weights_when_validated(self):
        cfg = FitnessReflectionConfig(
            enabled=True, interval=1, min_programs=3,
            min_correlation_gain=-99.0,  # auto-validate any gain (incl. zero)
            apply_mid_run=True,
        )
        response = "reasoning: ok\ndeltas:\n  time_weight: 0.01\n"
        engine = FitnessReflectionEngine(_StubLLM(response), cfg)
        self.assertAlmostEqual(engine.current_weights.time_weight, 0.10)
        proposal = engine.reflect_sync(
            iteration=5, programs=self._programs(), reference=self._reference()
        )
        self.assertTrue(proposal.validated)
        self.assertTrue(proposal.applied)
        self.assertAlmostEqual(engine.current_weights.time_weight, 0.11)

    def test_history_records_every_proposal(self):
        cfg = FitnessReflectionConfig(
            enabled=True, interval=1, min_programs=3, min_correlation_gain=-99.0
        )
        response = "reasoning: r\ndeltas:\n  time_weight: 0.005\n"
        engine = FitnessReflectionEngine(_StubLLM(response), cfg)
        engine.reflect_sync(1, self._programs(), self._reference())
        engine.reflect_sync(2, self._programs(), self._reference())
        self.assertEqual(len(engine.history), 2)
        snapshot = engine.to_dict()
        self.assertEqual(len(snapshot["history"]), 2)

    def test_insufficient_programs_returns_none(self):
        cfg = FitnessReflectionConfig(
            enabled=True, interval=1, min_programs=10, min_correlation_gain=-99.0
        )
        engine = FitnessReflectionEngine(_NoLLM(), cfg)
        # Only 6 eligible -> engine should return None BEFORE calling LLM.
        out = engine.reflect_sync(1, self._programs(), self._reference())
        self.assertIsNone(out)


class TestScoreCorrelation(unittest.TestCase):
    def test_score_correlation_none_when_too_few(self):
        programs = [{"raw_weighted_cost": 100, "robust_execution_time_ms": 1.0}]
        self.assertIsNone(_score_correlation(programs, FitnessWeights(), {"raw_weighted_cost": 100}))


class TestProposalRoundtrip(unittest.TestCase):
    def test_to_dict_contains_all_fields(self):
        p = FitnessWeightProposal(
            iteration=42,
            before_weights=FitnessWeights().to_dict(),
            proposed_deltas={"time_weight": 0.01},
            proposed_weights=FitnessWeights().copy_with({"time_weight": 0.01}).to_dict(),
            reasoning="test",
            correlation_before=0.2,
            correlation_after=0.35,
            validated=True,
            applied=False,
        )
        d = p.to_dict()
        self.assertEqual(d["iteration"], 42)
        self.assertIn("time_weight", d["proposed_deltas"])
        self.assertAlmostEqual(d["correlation_before"], 0.2)
        self.assertTrue(d["validated"])
        self.assertFalse(d["applied"])


if __name__ == "__main__":
    unittest.main()
