"""
Tests for Phase 2 stagnation diagnosis + break-basin mutation mode.

Covers:
- AdaptiveController stagnation-counter / cool-down / break_basin lifecycle.
- StagnationDiagnosis response parser (well-formed + malformed + partial).
- StagnationDiagnosisEngine rate-limiting and disabled-gate behaviour.
- PromptSampler.build_break_basin_prompt output shape.
"""

import unittest
from pathlib import Path
from typing import Any, Dict, List

from fhe_evolve.adaptive import AdaptiveConfig, AdaptiveController
from fhe_evolve.config import PromptConfig
from fhe_evolve.prompt.sampler import PromptSampler

# The break_basin_user template lives under the veclang prompt overlay.
_VECLANG_TEMPLATE_DIR = str(
    Path(__file__).resolve().parent.parent / "fhe_evolve" / "prompts" / "veclang"
)
from fhe_evolve.reflection_stagnation import (
    StagnationDiagnosis,
    StagnationDiagnosisConfig,
    StagnationDiagnosisEngine,
    _build_diagnosis_user_prompt,
    _parse_csv_list,
    _parse_diagnosis_response,
    _parse_target_op_shift,
)


def _adaptive(threshold: int = 5, window: int = 3, cooldown: int = 4) -> AdaptiveController:
    cfg = AdaptiveConfig(
        stagnation_diagnosis_enabled=True,
        stagnation_threshold=threshold,
        break_basin_window=window,
        stagnation_diagnosis_cooldown=cooldown,
    )
    ac = AdaptiveController(cfg, num_islands=2)
    # Pre-seed each island's cost baseline so the *first* ``_no_cost_gain``
    # call already ticks the cost-plateau counter (otherwise it would be
    # treated as the first cost observation and reset to 0). Use a
    # positive MOQD delta in the pre-seed so the legacy MOQD counter
    # also resets to 0 — keeps both counters at 0 after pre-seed, so
    # subsequent helper calls produce predictable counts.
    for i in range(2):
        ac.update_state(
            island_idx=i, moqd_before=1.0, moqd_after=2.0,
            child_cost=50.0, child_correctness=1.0,
        )
    return ac


class TestStagnationLifecycle(unittest.TestCase):
    """End-to-end lifecycle of the per-island stagnation / break-basin state.

    Stagnation diagnosis is keyed off COST-plateau (no new island-low
    correct cost in ``stagnation_threshold`` iterations) — not MOQD.
    The MOQD-based counter resets on any new archive cell, which makes
    it unreachable on dense archives.

    Helper convention:
      - ``_no_cost_gain(ac, island)`` : correct child whose cost matches
        the current best — cost-plateau counter ticks.
      - ``_cost_gain(ac, island)``    : correct child with a strictly
        lower cost — cost-plateau counter resets.
    """

    # Per-island next-best-cost ratchet so successive ``_cost_gain``
    # calls always strictly improve the running minimum.
    _ratchet: Dict[int, float] = {}

    @classmethod
    def _no_cost_gain(cls, ac, island_idx):
        # Pass a cost strictly worse than the pre-seeded baseline (50.0
        # set in ``_adaptive``) so each call hits the "no improvement"
        # branch and ticks the cost-plateau counter.
        ac.update_state(
            island_idx=island_idx, moqd_before=1.0, moqd_after=1.0,
            child_cost=999.0, child_correctness=1.0,
        )

    @classmethod
    def _cost_gain(cls, ac, island_idx):
        # Strictly decrement so each call sets a new island-low cost.
        c = cls._ratchet.get(island_idx, 50.0) - 1.0
        cls._ratchet[island_idx] = c
        ac.update_state(
            island_idx=island_idx, moqd_before=1.0, moqd_after=2.0,
            child_cost=c, child_correctness=1.0,
        )

    def setUp(self):
        # Reset the cross-test ratchet so each test is independent.
        type(self)._ratchet = {}

    # Backwards-compat aliases (the old MOQD-keyed helpers still appear
    # in tests further down; the new logic ticks the same counter the
    # current trigger reads, so the call sites read identically).
    _no_hv_gain = _no_cost_gain
    _hv_gain = _cost_gain

    def test_disabled_never_triggers(self):
        cfg = AdaptiveConfig(
            stagnation_diagnosis_enabled=False, stagnation_threshold=1
        )
        ac = AdaptiveController(cfg, num_islands=1)
        for _ in range(10):
            self._no_hv_gain(ac, 0)
        self.assertFalse(ac.should_trigger_stagnation_diagnosis(0))

    def test_counter_increments_on_non_improvement(self):
        ac = _adaptive(threshold=5)
        for _ in range(4):
            self._no_hv_gain(ac, 0)
        self.assertFalse(ac.should_trigger_stagnation_diagnosis(0))
        self._no_hv_gain(ac, 0)
        self.assertTrue(ac.should_trigger_stagnation_diagnosis(0))

    def test_improvement_resets_counter(self):
        ac = _adaptive(threshold=3)
        for _ in range(3):
            self._no_cost_gain(ac, 0)
        self.assertTrue(ac.should_trigger_stagnation_diagnosis(0))
        # A strictly-lower correct cost should reset the cost-plateau
        # counter that the trigger reads.
        self._cost_gain(ac, 0)
        self.assertFalse(ac.should_trigger_stagnation_diagnosis(0))
        self.assertEqual(ac.islands[0].iterations_since_cost_improvement, 0)

    def test_break_basin_window_suppresses_trigger(self):
        ac = _adaptive(threshold=2, window=3)
        self._no_hv_gain(ac, 0)
        self._no_hv_gain(ac, 0)
        self.assertTrue(ac.should_trigger_stagnation_diagnosis(0))
        ac.begin_break_basin(0, diagnosis={"diagnosis": "stuck"})
        # While break_basin is open, trigger must stay False even as counter grows.
        self.assertFalse(ac.should_trigger_stagnation_diagnosis(0))
        self._no_hv_gain(ac, 0)
        self.assertFalse(ac.should_trigger_stagnation_diagnosis(0))

    def test_break_basin_window_decrements_and_enters_cooldown(self):
        ac = _adaptive(threshold=1, window=2, cooldown=3)
        self._no_hv_gain(ac, 0)
        self.assertTrue(ac.should_trigger_stagnation_diagnosis(0))
        ac.begin_break_basin(0, diagnosis={"diagnosis": "stuck"})
        self.assertTrue(ac.in_break_basin(0))
        ac.consume_break_basin_slot(0)
        self.assertTrue(ac.in_break_basin(0))
        ac.consume_break_basin_slot(0)
        self.assertFalse(ac.in_break_basin(0))
        self.assertEqual(ac.islands[0].diagnosis_cooldown, 3)
        self.assertIsNone(ac.islands[0].active_diagnosis)

    def test_cooldown_blocks_retrigger(self):
        ac = _adaptive(threshold=1, window=1, cooldown=3)
        self._no_hv_gain(ac, 0)
        ac.begin_break_basin(0)
        ac.consume_break_basin_slot(0)  # closes window, opens cool-down=3
        for _ in range(2):
            self._no_hv_gain(ac, 0)
            ac.tick_diagnosis_cooldown(0)
            self.assertFalse(ac.should_trigger_stagnation_diagnosis(0))
        self._no_hv_gain(ac, 0)
        ac.tick_diagnosis_cooldown(0)
        self.assertTrue(ac.should_trigger_stagnation_diagnosis(0))

    def test_per_island_isolation(self):
        ac = _adaptive(threshold=3)
        for _ in range(3):
            self._no_hv_gain(ac, 1)
        self.assertTrue(ac.should_trigger_stagnation_diagnosis(1))
        self.assertFalse(ac.should_trigger_stagnation_diagnosis(0))

    def test_active_diagnosis_exposed(self):
        ac = _adaptive()
        ac.begin_break_basin(0, diagnosis={"diagnosis": "deep basin", "target_op_shift": {"+": -10}})
        active = ac.get_active_diagnosis(0)
        self.assertIsNotNone(active)
        self.assertEqual(active["diagnosis"], "deep basin")

    def test_serialization_roundtrips_phase2_state(self):
        ac = _adaptive(threshold=2, window=3, cooldown=4)
        self._no_cost_gain(ac, 0)
        self._no_cost_gain(ac, 0)
        ac.begin_break_basin(0, diagnosis={"diagnosis": "x"})
        ac.consume_break_basin_slot(0)

        snapshot = ac.to_dict()
        ac2 = _adaptive(threshold=2, window=3, cooldown=4)
        ac2.load_dict(snapshot)

        self.assertEqual(ac2.islands[0].iterations_since_improvement, 2)
        # ``begin_break_basin`` resets the cost-plateau counter to 0.
        self.assertEqual(ac2.islands[0].iterations_since_cost_improvement, 0)
        # ``_adaptive`` pre-seeds best_cost_seen=50.0 so the first
        # ``_no_cost_gain`` (which uses cost=999.0, worse than 50)
        # ticks instead of resetting.
        self.assertEqual(ac2.islands[0].best_cost_seen, 50.0)
        self.assertEqual(ac2.islands[0].break_basin_remaining, 2)
        self.assertEqual(ac2.islands[0].active_diagnosis, {"diagnosis": "x"})


class TestDiagnosisParser(unittest.TestCase):
    """Parsing of the four-line LLM diagnosis response."""

    def test_parse_canonical_response(self):
        resp = (
            "DIAGNOSIS: archive stuck on partial-vectorization with long + chains\n"
            "TARGET_OP_SHIFT: +: -200, VecAdd: +5, <<: -10\n"
            "FORBIDDEN_PATTERNS: long + chains, repeated (<< x 1) chains\n"
            "SUGGESTED_STRUCTURE: a single VecAddRot reduction over the input\n"
        )
        d = _parse_diagnosis_response(resp)
        self.assertIn("stuck on partial-vectorization", d.diagnosis)
        self.assertEqual(d.target_op_shift, {"+": -200, "VecAdd": 5, "<<": -10})
        self.assertEqual(
            d.forbidden_patterns,
            ["long + chains", "repeated (<< x 1) chains"],
        )
        self.assertIn("VecAddRot", d.suggested_structure)

    def test_parse_with_extra_prose_and_reordered_labels(self):
        resp = (
            "Here is my analysis.\n\n"
            "SUGGESTED_STRUCTURE: reduce via VecAddRot\n"
            "FORBIDDEN_PATTERNS: scalar +\n"
            "DIAGNOSIS: stuck\n"
            "TARGET_OP_SHIFT: +: -50\n"
        )
        d = _parse_diagnosis_response(resp)
        self.assertEqual(d.diagnosis, "stuck")
        self.assertEqual(d.target_op_shift, {"+": -50})
        self.assertEqual(d.forbidden_patterns, ["scalar +"])
        self.assertEqual(d.suggested_structure, "reduce via VecAddRot")

    def test_parse_malformed_returns_empty_diagnosis_object(self):
        d = _parse_diagnosis_response("Unrelated prose with no labels.")
        self.assertTrue(d.is_empty())

    def test_target_op_shift_tolerates_equals_and_missing_sign(self):
        # Accept "op=1", positive integers without leading "+".
        shift = _parse_target_op_shift("VecAdd=3, +: 2, rubbish, <<: -7")
        self.assertEqual(shift, {"VecAdd": 3, "+": 2, "<<": -7})

    def test_target_op_shift_empty_input(self):
        self.assertEqual(_parse_target_op_shift(""), {})
        self.assertEqual(_parse_target_op_shift("   "), {})

    def test_csv_list_strips_quotes_and_empties(self):
        self.assertEqual(
            _parse_csv_list('"long + chains", "", scalar adds'),
            ["long + chains", "scalar adds"],
        )


class TestDiagnosisPromptBuilder(unittest.TestCase):
    """The metrics-only diagnosis prompt must not leak full code."""

    def test_prompt_includes_best_metrics_and_archive_distribution(self):
        cfg = StagnationDiagnosisConfig()
        best = {
            "raw_mul_depth": 3,
            "raw_weighted_cost": 420,
            "raw_rotation_count": 5,
            "raw_total_ops": 12,
            "operation_counts": {"+": 356, "VecAdd": 1, "Vec": 2},
        }
        archive: List[Dict[str, Any]] = [
            {"operation_counts": {"+": 360, "VecAdd": 1, "Vec": 2}},
            {"operation_counts": {"+": 350, "VecAdd": 1, "Vec": 2}},
            {"operation_counts": {"+": 340, "VecAdd": 2, "Vec": 3}},
        ]
        muts: List[Dict[str, Any]] = [
            {
                "iteration": 30,
                "parent_ops": {"+": 350, "Vec": 2},
                "child_ops": {"+": 360, "Vec": 2},
                "moqd_delta": 0.0,
            }
        ]
        trajectory = [55.0, 56.0, 57.9, 57.94, 57.94, 57.94]

        prompt = _build_diagnosis_user_prompt(
            best_metrics=best,
            archive_metrics=archive,
            recent_mutations=muts,
            score_trajectory=trajectory,
            config=cfg,
        )

        self.assertIn("Current best", prompt)
        # Per-objective values show up; combined_score header line is gone.
        self.assertIn("mul_depth=3", prompt)
        self.assertIn("weighted_cost=420", prompt)
        self.assertIn("operation_counts", prompt)
        # Archive distribution should show + as a strong mean signal.
        self.assertIn("+: mean=", prompt)
        # Recent mutation triple rendered as diff ops.
        self.assertIn("ΔMOQD=+0.00%", prompt)
        self.assertIn("Best-score trajectory", prompt)
        # Crucial invariant: no code-fence appears in the diagnosis prompt.
        self.assertNotIn("```", prompt)


class TestDiagnosisEngineGating(unittest.TestCase):
    """The engine respects the `enabled` gate without touching the LLM."""

    def test_disabled_engine_short_circuits_sync(self):
        class _NullLLM:
            async def generate_with_context(self, **kwargs):  # pragma: no cover
                raise AssertionError("LLM must not be called when engine is disabled")

        cfg = StagnationDiagnosisConfig(enabled=False)
        engine = StagnationDiagnosisEngine(_NullLLM(), cfg)
        result = engine.diagnose_sync(
            best_metrics={"correctness": 1.0}, archive_metrics=[], recent_mutations=[], score_trajectory=[]
        )
        self.assertIsNone(result)


class TestBreakBasinPromptBuilder(unittest.TestCase):
    """build_break_basin_prompt composes the diagnosis into the template."""

    def _sampler(self) -> PromptSampler:
        cfg = PromptConfig(template_dir=_VECLANG_TEMPLATE_DIR)
        return PromptSampler(cfg)

    def test_prompt_hides_parent_and_includes_donor_plus_diagnosis(self):
        sampler = self._sampler()
        donor_code = "(VecAddRot (Vec A) (Vec B) 1)"
        donor_metrics = {"combined_score": 62.0, "raw_mul_depth": 2}
        diagnosis = {
            "diagnosis": "archive stuck on scalar + chains",
            "target_op_shift": {"+": -200, "VecAdd": 5},
            "forbidden_patterns": ["scalar + chains", "isolated <<"],
            "suggested_structure": "VecAddRot reduction",
        }
        prompt = sampler.build_break_basin_prompt(
            donor_code=donor_code,
            donor_metrics=donor_metrics,
            diagnosis=diagnosis,
            stagnation_threshold=30,
            language="veclang",
        )
        self.assertIn("system", prompt)
        self.assertIn("user", prompt)
        user = prompt["user"]
        # Must include donor and diagnosis fields.
        self.assertIn(donor_code, user)
        self.assertIn("archive stuck on scalar + chains", user)
        self.assertIn("+: -200", user)
        self.assertIn("VecAdd: +5", user)
        self.assertIn("scalar + chains", user)
        self.assertIn("VecAddRot reduction", user)
        # Must contain the anti-anchoring language.
        self.assertIn("BREAK-BASIN", user)
        self.assertIn("hide the current parent", user.lower())

    def test_prompt_handles_empty_diagnosis(self):
        sampler = self._sampler()
        prompt = sampler.build_break_basin_prompt(
            donor_code="(Vec x)",
            donor_metrics={"correctness": 1.0},
            diagnosis={},  # empty diagnosis
            stagnation_threshold=30,
        )
        user = prompt["user"]
        # Falls back to placeholder copy, still renders.
        self.assertIn("(Vec x)", user)
        self.assertIn("No structural diagnosis available", user)
        self.assertIn("no specific op-count shift", user)

    def test_prompt_handles_none_diagnosis(self):
        sampler = self._sampler()
        prompt = sampler.build_break_basin_prompt(
            donor_code="(Vec x)",
            donor_metrics={"correctness": 1.0},
            diagnosis=None,  # type: ignore[arg-type]
            stagnation_threshold=30,
        )
        # Should not raise; still produces a valid prompt.
        self.assertIn("(Vec x)", prompt["user"])


class TestStagnationDiagnosisDataclass(unittest.TestCase):
    def test_is_empty(self):
        self.assertTrue(StagnationDiagnosis().is_empty())
        self.assertFalse(StagnationDiagnosis(diagnosis="x").is_empty())
        self.assertFalse(StagnationDiagnosis(target_op_shift={"+": -1}).is_empty())

    def test_to_dict_roundtrip(self):
        d = StagnationDiagnosis(
            diagnosis="x",
            target_op_shift={"+": -10},
            forbidden_patterns=["p"],
            suggested_structure="s",
        )
        out = d.to_dict()
        self.assertEqual(out["diagnosis"], "x")
        self.assertEqual(out["target_op_shift"], {"+": -10})
        self.assertEqual(out["forbidden_patterns"], ["p"])
        self.assertEqual(out["suggested_structure"], "s")


if __name__ == "__main__":
    unittest.main()
