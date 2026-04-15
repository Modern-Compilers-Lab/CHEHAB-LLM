"""Unit tests for _coerce_selection_to_known_expression."""

from __future__ import annotations

from chehab_agent.models import (
    EvalMetrics,
    LLMSelection,
    ObjectiveMetrics,
    VerifiedCandidate,
)
from chehab_agent.workflows.optimize_llm import _coerce_selection_to_known_expression


def _vc(expr: str) -> VerifiedCandidate:
    return VerifiedCandidate(
        expression=expr,
        source="llm",
        parse_ok=True,
        random_testing_ok=True,
        smt_ok=True,
        verification_notes="ok",
        objective=ObjectiveMetrics(
            multiplicative_depth=0,
            total_ops=1,
            num_muls=0,
            num_adds=1,
            num_rotates=0,
            tree_depth=2,
            num_symbols=2,
        ),
        execution=EvalMetrics(execution_time_ms=100.0, remaining_noise_budget=30),
    )


def test_index_zero_returns_baseline():
    baseline = "(+ a b)"
    verified = [_vc("(+ b a)")]
    sel = LLMSelection(choice_index=0, chosen_expression=baseline, rationale="x")
    assert _coerce_selection_to_known_expression(sel, baseline_expression=baseline, verified=verified) == baseline


def test_index_in_range_returns_verified_candidate():
    baseline = "(+ a b)"
    verified = [_vc("(+ b a)"), _vc("(* (+ a b) 1)")]
    sel = LLMSelection(choice_index=2, chosen_expression="(* (+ a b) 1)", rationale="x")
    out = _coerce_selection_to_known_expression(sel, baseline_expression=baseline, verified=verified)
    assert out == "(* (+ a b) 1)"


def test_out_of_range_index_falls_back_to_string_match():
    baseline = "(+ a b)"
    verified = [_vc("(+ b a)")]
    sel = LLMSelection(choice_index=99, chosen_expression="(+ b a)", rationale="x")
    assert _coerce_selection_to_known_expression(sel, baseline_expression=baseline, verified=verified) == "(+ b a)"


def test_out_of_range_and_unknown_expression_returns_baseline():
    baseline = "(+ a b)"
    verified = [_vc("(+ b a)")]
    sel = LLMSelection(choice_index=99, chosen_expression="(made up)", rationale="x")
    assert _coerce_selection_to_known_expression(sel, baseline_expression=baseline, verified=verified) == baseline


def test_whitespace_tolerant_match():
    baseline = "(+ a b)"
    verified = [_vc("(+ b a)")]
    sel = LLMSelection(choice_index=99, chosen_expression="  (+ b a)  ", rationale="x")
    assert _coerce_selection_to_known_expression(sel, baseline_expression=baseline, verified=verified) == "(+ b a)"
