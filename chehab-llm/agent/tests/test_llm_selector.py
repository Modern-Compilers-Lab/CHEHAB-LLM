"""LLM selector tests with PydanticAI ``TestModel``."""

from __future__ import annotations

import pytest

from chehab_agent.llm.selector import (
    build_selector_agent,
    render_selection_prompt,
    select_candidate,
)
from chehab_agent.models import EvalMetrics, LLMSelection, ObjectiveMetrics, VerifiedCandidate


def _vc(expr: str, depth: int, time_ms: float, noise: float, source: str) -> VerifiedCandidate:
    return VerifiedCandidate(
        expression=expr,
        source=source,
        parse_ok=True,
        random_testing_ok=True,
        smt_ok=True,
        verification_notes="ok",
        objective=ObjectiveMetrics(
            multiplicative_depth=depth,
            total_ops=depth + 2,
            num_muls=depth,
            num_adds=2,
            num_rotates=0,
            tree_depth=depth + 1,
            num_symbols=2,
        ),
        execution=EvalMetrics(execution_time_ms=time_ms, remaining_noise_budget=noise),
    )


def test_render_selection_prompt_lists_all_candidates_with_indices():
    baseline = _vc("(+ a b)", 0, 100, 30, source="baseline")
    c1 = _vc("(+ b a)", 0, 95, 30, source="llm")
    c2 = _vc("(* (+ a b) 1)", 1, 70, 25, source="llm")
    prompt = render_selection_prompt(baseline, [c1, c2])
    assert "[0]" in prompt and "(+ a b)" in prompt  # baseline
    assert "[1]" in prompt and "(+ b a)" in prompt
    assert "[2]" in prompt and "(* (+ a b) 1)" in prompt
    assert "LLMSelection" in prompt


@pytest.mark.asyncio
async def test_selector_returns_chosen_expression_via_test_model():
    from pydantic_ai.models.test import TestModel

    baseline = _vc("(+ a b)", 0, 100, 30, source="baseline")
    c1 = _vc("(+ b a)", 0, 95, 30, source="llm")

    agent = build_selector_agent()
    selection = LLMSelection(
        choice_index=1,
        chosen_expression="(+ b a)",
        rationale="commutativity keeps budget, trims 5 ms",
    )
    with agent.override(model=TestModel(custom_output_args=selection)):
        out = await select_candidate(baseline, [c1], agent=agent)
    assert out.choice_index == 1
    assert out.chosen_expression == "(+ b a)"
    assert "budget" in out.rationale
