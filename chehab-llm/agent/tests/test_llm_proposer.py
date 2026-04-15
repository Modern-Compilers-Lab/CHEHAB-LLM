"""LLM proposer tests using PydanticAI's ``TestModel`` — no real API calls."""

from __future__ import annotations

import pytest

from chehab_agent.llm.proposer import (
    build_proposer_agent,
    propose_candidates,
    _render_prompt,
)
from chehab_agent.models import EvalMetrics, ObjectiveMetrics
from chehab_agent.veclang.objective import compute_objective_metrics


def test_render_prompt_contains_baseline_and_metrics():
    objective = compute_objective_metrics("(+ a b)")
    execution = EvalMetrics(execution_time_ms=42.0, remaining_noise_budget=17)
    prompt = _render_prompt("(+ a b)", objective, execution, notes="try harder")
    assert "(+ a b)" in prompt
    assert "multiplicative_depth" in prompt
    assert "42.0" in prompt
    assert "17" in prompt
    assert "try harder" in prompt


@pytest.mark.asyncio
async def test_propose_candidates_returns_list_via_test_model():
    from pydantic_ai.models.test import TestModel

    agent = build_proposer_agent()
    # Override the model with a TestModel that returns a fixed typed output.
    test_model = TestModel(custom_output_args=["(+ b a)", "(* 1 (+ a b))"])
    with agent.override(model=test_model):
        out = await propose_candidates("(+ a b)", agent=agent)
    assert out == ["(+ b a)", "(* 1 (+ a b))"]


@pytest.mark.asyncio
async def test_propose_candidates_empty_model_output_returns_empty_list():
    from pydantic_ai.models.test import TestModel

    agent = build_proposer_agent()
    test_model = TestModel(custom_output_args=[])
    with agent.override(model=test_model):
        out = await propose_candidates("(+ a b)", agent=agent)
    assert out == []
