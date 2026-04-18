"""Loop 2 workflow integration test — proposer + selector mocked, verification real.

Exercises the full ``optimize_expression_llm`` path without any real LLM or
live MCP server. A fake MCP server responds to ``chehab.veclang_parse_check``,
``chehab.run_veclang_expression_repeated`` so the workflow can compute baseline
execution, iterate, verify candidates, measure them, and invoke the selector.
"""

from __future__ import annotations

import pytest

from chehab_agent.llm.proposer import build_proposer_agent
from chehab_agent.llm.selector import build_selector_agent
from chehab_agent.models import LLMSelection
from chehab_agent.workflows.optimize_llm import LLMOptimizeParams, optimize_expression_llm

pytestmark = pytest.mark.asyncio


class _FakeServer:
    """Minimal MCP server stand-in used by the workflow under test."""

    def __init__(self, run_metrics: dict) -> None:
        self.run_metrics = run_metrics
        self.calls: list[tuple[str, dict]] = []

    async def direct_call_tool(self, name: str, args: dict):
        self.calls.append((name, args))
        if name == "chehab.veclang_parse_check":
            return {"ok": True, "error": None, "head": "+", "top_arity": 2}
        if name == "chehab.run_veclang_expression_repeated":
            # Return distinct metrics per expression so the selector has info to choose.
            expr = args.get("expression", "")
            metrics = self.run_metrics.get(expr, {"execution_time_ms": 100.0, "remaining_noise_budget": 30})
            return {
                "he_metrics_mean": metrics,
                "he_run_result": {"exit_code": 0, "stderr": ""},
            }
        raise AssertionError(f"unexpected MCP tool: {name}")


async def test_loop2_end_to_end_with_mocked_llms():
    from pydantic_ai.models.test import TestModel

    baseline = "(+ a b)"
    candidate_ok = "(+ b a)"         # equivalent (commutativity)
    candidate_bad = "(* a b)"        # NOT equivalent

    proposer = build_proposer_agent()
    selector = build_selector_agent()

    # Proposer returns both; only the equivalent one should survive verification.
    proposer_model = TestModel(custom_output_args=[candidate_ok, candidate_bad])

    # Selector picks the candidate (index 1, since baseline is index 0).
    selector_model = TestModel(
        custom_output_args=LLMSelection(
            choice_index=1,
            chosen_expression=candidate_ok,
            rationale="slightly faster, same budget",
        )
    )

    server = _FakeServer(
        run_metrics={
            baseline: {"execution_time_ms": 100.0, "remaining_noise_budget": 30},
            candidate_ok: {"execution_time_ms": 90.0, "remaining_noise_budget": 30},
        }
    )

    with proposer.override(model=proposer_model), selector.override(model=selector_model):
        result = await optimize_expression_llm(
            server,  # type: ignore[arg-type]
            baseline,
            params=LLMOptimizeParams(
                slot_count=4,
                measure_execution=True,
                execution_runs=2,
                max_iterations=1,
                max_candidates_per_iteration=5,
            ),
            proposer_agent=proposer,
            selector_agent=selector,
        )

    assert result.baseline_expression == baseline
    assert result.baseline_execution is not None
    assert result.baseline_execution.execution_time_ms == 100.0

    # Exactly one candidate should survive verification (candidate_ok).
    survivors = [v.expression for v in result.verified_candidates]
    assert survivors == [candidate_ok]

    # The inequivalent candidate should appear in rejected.
    rejected = [v.expression for v in result.rejected_candidates]
    assert candidate_bad in rejected

    # Agentic selection should have picked the LLM's choice.
    assert result.selection is not None
    assert result.selection.choice_index == 1
    assert result.chosen_expression == candidate_ok


async def test_loop2_returns_baseline_when_no_candidate_verifies():
    from pydantic_ai.models.test import TestModel

    baseline = "(+ a b)"
    bad_only = "(* a b)"
    proposer = build_proposer_agent()
    selector = build_selector_agent()

    proposer_model = TestModel(custom_output_args=[bad_only])
    # Selector should not even be called; prepare a safe default just in case.
    selector_model = TestModel(
        custom_output_args=LLMSelection(choice_index=0, chosen_expression=baseline, rationale="baseline")
    )

    server = _FakeServer(
        run_metrics={baseline: {"execution_time_ms": 100.0, "remaining_noise_budget": 30}}
    )

    with proposer.override(model=proposer_model), selector.override(model=selector_model):
        result = await optimize_expression_llm(
            server,  # type: ignore[arg-type]
            baseline,
            params=LLMOptimizeParams(
                measure_execution=True,
                execution_runs=2,
                max_iterations=1,
            ),
            proposer_agent=proposer,
            selector_agent=selector,
        )

    assert result.verified_candidates == []
    assert result.selection is None
    assert result.chosen_expression == baseline


async def test_loop2_event_hook_emits_workflow_milestones():
    """Confirm the streaming event_hook fires the documented milestone set.

    Guards against regressions where a refactor drops (or reorders) events
    and silently breaks the SSE contract consumed by the website.
    """
    from pydantic_ai.models.test import TestModel

    baseline = "(+ a b)"
    candidate_ok = "(+ b a)"
    candidate_bad = "(* a b)"

    proposer = build_proposer_agent()
    selector = build_selector_agent()
    proposer_model = TestModel(custom_output_args=[candidate_ok, candidate_bad])
    selector_model = TestModel(
        custom_output_args=LLMSelection(
            choice_index=1,
            chosen_expression=candidate_ok,
            rationale="faster",
        )
    )
    server = _FakeServer(
        run_metrics={
            baseline: {"execution_time_ms": 100.0, "remaining_noise_budget": 30},
            candidate_ok: {"execution_time_ms": 90.0, "remaining_noise_budget": 30},
        }
    )

    events: list[tuple[str, dict]] = []

    async def hook(kind: str, payload: dict) -> None:
        events.append((kind, payload))

    with proposer.override(model=proposer_model), selector.override(model=selector_model):
        await optimize_expression_llm(
            server,  # type: ignore[arg-type]
            baseline,
            params=LLMOptimizeParams(
                measure_execution=True,
                execution_runs=2,
                max_iterations=1,
                max_candidates_per_iteration=5,
            ),
            proposer_agent=proposer,
            selector_agent=selector,
            event_hook=hook,
        )

    kinds = [k for k, _ in events]
    # The 12 canonical event kinds must all appear at least once.
    expected = {
        "baseline", "iteration_start", "proposer_start",
        "proposer_candidates", "candidate_proposed",
        "candidate_verified", "candidate_rejected",
        "candidate_measured", "iteration_end",
        "selection_start", "selection", "result",
    }
    missing = expected - set(kinds)
    assert not missing, f"missing event kinds: {sorted(missing)}; got {kinds}"

    # Ordering invariants the UI depends on.
    assert kinds.index("baseline") < kinds.index("iteration_start")
    assert kinds.index("proposer_start") < kinds.index("proposer_candidates")
    assert kinds.index("iteration_end") < kinds.index("selection_start")
    assert kinds.index("selection") < kinds.index("result")

    # Payload spot-check: the selection event should carry the chosen idx.
    sel_payload = next(p for k, p in events if k == "selection")
    assert sel_payload["choice_index"] == 1
    assert sel_payload["chosen_expression"] == candidate_ok


async def test_loop2_event_hook_errors_do_not_break_run():
    """A buggy hook must not corrupt the optimization run."""
    from pydantic_ai.models.test import TestModel

    baseline = "(+ a b)"
    proposer = build_proposer_agent()
    selector = build_selector_agent()
    proposer_model = TestModel(custom_output_args=["(+ b a)"])
    selector_model = TestModel(
        custom_output_args=LLMSelection(
            choice_index=1, chosen_expression="(+ b a)", rationale="ok"
        )
    )
    server = _FakeServer(
        run_metrics={baseline: {"execution_time_ms": 100.0, "remaining_noise_budget": 30}}
    )

    async def buggy_hook(_kind: str, _payload: dict) -> None:
        raise RuntimeError("observer crashed")

    with proposer.override(model=proposer_model), selector.override(model=selector_model):
        result = await optimize_expression_llm(
            server,  # type: ignore[arg-type]
            baseline,
            params=LLMOptimizeParams(measure_execution=True, max_iterations=1),
            proposer_agent=proposer,
            selector_agent=selector,
            event_hook=buggy_hook,
        )

    # The run must still complete successfully despite the hook crashing
    # on every event.
    assert result.baseline_expression == baseline
    assert result.chosen_expression == "(+ b a)"
