"""Loop 2 — LLM-driven VecLang expression optimization.

Shape:
    baseline  = parse + static metrics + (optional) execution metrics
    for iteration in 1..max_iterations:
        raw       = proposer_agent(baseline, prior_verified)      # LLM
        verified  = [verify(c) for c in raw]                      # parse + random + SMT
        for v in verified: measure execution if equivalent
        keep equivalents; accumulate across iterations
    selection = selector_agent(baseline, verified)                # LLM pick (agentic)
    return    LLMOptimizationResult(..., chosen_expression=...)

The **final pick is LLM-driven** per user directive: no Pareto, no
lexicographic tiebreak. The selector receives objective + execution metrics
for every verified candidate (plus the baseline) and returns a
``LLMSelection`` with an index + rationale.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.llm.proposer import build_proposer_agent, propose_candidates
from chehab_agent.llm.selector import build_selector_agent, select_candidate
from chehab_agent.models import (
    EvalMetrics,
    LLMOptimizationResult,
    LLMSelection,
    ObjectiveMetrics,
    VerifiedCandidate,
)
from chehab_agent.settings import Settings
from chehab_agent.tools.optimize_tools import evaluate_candidate
from chehab_agent.tools.verify_tools import verify_candidate
from chehab_agent.models import ConfigSpec
from chehab_agent.veclang.objective import compute_objective_metrics

log = logging.getLogger(__name__)


# Callback signature for streaming observers. Callers pass an async hook
# that receives a ``(kind, payload)`` pair for each workflow milestone:
#
#   baseline | iteration_start | proposer_start | proposer_candidates |
#   candidate_proposed | candidate_verified | candidate_rejected |
#   candidate_measured | iteration_end | selection_start | selection |
#   result
#
# Payloads are JSON-serialisable dicts. The workflow continues regardless
# of whether the hook crashes (we log + swallow) so observation failures
# never corrupt an optimization run.
WorkflowEventHook = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class LLMOptimizeParams:
    slot_count: int = 4
    random_trials: int = 32
    value_range: tuple[int, int] = (-8, 8)
    use_smt: bool = True
    smt_timeout_ms: int = 5000
    measure_execution: bool = True
    execution_runs: int = 3
    vector_width: int = 4
    initial_ruleset: int = 2
    default_input_value: int = 1
    input_values: dict | None = None
    max_iterations: int = 2
    max_candidates_per_iteration: int = 5


def _baseline_verified(
    expression: str,
    *,
    objective: ObjectiveMetrics,
    execution: EvalMetrics | None,
) -> VerifiedCandidate:
    """Wrap the baseline as a ``VerifiedCandidate`` so the selector sees it at index 0."""
    return VerifiedCandidate(
        expression=expression,
        source="baseline",
        parse_ok=True,
        random_testing_ok=True,
        smt_ok=True,  # self-equivalence is trivially true
        verification_notes="baseline (self-equivalent by definition)",
        objective=objective,
        execution=execution,
    )


async def _measure_execution(
    mcp: MCPServerStdio,
    expression: str,
    params: LLMOptimizeParams,
    *,
    source: str,
) -> tuple[EvalMetrics | None, str | None]:
    """Run ``chehab.run_veclang_expression_repeated`` and extract metrics.

    Reuses :func:`evaluate_candidate` so MCP call shape stays centralized.
    """
    cfg = ConfigSpec(
        vector_width=params.vector_width,
        initial_ruleset=params.initial_ruleset,
    )
    cand = await evaluate_candidate(
        mcp,
        expression,
        cfg,
        source=source,
        input_slot_count=params.slot_count,
        default_input_value=params.default_input_value,
        input_values=params.input_values,
        execution_runs=params.execution_runs,
    )
    return cand.metrics, cand.error


async def _safe_emit(hook: WorkflowEventHook | None, kind: str, payload: dict[str, Any]) -> None:
    """Invoke a streaming observer without letting its crashes derail the run."""
    if hook is None:
        return
    try:
        await hook(kind, payload)
    except Exception as exc:  # noqa: BLE001
        log.warning("loop2 event hook crashed on %r: %s", kind, exc)


def _verified_payload(v: VerifiedCandidate) -> dict[str, Any]:
    """Minimal JSON-serialisable view of a VerifiedCandidate for the stream.

    Keeps payloads bounded; the full object is available in the final
    ``result`` event. We preserve enough fields for the UI to render a row
    with verification + metrics without a second round-trip.
    """
    o = v.objective
    e = v.execution
    return {
        "expression": v.expression,
        "source": v.source,
        "parse_ok": v.parse_ok,
        "random_testing_ok": v.random_testing_ok,
        "smt_ok": v.smt_ok,
        "notes": v.verification_notes,
        "execution_error": getattr(v, "execution_error", None),
        "objective": (
            {
                "multiplicative_depth": o.multiplicative_depth,
                "total_ops": o.total_ops,
                "num_muls": o.num_muls,
                "num_adds": o.num_adds,
                "num_rotates": o.num_rotates,
                "tree_depth": o.tree_depth,
                "num_symbols": o.num_symbols,
            }
            if o
            else None
        ),
        "execution": (
            {
                "execution_time_ms": e.execution_time_ms,
                "remaining_noise_budget": e.remaining_noise_budget,
                "multiplicative_depth": e.multiplicative_depth,
            }
            if e
            else None
        ),
    }


async def optimize_expression_llm(
    mcp: MCPServerStdio,
    expression: str,
    *,
    params: LLMOptimizeParams | None = None,
    proposer_agent: Agent | None = None,
    selector_agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
    event_hook: WorkflowEventHook | None = None,
) -> LLMOptimizationResult:
    """Run Loop 2 end-to-end, returning an ``LLMOptimizationResult``.

    Both agents are optional — if omitted we build them here using ``settings``
    / ``model``. This lets callers share one ``Agent`` across many expressions
    (saves warm-up latency) or test with mock agents.

    ``event_hook`` (optional) receives workflow milestones for streaming UIs.
    Event ``kind`` values: ``baseline``, ``iteration_start``,
    ``proposer_start``, ``proposer_candidates``, ``candidate_proposed``,
    ``candidate_verified``, ``candidate_rejected``, ``candidate_measured``,
    ``iteration_end``, ``selection_start``, ``selection``, ``result``.
    The workflow swallows hook exceptions so observation failures never
    corrupt the run.
    """
    params = params or LLMOptimizeParams()
    settings = settings or Settings()
    proposer = proposer_agent or build_proposer_agent(settings=settings, model=model)
    selector = selector_agent or build_selector_agent(settings=settings, model=model)

    # --- 1. Baseline.
    baseline_objective = compute_objective_metrics(expression)
    baseline_execution: EvalMetrics | None = None
    if params.measure_execution:
        baseline_execution, base_err = await _measure_execution(
            mcp, expression, params, source="baseline"
        )
        if base_err:
            log.warning("loop2: baseline execution failed: %s", base_err)

    baseline_verified = _baseline_verified(
        expression, objective=baseline_objective, execution=baseline_execution
    )

    await _safe_emit(
        event_hook,
        "baseline",
        {
            "expression": expression,
            "objective": _verified_payload(baseline_verified)["objective"],
            "execution": _verified_payload(baseline_verified)["execution"],
        },
    )

    # --- 2. Iterative propose + verify + measure.
    all_verified: list[VerifiedCandidate] = []
    all_rejected: list[VerifiedCandidate] = []
    seen_expressions: set[str] = {expression}

    for iteration in range(params.max_iterations):
        await _safe_emit(
            event_hook,
            "iteration_start",
            {"iteration": iteration, "of_total": params.max_iterations},
        )
        iter_verified = 0
        iter_rejected = 0
        notes = _build_iteration_notes(iteration, all_verified, baseline_verified)
        await _safe_emit(event_hook, "proposer_start", {"iteration": iteration})
        try:
            raw_candidates = await propose_candidates(
                expression,
                objective=baseline_objective,
                execution=baseline_execution,
                notes=notes,
                agent=proposer,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("loop2 iter %d: proposer raised: %s", iteration, exc)
            await _safe_emit(
                event_hook,
                "iteration_end",
                {
                    "iteration": iteration,
                    "verified_count": iter_verified,
                    "rejected_count": iter_rejected,
                    "error": str(exc),
                },
            )
            break

        raw_candidates = raw_candidates[: params.max_candidates_per_iteration]
        await _safe_emit(
            event_hook,
            "proposer_candidates",
            {"iteration": iteration, "count": len(raw_candidates)},
        )
        if not raw_candidates:
            log.info("loop2 iter %d: proposer returned 0 candidates", iteration)
            await _safe_emit(
                event_hook,
                "iteration_end",
                {
                    "iteration": iteration,
                    "verified_count": 0,
                    "rejected_count": 0,
                    "reason": "empty_proposal",
                },
            )
            break

        for idx, raw in enumerate(raw_candidates):
            if raw in seen_expressions:
                continue
            seen_expressions.add(raw)
            await _safe_emit(
                event_hook,
                "candidate_proposed",
                {"iteration": iteration, "index": idx, "expression": raw},
            )

            verified = await verify_candidate(
                mcp,
                baseline_expression=expression,
                candidate_expression=raw,
                source="llm",
                slot_count=params.slot_count,
                random_trials=params.random_trials,
                value_range=params.value_range,
                use_smt=params.use_smt,
                smt_timeout_ms=params.smt_timeout_ms,
            )
            if not (verified.parse_ok and verified.random_testing_ok and verified.smt_ok is not False):
                all_rejected.append(verified)
                iter_rejected += 1
                await _safe_emit(
                    event_hook,
                    "candidate_rejected",
                    {"iteration": iteration, "index": idx, "verified": _verified_payload(verified)},
                )
                continue

            await _safe_emit(
                event_hook,
                "candidate_verified",
                {"iteration": iteration, "index": idx, "verified": _verified_payload(verified)},
            )

            if params.measure_execution:
                exec_metrics, exec_err = await _measure_execution(
                    mcp, raw, params, source="llm"
                )
                verified = verified.model_copy(
                    update={"execution": exec_metrics, "execution_error": exec_err}
                )
                await _safe_emit(
                    event_hook,
                    "candidate_measured",
                    {
                        "iteration": iteration,
                        "index": idx,
                        "expression": raw,
                        "execution": _verified_payload(verified)["execution"],
                        "execution_error": exec_err,
                    },
                )
            all_verified.append(verified)
            iter_verified += 1

        await _safe_emit(
            event_hook,
            "iteration_end",
            {
                "iteration": iteration,
                "verified_count": iter_verified,
                "rejected_count": iter_rejected,
            },
        )

    # --- 3. Agentic final-candidate selection.
    selection: LLMSelection | None = None
    chosen_expression = expression
    if all_verified:
        await _safe_emit(
            event_hook,
            "selection_start",
            {"total_verified": len(all_verified)},
        )
        try:
            selection = await select_candidate(
                baseline_verified,
                all_verified,
                agent=selector,
            )
            chosen_expression = _coerce_selection_to_known_expression(
                selection, baseline_expression=expression, verified=all_verified
            )
            await _safe_emit(
                event_hook,
                "selection",
                {
                    "choice_index": selection.choice_index,
                    "chosen_expression": chosen_expression,
                    "rationale": selection.rationale,
                },
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("loop2: selector raised: %s — returning baseline", exc)
            await _safe_emit(
                event_hook,
                "selection",
                {
                    "choice_index": 0,
                    "chosen_expression": expression,
                    "rationale": f"Selector crashed: {exc}. Falling back to baseline.",
                    "error": str(exc),
                },
            )

    result = LLMOptimizationResult(
        baseline_expression=expression,
        baseline_objective=baseline_objective,
        baseline_execution=baseline_execution,
        verified_candidates=all_verified,
        rejected_candidates=all_rejected,
        selection=selection,
        chosen_expression=chosen_expression,
        iterations=params.max_iterations,
    )
    await _safe_emit(
        event_hook,
        "result",
        {
            "chosen_expression": chosen_expression,
            "verified_count": len(all_verified),
            "rejected_count": len(all_rejected),
            "iterations": params.max_iterations,
        },
    )
    return result


def _coerce_selection_to_known_expression(
    selection: LLMSelection,
    *,
    baseline_expression: str,
    verified: list[VerifiedCandidate],
) -> str:
    """Map the selector's output to an expression we actually evaluated.

    The LLM may return an index out of range OR a hallucinated expression
    string. We prefer the ``choice_index`` path — index 0 is the baseline,
    1..N indexes into ``verified`` — falling back to string-matching, and
    finally to the baseline if nothing matches. This guarantees the returned
    expression is one we verified + measured.
    """
    idx = selection.choice_index
    if idx == 0:
        return baseline_expression
    if 1 <= idx <= len(verified):
        return verified[idx - 1].expression
    # Out-of-range index: try to match the expression string.
    chosen = selection.chosen_expression.strip()
    for v in verified:
        if v.expression.strip() == chosen:
            return v.expression
    if chosen == baseline_expression.strip():
        return baseline_expression
    log.warning(
        "selector returned unknown expression (index=%d, chosen=%r) — falling back to baseline",
        idx,
        chosen,
    )
    return baseline_expression


def _build_iteration_notes(
    iteration: int,
    prior_verified: list[VerifiedCandidate],
    baseline: VerifiedCandidate,
) -> str:
    """Short context for the proposer on iterations 1+ so it knows what's been tried."""
    if iteration == 0:
        return ""
    if not prior_verified:
        return (
            f"Iteration {iteration}. Previous iterations produced no verified "
            "candidates — try a structurally different rewrite."
        )
    summary = [
        f"Iteration {iteration}. {len(prior_verified)} candidates already verified:"
    ]
    for i, v in enumerate(prior_verified[-5:], start=1):  # cap to last 5 for prompt length
        o = v.objective
        e = v.execution
        obj = f"mul_depth={o.multiplicative_depth} ops={o.total_ops}" if o else "obj=?"
        ex = (
            f" time_ms={e.execution_time_ms} noise={e.remaining_noise_budget}"
            if e and e.execution_time_ms is not None
            else ""
        )
        summary.append(f"  prev[{i}]: {v.expression[:120]} ({obj}{ex})")
    summary.append(
        "Propose candidates that are structurally different from the above, "
        "or deeper rewrites attacking multiplicative depth."
    )
    return "\n".join(summary)
