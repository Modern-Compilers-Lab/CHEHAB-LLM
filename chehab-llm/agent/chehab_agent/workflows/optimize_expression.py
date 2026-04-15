"""End-to-end VecLang expression optimization.

This workflow is deterministic and **does not require an LLM** — it exercises
the full MCP-backed pipeline using egraph and RL optimizers as candidate
generators. An LLM proposer can be plugged in via the ``llm_proposer``
argument (any async callable returning a list of candidate expressions).

Shape:
    baseline  = run(expression, stage_a_configs[0])   # seed measurement
    candidates += egraph_optimize(expression)          # structural rewrites
    candidates += rl_optimize(expression)              # RL-picked rewrite
    candidates += llm_proposer(expression, baseline)   # optional
    for c in candidates: evaluate under stage_a_configs
    front = pareto_filter(...)
    best  = pick_best(...)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.models import Candidate, ConfigSpec, OptimizationResult
from chehab_agent.tools.analyze_tools import pareto_filter, pick_best
from chehab_agent.tools.config_tools import propose_stage_a
from chehab_agent.tools.optimize_tools import evaluate_candidate
from chehab_agent.tools.veclang_tools import verify_veclang

log = logging.getLogger(__name__)

LLMProposer = Callable[[str, Candidate], Awaitable[list[str]]]


@dataclass(frozen=True)
class OptimizeParams:
    input_slot_count: int = 1
    default_input_value: int = 1
    input_values: dict | None = None
    execution_runs: int = 5
    vector_width: int = 4
    initial_ruleset: int = 2


def _extract_expression(payload: Any) -> str | None:
    """Pull a rewritten expression from egraph_optimize / rl_optimize output."""
    if not isinstance(payload, dict):
        return None
    # egraph_optimize: result.stdout contains "<expr>\n<metadata line>"
    result = payload.get("result")
    if isinstance(result, dict) and result.get("exit_code") == 0:
        stdout = str(result.get("stdout", "")).strip()
        if stdout:
            first = stdout.splitlines()[0].strip()
            if first.startswith("("):
                return first
    # rl_optimize: explicit field
    opt = payload.get("optimized_expression")
    if isinstance(opt, str) and opt.strip().startswith("("):
        return opt.strip()
    return None


async def _collect_egraph_candidate(mcp: MCPServerStdio, expression: str, params: OptimizeParams) -> str | None:
    try:
        payload = await mcp.direct_call_tool(
            "chehab.egraph_optimize",
            {
                "expression": expression,
                "vector_width": params.vector_width,
                "initial_ruleset": params.initial_ruleset,
            },
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("egraph_optimize failed: %s", exc)
        return None
    return _extract_expression(payload)


async def _collect_rl_candidate(mcp: MCPServerStdio, expression: str) -> str | None:
    try:
        payload = await mcp.direct_call_tool(
            "chehab.rl_optimize",
            {"expression": expression, "tokenizer_type": "dynamic"},
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("rl_optimize failed: %s", exc)
        return None
    return _extract_expression(payload)


async def _verify_dedup(
    mcp: MCPServerStdio,
    candidates: list[tuple[str, str]],
    *,
    seen: set[str],
) -> list[tuple[str, str]]:
    """Verify each candidate with MCP; drop invalid and duplicate expressions."""
    kept: list[tuple[str, str]] = []
    for expr, source in candidates:
        if expr in seen:
            continue
        verdict = await verify_veclang(mcp, expr)
        if verdict.ok:
            seen.add(expr)
            kept.append((expr, source))
        else:
            log.info("skipping %s candidate: %s", source, verdict.error)
    return kept


async def optimize_expression(
    mcp: MCPServerStdio,
    expression: str,
    *,
    params: OptimizeParams | None = None,
    llm_proposer: LLMProposer | None = None,
    max_llm_proposals: int = 4,
) -> OptimizationResult:
    """Return the best (expression, config) under Stage-A configs."""
    params = params or OptimizeParams()
    configs = propose_stage_a(
        vector_width=params.vector_width,
        initial_ruleset=params.initial_ruleset,
    )

    async def eval_at(expr: str, cfg: ConfigSpec, source: str) -> Candidate:
        return await evaluate_candidate(
            mcp,
            expr,
            cfg,
            source=source,
            input_slot_count=params.input_slot_count,
            default_input_value=params.default_input_value,
            input_values=params.input_values,
            execution_runs=params.execution_runs,
        )

    # --- Baseline: original expression under first Stage-A config.
    baseline = await eval_at(expression, configs[0], source="baseline")
    if baseline.error:
        log.warning("baseline evaluation failed: %s", baseline.error)
    evaluated: list[Candidate] = [baseline]

    # --- Collect candidate expressions from the optimizers.
    seen_expressions: set[str] = {expression}
    raw_candidates: list[tuple[str, str]] = []

    eg = await _collect_egraph_candidate(mcp, expression, params)
    if eg:
        raw_candidates.append((eg, "egraph"))
    rl = await _collect_rl_candidate(mcp, expression)
    if rl:
        raw_candidates.append((rl, "rl"))

    if llm_proposer is not None:
        try:
            extras = await llm_proposer(expression, baseline)
        except Exception as exc:  # noqa: BLE001
            log.warning("llm_proposer raised: %s", exc)
            extras = []
        for extra in extras[:max_llm_proposals]:
            raw_candidates.append((extra, "llm"))

    candidates = await _verify_dedup(mcp, raw_candidates, seen=seen_expressions)

    # --- Evaluate each surviving candidate under every Stage-A config.
    for expr, source in candidates:
        for cfg in configs:
            cand = await eval_at(expr, cfg, source=source)
            evaluated.append(cand)
            if cand.error:
                log.info("candidate %s failed under %s: %s", source, cfg, cand.error)

    front = pareto_filter(evaluated)
    best = pick_best(evaluated, baseline)
    return OptimizationResult(
        baseline=baseline,
        best=best,
        front=front,
        evaluated=evaluated,
        iterations=1,
    )
