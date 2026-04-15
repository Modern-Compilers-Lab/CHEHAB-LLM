"""Single-candidate evaluator: VecLang expression + config -> measured metrics.

Wraps ``chehab.run_veclang_expression_repeated`` and converts the MCP response
into the agent's internal ``Candidate`` / ``EvalMetrics`` types.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.models import Candidate, ConfigSpec, EvalMetrics
from chehab_agent.tools.config_tools import expression_run_args

_MCP_TOOL_RUN_REPEATED = "chehab.run_veclang_expression_repeated"


def _extract_metrics(payload: Any) -> EvalMetrics:
    if not isinstance(payload, dict):
        return EvalMetrics()
    mean = payload.get("he_metrics_mean") or {}
    return EvalMetrics(
        execution_time_ms=mean.get("execution_time_ms"),
        remaining_noise_budget=mean.get("remaining_noise_budget"),
    )


def _extract_error(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    # MCP tool errors surface as {"error": ..., "tool": ...}. Runtime failures
    # inside run_veclang_expression_repeated still return a dict shape, but with
    # non-zero exit codes on one of the inner results.
    if "error" in payload:
        return str(payload.get("error"))
    run = payload.get("he_run_result") or {}
    if isinstance(run, dict) and run.get("exit_code", 0) != 0:
        return f"HE run failed: {run.get('stderr', '').strip()[:200]}"
    return None


async def evaluate_candidate(
    mcp: MCPServerStdio,
    expression: str,
    config: ConfigSpec,
    *,
    source: str,
    input_slot_count: int = 1,
    default_input_value: int = 1,
    input_values: dict | None = None,
    execution_runs: int = 5,
) -> Candidate:
    """Run an expression under one config and return a populated Candidate."""
    args = expression_run_args(
        expression,
        config,
        input_slot_count=input_slot_count,
        default_input_value=default_input_value,
        input_values=input_values,
        execution_runs=execution_runs,
    )
    try:
        payload = await mcp.direct_call_tool(_MCP_TOOL_RUN_REPEATED, args)
    except Exception as exc:  # noqa: BLE001 — we wrap for the caller
        return Candidate(expression=expression, config=config, source=source, error=str(exc))
    error = _extract_error(payload)
    metrics = None if error else _extract_metrics(payload)
    return Candidate(
        expression=expression,
        config=config,
        source=source,
        metrics=metrics,
        error=error,
    )
