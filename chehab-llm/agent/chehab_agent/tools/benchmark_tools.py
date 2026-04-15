"""Runner for the benchmark-level compile → build_he → run_he pipeline.

Wraps the three MCP tools that together correspond to running one benchmark
under one ``CompilerConfig``. Returns a typed ``BenchmarkCandidate`` so the
Loop 1 workflow can accumulate results without dealing with raw MCP shapes.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.models import BenchmarkCandidate, CompilerConfig, EvalMetrics

_COMPILE_TOOL = "chehab.compile_benchmark"
_GENERATE_IO_TOOL = "chehab.generate_io"
_BUILD_HE_TOOL = "chehab.build_he"
_RUN_HE_TOOL = "chehab.run_he"


def _metrics_from_run_he(payload: Any) -> EvalMetrics:
    if not isinstance(payload, dict):
        return EvalMetrics()
    mm = payload.get("metrics") or {}
    return EvalMetrics(
        execution_time_ms=mm.get("execution_time_ms"),
        remaining_noise_budget=mm.get("remaining_noise_budget"),
    )


def _compile_time_ms(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    mm = payload.get("metrics") or {}
    return mm.get("compile_time_ms")


def _mul_depth(payload: Any) -> int | None:
    if not isinstance(payload, dict):
        return None
    mm = payload.get("metrics") or {}
    return mm.get("multiplicative_depth")


def _failed_cmd_error(payload: Any, label: str) -> str | None:
    if not isinstance(payload, dict):
        return None
    if "error" in payload:
        return f"{label}: {payload['error']}"
    result = payload.get("result")
    if isinstance(result, dict) and result.get("exit_code", 0) != 0:
        stderr = str(result.get("stderr", "")).strip()
        return f"{label} exit={result.get('exit_code')} {stderr[:240]}"
    results = payload.get("results")
    if isinstance(results, list):
        for step in results:
            if isinstance(step, dict) and step.get("exit_code", 0) != 0:
                stderr = str(step.get("stderr", "")).strip()
                return f"{label} exit={step.get('exit_code')} {stderr[:240]}"
    return None


async def run_benchmark_under_config(
    mcp: MCPServerStdio,
    benchmark: str,
    config: CompilerConfig,
    *,
    regenerate_io: bool = True,
    source: str = "sweep",
) -> BenchmarkCandidate:
    """Compile + build HE + run HE for a benchmark under ``config``."""
    if regenerate_io:
        try:
            await mcp.direct_call_tool(
                _GENERATE_IO_TOOL,
                {"benchmark": benchmark, "slot_count": config.slot_count},
            )
        except Exception as exc:  # noqa: BLE001 — surfaced as error on candidate
            return BenchmarkCandidate(
                benchmark=benchmark,
                config=config,
                source=source,
                error=f"generate_io failed: {exc}",
            )

    try:
        compile_payload = await mcp.direct_call_tool(
            _COMPILE_TOOL,
            {"benchmark": benchmark, **config.as_compile_args()},
        )
    except Exception as exc:  # noqa: BLE001
        return BenchmarkCandidate(
            benchmark=benchmark,
            config=config,
            source=source,
            error=f"compile_benchmark failed: {exc}",
        )
    err = _failed_cmd_error(compile_payload, "compile")
    if err:
        return BenchmarkCandidate(benchmark=benchmark, config=config, source=source, error=err)

    try:
        build_payload = await mcp.direct_call_tool(_BUILD_HE_TOOL, {"benchmark": benchmark})
    except Exception as exc:  # noqa: BLE001
        return BenchmarkCandidate(
            benchmark=benchmark,
            config=config,
            source=source,
            error=f"build_he failed: {exc}",
        )
    err = _failed_cmd_error(build_payload, "build_he")
    if err:
        return BenchmarkCandidate(benchmark=benchmark, config=config, source=source, error=err)

    try:
        run_payload = await mcp.direct_call_tool(_RUN_HE_TOOL, {"benchmark": benchmark})
    except Exception as exc:  # noqa: BLE001
        return BenchmarkCandidate(
            benchmark=benchmark,
            config=config,
            source=source,
            error=f"run_he failed: {exc}",
        )
    err = _failed_cmd_error(run_payload, "run_he")
    if err:
        return BenchmarkCandidate(benchmark=benchmark, config=config, source=source, error=err)

    metrics = _metrics_from_run_he(run_payload)
    return BenchmarkCandidate(
        benchmark=benchmark,
        config=config,
        source=source,
        metrics=EvalMetrics(
            execution_time_ms=metrics.execution_time_ms,
            remaining_noise_budget=metrics.remaining_noise_budget,
            multiplicative_depth=_mul_depth(compile_payload),
        ),
        compile_time_ms=_compile_time_ms(compile_payload),
    )
