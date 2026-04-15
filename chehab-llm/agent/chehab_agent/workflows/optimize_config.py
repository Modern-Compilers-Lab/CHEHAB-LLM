"""Loop 1 — Compiler-parameter optimization for a named benchmark.

This loop sweeps the seven flags Chehab's benchmark CLI accepts
(``vectorize_code``, ``slot_count``, ``optimization_method``, ``window``,
``call_quantifier``, ``cse``, ``const_folding``) and picks the configuration
that minimizes ``execution_time_ms`` without regressing
``remaining_noise_budget`` below the baseline. Selection is purely
**metrics-driven** — no LLM is involved in this loop.

Two-stage search by default:
  Stage A: the 2x2 grid (optimization_method, vectorize_code).
  Stage B: around the Stage-A winner, toggle cse / const_folding /
           call_quantifier and sweep ``window``.

Pass ``strategy="ofat"`` or ``strategy="full"`` to override.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.models import (
    BenchmarkCandidate,
    CompilerConfig,
    CompilerSweepResult,
)
from chehab_agent.tools.benchmark_tools import run_benchmark_under_config
from chehab_agent.tools.compiler_config_tools import (
    Strategy,
    propose_configs_for,
    propose_stage_b_compiler,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfigSweepParams:
    slot_count: int = 4
    strategy: Strategy = "stage_a"
    do_stage_b: bool = True
    windows: tuple[int, ...] = (0, 4, 8)


def _usable(c: BenchmarkCandidate) -> bool:
    return (
        c.error is None
        and c.metrics is not None
        and c.metrics.execution_time_ms is not None
    )


def _pick_best_benchmark(
    baseline: BenchmarkCandidate,
    evaluated: list[BenchmarkCandidate],
) -> BenchmarkCandidate:
    """Pick config minimizing exec_time_ms, preferring noise_budget >= baseline."""
    usable = [c for c in evaluated if _usable(c)]
    if not usable:
        return baseline

    def exec_ms(c: BenchmarkCandidate) -> float:
        assert c.metrics is not None and c.metrics.execution_time_ms is not None
        return c.metrics.execution_time_ms

    if _usable(baseline) and baseline.metrics and baseline.metrics.remaining_noise_budget is not None:
        budget = baseline.metrics.remaining_noise_budget
        viable = [
            c
            for c in usable
            if c.metrics is not None
            and c.metrics.remaining_noise_budget is not None
            and c.metrics.remaining_noise_budget >= budget
        ]
        if viable:
            return min(viable, key=exec_ms)
    return min(usable, key=exec_ms)


async def optimize_compiler_config(
    mcp: MCPServerStdio,
    benchmark: str,
    *,
    params: ConfigSweepParams | None = None,
    baseline_config: CompilerConfig | None = None,
) -> CompilerSweepResult:
    """Run Loop 1 end-to-end; return a typed ``CompilerSweepResult``."""
    params = params or ConfigSweepParams()

    # Baseline run.
    baseline_config = baseline_config or CompilerConfig(slot_count=params.slot_count)
    log.info("loop1: running baseline config for %s", benchmark)
    baseline = await run_benchmark_under_config(
        mcp, benchmark, baseline_config, source="baseline"
    )
    evaluated: list[BenchmarkCandidate] = [baseline]

    if params.strategy == "ofat" or params.strategy == "full":
        grid = propose_configs_for(
            strategy=params.strategy,
            slot_count=params.slot_count,
            baseline=baseline_config,
            windows=params.windows,
        )
        for cfg in grid:
            if cfg == baseline_config:
                continue
            log.info("loop1: evaluating %s", cfg)
            cand = await run_benchmark_under_config(mcp, benchmark, cfg, source="sweep")
            evaluated.append(cand)
        best = _pick_best_benchmark(baseline, evaluated)
        return CompilerSweepResult(
            benchmark=benchmark, baseline=baseline, best=best, evaluated=evaluated
        )

    # Staged search (default).
    stage_a_grid = propose_configs_for(
        strategy="stage_a", slot_count=params.slot_count, windows=params.windows
    )
    for cfg in stage_a_grid:
        if cfg == baseline_config:
            continue
        log.info("loop1.stage_a: evaluating %s", cfg)
        cand = await run_benchmark_under_config(mcp, benchmark, cfg, source="stage_a")
        evaluated.append(cand)

    stage_a_best = _pick_best_benchmark(baseline, evaluated)
    if params.do_stage_b and _usable(stage_a_best):
        log.info("loop1.stage_b: sweeping around %s", stage_a_best.config)
        stage_b_grid = propose_stage_b_compiler(stage_a_best.config, windows=params.windows)
        already = {c.config for c in evaluated}
        for cfg in stage_b_grid:
            if cfg in already:
                continue
            log.info("loop1.stage_b: evaluating %s", cfg)
            cand = await run_benchmark_under_config(mcp, benchmark, cfg, source="stage_b")
            evaluated.append(cand)

    best = _pick_best_benchmark(baseline, evaluated)
    return CompilerSweepResult(
        benchmark=benchmark, baseline=baseline, best=best, evaluated=evaluated
    )
