"""Loop 1 workflow tests using a fake MCP server.

No real benchmark compile / build / run is attempted — the fake server
returns canned payloads so the workflow can be exercised for shape,
best-pick logic, and stage progression.
"""

from __future__ import annotations

import pytest

from chehab_agent.models import CompilerConfig
from chehab_agent.workflows.optimize_config import ConfigSweepParams, optimize_compiler_config

pytestmark = pytest.mark.asyncio


class _FakeBenchmarkServer:
    """Canned-payload MCP server keyed off compiler-config properties."""

    def __init__(self, time_map: dict, noise_map: dict, depth: int = 5) -> None:
        self.time_map = time_map
        self.noise_map = noise_map
        self.depth = depth
        self.calls: list[tuple[str, dict]] = []

    def _config_key(self, compile_args: dict) -> tuple:
        return (
            bool(compile_args["vectorize_code"]),
            int(compile_args["optimization_method"]),
            int(compile_args["window"]),
            bool(compile_args["cse"]),
            bool(compile_args["const_folding"]),
        )

    async def direct_call_tool(self, name: str, args: dict):
        self.calls.append((name, args))
        if name == "chehab.generate_io":
            return {"benchmark": args["benchmark"], "result": {"exit_code": 0}}
        if name == "chehab.compile_benchmark":
            key = self._config_key(args)
            # Use compile_benchmark to inject metrics that ``run_he`` will echo.
            self._last_key = key
            return {
                "benchmark": args["benchmark"],
                "result": {"exit_code": 0, "stderr": "", "stdout": ""},
                "metrics": {"compile_time_ms": 10.0, "multiplicative_depth": self.depth},
            }
        if name == "chehab.build_he":
            return {"benchmark": args["benchmark"], "results": [{"exit_code": 0}, {"exit_code": 0}]}
        if name == "chehab.run_he":
            key = self._last_key
            return {
                "benchmark": args["benchmark"],
                "result": {"exit_code": 0, "stderr": "", "stdout": ""},
                "metrics": {
                    "execution_time_ms": self.time_map.get(key, 100.0),
                    "remaining_noise_budget": self.noise_map.get(key, 30),
                },
            }
        raise AssertionError(f"unexpected tool: {name}")


async def test_loop1_picks_fastest_config_that_preserves_noise_budget():
    # Build a time map where (method=1, vectorize=True) is fastest but regresses noise.
    # Best should be (method=0, vectorize=True) which is only slightly slower but keeps budget.
    time_map = {
        (True, 0, 0, True, True): 90.0,    # method 0, vectorize True -- GOOD
        (False, 0, 0, True, True): 100.0,  # baseline-ish
        (True, 1, 0, True, True): 70.0,    # fastest, but lower budget (regresses)
        (False, 1, 0, True, True): 110.0,
    }
    noise_map = {
        (True, 0, 0, True, True): 30,
        (False, 0, 0, True, True): 30,
        (True, 1, 0, True, True): 10,      # regresses budget
        (False, 1, 0, True, True): 30,
    }
    server = _FakeBenchmarkServer(time_map=time_map, noise_map=noise_map)
    result = await optimize_compiler_config(
        server,  # type: ignore[arg-type]
        benchmark="box_blur",
        params=ConfigSweepParams(slot_count=4, strategy="stage_a", do_stage_b=False),
        baseline_config=CompilerConfig(
            slot_count=4, vectorize_code=False, optimization_method=0
        ),
    )

    assert result.benchmark == "box_blur"
    # Best should keep the baseline's budget (30) AND be faster.
    assert result.best.metrics is not None
    assert result.best.metrics.remaining_noise_budget is not None
    assert result.best.metrics.remaining_noise_budget >= 30
    assert result.best.metrics.execution_time_ms == 90.0


async def test_loop1_runs_stage_b_after_stage_a_winner():
    # Stage A: (vectorize=True, method=0) wins.
    # Stage B should then sweep around it.
    stage_a_key = (True, 0, 0, True, True)
    time_map = {stage_a_key: 100.0}
    # Reward a specific stage-B combo (window=4, cse=False).
    stage_b_winner = (True, 0, 4, False, True)
    time_map[stage_b_winner] = 60.0
    noise_map = {k: 30 for k in list(time_map.keys())}
    server = _FakeBenchmarkServer(time_map=time_map, noise_map=noise_map)
    result = await optimize_compiler_config(
        server,  # type: ignore[arg-type]
        benchmark="box_blur",
        params=ConfigSweepParams(slot_count=4, strategy="stage_a", do_stage_b=True),
    )

    # The best config should come from Stage B (window=4, cse=False).
    assert result.best.config.window == 4
    assert result.best.config.cse is False
    assert result.best.metrics.execution_time_ms == 60.0  # type: ignore[union-attr]
    assert any(c.source == "stage_b" for c in result.evaluated)


async def test_loop1_falls_back_to_baseline_when_all_sweeps_error():
    class _ErroringServer:
        async def direct_call_tool(self, name: str, args: dict):
            if name == "chehab.generate_io":
                return {"result": {"exit_code": 0}}
            if name == "chehab.compile_benchmark":
                # Baseline succeeds, all others fail.
                if not args.get("vectorize_code"):
                    return {
                        "result": {"exit_code": 0},
                        "metrics": {"compile_time_ms": 5.0, "multiplicative_depth": 3},
                    }
                return {"result": {"exit_code": 1, "stderr": "boom", "stdout": ""}}
            if name == "chehab.build_he":
                return {"results": [{"exit_code": 0}, {"exit_code": 0}]}
            if name == "chehab.run_he":
                return {
                    "result": {"exit_code": 0},
                    "metrics": {"execution_time_ms": 77.0, "remaining_noise_budget": 25},
                }
            raise AssertionError(f"unexpected: {name}")

    result = await optimize_compiler_config(
        _ErroringServer(),  # type: ignore[arg-type]
        benchmark="box_blur",
        params=ConfigSweepParams(slot_count=4, strategy="stage_a", do_stage_b=False),
        baseline_config=CompilerConfig(slot_count=4, vectorize_code=False),
    )

    # Only the baseline succeeded; it must be returned as best.
    assert result.best.source == "baseline"
    assert result.best.metrics is not None
    assert result.best.metrics.execution_time_ms == 77.0
