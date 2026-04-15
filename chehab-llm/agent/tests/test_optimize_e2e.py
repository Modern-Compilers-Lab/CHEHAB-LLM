"""End-to-end optimization test against a live MCP server.

Uses a **tiny** VecLang expression so the integration test finishes in
reasonable wall-clock time. The goal is pipeline coverage, not a benchmark
regression study — full-size benchmarks (roberts_cross_16, etc.) should be
exercised through the CLI against longer timeouts.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from chehab_agent.mcp_client import build_chehab_mcp_server
from chehab_agent.settings import Settings
from chehab_agent.workflows.optimize_expression import OptimizeParams, optimize_expression

pytestmark = pytest.mark.asyncio


def _resolve_server_cmd(cmd: str) -> str | None:
    found = shutil.which(cmd)
    if found:
        return found
    venv_bin = Path(sys.executable).parent / cmd
    return str(venv_bin) if venv_bin.is_file() else None


@pytest.fixture(scope="module")
def settings() -> Settings:
    if os.environ.get("CHEHAB_AGENT_SKIP_E2E") == "1":
        pytest.skip("CHEHAB_AGENT_SKIP_E2E=1")
    base = Settings()
    resolved = _resolve_server_cmd(base.mcp_server_cmd)
    if resolved is None:
        pytest.skip(f"chehab-mcp-server {base.mcp_server_cmd!r} not found")
    return Settings(
        workspace_root=base.workspace_root,
        build_dir=base.build_dir,
        egraphs_dir=base.egraphs_dir,
        model=base.model,
        mcp_server_cmd=resolved,
        mcp_server_extra_args=base.mcp_server_extra_args,
        default_timeout_seconds=600.0,
        max_iterations=base.max_iterations,
        execution_runs=2,
    )


async def test_optimize_small_expression_produces_baseline_and_front(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)
    expression = "(+ a b)"
    params = OptimizeParams(
        input_slot_count=1,
        default_input_value=1,
        execution_runs=2,
        vector_width=4,
        initial_ruleset=2,
    )
    async with server:
        result = await optimize_expression(server, expression, params=params)

    # The baseline must be measured (even if it failed, the structured result
    # should be present so the caller can inspect the error).
    assert result.baseline.expression == expression
    assert result.baseline.source == "baseline"
    # We always get at least the baseline back in evaluated.
    assert result.evaluated, "expected at least one evaluated candidate"
    # ``best`` should always be one of the evaluated candidates or the baseline.
    assert result.best.expression in {c.expression for c in result.evaluated}
