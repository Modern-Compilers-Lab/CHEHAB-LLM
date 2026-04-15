"""Smoke test: spawn the Chehab MCP stdio server and list its tools.

Skipped if the ``chehab-mcp-server`` entry point is not on ``PATH``. The test
does not call any LLM — it just verifies that the PydanticAI ``MCPServerStdio``
can handshake with our server and that the project_details tool returns a
schema we expect.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from chehab_agent.mcp_client import build_chehab_mcp_server
from chehab_agent.settings import Settings

pytestmark = pytest.mark.asyncio


def _resolve_server_cmd(cmd: str) -> str | None:
    """Find the server binary on PATH or in the active venv's bin directory."""
    found = shutil.which(cmd)
    if found:
        return found
    venv_bin = Path(sys.executable).parent / cmd
    return str(venv_bin) if venv_bin.is_file() else None


@pytest.fixture(scope="module")
def settings() -> Settings:
    base = Settings()
    resolved = _resolve_server_cmd(base.mcp_server_cmd)
    if resolved is None:
        pytest.skip(
            f"chehab-mcp-server entry point {base.mcp_server_cmd!r} not found on PATH or in venv bin dir"
        )
    # Return a settings object pointing directly at the resolved binary so the
    # stdio spawn does not depend on the caller's PATH.
    return Settings(
        workspace_root=base.workspace_root,
        build_dir=base.build_dir,
        egraphs_dir=base.egraphs_dir,
        model=base.model,
        mcp_server_cmd=resolved,
        mcp_server_extra_args=base.mcp_server_extra_args,
        default_timeout_seconds=base.default_timeout_seconds,
        max_iterations=base.max_iterations,
        execution_runs=base.execution_runs,
    )


async def test_mcp_server_handshake_and_project_details(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)
    async with server:
        tools = await server.list_tools()
        tool_names = {t.name for t in tools}
        assert any("project_details" in n for n in tool_names), f"got tools: {sorted(tool_names)}"
        assert any("egraph_optimize" in n for n in tool_names)
        assert any("run_veclang_expression" in n for n in tool_names)

        # Invoke project_details via the MCP client session directly.
        result = await server.direct_call_tool("chehab.project_details", {})
        # result is the parsed content payload from the MCP server.
        assert isinstance(result, (dict, list)), f"unexpected result type: {type(result)}"
        if isinstance(result, dict):
            assert "benchmarks" in result or "workspace_root" in result
