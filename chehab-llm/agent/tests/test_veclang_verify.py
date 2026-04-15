"""Integration tests: verify_veclang against a live MCP server.

Skipped when ``chehab-mcp-server`` is not available on PATH or in the venv
bin directory.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from chehab_agent.mcp_client import build_chehab_mcp_server
from chehab_agent.settings import Settings
from chehab_agent.tools.veclang_tools import verify_veclang, verify_veclang_with_retry

pytestmark = pytest.mark.asyncio


def _resolve_server_cmd(cmd: str) -> str | None:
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
        pytest.skip(f"chehab-mcp-server {base.mcp_server_cmd!r} not found")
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


async def test_local_precheck_rejects_bad_arity_without_hitting_mcp(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)
    # No ``async with`` — we expect the local precheck to short-circuit.
    result = await verify_veclang(server, "(+ a)")
    assert result.ok is False
    assert result.stage == "local"
    assert "Arity" in (result.error or "")


async def test_local_precheck_rejects_unknown_head(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)
    result = await verify_veclang(server, "(Bogus a b)")
    assert result.ok is False
    assert result.stage == "local"


async def test_valid_expression_passes_mcp_authoritative_check(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)
    async with server:
        result = await verify_veclang(server, "(+ a b)")
        assert result.ok, f"expected mcp-verified ok, got: {result}"
        assert result.stage == "mcp"


async def test_retry_loop_repairs_once(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)

    async def repairer(_expr: str, _err: str) -> str:
        return "(+ a b)"

    async with server:
        final, result = await verify_veclang_with_retry(
            server,
            "(+ a)",  # local precheck fails
            repair=repairer,
            max_attempts=2,
        )
        assert result.ok
        assert final == "(+ a b)"
