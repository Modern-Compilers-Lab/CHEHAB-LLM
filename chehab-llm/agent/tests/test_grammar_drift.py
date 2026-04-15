"""Drift guard: the agent's local VecLang grammar must agree with MCP's.

Runs 5 known-good and 5 known-bad expressions through both:
  - the local parser in ``chehab_agent.veclang.parser``, and
  - the authoritative server-side ``chehab.veclang_parse_check``.

If they disagree on any expression, either the agent grammar table or the
MCP grammar table has drifted and one of them must be updated.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from chehab_agent.mcp_client import build_chehab_mcp_server
from chehab_agent.settings import Settings
from chehab_agent.veclang.parser import ParseError, parse_veclang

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


_GOOD = [
    "(+ a b)",
    "(VecAdd (Vec a b) (Vec c d))",
    "(VecMul (Vec a b) (VecNeg (Vec c d)))",
    "(<< a 1)",
    "(+ -1 2)",
]

_BAD = [
    "(+ a)",
    "(Vec)",
    "(Foo a b)",
    "(+ a b))",
    "(+ a b",
]


async def test_good_expressions_accepted_by_both(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)
    async with server:
        for expr in _GOOD:
            # Local.
            try:
                parse_veclang(expr)
                local_ok = True
            except ParseError:
                local_ok = False
            # MCP.
            payload = await server.direct_call_tool("chehab.veclang_parse_check", {"expression": expr})
            mcp_ok = bool(isinstance(payload, dict) and payload.get("ok"))
            assert local_ok and mcp_ok, f"drift on {expr!r}: local={local_ok} mcp={mcp_ok}"


async def test_bad_expressions_rejected_by_both(settings: Settings) -> None:
    server = build_chehab_mcp_server(settings)
    async with server:
        for expr in _BAD:
            try:
                parse_veclang(expr)
                local_ok = True
            except ParseError:
                local_ok = False
            payload = await server.direct_call_tool("chehab.veclang_parse_check", {"expression": expr})
            mcp_ok = bool(isinstance(payload, dict) and payload.get("ok"))
            assert not local_ok and not mcp_ok, f"drift on {expr!r}: local={local_ok} mcp={mcp_ok}"
