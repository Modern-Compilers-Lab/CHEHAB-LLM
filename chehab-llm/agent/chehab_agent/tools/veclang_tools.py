"""VecLang syntax verification backed by the Chehab MCP server.

The flow is:
  1. Local AST pre-check (``chehab_agent.veclang.parser``) — fast, cheap, often
     catches typos before paying for an MCP round-trip.
  2. Authoritative MCP check via ``chehab.veclang_parse_check`` (pure-Python
     server-side parser) — a single JSON-RPC round-trip, no Rust compilation.
  3. Deep check (opt-in) via ``chehab.egraph_optimize`` — catches semantic
     issues the parser does not (e.g. unbound symbols in context). Slow, so
     gated behind ``deep_check=True``.

The module exposes PydanticAI-friendly plain async functions. They take an
``MCPServerStdio`` instance (built by ``chehab_agent.mcp_client``) so the same
connection can be reused across calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.veclang import ParseError, parse_veclang

_MCP_TOOL_PARSE_CHECK = "chehab.veclang_parse_check"
_MCP_TOOL_EGRAPH = "chehab.egraph_optimize"


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    stage: str  # "local" | "mcp"
    error: str | None = None
    raw: Any | None = None


def _extract_command_output(payload: Any) -> tuple[int, str, str]:
    """Pull (exit_code, stdout, stderr) out of an egraph_optimize response."""
    if isinstance(payload, dict):
        result = payload.get("result", {})
        if isinstance(result, dict):
            return (
                int(result.get("exit_code", -1)),
                str(result.get("stdout", "")),
                str(result.get("stderr", "")),
            )
    return -1, "", ""


async def _mcp_parse_check(mcp: MCPServerStdio, expression: str) -> VerifyResult:
    payload = await mcp.direct_call_tool(_MCP_TOOL_PARSE_CHECK, {"expression": expression})
    if isinstance(payload, dict) and payload.get("ok"):
        return VerifyResult(ok=True, stage="mcp", raw=payload)
    error = None
    if isinstance(payload, dict):
        error = payload.get("error")
    return VerifyResult(
        ok=False,
        stage="mcp",
        error=str(error) if error else "veclang_parse_check rejected expression",
        raw=payload,
    )


async def _egraph_deep_check(mcp: MCPServerStdio, expression: str) -> VerifyResult:
    payload = await mcp.direct_call_tool(
        _MCP_TOOL_EGRAPH,
        {"expression": expression, "vector_width": 1, "initial_ruleset": 0},
    )
    exit_code, _stdout, stderr = _extract_command_output(payload)
    if exit_code == 0:
        return VerifyResult(ok=True, stage="mcp", raw=payload)
    return VerifyResult(
        ok=False,
        stage="mcp",
        error=stderr.strip() or f"egraph_optimize exit={exit_code}",
        raw=payload,
    )


async def verify_veclang(
    mcp: MCPServerStdio,
    expression: str,
    *,
    skip_local_check: bool = False,
    deep_check: bool = False,
) -> VerifyResult:
    """Verify a VecLang expression using the cheapest sufficient check.

    By default the call stack is:
      local precheck -> chehab.veclang_parse_check (single JSON-RPC, no Rust).

    Set ``deep_check=True`` to also run ``chehab.egraph_optimize`` as a
    semantic sanity check (slow — spins up the Rust binary).
    """
    if not skip_local_check:
        try:
            parse_veclang(expression)
        except ParseError as exc:
            return VerifyResult(ok=False, stage="local", error=str(exc))

    parse_result = await _mcp_parse_check(mcp, expression)
    if not parse_result.ok or not deep_check:
        return parse_result
    return await _egraph_deep_check(mcp, expression)


async def verify_veclang_with_retry(
    mcp: MCPServerStdio,
    expression: str,
    *,
    repair: "Repairer | None" = None,
    max_attempts: int = 3,
) -> tuple[str, VerifyResult]:
    """Run ``verify_veclang`` and, on failure, let a ``Repairer`` rewrite.

    Returns ``(final_expression, final_result)``. When ``repair`` is ``None``
    the function collapses to a single-shot ``verify_veclang`` call.
    """
    attempt = 0
    current = expression
    result = await verify_veclang(mcp, current)
    while not result.ok and repair is not None and attempt < max_attempts - 1:
        attempt += 1
        current = await repair(current, result.error or "")
        result = await verify_veclang(mcp, current)
    return current, result


# ``Repairer`` is any async callable mapping (expression, error_message) -> new_expression.
# PydanticAI agents can bind a closure over a sub-agent to fulfil this contract.
from typing import Awaitable, Callable  # noqa: E402 — placed here to keep the public surface at the top.

Repairer = Callable[[str, str], Awaitable[str]]
