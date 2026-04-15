"""DSL (Chehab/fheco C++) verification tools.

Authoritative check is ``chehab.compile_benchmark`` on a named benchmark. We
do not compile ad-hoc source strings — the Chehab pipeline expects a benchmark
directory under ``benchmarks/<name>/`` with CMakeLists.txt and helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.dsl.parser import precheck_dsl

_MCP_TOOL_COMPILE = "chehab.compile_benchmark"


@dataclass(frozen=True)
class DSLVerifyResult:
    ok: bool
    stage: str  # "local" | "mcp"
    error: str | None = None
    raw: Any | None = None


def _extract_exit(payload: Any) -> tuple[int, str]:
    if isinstance(payload, dict):
        result = payload.get("result", {})
        if isinstance(result, dict):
            return int(result.get("exit_code", -1)), str(result.get("stderr", ""))
    return -1, ""


def verify_dsl_source(source: str) -> DSLVerifyResult:
    """Local-only precheck for a DSL source snippet."""
    pre = precheck_dsl(source)
    if pre.ok:
        return DSLVerifyResult(ok=True, stage="local")
    return DSLVerifyResult(ok=False, stage="local", error=pre.error)


async def verify_benchmark_builds(
    mcp: MCPServerStdio,
    benchmark: str,
    *,
    slot_count: int = 4,
    optimization_method: int = 0,
    vectorize_code: bool = True,
) -> DSLVerifyResult:
    """Authoritative: run the real compile for an existing benchmark."""
    payload = await mcp.direct_call_tool(
        _MCP_TOOL_COMPILE,
        {
            "benchmark": benchmark,
            "slot_count": slot_count,
            "optimization_method": optimization_method,
            "vectorize_code": vectorize_code,
        },
    )
    exit_code, stderr = _extract_exit(payload)
    if exit_code == 0:
        return DSLVerifyResult(ok=True, stage="mcp", raw=payload)
    return DSLVerifyResult(
        ok=False,
        stage="mcp",
        error=stderr.strip() or f"compile_benchmark exit={exit_code}",
        raw=payload,
    )
