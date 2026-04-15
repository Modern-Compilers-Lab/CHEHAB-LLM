"""Verification pipeline tests that do NOT require a live MCP server.

We stub ``verify_veclang`` by driving ``verify_candidate`` with a fake server
whose ``direct_call_tool`` returns a pre-canned ``veclang_parse_check`` payload.
"""

from __future__ import annotations

import pytest

from chehab_agent.tools.verify_tools import verify_candidate

pytestmark = pytest.mark.asyncio


class _FakeMCP:
    def __init__(self, ok: bool = True, error: str | None = None) -> None:
        self.ok = ok
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    async def direct_call_tool(self, name: str, args: dict):
        self.calls.append((name, args))
        if name == "chehab.veclang_parse_check":
            return {"ok": self.ok, "error": self.error, "head": "+", "top_arity": 2}
        raise AssertionError(f"unexpected MCP tool: {name}")


async def test_verify_passes_for_commutative_rewrite():
    mcp = _FakeMCP(ok=True)
    v = await verify_candidate(
        mcp, baseline_expression="(+ a b)", candidate_expression="(+ b a)"
    )
    assert v.parse_ok
    assert v.random_testing_ok
    # SMT should prove equivalence (z3 is installed in the agent venv).
    assert v.smt_ok is True


async def test_verify_rejects_inequivalent_via_random_testing():
    mcp = _FakeMCP(ok=True)
    v = await verify_candidate(
        mcp, baseline_expression="(+ a b)", candidate_expression="(* a b)"
    )
    assert v.parse_ok
    assert not v.random_testing_ok
    # SMT not attempted once random testing already falsified equivalence.
    assert v.smt_ok is None


async def test_verify_fails_fast_on_parse_reject():
    mcp = _FakeMCP(ok=False, error="Unknown VecLang head: 'Bogus'")
    v = await verify_candidate(
        mcp, baseline_expression="(+ a b)", candidate_expression="(Bogus a b)"
    )
    assert not v.parse_ok
    assert "Unknown" in (v.verification_notes or "")
    assert v.objective is None  # not computed when parse fails


async def test_verify_records_objective_on_parse_success():
    mcp = _FakeMCP(ok=True)
    v = await verify_candidate(
        mcp, baseline_expression="(* (+ a b) c)", candidate_expression="(+ (* a c) (* b c))"
    )
    assert v.parse_ok
    assert v.random_testing_ok
    assert v.smt_ok is True
    assert v.objective is not None
    assert v.objective.num_muls == 2


async def test_verify_skips_smt_when_disabled():
    mcp = _FakeMCP(ok=True)
    v = await verify_candidate(
        mcp,
        baseline_expression="(+ a b)",
        candidate_expression="(+ b a)",
        use_smt=False,
    )
    assert v.parse_ok
    assert v.random_testing_ok
    assert v.smt_ok is None
