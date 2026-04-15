"""Verification pipeline for Loop 2.

Combines:
  1. Local ``parse_veclang`` — cheap AST check.
  2. ``chehab.veclang_parse_check`` (MCP) — authoritative grammar/arity.
  3. Random testing against the baseline.
  4. SMT equivalence (Z3, optional).

Returns a ``VerifiedCandidate`` with all sub-results recorded so the LLM
selector can see verification depth when choosing.
"""

from __future__ import annotations

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.models import ObjectiveMetrics, VerifiedCandidate
from chehab_agent.tools.veclang_tools import verify_veclang
from chehab_agent.veclang.objective import compute_objective_metrics
from chehab_agent.veclang.random_testing import random_equivalence
from chehab_agent.veclang.smt import smt_equivalence


async def verify_candidate(
    mcp: MCPServerStdio,
    baseline_expression: str,
    candidate_expression: str,
    *,
    source: str = "llm",
    slot_count: int = 4,
    random_trials: int = 32,
    value_range: tuple[int, int] = (-8, 8),
    random_seed: int = 0xC4E4A6,
    use_smt: bool = True,
    smt_timeout_ms: int = 5000,
) -> VerifiedCandidate:
    """Return a ``VerifiedCandidate`` regardless of pass/fail.

    If any stage rejects the candidate, downstream stages are skipped but
    already-computed evidence is still recorded on the returned object.
    """
    # 1. Parse + arity via the MCP parse_check (single round-trip, no Rust).
    parse_result = await verify_veclang(mcp, candidate_expression)
    parse_ok = parse_result.ok
    notes_parts: list[str] = []
    if not parse_ok:
        notes_parts.append(f"parse: {parse_result.error}")
        return VerifiedCandidate(
            expression=candidate_expression,
            source=source,
            parse_ok=False,
            random_testing_ok=False,
            smt_ok=None,
            verification_notes="; ".join(notes_parts),
            objective=None,
        )

    # 2. Static objective metrics (cheap; always compute when parse passes).
    try:
        objective = compute_objective_metrics(candidate_expression)
    except Exception as exc:  # noqa: BLE001
        return VerifiedCandidate(
            expression=candidate_expression,
            source=source,
            parse_ok=True,
            random_testing_ok=False,
            smt_ok=None,
            verification_notes=f"objective: {exc}",
        )

    # 3. Random testing.
    rt = random_equivalence(
        baseline_expression,
        candidate_expression,
        num_trials=random_trials,
        slot_count=slot_count,
        value_range=value_range,
        seed=random_seed,
    )
    random_ok = rt.equivalent
    if not random_ok:
        if rt.error:
            notes_parts.append(f"random: {rt.error}")
        elif rt.first_disagreement:
            notes_parts.append(f"random: disagreement on trial {rt.trials_run}")
        else:
            notes_parts.append("random: inequivalent")
        return VerifiedCandidate(
            expression=candidate_expression,
            source=source,
            parse_ok=True,
            random_testing_ok=False,
            smt_ok=None,
            verification_notes="; ".join(notes_parts),
            objective=objective,
        )
    notes_parts.append(f"random: {rt.trials_run} trials")

    # 4. SMT (optional).
    smt_ok: bool | None = None
    if use_smt:
        smt = smt_equivalence(
            baseline_expression,
            candidate_expression,
            slot_count=slot_count,
            timeout_ms=smt_timeout_ms,
        )
        if smt.status == "equivalent":
            smt_ok = True
            notes_parts.append("smt: proved equivalent")
        elif smt.status == "not_equivalent":
            smt_ok = False
            notes_parts.append("smt: counterexample found")
            return VerifiedCandidate(
                expression=candidate_expression,
                source=source,
                parse_ok=True,
                random_testing_ok=True,
                smt_ok=False,
                verification_notes="; ".join(notes_parts),
                objective=objective,
            )
        elif smt.status == "unknown":
            smt_ok = None
            notes_parts.append(f"smt: unknown ({smt.error or 'timeout'})")
        elif smt.status == "unavailable":
            smt_ok = None
            notes_parts.append("smt: z3 unavailable")
        else:
            smt_ok = None
            notes_parts.append(f"smt: {smt.error}")

    return VerifiedCandidate(
        expression=candidate_expression,
        source=source,
        parse_ok=True,
        random_testing_ok=True,
        smt_ok=smt_ok,
        verification_notes="; ".join(notes_parts),
        objective=objective,
    )
