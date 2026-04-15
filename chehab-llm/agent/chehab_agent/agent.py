"""Top-level Chehab optimization agent (PydanticAI).

The agent is provider-agnostic — pass any model string accepted by
``providers.resolve_model`` (default: ``anthropic:claude-opus-4-6``). The
MCP stdio server is attached as a toolset so every Chehab tool
(``chehab.egraph_optimize``, ``chehab.run_veclang_expression_repeated`` …) is
available to the LLM alongside the local tools registered in
``chehab_agent.tools``.

The ``Agent`` object is intentionally stateless; conversation state lives on
the caller (``run``/``run_sync`` return the full ``AgentRunResult``).
"""

from __future__ import annotations

from pydantic_ai import Agent

from chehab_agent.mcp_client import build_chehab_mcp_server
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings

SYSTEM_PROMPT = """You are the Chehab optimization agent. You optimize FHE (fully
homomorphic encryption) computations by combining VecLang S-expression rewrites,
egraph/RL vectorizers, and HE-runtime measurements.

Authoritative pipeline: every compile, vectorize, and HE-execute step MUST go
through the attached `chehab.*` MCP tools. Never fabricate metrics — always
call `chehab.run_veclang_expression_repeated` (or `chehab.run_veclang_expression`
when one run suffices) to obtain `execution_time_ms` and `remaining_noise_budget`.

Workflow (adapt as needed):
 1. Initialize: `chehab.project_details`, `chehab.collect_diagnostics`,
    configure/build only if the diagnostics require it.
 2. Normalize/verify: for any generated expression, first check locally, then
    call `chehab.egraph_optimize(expression=..., vector_width=1, initial_ruleset=0)`
    as the authoritative syntax gate. On failure, read the Rust parser error from
    `stderr` and self-repair within a small retry budget.
 3. Generate candidates: use `chehab.egraph_optimize`, `chehab.rl_optimize`,
    and your own rewrites. Deduplicate before evaluating.
 4. Config search: staged — Stage A over `{optimization_method: 0|1} × {vectorize_code}`;
    Stage B for top-k adds `cse`, `const_folding`, `call_quantifier`, `window`,
    `initial_ruleset`, `vector_width`.
 5. Evaluate candidates with IDENTICAL `vector_width`, `input_slot_count`,
    `input_values`, and `execution_runs`. Compare on (execution_time_ms,
    remaining_noise_budget); keep the Pareto-non-dominated set.
 6. Stop when the iteration/time budget is exhausted or no new candidate
    strictly dominates the current best.

Return structured results; do not summarize metrics as prose when a typed
field exists. Prefer short, targeted tool calls over long LLM reasoning when
the next decision is purely data-driven.
""".strip()


def build_agent(
    settings: Settings | None = None,
    *,
    model: str | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> Agent:
    """Construct the Chehab agent with MCP tools attached.

    The returned ``Agent`` is not started yet; use
    ``async with agent.run_mcp_servers(): ...`` or ``agent.run_sync(...)`` per
    PydanticAI conventions.
    """
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    mcp_server = build_chehab_mcp_server(settings)
    return Agent(
        model=model_string,
        system_prompt=system_prompt,
        toolsets=[mcp_server],
    )
