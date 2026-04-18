"""Top-level entry point: the Chehab orchestrator.

This is the single user-facing agent. It reads the user's turn and
returns a typed :class:`OrchestratorDecision` naming which specialist
should handle it next (or asking for clarification, or refusing).

The orchestrator itself has no MCP tools - routing is purely
classification. Specialists (``explainer``, ``dsl_proposer``,
``veclang_proposer``, ``config_proposer``, ``veclang_optimizer``) are
constructed by the host harness on dispatch, each with its own
system prompt and toolset.

The orchestrator is provider-agnostic: pass any model string accepted
by :func:`chehab_agent.providers.resolve_model` (default:
``anthropic:claude-opus-4-6``).
"""

from __future__ import annotations

from pydantic_ai import Agent

from chehab_agent.llm.orchestrator import build_orchestrator_agent


def build_agent(
    settings=None,
    *,
    model: str | None = None,
) -> Agent:
    """Return the top-level Chehab agent (the orchestrator).

    Kept as a thin alias over :func:`build_orchestrator_agent` so
    existing callers that import ``build_agent`` continue to work.
    """
    return build_orchestrator_agent(settings=settings, model=model)
