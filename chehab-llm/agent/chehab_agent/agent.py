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
from chehab_agent.prompts import load_prompt
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings

SYSTEM_PROMPT = load_prompt("agent_system")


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
