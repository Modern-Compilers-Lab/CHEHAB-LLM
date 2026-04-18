"""Explainer agent: user onboarding and Q&A over the Chehab pipeline.

Answers conceptual questions (what is VecLang, what benchmarks exist,
what does flag X do, how do I run Y). Read-only MCP access via the
attached Chehab MCP toolset - the agent may call
``chehab.project_details``, ``chehab.list_benchmarks``,
``chehab.get_benchmark_source``, ``chehab.list_optimization_options``,
``chehab.collect_diagnostics``, ``chehab.symbol_lookup``, and
``chehab.veclang_parse_check``. It must not call the execute / write
tools; the system prompt spells this out and we additionally do not
advertise those tools here by convention.

Output is free-form markdown, capped by the system prompt to a short
answer + optional "Next steps" redirect to another specialist.
"""

from __future__ import annotations

from pydantic_ai import Agent

from chehab_agent.mcp_client import build_chehab_mcp_server
from chehab_agent.prompts import load_prompt
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings

SYSTEM_PROMPT = load_prompt("explainer_system")


def build_explainer_agent(
    settings: Settings | None = None, *, model: str | None = None
) -> Agent:
    """Construct the explainer with the MCP toolset attached."""
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    mcp_server = build_chehab_mcp_server(settings)
    return Agent(
        model=model_string,
        system_prompt=SYSTEM_PROMPT,
        toolsets=[mcp_server],
        defer_model_check=True,
    )


async def answer(
    question: str,
    *,
    agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
) -> str:
    """Run one explainer turn and return the markdown answer."""
    agent = agent or build_explainer_agent(settings=settings, model=model)
    async with agent:
        result = await agent.run(question)
    output = getattr(result, "output", None) or getattr(result, "data", None)
    return str(output) if output is not None else ""
