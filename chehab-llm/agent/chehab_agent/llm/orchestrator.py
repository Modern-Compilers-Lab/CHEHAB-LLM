"""Orchestrator: the single entry point that classifies user intent.

Wraps a PydanticAI agent whose system prompt is
``prompts/agent_system.md``. The orchestrator does **not** own MCP
tools - it only decides which specialist should handle the user's
turn and returns a typed dispatch decision. The host harness then
spins up the matching specialist with its own prompt and tool
surface.

Specialists the orchestrator dispatches to:

- ``explainer``          - Q&A over the Chehab pipeline (read-only MCP).
- ``dsl_proposer``       - generate or repair a C++/fheco benchmark.
- ``veclang_proposer``   - a single batch of VecLang rewrites.
- ``config_proposer``    - a shortlist of 7-flag compiler configurations.
- ``veclang_optimizer``  - full expression-optimization loop with a
  chosen ``method`` (``egraph`` / ``rl`` / ``llm`` / ``mixed`` /
  ``auto``).

Output: a strict :class:`OrchestratorDecision`. Three mutually
exclusive branches (``dispatch`` / ``clarify`` / ``refuse``) - see
the field docstrings.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent

from chehab_agent.prompts import load_prompt
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings

SYSTEM_PROMPT = load_prompt("agent_system")

SpecialistName = Literal[
    "explainer",
    "dsl_proposer",
    "veclang_proposer",
    "config_proposer",
    "veclang_optimizer",
]

OptimizerMethod = Literal["egraph", "rl", "llm", "mixed", "auto"]


class OrchestratorDecision(BaseModel):
    """Typed output of the orchestrator.

    Branches are mutually exclusive:

    - ``dispatch``: ``target`` and ``payload`` are non-null; the host
      spins up the named specialist with the payload.
    - ``clarify``:  ``question`` is non-null; the host relays it to
      the user and re-invokes the orchestrator with the answer.
    - ``refuse``:   ``rationale`` explains why; the host surfaces
      the rationale to the user.

    The ``method`` field inside a ``veclang_optimizer`` payload is
    the user's chosen optimizer - ``egraph``, ``rl``, ``llm``,
    ``mixed``, or ``auto`` (default). The host dispatches accordingly:
    ``egraph`` -> one-shot ``chehab.egraph_optimize``; ``rl`` ->
    one-shot ``chehab.rl_optimize``; ``llm`` -> the full Loop-2
    propose/verify/select pipeline; ``mixed`` -> Loop 2 seeded with
    egraph and RL outputs; ``auto`` -> host's default.
    """

    model_config = ConfigDict(extra="forbid")

    decision: Literal["dispatch", "clarify", "refuse"]
    target: SpecialistName | None = None
    payload: dict | None = None
    question: str | None = None
    rationale: str = Field(min_length=1)


def build_orchestrator_agent(
    settings: Settings | None = None, *, model: str | None = None
) -> Agent:
    """Construct the orchestrator agent. Returned agent is not yet started.

    The orchestrator has **no** MCP toolset attached: it classifies
    intent only. Specialists hold the tools.
    """
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    return Agent(
        model=model_string,
        output_type=OrchestratorDecision,
        system_prompt=SYSTEM_PROMPT,
        defer_model_check=True,
    )


async def classify_intent(
    user_message: str,
    *,
    agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
) -> OrchestratorDecision:
    """Run the orchestrator on one user turn and return the typed decision."""
    agent = agent or build_orchestrator_agent(settings=settings, model=model)
    result = await agent.run(user_message)
    output = getattr(result, "output", None) or getattr(result, "data", None)
    if isinstance(output, OrchestratorDecision):
        return output
    if output:
        return OrchestratorDecision.model_validate(output)
    return _fallback_clarify("Orchestrator returned no structured decision.")


def _fallback_clarify(reason: str) -> OrchestratorDecision:
    return OrchestratorDecision(
        decision="clarify",
        target=None,
        payload=None,
        question="Could you restate what you'd like me to do?",
        rationale=reason,
    )
