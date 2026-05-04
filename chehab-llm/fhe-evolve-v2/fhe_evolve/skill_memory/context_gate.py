"""Context-gating Pydantic AI agent.

Before the full memory block is assembled and injected into the
mutation prompt, this lightweight agent decides whether the current
iteration actually benefits from any extra context. The gate's job is
to keep prompts tight when the parent program is well-understood and
to fan out skills aggressively when the search is stuck.

Implementation choice
=====================
A single :class:`pydantic_ai.Agent` with
``output_type=ContextGateDecision`` is sufficient — the decision is
binary plus an optional restriction list. We do NOT use a
:class:`pydantic_graph.Graph` here. The spec explicitly says graphs
are warranted only when the gating logic needs multi-step stateful
reasoning; one structured-output call meets the requirement.

Failure mode
============
Every exception, timeout, or import failure must fall back to
"include the full context" — never to "skip context". The mutation
LLM is more likely to do something useful with too much context than
with none.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.models import ContextGateDecision, SkillType

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """\
You are a context-gating agent for an evolutionary FHE-VecLang
optimiser. The optimiser mutates a parent expression every iteration
and feeds the mutation LLM a prompt. You decide whether to enrich
that prompt with skill files from a memory store.

Skill types available:
- benchmark: Describes the optimisation target (one per benchmark).
- pattern: Optimisation patterns the curator has learned from past
  successful mutations.
- failure_mode: Known dead-ends to avoid.
- custom: Engineer-authored guidance — load when present, never
  filter out.

Decision heuristic:
- Early iterations (iteration < 50) and high stagnation_count favour
  loading the FULL context (benchmark + patterns + failure modes).
- Once the search is making steady progress on a familiar parent,
  patterns alone usually suffice.
- If the metadata listing is empty (no skills exist yet) you may
  still set needs_context=true for `custom` skills — the loader will
  return an empty block when the lists are empty.

Reply with the structured ContextGateDecision schema:
- needs_context: true to load skills, false to skip entirely.
- reason: one short sentence (≤25 words) for logs.
- requested_types: subset of [benchmark, pattern, failure_mode,
  custom]. Empty list = load every type.
"""


class _AgentHolder:
    """Module-level singleton for the gating agent.

    Built lazily on first use so import of the skill_memory package
    never imports pydantic_ai (which costs a second of startup time
    on cold caches and pulls in heavyweight dependencies).
    """

    def __init__(self) -> None:
        self._agent: Optional[object] = None
        self._cfg_signature: Optional[tuple] = None

    def get(self, cfg: SkillMemoryConfig):  # type: ignore[no-untyped-def]
        """Return the cached Agent or build a new one for ``cfg``."""
        # Gate-specific model override; falls back to ``cfg.model`` when
        # unset. The gate is high-volume and narrow (yes/no with brief
        # justification) — a Haiku-tier model fits the shape and keeps
        # the per-iteration spend low.
        model_id = cfg.gate_model or cfg.model
        # Re-build only when the config changes (model swap, key swap).
        signature = (model_id, cfg.api_base, cfg.api_key)
        if self._agent is not None and self._cfg_signature == signature:
            return self._agent

        from pydantic_ai import Agent
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        provider = OpenAIProvider(
            base_url=cfg.api_base,
            api_key=cfg.api_key,
        )
        model = OpenAIChatModel(model_id, provider=provider)
        self._agent = Agent(
            model,
            output_type=ContextGateDecision,
            system_prompt=_SYSTEM_PROMPT,
        )
        self._cfg_signature = signature
        return self._agent


_agent_holder = _AgentHolder()


def _full_context_decision(reason: str) -> ContextGateDecision:
    """Build the safe fallback decision (load every type)."""
    return ContextGateDecision(
        needs_context=True,
        reason=reason,
        requested_types=[],
    )


async def decide_context_async(
    cfg: SkillMemoryConfig,
    *,
    benchmark_name: str,
    parent_code: str,
    iteration: int,
    stagnation_count: int,
    metadata_listing: str,
) -> ContextGateDecision:
    """Single async entry point; never raises.

    Args:
        cfg: Subsystem config.
        benchmark_name: Stem of the initial program path.
        parent_code: Parent VecLang expression (will be truncated to
            2000 chars in the user prompt).
        iteration: Current outer-loop iteration index.
        stagnation_count: ``iterations_since_improvement`` for the
            current parent's island.
        metadata_listing: Output of
            :meth:`SkillLoader.metadata_listing` — one line per skill,
            metadata only.

    Returns:
        :class:`ContextGateDecision`. On any exception or timeout
        returns a fallback decision that requests the full context.
    """
    if not cfg.context_gate_enabled:
        # Gate disabled by config — load full context unconditionally.
        # This is the documented escape hatch for runs where the user
        # wants every iteration to see the entire memory store
        # (e.g. small skill stores where the gate cost outweighs the
        # benefit of trimming). Treated as fail-open at the gate level.
        return _full_context_decision("context_gate_disabled")

    user_prompt = (
        f"Benchmark: {benchmark_name}\n"
        f"Iteration: {iteration}\n"
        f"Stagnation count: {stagnation_count}\n"
        f"Parent code (truncated):\n```\n{parent_code[:2000]}\n```\n\n"
        f"Available skills (metadata only):\n{metadata_listing or '(none yet)'}\n"
    )

    try:
        agent = _agent_holder.get(cfg)
        run = agent.run(user_prompt)  # type: ignore[attr-defined]
        result = await asyncio.wait_for(run, timeout=cfg.timeout)
        decision: ContextGateDecision = getattr(result, "output", None) or _full_context_decision(  # type: ignore[assignment]
            "missing_output_falling_back_to_full",
        )
        logger.info(
            "context_gate: needs_context=%s reason=%r types=%s",
            decision.needs_context, decision.reason,
            [t.value for t in decision.requested_types],
        )
        return decision
    except asyncio.TimeoutError:
        logger.warning("context_gate: timeout after %.1fs; fail-open", cfg.timeout)
        return _full_context_decision("timeout")
    except Exception as exc:  # noqa: BLE001 — fail-open on every error
        logger.warning("context_gate: error %r; fail-open", exc)
        return _full_context_decision("exception")


def filter_types(
    decision: ContextGateDecision,
) -> List[SkillType]:
    """Resolve ``decision.requested_types`` into the actual list to load.

    An empty list in ``decision.requested_types`` means "load every
    type"; a non-empty list is treated literally.
    """
    if decision.requested_types:
        return list(decision.requested_types)
    return list(SkillType)
