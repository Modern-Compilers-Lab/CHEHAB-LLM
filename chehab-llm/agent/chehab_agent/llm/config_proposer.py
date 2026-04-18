"""Config proposer agent: recommend a short list of compiler configurations.

The agent does not run the compiler; it nominates configurations for
the caller to evaluate via ``chehab.compile_benchmark`` +
``chehab.build_he`` + ``chehab.run_he`` or to feed into the
deterministic sweep in :mod:`chehab_agent.workflows.optimize_config`.

Output is a strict :class:`ConfigProposal` with one or more
``ShortlistEntry`` items and an optional deterministic-sweep fallback.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent

from chehab_agent.prompts import load_prompt
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings


class ConfigPoint(BaseModel):
    """One point in the 7-flag compiler configuration space."""

    model_config = ConfigDict(extra="forbid")

    optimization_method: Literal[0, 1]
    vectorize_code: Literal[0, 1]
    slot_count: int = Field(ge=1, le=131072)
    window: int = Field(ge=0, le=64)
    call_quantifier: Literal[0, 1]
    cse: Literal[0, 1]
    const_folding: Literal[0, 1]


class ShortlistEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: ConfigPoint
    hypothesis: str = Field(min_length=1, max_length=400)
    risk: Literal["low", "medium", "high"]


class ConfigProposal(BaseModel):
    """Typed output of the config-proposer agent."""

    model_config = ConfigDict(extra="forbid")

    shortlist: list[ShortlistEntry] = Field(min_length=1, max_length=6)
    deterministic_sweep: Literal["stage_a", "stage_b", "ofat", "full"] | None = None
    rationale: str = Field(min_length=1, max_length=800)
    open_questions: list[str] = Field(default_factory=list)


def build_config_proposer_agent(
    settings: Settings | None = None, *, model: str | None = None
) -> Agent:
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    return Agent(
        model=model_string,
        output_type=ConfigProposal,
        system_prompt=load_prompt("config_proposer_system"),
        defer_model_check=True,
    )


async def propose_configs(
    *,
    benchmark: str,
    slot_count: int | None = None,
    strategy_hint: Literal["stage_a", "stage_b", "ofat", "full"] | None = None,
    notes: str = "",
    observed_baseline: dict | None = None,
    prior_evaluations: list[dict] | None = None,
    agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
) -> ConfigProposal:
    """Run the config proposer and return the typed proposal."""
    agent = agent or build_config_proposer_agent(settings=settings, model=model)
    prompt = _render_prompt(
        benchmark=benchmark,
        slot_count=slot_count,
        strategy_hint=strategy_hint,
        notes=notes,
        observed_baseline=observed_baseline,
        prior_evaluations=prior_evaluations or [],
    )
    result = await agent.run(prompt)
    output = getattr(result, "output", None) or getattr(result, "data", None)
    if not isinstance(output, ConfigProposal):
        output = ConfigProposal.model_validate(output)
    return output


def _render_prompt(
    *,
    benchmark: str,
    slot_count: int | None,
    strategy_hint: str | None,
    notes: str,
    observed_baseline: dict | None,
    prior_evaluations: list[dict],
) -> str:
    lines = [
        f"BENCHMARK: {benchmark}",
        f"SLOT_COUNT: {slot_count if slot_count is not None else 'null'}",
        f"STRATEGY_HINT: {strategy_hint or 'null'}",
        "NOTES:",
        notes.strip() or "(none)",
    ]
    if observed_baseline is not None:
        lines.append("")
        lines.append("OBSERVED_BASELINE:")
        for k, v in observed_baseline.items():
            lines.append(f"  {k}: {v}")
    if prior_evaluations:
        lines.append("")
        lines.append("PRIOR_EVALUATIONS:")
        for i, entry in enumerate(prior_evaluations, start=1):
            lines.append(f"  [{i}] {entry}")
    return "\n".join(lines)
