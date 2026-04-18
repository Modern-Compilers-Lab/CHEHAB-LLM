"""DSL proposer agent: generate or repair a Chehab C++/fheco benchmark source.

Two related agents live here:

- :func:`build_dsl_proposer_agent` / :func:`propose_dsl`: initial
  generation from a spec (``intent = "create"``) or a targeted repair
  (``intent = "repair"``) with ``existing_source`` and
  ``compile_error`` supplied.
- :func:`build_dsl_repair_agent` / :func:`repair_dsl`: a specialised
  repair-only agent whose prompt (``dsl_repair_system.md``) narrows
  to the repair contract. Use it when the caller wants a
  repair-specific agent for a retry loop.

The authoritative verdict for any emitted source is
``chehab.compile_benchmark`` - this module only shapes the prompt and
validates the typed output.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent

from chehab_agent.prompts import load_prompt
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings

_BENCHMARK_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


class DSLProposal(BaseModel):
    """Typed output from the DSL proposer."""

    model_config = ConfigDict(extra="forbid")

    benchmark_name: str = Field(min_length=1, max_length=128)
    source_cpp: str = Field(min_length=1)
    generator_py: str | None = None
    rationale: str = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)


class DSLRepair(BaseModel):
    """Typed output from the DSL repair agent."""

    model_config = ConfigDict(extra="forbid")

    benchmark_name: str = Field(min_length=1, max_length=128)
    source_cpp: str = Field(min_length=1)
    generator_py: str | None = None
    rationale: str = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)


def build_dsl_proposer_agent(
    settings: Settings | None = None, *, model: str | None = None
) -> Agent:
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    return Agent(
        model=model_string,
        output_type=DSLProposal,
        system_prompt=load_prompt("dsl_proposer_system"),
        defer_model_check=True,
    )


def build_dsl_repair_agent(
    settings: Settings | None = None, *, model: str | None = None
) -> Agent:
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    return Agent(
        model=model_string,
        output_type=DSLRepair,
        system_prompt=load_prompt("dsl_repair_system"),
        defer_model_check=True,
    )


async def propose_dsl(
    *,
    intent: Literal["create", "repair"],
    spec: str,
    benchmark_name: str | None = None,
    existing_source: str | None = None,
    compile_error: str | None = None,
    agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
) -> DSLProposal:
    """Run the DSL proposer and return the typed proposal.

    Raises ``ValueError`` when inputs violate the agent's input contract
    (so we fail loudly rather than sending malformed payloads to the
    model).
    """
    if intent == "repair":
        if not existing_source or not compile_error:
            raise ValueError(
                "intent='repair' requires both existing_source and compile_error"
            )
    if benchmark_name is not None and not _BENCHMARK_NAME_RE.match(benchmark_name):
        raise ValueError(
            f"benchmark_name {benchmark_name!r} must match [A-Za-z0-9_]+"
        )
    agent = agent or build_dsl_proposer_agent(settings=settings, model=model)
    prompt = _render_proposer_prompt(
        intent=intent,
        spec=spec,
        benchmark_name=benchmark_name,
        existing_source=existing_source,
        compile_error=compile_error,
    )
    result = await agent.run(prompt)
    output = getattr(result, "output", None) or getattr(result, "data", None)
    if not isinstance(output, DSLProposal):
        output = DSLProposal.model_validate(output)
    if not _BENCHMARK_NAME_RE.match(output.benchmark_name):
        raise ValueError(
            f"Model emitted invalid benchmark_name {output.benchmark_name!r}"
        )
    return output


async def repair_dsl(
    *,
    benchmark_name: str,
    source_cpp: str,
    compile_error: str,
    attempt: int = 1,
    previous_attempts: list[tuple[str, str]] | None = None,
    agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
) -> DSLRepair:
    """Run the repair-specialised agent on one failing source."""
    if not _BENCHMARK_NAME_RE.match(benchmark_name):
        raise ValueError(
            f"benchmark_name {benchmark_name!r} must match [A-Za-z0-9_]+"
        )
    agent = agent or build_dsl_repair_agent(settings=settings, model=model)
    prompt = _render_repair_prompt(
        benchmark_name=benchmark_name,
        source_cpp=source_cpp,
        compile_error=compile_error,
        attempt=attempt,
        previous_attempts=previous_attempts or [],
    )
    result = await agent.run(prompt)
    output = getattr(result, "output", None) or getattr(result, "data", None)
    if not isinstance(output, DSLRepair):
        output = DSLRepair.model_validate(output)
    if output.benchmark_name != benchmark_name:
        raise ValueError(
            "Repair agent renamed the benchmark, which is forbidden by contract"
        )
    return output


def _render_proposer_prompt(
    *,
    intent: str,
    spec: str,
    benchmark_name: str | None,
    existing_source: str | None,
    compile_error: str | None,
) -> str:
    lines = [f"INTENT: {intent}"]
    lines.append(f"BENCHMARK_NAME: {benchmark_name if benchmark_name is not None else 'null'}")
    lines.append("SPEC:")
    lines.append(spec.strip())
    if existing_source is not None:
        lines.append("")
        lines.append("EXISTING_SOURCE:")
        lines.append(existing_source.rstrip())
    if compile_error is not None:
        lines.append("")
        lines.append("COMPILE_ERROR:")
        lines.append(compile_error.rstrip())
    return "\n".join(lines)


def _render_repair_prompt(
    *,
    benchmark_name: str,
    source_cpp: str,
    compile_error: str,
    attempt: int,
    previous_attempts: list[tuple[str, str]],
) -> str:
    lines = [
        f"BENCHMARK_NAME: {benchmark_name}",
        f"ATTEMPT: {attempt}",
        "SOURCE_CPP:",
        source_cpp.rstrip(),
        "",
        "COMPILE_ERROR:",
        compile_error.rstrip(),
    ]
    if previous_attempts:
        lines.append("")
        lines.append("PREVIOUS_ATTEMPTS:")
        for i, (src, err) in enumerate(previous_attempts, start=1):
            lines.append(f"  [{i}] source_cpp (truncated): {src[:160]!r}")
            lines.append(f"       compile_error (truncated): {err[:160]!r}")
    return "\n".join(lines)
