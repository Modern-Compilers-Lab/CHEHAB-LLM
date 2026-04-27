"""Builds the memory-context block injected into every mutation prompt.

Single public function: :func:`build_context_sync`. It calls the
context-gate agent (async, with timeout), then assembles the markdown
block in the format the spec mandates:

    ## Memory Context
    {high-priority custom skills}
    ### Benchmark: {benchmark_name}
    {benchmark body}
    ### Known Optimization Patterns (from memory)
    {top-N pattern bodies}
    ### Known Dead Ends (avoid these)
    {failure-mode one-liners}
    {normal/low-priority custom skills}

Sync wrapper
============
The mutation submitter (``ProcessParallelController._submit_iteration``)
is synchronous, so we expose ``build_context_sync`` that runs the
async pipeline on a fresh event loop. Total wall-clock cost is one
gating LLM call (≤ ``cfg.timeout`` seconds, default 20s) plus a
handful of file reads.

Failure mode
============
Any exception inside the pipeline returns ``""`` — the mutation prompt
falls back to whatever it already had in ``guidance_section``. This
matches the spec's *graceful degradation* requirement.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import List, Optional

from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.context_gate import (
    decide_context_async,
    filter_types,
)
from fhe_evolve.skill_memory.models import (
    ContextGateDecision,
    SkillMetadata,
    SkillPriority,
    SkillType,
)
from fhe_evolve.skill_memory.skill_loader import SkillLoader

logger = logging.getLogger(__name__)


def _custom_by_priority(
    loader: SkillLoader, priority: SkillPriority,
) -> List[SkillMetadata]:
    """Return ``custom/`` skills with the given priority."""
    return [
        m for m in loader.list_by_type(SkillType.CUSTOM)
        if m.priority == priority
    ]


def _benchmark_skill(
    loader: SkillLoader, benchmark_name: str,
) -> Optional[SkillMetadata]:
    """Locate the benchmark skill, if any.

    The describer always uses ``benchmark_name`` as the directory and
    the ``name`` field, so a direct lookup is enough.
    """
    return loader.get(benchmark_name)


def _top_pattern_skills(
    loader: SkillLoader,
    benchmark_name: str,
    n: int,
) -> List[SkillMetadata]:
    """Return up to ``n`` pattern skills, ranked by best execution time.

    Patterns whose ``benchmarks`` list is non-empty AND does not
    include the current benchmark are filtered out. Patterns with no
    cached time sort to the end.
    """
    candidates: List[SkillMetadata] = []
    for m in loader.list_by_type(SkillType.PATTERN):
        if m.benchmarks and benchmark_name not in m.benchmarks:
            continue
        candidates.append(m)
    candidates.sort(
        key=lambda m: (
            float("inf")
            if m.best_execution_time_ms is None
            else m.best_execution_time_ms
        )
    )
    return candidates[: max(0, n)]


def _failure_modes(
    loader: SkillLoader, benchmark_name: str,
) -> List[SkillMetadata]:
    """Return failure-mode skills relevant to the current benchmark."""
    out: List[SkillMetadata] = []
    for m in loader.list_by_type(SkillType.FAILURE_MODE):
        if m.benchmarks and benchmark_name not in m.benchmarks:
            continue
        out.append(m)
    return out


def _render_block(
    loader: SkillLoader,
    benchmark_name: str,
    cfg: SkillMemoryConfig,
    decision: ContextGateDecision,
) -> str:
    """Assemble the markdown context block from current loader state."""
    selected_types = set(filter_types(decision))
    sections: List[str] = ["## Memory Context"]

    # ----- High-priority custom skills (always shown when present) ---
    high = _custom_by_priority(loader, SkillPriority.HIGH)
    if high and SkillType.CUSTOM in selected_types:
        sections.append("### Engineer Guidance (always apply)")
        for m in high:
            body = loader.load_body(m.name)
            sections.append(f"#### {m.name}\n{body.strip()}\n")

    # ----- Benchmark block ------------------------------------------
    if SkillType.BENCHMARK in selected_types:
        bench = _benchmark_skill(loader, benchmark_name)
        if bench is not None:
            body = loader.load_body(bench.name)
            sections.append(f"### Benchmark: {benchmark_name}\n{body.strip()}\n")

    # ----- Top-N pattern bodies -------------------------------------
    if SkillType.PATTERN in selected_types:
        top = _top_pattern_skills(
            loader, benchmark_name, cfg.max_pattern_skills_in_context,
        )
        if top:
            sections.append("### Known Optimization Patterns (from memory)")
            for m in top:
                body = loader.load_body(m.name)
                tag = (
                    f" (best execution_time_ms = {m.best_execution_time_ms:.2f})"
                    if m.best_execution_time_ms is not None
                    else ""
                )
                sections.append(
                    f"#### Pattern: {m.name}{tag}\n{body.strip()}\n"
                )

    # ----- Known dead-ends (one-liners) -----------------------------
    if SkillType.FAILURE_MODE in selected_types:
        fails = _failure_modes(loader, benchmark_name)
        if fails:
            sections.append("### Known Dead Ends (avoid these)")
            for m in fails:
                desc = (m.description or "(no description)").strip()
                sections.append(f"- **{m.name}**: {desc}")
            sections.append("")  # trailing newline

    # ----- Normal/low-priority custom skills -------------------------
    if SkillType.CUSTOM in selected_types:
        rest = (
            _custom_by_priority(loader, SkillPriority.NORMAL)
            + _custom_by_priority(loader, SkillPriority.LOW)
        )
        if rest:
            sections.append("### Additional Engineer Notes")
            for m in rest:
                body = loader.load_body(m.name)
                sections.append(f"#### {m.name}\n{body.strip()}\n")

    rendered = "\n".join(sections).rstrip() + "\n"
    # If only the header survived (every section was empty), return ""
    # so the caller's ``guidance_section`` stays clean.
    if rendered.strip() == "## Memory Context":
        return ""
    return rendered


async def build_context_async(
    cfg: SkillMemoryConfig,
    loader: SkillLoader,
    *,
    benchmark_name: str,
    parent_code: str,
    iteration: int,
    stagnation_count: int,
) -> str:
    """Async-side of :func:`build_context_sync`.

    Calls the gate, then assembles the block. Always returns ``""``
    when ``cfg.enabled`` is ``False`` or the skills directory is
    missing.
    """
    if not cfg.enabled:
        return ""
    if not Path(cfg.skills_dir).exists():
        return ""

    metadata_listing = loader.metadata_listing()
    decision = await decide_context_async(
        cfg,
        benchmark_name=benchmark_name,
        parent_code=parent_code,
        iteration=iteration,
        stagnation_count=stagnation_count,
        metadata_listing=metadata_listing,
    )
    if not decision.needs_context:
        logger.debug(
            "context_provider: gate skipped context | reason=%r",
            decision.reason,
        )
        return ""

    return _render_block(loader, benchmark_name, cfg, decision)


def build_context_sync(
    cfg: SkillMemoryConfig,
    loader: SkillLoader,
    *,
    benchmark_name: str,
    parent_code: str,
    iteration: int,
    stagnation_count: int,
) -> str:
    """Sync façade for the mutation submitter.

    Wraps the async pipeline in ``asyncio.run`` and swallows every
    exception (returning ``""``) so a misbehaving gate never breaks
    the iteration loop.
    """
    try:
        return asyncio.run(
            build_context_async(
                cfg,
                loader,
                benchmark_name=benchmark_name,
                parent_code=parent_code,
                iteration=iteration,
                stagnation_count=stagnation_count,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("context_provider: build failed %r; returning empty", exc)
        return ""
