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


def _benchmark_match(
    skill_benchmarks: List[str], benchmark_name: str,
) -> bool:
    """Decide whether a skill should be considered for the current benchmark.

    The ``benchmarks`` field on a pattern / failure-mode skill is
    interpreted as a *prefer-list*, not a strict include-list:
      * Empty list  → skill is generic, always considered.
      * Exact match → considered.
      * Family match (same prefix before the size suffix, e.g. a
        skill tagged for ``matrix_mul_4`` is considered when the
        current benchmark is ``matrix_mul_16``) → considered. The
        gate's metadata listing exposes the benchmarks list, so the
        gate still has the option to drop a family-matched skill if
        it judges it irrelevant — the LOADER no longer pre-filters
        on exact match.
      * No overlap of any kind → dropped.

    The original strict-equality filter caused manually-curated
    cross-family patterns (e.g. matrix_mul_3..8 → matrix_mul_16) to
    be silently dropped at the loader, even when the gate had
    explicitly asked for patterns. Family matching keeps the loader
    permissive without making it generic.
    """
    if not skill_benchmarks:
        return True
    if benchmark_name in skill_benchmarks:
        return True
    bench_family = benchmark_name.rsplit("_", 1)[0]
    for sb in skill_benchmarks:
        if sb.rsplit("_", 1)[0] == bench_family:
            return True
    return False


def _top_pattern_skills(
    loader: SkillLoader,
    benchmark_name: str,
    n: int,
) -> List[SkillMetadata]:
    """Return up to ``n`` pattern skills, ranked by best execution time.

    Filtering uses :func:`_benchmark_match` (prefer-list semantics with
    family fallback) so cross-size patterns still surface. Patterns
    with no cached time sort to the end.
    """
    candidates: List[SkillMetadata] = []
    for m in loader.list_by_type(SkillType.PATTERN):
        if not _benchmark_match(m.benchmarks or [], benchmark_name):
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
        if not _benchmark_match(m.benchmarks or [], benchmark_name):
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
    # Per-section tally for the post-render observability log. Tracks
    # which categories actually contributed content so a downstream
    # reader can tell at a glance whether the memory pipeline injected
    # the matrix_mul benchmark skill, the matrix_mul pattern, etc.
    rendered_summary: List[str] = []

    # ----- High-priority custom skills (always shown when present) ---
    high = _custom_by_priority(loader, SkillPriority.HIGH)
    if high and SkillType.CUSTOM in selected_types:
        sections.append("### Engineer Guidance (always apply)")
        for m in high:
            body = loader.load_body(m.name)
            sections.append(f"#### {m.name}\n{body.strip()}\n")
        rendered_summary.append(f"engineer_guidance:{len(high)}")

    # ----- Benchmark block ------------------------------------------
    if SkillType.BENCHMARK in selected_types:
        bench = _benchmark_skill(loader, benchmark_name)
        if bench is not None:
            body = loader.load_body(bench.name)
            sections.append(f"### Benchmark: {benchmark_name}\n{body.strip()}\n")
            rendered_summary.append(f"benchmark:{bench.name}")
        else:
            rendered_summary.append(f"benchmark:none(asked_for={benchmark_name})")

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
            rendered_summary.append(
                f"patterns:{','.join(m.name for m in top)}"
            )
        else:
            rendered_summary.append("patterns:none")

    # ----- Known dead-ends (one-liners) -----------------------------
    if SkillType.FAILURE_MODE in selected_types:
        fails = _failure_modes(loader, benchmark_name)
        if fails:
            sections.append("### Known Dead Ends (avoid these)")
            for m in fails:
                desc = (m.description or "(no description)").strip()
                sections.append(f"- **{m.name}**: {desc}")
            sections.append("")  # trailing newline
            rendered_summary.append(
                f"failure_modes:{','.join(m.name for m in fails)}"
            )
        else:
            rendered_summary.append("failure_modes:none")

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
            rendered_summary.append(f"engineer_notes:{len(rest)}")

    rendered = "\n".join(sections).rstrip() + "\n"
    # If only the header survived (every section was empty), return ""
    # so the caller's ``guidance_section`` stays clean.
    if rendered.strip() == "## Memory Context":
        logger.info(
            "context_provider: render produced no content | benchmark=%s "
            "selected_types=%s",
            benchmark_name,
            sorted(t.value for t in selected_types),
        )
        return ""
    logger.info(
        "context_provider: rendered | benchmark=%s sections=[%s] block_chars=%d",
        benchmark_name, " ".join(rendered_summary) or "(none)", len(rendered),
    )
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
        logger.warning(
            "context_provider: skills_dir does not exist | path=%s; returning empty",
            cfg.skills_dir,
        )
        return ""

    metadata_listing = loader.metadata_listing()
    logger.info(
        "context_provider: gate_call | benchmark=%s iteration=%d stagnation=%d "
        "skills_in_store=%d",
        benchmark_name, iteration, stagnation_count,
        metadata_listing.count("\n") + (1 if metadata_listing else 0),
    )
    decision = await decide_context_async(
        cfg,
        benchmark_name=benchmark_name,
        parent_code=parent_code,
        iteration=iteration,
        stagnation_count=stagnation_count,
        metadata_listing=metadata_listing,
    )
    # Always emit a fallback log of the decision — the gate itself
    # logs at INFO too, but pydantic-ai's threading + logfire
    # interception can swallow that record on some setups, so we
    # echo here to guarantee runtime visibility.
    logger.info(
        "context_provider: gate_decision | benchmark=%s needs_context=%s "
        "reason=%r requested_types=%s",
        benchmark_name, decision.needs_context, decision.reason,
        [t.value for t in decision.requested_types],
    )
    if not decision.needs_context:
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

    Why this is non-trivial:
        ``ProcessParallelController._submit_iteration`` is a sync
        method, but it is called from inside the ``run_evolution``
        coroutine. Calling :func:`asyncio.run` from any thread that
        already has a running event loop raises
        ``RuntimeError: asyncio.run() cannot be called from a
        running event loop``.

    Strategy:
        * If no running loop is detected on the current thread, use
          :func:`asyncio.run` — cheapest path, used by tests and
          by callers that happen to be on a non-async thread.
        * If a running loop *is* detected, fall back to running the
          coroutine on a dedicated worker thread with its own fresh
          event loop. Total wall-clock cost stays bounded by
          ``cfg.timeout`` (the gate agent's own deadline) plus a
          couple of file reads.

    Returns ``""`` on any failure mode — fail-open at the
    empty-string level so the mutation prompt never breaks.
    """
    coro_factory = lambda: build_context_async(
        cfg, loader,
        benchmark_name=benchmark_name,
        parent_code=parent_code,
        iteration=iteration,
        stagnation_count=stagnation_count,
    )

    # Detect a running loop on the current thread. ``get_running_loop``
    # raises ``RuntimeError`` when there isn't one — that's our cheap
    # fast path.
    try:
        asyncio.get_running_loop()
        running_in_loop = True
    except RuntimeError:
        running_in_loop = False

    if not running_in_loop:
        try:
            return asyncio.run(coro_factory())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "context_provider: asyncio.run failed %r; returning empty",
                exc,
            )
            return ""

    # We are inside an already-running event loop (the typical
    # production path: ``_submit_iteration`` runs inside
    # ``run_evolution``). Spin up a one-shot thread with its own loop.
    import threading

    result_holder: dict = {"value": ""}

    def _runner() -> None:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            result_holder["value"] = loop.run_until_complete(coro_factory())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "context_provider: thread runner failed %r; returning empty",
                exc,
            )
            result_holder["value"] = ""
        finally:
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass

    # ``cfg.timeout`` is the per-agent timeout; the gate already
    # enforces it via ``asyncio.wait_for``. We give the thread a
    # generous absolute ceiling — twice the agent budget plus a
    # small constant for setup/teardown — to guarantee we never
    # block the iteration loop forever even if pydantic-ai's
    # internal cleanup hangs.
    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join(timeout=max(1.0, cfg.timeout * 2 + 5.0))
    if t.is_alive():
        logger.warning(
            "context_provider: thread runner exceeded timeout; returning empty",
        )
        return ""
    return result_holder["value"]
