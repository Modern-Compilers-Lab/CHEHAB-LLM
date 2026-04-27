"""Memory Curator: watches improvements, writes pattern skills.

The curator is a Pydantic AI agent with structured output
(:class:`CuratorDecision`). The evolution loop fires the curator when:

    child_execution_time_ms < parent_execution_time_ms
                              * (1 - min_improvement_pct/100)

i.e. ``execution_time_ms`` is the SOLE signal — no MOQD, no
combined_score, no mul_depth.

Concurrency model
=================
The hot path (``process_parallel``) is synchronous-from-the-controller.
Calling Pydantic AI on the iteration thread would block evolution for
a full LLM round trip. Instead we expose
:meth:`Curator.maybe_curate_async` which spins up a daemon thread that
runs the async pipeline on its own event loop. The thread is
short-lived (one LLM call + a few file I/O operations) and never
joined — fire-and-forget, never blocks evolution.

Rate limiting
=============
``_calls_in_window`` and ``_window_start_iteration`` cap the curator at
``cfg.max_curator_calls_per_window`` calls per
``meta_pattern_window`` iterations. Reset is driven by the iteration
number, not wall-clock time, so a slow run does not get extra calls.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import List, Optional

from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.models import (
    CuratorAction,
    CuratorDecision,
    SkillMetadata,
    SkillType,
)
from fhe_evolve.skill_memory.skill_loader import SkillLoader
from fhe_evolve.skill_memory.skill_writer import (
    append_evidence_to_skill,
    create_skill,
)

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """\
You are the memory curator for an evolutionary FHE-VecLang optimiser.
After every measurable speed-up (parent execution time → child
execution time), you decide whether the change is worth recording as
a reusable optimisation pattern.

Inputs you receive:
- The parent expression and the child expression (truncated).
- Their execution times (ms).
- An optional reflection from a separate reflection LLM.
- The list of existing pattern skills (name + description).

Output the structured CuratorDecision:
- action = "create_pattern" — when the speed-up was driven by a
  recognisable, reusable structural change that no existing pattern
  already captures. Set pattern_name (snake_case, ≤ 40 chars),
  description (one sentence), body_markdown (markdown body without
  YAML frontmatter — include ## Description, ## When it applies,
  ## Example transformation), execution_time_ms (the child's time).
- action = "update_pattern" — when an existing pattern in the listing
  is the right home for this evidence. Set pattern_name to that
  existing skill, body_markdown to a short evidence paragraph (no
  heading; the writer adds it), execution_time_ms to the child's time.
- action = "skip" — when the speed-up was an artefact (timing noise,
  one-off micro-edit, redundant with an existing pattern, or simply
  not generalisable).

Set rationale to one short sentence explaining the choice. Keep
pattern names and bodies generic across benchmarks where possible —
patterns will be re-applied beyond the benchmark they were learned
from.
"""


class _AgentHolder:
    """Module-level singleton for the curator agent."""

    def __init__(self) -> None:
        self._agent: Optional[object] = None
        self._cfg_signature: Optional[tuple] = None

    def get(self, cfg: SkillMemoryConfig):  # type: ignore[no-untyped-def]
        """Return the cached Agent or build a new one for ``cfg``."""
        # Curator-specific model override; falls back to the shared
        # ``cfg.model`` when unset so legacy single-model configs still
        # work. Knowledge-engineering quality compounds — an Opus-tier
        # model is the right pick when budget allows.
        model_id = cfg.curator_model or cfg.model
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
            output_type=CuratorDecision,
            system_prompt=_SYSTEM_PROMPT,
        )
        self._cfg_signature = signature
        return self._agent


_agent_holder = _AgentHolder()


def _format_pattern_listing(patterns: List[SkillMetadata]) -> str:
    """One-line-per-pattern listing for the curator's user prompt."""
    if not patterns:
        return "(no existing pattern skills yet)"
    return "\n".join(
        f"- {m.name}: {m.description}"
        + (
            f"  [best={m.best_execution_time_ms:.2f}ms, evidence={m.evidence_count}]"
            if m.best_execution_time_ms is not None
            else ""
        )
        for m in patterns
    )


def _build_user_prompt(
    *,
    benchmark_name: str,
    parent_code: str,
    child_code: str,
    parent_execution_time_ms: float,
    child_execution_time_ms: float,
    improvement_pct: float,
    reflection_text: Optional[str],
    existing_patterns: List[SkillMetadata],
) -> str:
    """Render the curator's user message."""
    refl = (reflection_text or "").strip() or "(no reflection text available)"
    return (
        f"Benchmark: {benchmark_name}\n"
        f"Parent execution_time_ms: {parent_execution_time_ms:.2f}\n"
        f"Child  execution_time_ms: {child_execution_time_ms:.2f}\n"
        f"Improvement: {improvement_pct:.2f}%\n\n"
        f"Reflection (from a separate analysis LLM):\n{refl}\n\n"
        f"Parent expression (truncated):\n```\n{parent_code[:3000]}\n```\n\n"
        f"Child expression (truncated):\n```\n{child_code[:3000]}\n```\n\n"
        f"Existing pattern skills:\n{_format_pattern_listing(existing_patterns)}\n"
    )


class Curator:
    """Stateful façade around the curator agent.

    Holds the rate-limit counters and the shared :class:`SkillLoader`.
    Two public methods:

    * :meth:`should_curate` — pure check (improvement threshold +
      rate-limit budget) so the caller can short-circuit before
      gathering data.
    * :meth:`maybe_curate_async` — non-blocking dispatcher; spawns a
      daemon thread that runs the async pipeline.
    """

    def __init__(self, cfg: SkillMemoryConfig, loader: SkillLoader):
        """Hold config + loader; counters start at zero."""
        self._cfg = cfg
        self._loader = loader
        self._lock = threading.Lock()
        self._calls_in_window = 0
        self._window_start_iteration = 0
        # Track every spawned daemon thread so :meth:`flush` can wait
        # on them at run shutdown. Threads are removed once they've
        # been joined or detected dead.
        self._inflight: List[threading.Thread] = []

    # ------------------------------------------------------------------
    # Pre-check (synchronous, fast)
    # ------------------------------------------------------------------

    def is_improvement(
        self,
        parent_execution_time_ms: Optional[float],
        child_execution_time_ms: Optional[float],
    ) -> bool:
        """Apply the spec's threshold: child must beat parent by ≥ pct."""
        if (
            parent_execution_time_ms is None
            or child_execution_time_ms is None
        ):
            return False
        if parent_execution_time_ms <= 0 or child_execution_time_ms <= 0:
            return False
        threshold = parent_execution_time_ms * (
            1.0 - self._cfg.min_improvement_pct / 100.0
        )
        return child_execution_time_ms < threshold

    def reset_window(self, iteration: int) -> None:
        """Reset the rate-limit window. Called externally each
        ``meta_pattern_window`` boundary."""
        with self._lock:
            self._calls_in_window = 0
            self._window_start_iteration = iteration

    def should_curate(self, iteration: int) -> bool:
        """Return ``True`` iff the rate-limit budget has remaining slots."""
        with self._lock:
            return self._calls_in_window < max(
                1, self._cfg.max_curator_calls_per_window
            )

    def flush(self, timeout: float = 5.0) -> int:
        """Wait up to ``timeout`` seconds for in-flight curator threads.

        Called from :meth:`FHEEvolve.run`'s ``finally`` block at run
        shutdown. Without this, the last few improvements of a run
        could be silently dropped because the daemon threads exit when
        the process does — even if their LLM call was about to return.

        We deliberately cap the total wait by ``timeout`` (default 5s,
        not the full per-call ``cfg.timeout``) because a stuck LLM
        call should not delay user-visible shutdown. Threads still
        running after the deadline are dropped — they are daemon
        threads, so the interpreter exit will terminate them.

        Args:
            timeout: Maximum total wall-clock seconds to wait across
                all in-flight threads. Per-thread share is computed
                evenly so one slow thread cannot starve the rest.

        Returns:
            Number of threads that finished within the deadline.
        """
        with self._lock:
            threads = [t for t in self._inflight if t.is_alive()]
            self._inflight = []
        if not threads:
            return 0

        import time
        deadline = time.monotonic() + max(0.0, timeout)
        completed = 0
        for t in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            t.join(timeout=remaining)
            if not t.is_alive():
                completed += 1
        if completed < len(threads):
            logger.info(
                "curator: flush timed out | completed=%d/%d",
                completed, len(threads),
            )
        else:
            logger.debug("curator: flush completed all %d threads", completed)
        return completed

    # ------------------------------------------------------------------
    # Async dispatcher
    # ------------------------------------------------------------------

    def maybe_curate_async(
        self,
        *,
        benchmark_name: str,
        parent_code: str,
        child_code: str,
        parent_execution_time_ms: float,
        child_execution_time_ms: float,
        iteration: int,
        reflection_text: Optional[str] = None,
    ) -> None:
        """Fire-and-forget curator dispatch.

        Does NOT block. Returns immediately after spawning a daemon
        thread that runs the async pipeline. The thread joins itself
        when the LLM call completes (or its timeout fires).

        Visibility timing
        -----------------
        The index refresh that follows a successful curator write
        (``SkillLoader.discover_skills()``) is best-effort: the daemon
        thread does the LLM round-trip + the file write + the refresh
        out-of-band, so the new skill is **visible from the following
        iteration at the earliest**, never the iteration that triggered
        it. Concurrent reads during the refresh are safe (the loader
        guards every reader/writer with an ``RLock``), but a reader
        running before the refresh completes simply observes the
        previous index — exactly as if the curator had not yet fired.
        Treat the curator as eventually consistent with the live
        evolution loop.
        """
        if not self._cfg.enabled:
            return
        if not self.is_improvement(
            parent_execution_time_ms, child_execution_time_ms,
        ):
            return
        if not self.should_curate(iteration):
            return

        with self._lock:
            self._calls_in_window += 1

        improvement_pct = (
            (parent_execution_time_ms - child_execution_time_ms)
            / parent_execution_time_ms
            * 100.0
        )

        async def _run() -> None:
            await self._process_improvement_async(
                benchmark_name=benchmark_name,
                parent_code=parent_code,
                child_code=child_code,
                parent_execution_time_ms=parent_execution_time_ms,
                child_execution_time_ms=child_execution_time_ms,
                improvement_pct=improvement_pct,
                reflection_text=reflection_text,
            )

        t = threading.Thread(
            target=lambda: asyncio.run(_run()),
            name=f"curator-iter{iteration}",
            daemon=True,
        )
        t.start()
        # Stash the thread so :meth:`flush` can wait on it at run
        # shutdown. Lock-protected because dispatch can race with a
        # concurrent flush call from another thread.
        with self._lock:
            # Opportunistic GC: drop already-dead threads so the list
            # doesn't grow unbounded over a long run.
            self._inflight = [
                th for th in self._inflight if th.is_alive()
            ]
            self._inflight.append(t)

    async def _process_improvement_async(
        self,
        *,
        benchmark_name: str,
        parent_code: str,
        child_code: str,
        parent_execution_time_ms: float,
        child_execution_time_ms: float,
        improvement_pct: float,
        reflection_text: Optional[str],
    ) -> None:
        """The actual async body run inside the daemon thread."""
        existing_patterns = self._loader.list_by_type(SkillType.PATTERN)
        user_prompt = _build_user_prompt(
            benchmark_name=benchmark_name,
            parent_code=parent_code,
            child_code=child_code,
            parent_execution_time_ms=parent_execution_time_ms,
            child_execution_time_ms=child_execution_time_ms,
            improvement_pct=improvement_pct,
            reflection_text=reflection_text,
            existing_patterns=existing_patterns,
        )

        try:
            agent = _agent_holder.get(self._cfg)
            run = agent.run(user_prompt)  # type: ignore[attr-defined]
            result = await asyncio.wait_for(run, timeout=self._cfg.timeout)
            decision: Optional[CuratorDecision] = getattr(result, "output", None)  # type: ignore[assignment]
        except asyncio.TimeoutError:
            logger.info(
                "curator: timeout on benchmark=%s improvement=%.2f%%",
                benchmark_name, improvement_pct,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.info("curator: agent failed %r", exc)
            return

        if decision is None:
            logger.info("curator: empty decision")
            return

        try:
            self._apply_decision(
                decision,
                benchmark_name=benchmark_name,
                child_execution_time_ms=child_execution_time_ms,
            )
        except RuntimeError as exc:
            # The custom-guard is the only RuntimeError path; surface
            # loudly because it indicates a bug in the curator prompt
            # producing a CUSTOM-targeted decision.
            logger.error("curator: refused write %r", exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curator: write failed %r", exc)

    # ------------------------------------------------------------------
    # File-side application of the decision (synchronous, fast)
    # ------------------------------------------------------------------

    def _apply_decision(
        self,
        decision: CuratorDecision,
        *,
        benchmark_name: str,
        child_execution_time_ms: float,
    ) -> None:
        """Translate ``CuratorDecision`` into file I/O.

        Refreshes the loader's in-memory index after every successful
        write so the next iteration sees the new skill.
        """
        if decision.action == CuratorAction.SKIP:
            logger.info("curator: skip | rationale=%r", decision.rationale)
            return

        if not decision.pattern_name:
            logger.info("curator: missing pattern_name; skipping")
            return

        if decision.action == CuratorAction.CREATE_PATTERN:
            if not decision.body_markdown:
                logger.info("curator: create requested but no body; skipping")
                return
            try:
                create_skill(
                    self._cfg.skills_dir,
                    SkillType.PATTERN,
                    decision.pattern_name,
                    decision.description or decision.pattern_name,
                    decision.body_markdown,
                    benchmarks=[benchmark_name],
                    best_execution_time_ms=(
                        decision.execution_time_ms
                        if decision.execution_time_ms is not None
                        else child_execution_time_ms
                    ),
                    author="curator",
                )
            except FileExistsError:
                # Race: pattern already exists; convert to update.
                append_evidence_to_skill(
                    self._cfg.skills_dir,
                    decision.pattern_name,
                    decision.body_markdown,
                    new_execution_time_ms=(
                        decision.execution_time_ms
                        if decision.execution_time_ms is not None
                        else child_execution_time_ms
                    ),
                    benchmark=benchmark_name,
                    rationale=decision.rationale,
                )
            self._loader.discover_skills()
            return

        if decision.action == CuratorAction.UPDATE_PATTERN:
            if not decision.body_markdown:
                logger.info("curator: update requested but no body; skipping")
                return
            append_evidence_to_skill(
                self._cfg.skills_dir,
                decision.pattern_name,
                decision.body_markdown,
                new_execution_time_ms=(
                    decision.execution_time_ms
                    if decision.execution_time_ms is not None
                    else child_execution_time_ms
                ),
                benchmark=benchmark_name,
                rationale=decision.rationale,
            )
            self._loader.discover_skills()
            return
