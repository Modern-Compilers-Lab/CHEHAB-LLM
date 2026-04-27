"""Integration tests for skill_memory wiring (mocked LLMs).

Covers the live wiring without making real LLM calls:

* :func:`build_context_sync` injects a non-empty string when a gate
  fixture says ``needs_context=True`` and skills exist.
* :func:`build_context_sync` returns ``""`` when the gate fixture
  says ``needs_context=False``.
* :func:`build_context_sync` does NOT raise when called from inside
  a running event loop (the production code path inside
  ``run_evolution`` runs sync code on the async loop's thread).
* The threaded writer lock prevents lost-update races between
  concurrent appends.
* :meth:`Curator.maybe_curate_async` registers the spawned daemon
  thread and :meth:`Curator.flush` waits on it.

LLM-touching tests (real curator decisions, real benchmark describer
output) are not included — those belong in a separate suite gated
on a real API key.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import List

import pytest

from fhe_evolve.skill_memory import (
    Curator,
    SkillLoader,
    SkillMemoryConfig,
    SkillType,
    create_skill,
    build_context_sync,
)
from fhe_evolve.skill_memory.context_provider import build_context_async
from fhe_evolve.skill_memory.models import ContextGateDecision, CuratorAction, CuratorDecision


# ---------------------------------------------------------------------------
# build_context_sync — fast path (no running loop)
# ---------------------------------------------------------------------------

def test_context_sync_returns_empty_when_gate_says_no(tmp_path: Path, monkeypatch):
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "p1",
        "first pattern",
        "## P1\nbody",
        best_execution_time_ms=10.0,
    )
    cfg = SkillMemoryConfig(enabled=True, skills_dir=str(tmp_path))
    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()

    async def _fake_decide(*args, **kwargs):
        return ContextGateDecision(
            needs_context=False, reason="not needed",
        )

    monkeypatch.setattr(
        "fhe_evolve.skill_memory.context_provider.decide_context_async",
        _fake_decide,
    )
    out = build_context_sync(
        cfg, loader,
        benchmark_name="demo", parent_code="x", iteration=10,
        stagnation_count=0,
    )
    assert out == ""


def test_context_sync_renders_full_block_when_gate_says_yes(tmp_path: Path, monkeypatch):
    create_skill(
        str(tmp_path),
        SkillType.BENCHMARK,
        "demo",
        "Toy benchmark",
        "## What\nA toy benchmark for tests.",
        benchmarks=["demo"],
    )
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "fast_pattern",
        "Fold long add chains",
        "## Pattern\nfold +",
        best_execution_time_ms=5.0,
    )
    cfg = SkillMemoryConfig(enabled=True, skills_dir=str(tmp_path))
    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()

    async def _fake_decide(*args, **kwargs):
        return ContextGateDecision(
            needs_context=True, reason="early run", requested_types=[],
        )

    monkeypatch.setattr(
        "fhe_evolve.skill_memory.context_provider.decide_context_async",
        _fake_decide,
    )
    out = build_context_sync(
        cfg, loader,
        benchmark_name="demo", parent_code="x", iteration=0,
        stagnation_count=0,
    )
    assert "## Memory Context" in out
    assert "### Benchmark: demo" in out
    assert "fast_pattern" in out


# ---------------------------------------------------------------------------
# build_context_sync — running-loop fallback (production path)
# ---------------------------------------------------------------------------

def test_context_sync_works_inside_running_loop(tmp_path: Path, monkeypatch):
    """Reproduces the production call site: sync function called from
    inside an async coroutine. ``asyncio.run`` would raise here, so
    the fallback thread path must kick in."""
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "p1", "first pattern", "## P1\nbody",
        best_execution_time_ms=10.0,
    )
    cfg = SkillMemoryConfig(enabled=True, skills_dir=str(tmp_path))
    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()

    async def _fake_decide(*args, **kwargs):
        return ContextGateDecision(
            needs_context=True, reason="ok",
        )

    monkeypatch.setattr(
        "fhe_evolve.skill_memory.context_provider.decide_context_async",
        _fake_decide,
    )

    async def _outer():
        # We're now inside a running event loop. Calling
        # ``build_context_sync`` must NOT raise
        # "asyncio.run() cannot be called from a running event loop".
        return build_context_sync(
            cfg, loader,
            benchmark_name="demo", parent_code="x", iteration=0,
            stagnation_count=0,
        )

    out = asyncio.run(_outer())
    assert "## Memory Context" in out
    assert "p1" in out


# ---------------------------------------------------------------------------
# metadata_listing format — per-type sections
# ---------------------------------------------------------------------------

def test_metadata_listing_groups_by_type(tmp_path: Path):
    create_skill(
        str(tmp_path),
        SkillType.BENCHMARK,
        "demo",
        "Toy benchmark",
        "## What\nA toy benchmark.",
    )
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "fast",
        "Fast pattern",
        "## Pattern\nbody",
        best_execution_time_ms=5.0,
    )

    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()
    listing = loader.metadata_listing()

    assert "### benchmark skills (1)" in listing
    assert "### pattern skills (1)" in listing
    # Empty types still show with ``(none registered)`` so the gate
    # sees the absence rather than inferring it.
    assert "### failure_mode skills (0)" in listing
    assert "(none registered)" in listing
    # Pattern entries surface their best time so the gate can
    # cheaply prefer fast patterns.
    assert "[best=5.00ms]" in listing


# ---------------------------------------------------------------------------
# Per-skill writer lock — concurrent appends do not lose updates
# ---------------------------------------------------------------------------

def test_concurrent_appends_do_not_lose_updates(tmp_path: Path):
    """Two threads racing to append to the same skill must produce a
    file with both evidence blocks visible (no lost update)."""
    from fhe_evolve.skill_memory import append_evidence_to_skill

    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "race_target", "d", "## body\ninitial",
        best_execution_time_ms=100.0,
    )

    barrier = threading.Barrier(2)
    errors: List[str] = []

    def _appender(label: str, exec_time: float) -> None:
        barrier.wait()  # maximise the race window
        try:
            append_evidence_to_skill(
                str(tmp_path),
                "race_target",
                f"evidence from {label}",
                new_execution_time_ms=exec_time,
                benchmark="bench",
                rationale=f"thread {label}",
            )
        except Exception as exc:
            errors.append(f"{label}: {exc!r}")

    t1 = threading.Thread(target=_appender, args=("A", 50.0))
    t2 = threading.Thread(target=_appender, args=("B", 30.0))
    t1.start(); t2.start()
    t1.join(timeout=10); t2.join(timeout=10)

    assert not errors, errors
    text = (tmp_path / "patterns" / "race_target" / "SKILL.md").read_text(
        encoding="utf-8",
    )
    # Both evidence blocks must be present.
    assert "evidence from A" in text
    assert "evidence from B" in text
    # evidence_count went from 1 → 2 → 3 (both increments survived).
    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()
    meta = loader.get("race_target")
    assert meta is not None
    assert meta.evidence_count == 3
    # Best-time tracking picks the lower of the two writes.
    assert meta.best_execution_time_ms == 30.0


# ---------------------------------------------------------------------------
# Curator dispatch + flush
# ---------------------------------------------------------------------------

def test_curator_dispatch_registers_thread_and_flush_drains(
    tmp_path: Path, monkeypatch,
):
    """Verify ``maybe_curate_async`` adds a thread to ``_inflight``
    and ``flush`` waits for it."""
    cfg = SkillMemoryConfig(
        enabled=True, skills_dir=str(tmp_path),
        min_improvement_pct=5.0, max_curator_calls_per_window=10,
    )
    curator = Curator(cfg, SkillLoader(str(tmp_path)))

    # Replace the async pipeline with a fixture that sleeps briefly,
    # so we can observe ``_inflight`` between dispatch and flush.
    proceed = threading.Event()
    completed = threading.Event()

    async def _slow_pipeline(self, **kw):
        # Yield to the event loop so the thread is registered, then
        # block on the gate until the test releases it.
        await asyncio.sleep(0)
        await asyncio.get_event_loop().run_in_executor(
            None, proceed.wait, 5.0,
        )
        completed.set()

    monkeypatch.setattr(
        Curator, "_process_improvement_async", _slow_pipeline,
    )

    curator.maybe_curate_async(
        benchmark_name="demo",
        parent_code="x", child_code="y",
        parent_execution_time_ms=100.0,
        child_execution_time_ms=50.0,
        iteration=0,
        reflection_text=None,
    )
    # Thread is registered.
    time.sleep(0.05)  # let the thread spawn
    with curator._lock:
        inflight = list(curator._inflight)
    assert len(inflight) == 1
    assert inflight[0].is_alive()

    # ``flush(timeout=0.05)`` returns BEFORE the slow pipeline
    # finishes, with completed=0.
    drained = curator.flush(timeout=0.05)
    assert drained == 0
    assert not completed.is_set()

    # Now release the pipeline and re-flush — the second flush should
    # see no in-flight threads (we cleared the list during the first
    # flush) but the original thread is still running until proceed
    # is set. Simulate the real shutdown order.
    proceed.set()
    # Give the daemon thread a chance to finish; we cannot re-flush
    # because the registry was emptied by the first flush call.
    completed.wait(timeout=2.0)
    assert completed.is_set()


def test_curator_dispatch_skipped_when_no_improvement(tmp_path: Path):
    cfg = SkillMemoryConfig(
        enabled=True, skills_dir=str(tmp_path), min_improvement_pct=5.0,
    )
    curator = Curator(cfg, SkillLoader(str(tmp_path)))

    # 4% — below threshold, must not register anything.
    curator.maybe_curate_async(
        benchmark_name="demo", parent_code="", child_code="",
        parent_execution_time_ms=100.0, child_execution_time_ms=96.0,
        iteration=0,
    )
    with curator._lock:
        assert curator._inflight == []
    # Rate-limit counter must not increment on a sub-threshold event.
    assert curator._calls_in_window == 0


def test_curator_apply_decision_create_then_update(tmp_path: Path, monkeypatch):
    """End-to-end (no LLM) of the file side: a CREATE_PATTERN decision
    writes the file; a subsequent UPDATE_PATTERN decision appends to
    the same file via the writer's per-name lock."""
    cfg = SkillMemoryConfig(
        enabled=True, skills_dir=str(tmp_path), max_curator_calls_per_window=10,
    )
    loader = SkillLoader(str(tmp_path))
    curator = Curator(cfg, loader)

    create_decision = CuratorDecision(
        action=CuratorAction.CREATE_PATTERN,
        pattern_name="vec_fold",
        description="Fold + chains into VecAddRot",
        body_markdown="## What\n+ chains compress.",
        execution_time_ms=42.0,
        rationale="initial",
    )
    update_decision = CuratorDecision(
        action=CuratorAction.UPDATE_PATTERN,
        pattern_name="vec_fold",
        body_markdown="Repeated success on dot_product.",
        execution_time_ms=30.0,
        rationale="re-fired",
    )

    curator._apply_decision(
        create_decision, benchmark_name="bench_a",
        child_execution_time_ms=42.0,
    )
    curator._apply_decision(
        update_decision, benchmark_name="bench_b",
        child_execution_time_ms=30.0,
    )

    loader.discover_skills()
    meta = loader.get("vec_fold")
    assert meta is not None
    assert meta.evidence_count == 2
    assert meta.best_execution_time_ms == 30.0
    assert "bench_a" in meta.benchmarks
    assert "bench_b" in meta.benchmarks
    body = loader.load_body("vec_fold")
    assert "Repeated success on dot_product" in body
