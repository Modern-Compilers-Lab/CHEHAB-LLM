"""Persistent run history for streamed agent sessions.

Every SSE stream driven by :func:`server.stream.stream_iter` (and the GRPO
proxy in :mod:`server.routes.grpo`) is mirrored to disk under
``results/sessions/{solution}/{run_id}/``:

- ``meta.json``   — written at start, updated when the run finishes.
- ``events.jsonl`` — one ``{"ts", "event", "payload"}`` object per line.

The history feature reads these files via :mod:`server.routes.history` and
the web UI surfaces them in a drawer / detail view. Old runs are pruned
oldest-first per solution to keep disk usage bounded.

Filesystem-only by design: there is no auth layer, the volumes a single
developer produces fit in a flat directory, and JSONL streams cleanly back
to the browser via the existing SSE plumbing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

from .config import RESULTS_DIR

log = logging.getLogger(__name__)

SESSIONS_DIR = RESULTS_DIR / "sessions"
DEFAULT_RETAIN = 200

VALID_SOLUTIONS = {"1-mcp", "2-grpo", "3-agentic", "4-evolve"}


# ---------------------------------------------------------------------------
# Data shape
# ---------------------------------------------------------------------------


@dataclass
class SessionMeta:
    run_id: str
    solution: str
    started_at: float
    finished_at: float | None = None
    status: str = "running"  # running | completed | cancelled | error
    agent: str | None = None  # e.g. "explainer", "optimize_llm", "evolve"
    prompt: str | None = None
    benchmark: str | None = None
    slot_count: int | None = None
    model: str | None = None
    provider: str | None = None
    thread_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    event_count: int = 0


@dataclass
class RecordRequest:
    """What a route hands to ``stream_iter`` to enable history capture."""

    solution: str
    agent: str | None = None
    prompt: str | None = None
    benchmark: str | None = None
    slot_count: int | None = None
    model: str | None = None
    provider: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def _ensure_solution(solution: str) -> str:
    if solution not in VALID_SOLUTIONS:
        raise ValueError(f"unknown solution {solution!r}")
    return solution


def session_dir(solution: str, run_id: str) -> Path:
    return SESSIONS_DIR / _ensure_solution(solution) / run_id


def _meta_path(solution: str, run_id: str) -> Path:
    return session_dir(solution, run_id) / "meta.json"


def _events_path(solution: str, run_id: str) -> Path:
    return session_dir(solution, run_id) / "events.jsonl"


def _write_meta_sync(meta: SessionMeta) -> None:
    d = session_dir(meta.solution, meta.run_id)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(meta), ensure_ascii=False, indent=2))
    tmp.replace(path)


def _append_event_sync(solution: str, run_id: str, event: str, payload: Any) -> None:
    path = _events_path(solution, run_id)
    line = json.dumps(
        {"ts": time.time(), "event": event, "payload": payload},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _read_meta_sync(path: Path) -> SessionMeta | None:
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    try:
        return SessionMeta(**raw)
    except TypeError:
        # Legacy / partial meta — fill defaults from what's present.
        kept = {k: raw[k] for k in raw if k in SessionMeta.__dataclass_fields__}
        try:
            return SessionMeta(**kept)
        except TypeError:
            return None


# ---------------------------------------------------------------------------
# Recorder used by stream_iter
# ---------------------------------------------------------------------------


# A small set of terminal events whose payload is worth pinning into the
# session summary so the history list can show "best metric: 0.94" or the
# chosen expression without having to read events.jsonl.
_SUMMARY_EVENTS = {
    "result",          # 1-mcp optimize-llm
    "evolve_result",   # 4-evolve
    "evolve_baseline", # 4-evolve baseline metadata
    "selection",       # 1-mcp optimize-llm selection
    "baseline",        # 1-mcp optimize-llm baseline
    "provider_result", # 3-agentic terminal
    "provider_session", # 3-agentic resumable thread
}


class SessionRecorder:
    """Tee SSE events to ``events.jsonl`` while the stream is alive.

    One recorder per run. The constructor reserves a ``run_id`` and writes
    the initial ``meta.json`` immediately so the run is discoverable from
    the history list even if the process dies mid-stream. ``write_event``
    appends to ``events.jsonl`` and updates a running summary; ``finalize``
    flips status, sets ``finished_at``, and rewrites ``meta.json``.

    All filesystem I/O hops to a thread to avoid blocking the asyncio loop.
    """

    def __init__(self, *, solution: str, agent: str | None, request: RecordRequest) -> None:
        _ensure_solution(solution)
        self._meta = SessionMeta(
            run_id=str(uuid.uuid4()),
            solution=solution,
            started_at=time.time(),
            agent=agent or request.agent,
            prompt=request.prompt,
            benchmark=request.benchmark,
            slot_count=request.slot_count,
            model=request.model,
            provider=request.provider,
            extra=dict(request.extra),
        )
        self._lock = asyncio.Lock()

    @property
    def run_id(self) -> str:
        return self._meta.run_id

    @property
    def meta(self) -> SessionMeta:
        return self._meta

    async def begin(self) -> None:
        await asyncio.to_thread(_write_meta_sync, self._meta)
        await asyncio.to_thread(prune_oldest, self._meta.solution, DEFAULT_RETAIN)

    async def write_event(self, event_name: str, payload: Any) -> None:
        async with self._lock:
            self._meta.event_count += 1
            self._update_summary(event_name, payload)
            await asyncio.to_thread(
                _append_event_sync,
                self._meta.solution,
                self._meta.run_id,
                event_name,
                payload,
            )

    async def finalize(self, *, status: str) -> None:
        async with self._lock:
            self._meta.status = status
            self._meta.finished_at = time.time()
            await asyncio.to_thread(_write_meta_sync, self._meta)

    def _update_summary(self, event: str, payload: Any) -> None:
        # Capture provider thread_id the first time we see it so the run can
        # be resumed later from the history viewer.
        if event == "provider_session" and isinstance(payload, dict):
            tid = payload.get("thread_id")
            if isinstance(tid, str) and not self._meta.thread_id:
                self._meta.thread_id = tid
                provider = payload.get("provider")
                if isinstance(provider, str) and not self._meta.provider:
                    self._meta.provider = provider
        if event in _SUMMARY_EVENTS and isinstance(payload, dict):
            # Keep the latest summary-worthy event keyed by name; small and
            # bounded since the set itself is small.
            self._meta.summary[event] = _shrink_for_summary(payload)


def _shrink_for_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Trim large fields out of summary so meta.json stays compact."""

    out: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, str) and len(v) > 1024:
            out[k] = v[:1024] + "…"
        elif isinstance(v, (list, dict)) and len(json.dumps(v, default=str)) > 4096:
            out[k] = "<truncated>"
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Public queries (used by the history router)
# ---------------------------------------------------------------------------


def list_sessions(
    *,
    solution: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[SessionMeta]:
    """Return sessions newest-first. ``solution=None`` spans every solution."""

    solutions: list[str]
    if solution is None:
        solutions = sorted(VALID_SOLUTIONS)
    else:
        solutions = [_ensure_solution(solution)]

    rows: list[SessionMeta] = []
    for sol in solutions:
        sol_dir = SESSIONS_DIR / sol
        if not sol_dir.is_dir():
            continue
        for child in sol_dir.iterdir():
            if not child.is_dir():
                continue
            meta = _read_meta_sync(child / "meta.json")
            if meta is None:
                continue
            rows.append(meta)
    rows.sort(key=lambda m: m.started_at, reverse=True)
    return rows[offset : offset + limit]


def get_session(solution: str, run_id: str) -> SessionMeta | None:
    return _read_meta_sync(_meta_path(solution, run_id))


def read_events(solution: str, run_id: str) -> Iterator[tuple[str, Any]]:
    path = _events_path(solution, run_id)
    if not path.exists():
        return iter(())

    def _iter() -> Iterator[tuple[str, Any]]:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ev = obj.get("event")
                if not isinstance(ev, str):
                    continue
                yield ev, obj.get("payload")

    return _iter()


async def stream_saved_events(
    solution: str, run_id: str
) -> AsyncIterator[tuple[str, Any]]:
    """Async wrapper for callers that want to feed SSE responses."""

    for ev, payload in read_events(solution, run_id):
        yield ev, payload
        await asyncio.sleep(0)


def delete_session(solution: str, run_id: str) -> bool:
    d = session_dir(solution, run_id)
    if not d.exists():
        return False
    for p in sorted(d.iterdir(), key=lambda x: x.is_dir()):
        try:
            if p.is_dir():
                for sub in p.iterdir():
                    sub.unlink(missing_ok=True)
                p.rmdir()
            else:
                p.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        d.rmdir()
    except OSError:
        pass
    return True


def prune_oldest(solution: str, max_keep: int) -> int:
    sol_dir = SESSIONS_DIR / _ensure_solution(solution)
    if not sol_dir.is_dir():
        return 0
    candidates: list[tuple[float, Path]] = []
    for child in sol_dir.iterdir():
        if not child.is_dir():
            continue
        meta_file = child / "meta.json"
        try:
            ts = meta_file.stat().st_mtime
        except OSError:
            continue
        candidates.append((ts, child))
    if len(candidates) <= max_keep:
        return 0
    candidates.sort(key=lambda x: x[0])
    drop = candidates[: len(candidates) - max_keep]
    pruned = 0
    for _ts, path in drop:
        try:
            for sub in path.iterdir():
                sub.unlink(missing_ok=True)
            path.rmdir()
            pruned += 1
        except OSError:
            log.warning("prune_oldest: failed to remove %s", path)
    return pruned
