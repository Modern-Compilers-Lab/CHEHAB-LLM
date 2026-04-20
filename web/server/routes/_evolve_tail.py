"""File-based progress plumbing for live fhe-evolve runs.

fhe-evolve has no in-process callback surface — progress is emitted by
writing lines to ``evolution_trace.jsonl`` (one per iteration) and
checkpoint directories under ``checkpoints/`` every N iterations. This
module turns that filesystem activity into async iterators that the
streaming producer in ``evolve_stream.py`` can merge into one SSE feed.

Three primitives:

- :func:`tail_jsonl` — yields parsed JSON objects as they are appended
  to a file. Handles the file-not-yet-created case, multi-byte UTF-8,
  and partial trailing lines.
- :class:`LogQueueHandler` — a ``logging.Handler`` that pushes formatted
  records into an ``asyncio.Queue`` so the producer can surface them
  as ``thinking`` events.
- :func:`watch_checkpoints` — yields ``(iteration, payload)`` tuples as
  new ``checkpoint_*`` directories appear.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, AsyncIterator

from ._evolve_checkpoint import build_checkpoint_payload


_CHECKPOINT_ITER_RE = re.compile(r"^checkpoint_(\d+)$")


async def tail_jsonl(
    path: Path,
    cancel: asyncio.Event,
    *,
    poll_seconds: float = 0.25,
    drain_on_cancel: bool = True,
) -> AsyncIterator[dict[str, Any]]:
    """Yield JSON objects from ``path`` as it grows.

    Waits (polling) for the file to exist. Once open, seeks to end-of-
    last-read and emits every complete line. Lines that fail to parse
    are treated as partial and retried on the next tick — this matches
    fhe-evolve's ``EvolutionTracer`` which flushes one line at a time
    but may be caught mid-write.

    ``drain_on_cancel=True`` performs one last read pass after the
    cancel event fires so the trailing few entries (flushed during
    ``EvolutionTracer.close()``) are not lost. Callers should still
    drain once more after the worker task has ``await``-ed to
    completion to catch any post-cancel flushes.
    """
    while not path.exists():
        if cancel.is_set():
            return
        await asyncio.sleep(poll_seconds)

    offset = 0
    buf = b""
    while True:
        try:
            offset, buf, parsed = await asyncio.to_thread(
                _read_new_lines, path, offset, buf
            )
        except FileNotFoundError:
            # File was deleted underneath us; treat as end-of-stream.
            return
        for obj in parsed:
            yield obj
        if cancel.is_set():
            if drain_on_cancel:
                # One final pass after cancel so trailing flushed lines
                # still land. Best effort — producer runs its own drain
                # after the worker task finishes.
                try:
                    offset, buf, parsed = await asyncio.to_thread(
                        _read_new_lines, path, offset, buf
                    )
                except FileNotFoundError:
                    return
                for obj in parsed:
                    yield obj
            return
        await asyncio.sleep(poll_seconds)


def _read_new_lines(
    path: Path, offset: int, buf: bytes
) -> tuple[int, bytes, list[dict[str, Any]]]:
    """Blocking read of bytes since ``offset``. Returns (new_offset, new_buf, parsed).

    Any trailing incomplete / unparseable line is kept in ``buf`` for the
    next call. Parse errors on non-trailing lines are skipped (logged
    once would be noisy during normal writes; we trust the tracer).
    """
    with path.open("rb") as f:
        f.seek(offset)
        chunk = f.read()
        new_offset = f.tell()
    if not chunk and not buf:
        return new_offset, buf, []
    buf = buf + chunk
    parsed: list[dict[str, Any]] = []
    while True:
        nl = buf.find(b"\n")
        if nl == -1:
            break
        line = buf[:nl]
        buf = buf[nl + 1 :]
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed.append(json.loads(stripped.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            # Malformed non-trailing line — rare; skip without aborting.
            continue
    return new_offset, buf, parsed


class LogQueueHandler(logging.Handler):
    """Push formatted records into an ``asyncio.Queue`` for SSE relay.

    Installed on the ``fhe_evolve`` logger by the producer. Each record
    is formatted with a compact one-line template and queued as a
    ``(level, message)`` tuple. Queue saturation drops records rather
    than blocking the logging thread — UI lag must never stall the
    evolution loop.
    """

    def __init__(self, queue: asyncio.Queue[tuple[str, str]], loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._queue = queue
        self._loop = loop
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
        try:
            msg = self.format(record)
        except Exception:  # noqa: BLE001
            return
        try:
            self._loop.call_soon_threadsafe(self._put_nowait, record.levelname, msg)
        except RuntimeError:
            # Loop closed; nothing to do.
            return

    def _put_nowait(self, level: str, msg: str) -> None:
        try:
            self._queue.put_nowait((level, msg))
        except asyncio.QueueFull:
            # Drop rather than block. UI lag is preferable to evaluator stalls.
            pass


async def watch_checkpoints(
    checkpoints_dir: Path,
    cancel: asyncio.Event,
    *,
    poll_seconds: float = 1.0,
) -> AsyncIterator[tuple[int, dict[str, Any]]]:
    """Yield ``(iteration, payload)`` tuples as new checkpoint dirs appear.

    Payload is the ``CheckpointData``-shaped dict from
    :func:`build_checkpoint_payload`. Emits each checkpoint exactly
    once, ordered by iteration number.
    """
    seen: set[int] = set()
    while not cancel.is_set():
        if checkpoints_dir.exists():
            fresh: list[tuple[int, Path]] = []
            for child in checkpoints_dir.iterdir():
                if not child.is_dir():
                    continue
                m = _CHECKPOINT_ITER_RE.match(child.name)
                if not m:
                    continue
                iteration = int(m.group(1))
                if iteration in seen:
                    continue
                fresh.append((iteration, child))
            fresh.sort(key=lambda x: x[0])
            for iteration, cdir in fresh:
                try:
                    payload = await asyncio.to_thread(build_checkpoint_payload, cdir)
                except Exception:  # noqa: BLE001
                    continue
                if not payload.get("nodes"):
                    # Checkpoint may still be mid-write; retry next tick.
                    continue
                seen.add(iteration)
                yield iteration, payload
        await asyncio.sleep(poll_seconds)
