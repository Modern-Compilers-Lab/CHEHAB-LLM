"""Server-Sent Events primitive for streaming PydanticAI agent runs.

Wire protocol
-------------

Each stream is a sequence of SSE events with JSON payloads. Event types:

- ``start``       - lifecycle; payload carries ``request_id`` and ``agent``.
- ``thinking``    - reasoning-delta token. payload: ``{"delta": "..."}``.
- ``token``       - user-visible output delta. payload: ``{"delta": "..."}``.
- ``tool_call``   - agent initiated a tool call. payload:
  ``{"id": "t1", "tool": "...", "args": {...}}``.
- ``tool_result`` - tool returned. payload:
  ``{"id": "t1", "result": ..., "error": null | "..."}``.
- ``error``       - non-fatal error visible to the UI. payload:
  ``{"message": "...", "kind": "provider_error" | "cancel" | "unknown"}``.
- ``done``        - terminal event. payload: ``{"reason": "completed" | "cancelled" | "error"}``.

The stream always ends with exactly one ``done`` event (or a socket close on
abrupt disconnect). Clients should treat the absence of ``done`` as an
anomalous termination and reconnect / surface a warning.

Cancellation
------------

Two channels:

1. Client ``AbortController`` closes the fetch; the generator sees
   ``request.is_disconnected()`` on its next poll and exits the async
   context that runs PydanticAI, which propagates cancellation into the
   provider connection.
2. A separate ``POST /api/agent/stream/cancel?request_id=...`` sets a flag
   in the in-process cancel registry that the generator checks. Useful
   when a buffered proxy delays the client disconnect.

The registry is keyed by ``request_id`` (client-supplied or server-
generated UUID). It lives in-process (single FastAPI worker). For
multi-worker deployments, either pin streaming to one worker or swap the
registry backend for Redis pub/sub - the API surface (``register`` /
``cancel`` / ``cleanup``) is the abstraction boundary.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable

from .sessions import RecordRequest, SessionRecorder

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cancel registry
# ---------------------------------------------------------------------------


@dataclass
class _StreamHandle:
    request_id: str
    created_at: float
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    agent: str = "unknown"


class StreamRegistry:
    """In-process registry of active stream handles keyed by request_id."""

    def __init__(self, *, max_age_seconds: float = 1800.0) -> None:
        self._handles: dict[str, _StreamHandle] = {}
        self._lock = asyncio.Lock()
        self._max_age_seconds = max_age_seconds

    async def register(self, *, agent: str, request_id: str | None = None) -> _StreamHandle:
        rid = request_id or str(uuid.uuid4())
        handle = _StreamHandle(request_id=rid, created_at=time.time(), agent=agent)
        async with self._lock:
            await self._gc_locked()
            self._handles[rid] = handle
        return handle

    async def cancel(self, request_id: str) -> bool:
        async with self._lock:
            handle = self._handles.get(request_id)
            if handle is None:
                return False
            handle.cancel_event.set()
            return True

    async def release(self, request_id: str) -> None:
        async with self._lock:
            self._handles.pop(request_id, None)

    async def _gc_locked(self) -> None:
        cutoff = time.time() - self._max_age_seconds
        stale = [rid for rid, h in self._handles.items() if h.created_at < cutoff]
        for rid in stale:
            self._handles.pop(rid, None)

    async def snapshot(self) -> list[dict[str, Any]]:
        async with self._lock:
            return [
                {
                    "request_id": h.request_id,
                    "agent": h.agent,
                    "age_seconds": round(time.time() - h.created_at, 2),
                    "cancelled": h.cancel_event.is_set(),
                }
                for h in self._handles.values()
            ]


registry = StreamRegistry()


# ---------------------------------------------------------------------------
# SSE formatting
# ---------------------------------------------------------------------------


def sse_event(event: str, data: Any) -> bytes:
    """Format one SSE message. Returns bytes ready for a StreamingResponse.

    We prepend a single ``:keepalive`` comment-frame on a fixed cadence via
    :func:`stream_iter`; here we only format application events.
    """
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


def sse_keepalive() -> bytes:
    return b": ping\n\n"


# ---------------------------------------------------------------------------
# Stream driver
# ---------------------------------------------------------------------------


EventProducer = Callable[[asyncio.Event], AsyncIterator[tuple[str, Any]]]
"""Async iterator that yields ``(event_name, payload)`` tuples.

Receives a :class:`asyncio.Event` that is set when cancellation is requested.
Producers MUST check the event between operations (e.g. between tokens or
tool-call boundaries) and return gracefully when it is set.
"""


async def stream_iter(
    *,
    agent_name: str,
    request_id: str | None,
    produce: EventProducer,
    is_client_disconnected: Callable[[], Awaitable[bool]] | None = None,
    keepalive_seconds: float = 15.0,
    record: RecordRequest | None = None,
) -> AsyncIterator[bytes]:
    """Drive one SSE stream end-to-end.

    Handles:
      - lifecycle (``start`` / ``done``),
      - keepalive comment frames so intermediate proxies don't close idle
        connections,
      - cancellation via the registry OR client disconnect,
      - conversion of provider errors into a ``error`` + terminal ``done``
        event rather than raising out of the generator (raising mid-stream
        produces an ugly socket-level reset for the client),
      - optional persistence of every event to ``results/sessions/{solution}/
        {run_id}/`` when ``record`` is supplied. Recording failures are
        logged but never break the live stream.
    """
    handle = await registry.register(agent=agent_name, request_id=request_id)
    rid = handle.request_id
    recorder: SessionRecorder | None = None
    if record is not None:
        try:
            recorder = SessionRecorder(
                solution=record.solution, agent=agent_name, request=record
            )
            await recorder.begin()
        except Exception:  # noqa: BLE001
            log.exception("session recorder failed to start; continuing without history")
            recorder = None
    start_payload: dict[str, Any] = {"request_id": rid, "agent": agent_name}
    if recorder is not None:
        start_payload["session_id"] = recorder.run_id
        start_payload["solution"] = recorder.meta.solution
    yield sse_event("start", start_payload)
    if recorder is not None:
        await _record(recorder, "start", start_payload)
    last_sent = time.monotonic()
    reason = "completed"
    pending: asyncio.Task[tuple[str, Any]] | None = None
    try:
        producer = produce(handle.cancel_event)
        while True:
            # One persistent next-event task; reused across keepalive ticks so
            # we never cancel a producer mid-yield.
            if pending is None:
                pending = asyncio.create_task(_anext(producer))
            wait_for = keepalive_seconds - (time.monotonic() - last_sent)
            if wait_for <= 0:
                wait_for = keepalive_seconds
            done, _ = await asyncio.wait(
                {pending}, timeout=wait_for, return_when=asyncio.FIRST_COMPLETED
            )
            if pending not in done:
                # Keepalive tick - leave `pending` intact for next iteration.
                if handle.cancel_event.is_set():
                    reason = "cancelled"
                    break
                if is_client_disconnected and await is_client_disconnected():
                    handle.cancel_event.set()
                    reason = "cancelled"
                    break
                yield sse_keepalive()
                last_sent = time.monotonic()
                continue
            # Event (or StopAsyncIteration) arrived; consume the task.
            try:
                event_name, payload = pending.result()
            except StopAsyncIteration:
                pending = None
                break
            pending = None
            yield sse_event(event_name, payload)
            if recorder is not None:
                await _record(recorder, event_name, payload)
            if event_name == "error":
                reason = "error"
            last_sent = time.monotonic()
            if handle.cancel_event.is_set():
                reason = "cancelled"
                break
            if is_client_disconnected and await is_client_disconnected():
                handle.cancel_event.set()
                reason = "cancelled"
                break
    except asyncio.CancelledError:
        # Uvicorn will cancel us on client disconnect. Emit one final event.
        try:
            yield sse_event("done", {"reason": "cancelled"})
        except Exception:
            pass
        if recorder is not None:
            await _record(recorder, "done", {"reason": "cancelled"})
            try:
                await recorder.finalize(status="cancelled")
            except Exception:  # noqa: BLE001
                log.exception("session recorder failed to finalize on cancel")
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("stream producer crashed")
        yield sse_event(
            "error",
            {"message": str(exc), "kind": exc.__class__.__name__},
        )
        if recorder is not None:
            await _record(recorder, "error", {"message": str(exc), "kind": exc.__class__.__name__})
        reason = "error"
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            try:
                await pending
            except (StopAsyncIteration, asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        try:
            await producer.aclose()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        await registry.release(rid)
    yield sse_event("done", {"reason": reason})
    if recorder is not None:
        await _record(recorder, "done", {"reason": reason})
        try:
            await recorder.finalize(status=reason)
        except Exception:  # noqa: BLE001
            log.exception("session recorder failed to finalize")


async def _record(recorder: SessionRecorder, event_name: str, payload: Any) -> None:
    try:
        await recorder.write_event(event_name, payload)
    except Exception:  # noqa: BLE001
        log.exception("session recorder failed to write %s", event_name)


async def _anext(it: AsyncIterator[tuple[str, Any]]) -> tuple[str, Any]:
    return await it.__anext__()
