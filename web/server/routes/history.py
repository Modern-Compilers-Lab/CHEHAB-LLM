"""HTTP surface for the persisted run history.

The :mod:`server.sessions` module captures every streamed run to disk; this
router exposes those records to the web UI:

- ``GET /api/history`` — newest-first list of runs, optionally filtered by
  solution, with pagination.
- ``GET /api/history/{solution}/{run_id}`` — meta for a single run.
- ``GET /api/history/{solution}/{run_id}/events`` — saved SSE event stream
  with no timing delays (instant read-only replay).
- ``DELETE /api/history/{solution}/{run_id}`` — drop one run.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from .. import sessions
from ..stream import sse_event

router = APIRouter(prefix="/api/history", tags=["history"])


_SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@router.get("")
async def list_history(
    solution: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    if limit <= 0 or limit > 500:
        raise HTTPException(status_code=400, detail="limit must be 1..500")
    try:
        rows = sessions.list_sessions(solution=solution, limit=limit, offset=offset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"items": [asdict(m) for m in rows], "limit": limit, "offset": offset}


@router.get("/{solution}/{run_id}")
async def get_history(solution: str, run_id: str) -> dict[str, Any]:
    try:
        meta = sessions.get_session(solution, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if meta is None:
        raise HTTPException(status_code=404, detail="run not found")
    return asdict(meta)


@router.get("/{solution}/{run_id}/events")
async def get_history_events(solution: str, run_id: str) -> StreamingResponse:
    try:
        meta = sessions.get_session(solution, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if meta is None:
        raise HTTPException(status_code=404, detail="run not found")

    async def _gen() -> AsyncIterator[bytes]:
        # Re-emit a synthetic ``start`` so the client's SSE parser warms up
        # the same way as a live stream. The recorded events.jsonl already
        # contains the original ``start`` event, but emitting one with the
        # historical metadata first lets viewers latch on without special
        # casing replay.
        yield sse_event(
            "history_start",
            {
                "run_id": run_id,
                "solution": solution,
                "agent": meta.agent,
                "started_at": meta.started_at,
                "finished_at": meta.finished_at,
                "status": meta.status,
            },
        )
        async for event_name, payload in sessions.stream_saved_events(solution, run_id):
            yield sse_event(event_name, payload)
            # Yield to the event loop so very large traces don't block.
            await asyncio.sleep(0)
        yield sse_event(
            "history_done",
            {"run_id": run_id, "solution": solution, "status": meta.status},
        )

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.delete("/{solution}/{run_id}")
async def delete_history(solution: str, run_id: str) -> dict[str, Any]:
    try:
        ok = sessions.delete_session(solution, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="run not found")
    return {"deleted": True, "run_id": run_id, "solution": solution}
