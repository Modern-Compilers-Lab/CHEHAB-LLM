import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from ..config import SOLUTION_SOURCES
from ._evolve_checkpoint import build_checkpoint_payload, find_latest_checkpoint_dir

router = APIRouter(prefix="/api/replay", tags=["replay"])


def _find_agentic_trace(benchmark: str) -> Path | None:
    raw_dir: Path = SOLUTION_SOURCES["3-agentic"]["raw_dir"]
    if not raw_dir.exists():
        return None
    # Require exact boundary: dir names follow the pattern
    # {run}_{seq}_{benchmark}_traces, so insist on _{benchmark}_traces suffix.
    suffix = f"_{benchmark}_traces"
    for candidate in sorted(raw_dir.iterdir()):
        if not candidate.is_dir() or not candidate.name.endswith(suffix):
            continue
        for trace in candidate.rglob("tool_trace.jsonl"):
            return trace
    return None


def _find_evolve_raw(benchmark: str) -> Path | None:
    raw_dir: Path = SOLUTION_SOURCES["4-evolve"]["raw_dir"]
    if not raw_dir.exists():
        return None
    for candidate in raw_dir.iterdir():
        if candidate.is_dir() and candidate.name.endswith(f"_{benchmark}"):
            return candidate
        if candidate.is_dir() and candidate.name == benchmark:
            return candidate
    # Fallback: any directory whose name contains the benchmark
    for candidate in raw_dir.iterdir():
        if candidate.is_dir() and benchmark in candidate.name:
            return candidate
    return None


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


async def _stream_entries(
    entries: list[dict[str, Any]],
    speed: float,
    time_key: str,
    min_delay_s: float = 0.0,
) -> AsyncIterator[dict[str, Any]]:
    prev_ts: float | None = None
    for idx, entry in enumerate(entries):
        ts_raw = entry.get(time_key)
        ts: float | None
        if isinstance(ts_raw, (int, float)):
            ts = float(ts_raw)
        elif isinstance(ts_raw, str):
            try:
                from datetime import datetime
                ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
            except ValueError:
                ts = None
        else:
            ts = None

        delay = min_delay_s
        if prev_ts is not None and ts is not None and speed > 0:
            delta = max(0.0, ts - prev_ts)
            delay = max(min_delay_s, min(delta / speed, 5.0))
        prev_ts = ts if ts is not None else prev_ts

        if delay > 0:
            await asyncio.sleep(delay)
        yield {
            "event": "trace",
            "id": str(idx),
            "data": json.dumps({"index": idx, "total": len(entries), "entry": entry}),
        }
    yield {"event": "done", "data": json.dumps({"total": len(entries)})}


@router.get("/3-agentic/{benchmark}")
async def replay_agentic(
    benchmark: str,
    speed: float = Query(3.0, ge=0.1, le=10000.0),
    min_delay_ms: float = Query(800.0, ge=0.0, le=10000.0),
):
    trace = _find_agentic_trace(benchmark)
    if not trace:
        raise HTTPException(status_code=404, detail=f"No agentic trace for {benchmark}")
    entries = _iter_jsonl(trace)
    return EventSourceResponse(_stream_entries(entries, speed, "ts", min_delay_s=min_delay_ms / 1000))


@router.get("/4-evolve/{benchmark}")
async def replay_evolve(
    benchmark: str,
    speed: float = Query(50.0, ge=0.1, le=10000.0),
    min_delay_ms: float = Query(0.0, ge=0.0, le=10000.0),
):
    raw = _find_evolve_raw(benchmark)
    if not raw:
        raise HTTPException(status_code=404, detail=f"No evolve raw data for {benchmark}")
    trace_path = raw / SOLUTION_SOURCES["4-evolve"]["trace_file"]
    if not trace_path.exists():
        raise HTTPException(status_code=404, detail=f"No trace file at {trace_path}")
    entries = _iter_jsonl(trace_path)
    return EventSourceResponse(_stream_entries(entries, speed, "timestamp", min_delay_s=min_delay_ms / 1000))


@router.get("/4-evolve/{benchmark}/summary")
def evolve_summary(benchmark: str) -> dict[str, Any]:
    raw = _find_evolve_raw(benchmark)
    if not raw:
        raise HTTPException(status_code=404, detail=f"No evolve raw data for {benchmark}")
    summary_path = raw / SOLUTION_SOURCES["4-evolve"]["summary_file"]
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="No summary file")
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/4-evolve/{benchmark}/checkpoint")
def evolve_checkpoint(benchmark: str) -> dict[str, Any]:
    """Return the latest checkpoint data in visualizer-compatible format."""
    raw = _find_evolve_raw(benchmark)
    if not raw:
        raise HTTPException(status_code=404, detail=f"No evolve raw data for {benchmark}")
    latest = find_latest_checkpoint_dir(raw / "checkpoints")
    if latest is None:
        return {"archive": [], "nodes": [], "edges": []}
    return build_checkpoint_payload(latest)
