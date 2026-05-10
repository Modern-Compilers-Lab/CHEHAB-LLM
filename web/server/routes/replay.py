import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from ..config import SOLUTION_SOURCES
from ._evolve_checkpoint import build_checkpoint_payload, find_latest_checkpoint_dir

router = APIRouter(prefix="/api/replay", tags=["replay"])


def _find_agentic_trace(benchmark: str, variant: str | None = None) -> Path | None:
    """Return the tool_trace.jsonl path for *benchmark* under the requested
    variant, or ``None`` if no trace was captured for this combo.

    Two layouts are supported:
      * Claude variants — legacy ``raw_dir`` + ``trace_glob`` (e.g.
        ``<raw_dir>/NNN_<benchmark>_traces/tool_trace.jsonl``).
      * Codex / Haiku / Kimi — new ``logs_dir/<benchmark>/<trace_filename>``
        layout under ``comparaisons_v2/by_variant_logs``."""
    cfg = SOLUTION_SOURCES["3-agentic"]
    variants = cfg.get("variants", {})
    variant_id = variant or cfg.get("default_variant", "claude_with_exec")
    var = variants.get(variant_id, {}) if variants else {}

    # Layout A: comparaisons_v2 logs dir.
    trace_filename = var.get("trace_filename")
    logs_dir = var.get("logs_dir")
    if trace_filename and logs_dir is not None:
        candidate = Path(logs_dir) / benchmark / trace_filename
        if candidate.exists():
            return candidate
        return None

    # Layout B: legacy fhe-agentic raw_dir with NNN_<bench>_traces subdirs.
    raw_dir = var.get("raw_dir")
    trace_glob = var.get("trace_glob")
    if raw_dir is None or trace_glob is None or not Path(raw_dir).exists():
        return None
    suffix = f"_{benchmark}_traces"
    for candidate in sorted(Path(raw_dir).iterdir()):
        if not candidate.is_dir() or not candidate.name.endswith(suffix):
            continue
        for trace in candidate.rglob("tool_trace.jsonl"):
            return trace
    return None


def _evolve_raw_roots(version: str, config: str | None = None) -> list[Path]:
    """Return the source-tree roots to scan for a given (version, config).

    v1 has a single root (``v1_raw_dir``) and ignores config. v2 has one or
    more roots per config (``v2_raw_dirs[config]``); when no config is given
    we default to c3 — the demo-baseline ablation."""
    cfg = SOLUTION_SOURCES["4-evolve"]
    if version == "v1":
        single = cfg.get("v1_raw_dir") or cfg.get("raw_dir")
        return [single] if single else []
    # v2
    v2_roots = cfg.get("v2_raw_dirs", {})
    return list(v2_roots.get(config or "c3", []))


def _find_evolve_raw(
    benchmark: str,
    version: str = "v1",
    config: str | None = None,
) -> Path | None:
    """Locate the run directory for *benchmark* under *version*/*config*.

    Walks every configured source root in order and returns the first
    matching subdirectory. v1 and v2 use slightly different naming (v1
    prefixes ``NNN_``; v2 uses bare benchmark names possibly nested under
    a ``seed_*`` directory), so multiple match strategies are tried."""
    for root in _evolve_raw_roots(version, config):
        if not root.exists():
            continue
        # Exact match (v2 layout: `<root>/<benchmark>/`).
        exact = root / benchmark
        if exact.is_dir():
            return exact
        # v1 layout uses a numeric prefix (`NNN_<benchmark>`).
        for candidate in root.iterdir():
            if not candidate.is_dir():
                continue
            if candidate.name.endswith(f"_{benchmark}") or candidate.name == benchmark:
                return candidate
        # Fallback: any directory whose name contains the benchmark.
        for candidate in root.iterdir():
            if candidate.is_dir() and benchmark in candidate.name:
                return candidate
    return None


def _benchmark_name_from_dir(name: str) -> str:
    """Strip v1's ``NNN_`` numeric prefix; leave v2 names alone."""
    head, sep, rest = name.partition("_")
    return rest if sep and head.isdigit() else name


def _list_evolve_benchmarks(version: str, config: str | None = None) -> list[str]:
    """List benchmarks with a cached evolution_trace.jsonl for *(version,
    config)*. Recurses into seed_* subdirs so the nested mcr seed variants
    are discovered."""
    trace_name: str = SOLUTION_SOURCES["4-evolve"]["trace_file"]
    out: set[str] = set()
    for root in _evolve_raw_roots(version, config):
        if not root.exists():
            continue
        for trace in root.rglob(trace_name):
            run_dir = trace.parent
            # Walk up past `seed_*` containers — the benchmark name lives
            # one or two levels above the trace file in those layouts.
            while run_dir != root and run_dir.name.startswith("seed_"):
                run_dir = run_dir.parent
            out.add(_benchmark_name_from_dir(run_dir.name))
    return sorted(out)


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


_AGENTIC_VARIANT_RE = "^(claude_with_exec|claude_no_exec|haiku_no_exec|codex_v3|kimi)$"


@router.get("/3-agentic/{benchmark}")
async def replay_agentic(
    benchmark: str,
    speed: float = Query(3.0, ge=0.1, le=10000.0),
    min_delay_ms: float = Query(800.0, ge=0.0, le=10000.0),
    variant: str | None = Query(None, regex=_AGENTIC_VARIANT_RE),
):
    trace = _find_agentic_trace(benchmark, variant)
    if not trace:
        raise HTTPException(
            status_code=404,
            detail=f"No agentic trace for {benchmark} (variant={variant or 'default'})",
        )
    entries = _iter_jsonl(trace)
    return EventSourceResponse(_stream_entries(entries, speed, "ts", min_delay_s=min_delay_ms / 1000))


_CONFIG_RE = "^(c3|c4|c5|c6|c45|c7)$"


@router.get("/4-evolve/benchmarks")
def evolve_cached_benchmarks(
    version: str = Query("v1", regex="^(v1|v2)$"),
    config: str | None = Query(None, regex=_CONFIG_RE),
) -> dict[str, Any]:
    """List benchmarks with cached evolution traces for the given (version,
    config) combination. ``config`` is only meaningful for v2."""
    return {
        "version": version,
        "config": config,
        "benchmarks": _list_evolve_benchmarks(version, config),
    }


@router.get("/4-evolve/configs")
def evolve_cached_configs(
    version: str = Query("v2", regex="^(v1|v2)$"),
) -> dict[str, Any]:
    """Return the list of v2 ablation configs that have a non-empty
    aggregated results JSON. v1 has no configs."""
    if version != "v2":
        return {"version": version, "configs": []}
    cfg = SOLUTION_SOURCES["4-evolve"]
    out: list[dict[str, Any]] = []
    for label in ("c3", "c4", "c5", "c6", "c45", "c7"):
        path = cfg.get(f"aggregated_v2_{label}")
        if path is None or not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            count = len(data) if isinstance(data, list) else 0
        except (OSError, json.JSONDecodeError):
            count = 0
        out.append({"label": label, "benchmark_count": count})
    return {"version": version, "configs": out}


@router.get("/4-evolve/{benchmark}")
async def replay_evolve(
    benchmark: str,
    version: str = Query("v1", regex="^(v1|v2)$"),
    config: str | None = Query(None, regex=_CONFIG_RE),
    speed: float = Query(50.0, ge=0.1, le=10000.0),
    min_delay_ms: float = Query(0.0, ge=0.0, le=10000.0),
):
    raw = _find_evolve_raw(benchmark, version, config)
    if not raw:
        raise HTTPException(
            status_code=404, detail=f"No evolve {version}/{config or 'default'} raw data for {benchmark}"
        )
    trace_name = SOLUTION_SOURCES["4-evolve"]["trace_file"]
    # The trace may live in the run dir directly OR under a seed_* subdir.
    trace_candidates = [raw / trace_name] + sorted(raw.glob(f"*/{trace_name}"))
    trace_path = next((p for p in trace_candidates if p.exists()), None)
    if trace_path is None:
        raise HTTPException(status_code=404, detail=f"No trace file under {raw}")
    entries = _iter_jsonl(trace_path)
    return EventSourceResponse(_stream_entries(entries, speed, "timestamp", min_delay_s=min_delay_ms / 1000))


@router.get("/4-evolve/{benchmark}/summary")
def evolve_summary(
    benchmark: str,
    version: str = Query("v1", regex="^(v1|v2)$"),
    config: str | None = Query(None, regex=_CONFIG_RE),
) -> dict[str, Any]:
    raw = _find_evolve_raw(benchmark, version, config)
    if not raw:
        raise HTTPException(
            status_code=404, detail=f"No evolve {version}/{config or 'default'} raw data for {benchmark}"
        )
    summary_name = SOLUTION_SOURCES["4-evolve"]["summary_file"]
    summary_candidates = [raw / summary_name] + sorted(raw.glob(f"*/{summary_name}"))
    summary_path = next((p for p in summary_candidates if p.exists()), None)
    if summary_path is None:
        raise HTTPException(status_code=404, detail="No summary file")
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/4-evolve/{benchmark}/checkpoint")
def evolve_checkpoint(
    benchmark: str,
    version: str = Query("v1", regex="^(v1|v2)$"),
    config: str | None = Query(None, regex=_CONFIG_RE),
) -> dict[str, Any]:
    """Return the latest checkpoint data in visualizer-compatible format."""
    raw = _find_evolve_raw(benchmark, version, config)
    if not raw:
        raise HTTPException(
            status_code=404, detail=f"No evolve {version}/{config or 'default'} raw data for {benchmark}"
        )
    latest = find_latest_checkpoint_dir(raw / "checkpoints")
    if latest is None:
        # Try one level deeper (seed_* runs).
        for sub in raw.iterdir():
            if sub.is_dir():
                latest = find_latest_checkpoint_dir(sub / "checkpoints")
                if latest is not None:
                    break
    if latest is None:
        return {"archive": [], "nodes": [], "edges": []}
    return build_checkpoint_payload(latest)
