import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from ..config import SOLUTION_SOURCES
from ._evolve_checkpoint import build_checkpoint_payload, find_latest_checkpoint_dir

router = APIRouter(prefix="/api/replay", tags=["replay"])


def _find_agentic_trace(
    benchmark: str, variant: str | None = None
) -> tuple[Path, str | None] | None:
    """Return the trace path + optional parser hint for *benchmark*.

    Returns ``(path, parser)`` where ``parser`` is ``None`` for native
    ``tool_trace.jsonl`` files, or a parser name (e.g. ``"codex"``,
    ``"kimi"``) for raw stderr.log fallbacks that need text-parsing into
    synthetic entries.

    Layouts:
      * Claude variants — legacy ``raw_dir`` + ``trace_glob``.
      * Codex / Haiku / Kimi — ``logs_dir/<benchmark>/<trace_filename>``.
      * Codex / Kimi (no trace) — fallback to
        ``logs_dir/<benchmark>/<synth_trace_source>`` parsed via
        ``synth_parser``."""
    cfg = SOLUTION_SOURCES["3-agentic"]
    variants = cfg.get("variants", {})
    variant_id = variant or cfg.get("default_variant", "claude_with_exec")
    var = variants.get(variant_id, {}) if variants else {}

    # Layout A: comparaisons_v2 logs dir with a native JSONL trace.
    trace_filename = var.get("trace_filename")
    logs_dir = var.get("logs_dir")
    if trace_filename and logs_dir is not None:
        candidate = Path(logs_dir) / benchmark / trace_filename
        if candidate.exists():
            return candidate, None
        # Fall through to other layouts even if logs_dir is set — could be
        # a partial dataset where the bench has no JSONL but has stderr.

    # Layout A': synthetic trace parsed from stderr.log (codex, kimi).
    synth_source = var.get("synth_trace_source")
    synth_parser = var.get("synth_parser")
    if synth_source and synth_parser and logs_dir is not None:
        candidate = Path(logs_dir) / benchmark / synth_source
        if candidate.exists():
            return candidate, synth_parser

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
            return trace, None
    return None


def _parse_codex_stderr(path: Path) -> list[dict[str, Any]]:
    """Parse codex stderr.log into pseudo tool-trace entries.

    Codex emits a readable log with sections:
        ``codex``\\n<narrative>\\n
        ``exec``\\n<command> in <cwd> succeeded/failed in Xms:\\n<output>\\n
    We synthesize one entry per section so theater can replay the
    chain-of-thought + tool calls. Timestamps are derived from leading
    ISO-8601 lines when present, otherwise we fabricate a monotonic series.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    entries: list[dict[str, Any]] = []
    base_ts = 0.0
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped == "codex":
            # Collect narrative until the next section header.
            body: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() not in ("codex", "exec", "user"):
                body.append(lines[i])
                i += 1
            narrative = "\n".join(body).strip()
            if narrative:
                entries.append(
                    {
                        "ts": f"+{base_ts:.1f}s",
                        "tool": "codex.message",
                        "elapsed_ms": 0,
                        "inputs": {},
                        "output": narrative[:4000],
                        "error": None,
                    }
                )
                base_ts += 1.0
            continue
        if stripped == "exec":
            # Header line: "<cmd> in <cwd> succeeded/failed in Xms:"
            i += 1
            cmd_line = lines[i] if i < len(lines) else ""
            i += 1
            output_lines: list[str] = []
            while i < len(lines) and lines[i].strip() not in ("codex", "exec", "user"):
                output_lines.append(lines[i])
                i += 1
            output = "\n".join(output_lines).strip()
            # Extract command + duration + status from cmd_line.
            cmd = cmd_line
            elapsed_ms = 0
            error: str | None = None
            if " succeeded in " in cmd_line or " failed in " in cmd_line:
                _ok = " succeeded in " in cmd_line
                split_token = " succeeded in " if _ok else " failed in "
                head, _, tail = cmd_line.partition(split_token)
                cmd = head.strip()
                tail_clean = tail.rstrip(":").strip()
                try:
                    if tail_clean.endswith("ms"):
                        elapsed_ms = int(float(tail_clean[:-2]))
                    elif tail_clean.endswith("s"):
                        elapsed_ms = int(float(tail_clean[:-1]) * 1000)
                except ValueError:
                    pass
                if not _ok:
                    error = "exec failed"
            entries.append(
                {
                    "ts": f"+{base_ts:.1f}s",
                    "tool": "exec",
                    "elapsed_ms": elapsed_ms,
                    "inputs": {"command": cmd[:600]},
                    "output": output[:4000] if output else None,
                    "error": error,
                }
            )
            base_ts += max(0.5, elapsed_ms / 1000.0)
            continue
        i += 1
    return entries


def _parse_kimi_stderr(path: Path) -> list[dict[str, Any]]:
    """Parse opencode/kimi stderr.log into pseudo tool-trace entries.

    Kimi's log has a different shape — it uses ANSI ``[0m`` escapes and
    section markers like ``> fhe-tools-only · <model>``, ``→ Skill "..."``,
    and ``$ <command>``. We strip the ANSI bits and emit one entry per
    section similar to ``_parse_codex_stderr``."""
    import re as _re

    text = path.read_text(encoding="utf-8", errors="replace")
    # Strip ANSI escape codes (esc[...m).
    text = _re.sub(r"\x1b\[[0-9;]*m", "", text)
    lines = text.splitlines()
    entries: list[dict[str, Any]] = []
    base_ts = 0.0
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("> "):
            entries.append(
                {
                    "ts": f"+{base_ts:.1f}s",
                    "tool": "kimi.session",
                    "elapsed_ms": 0,
                    "inputs": {},
                    "output": stripped[2:],
                    "error": None,
                }
            )
            base_ts += 0.5
            i += 1
            continue
        if stripped.startswith("→ "):
            entries.append(
                {
                    "ts": f"+{base_ts:.1f}s",
                    "tool": "kimi.skill",
                    "elapsed_ms": 0,
                    "inputs": {},
                    "output": stripped[2:],
                    "error": None,
                }
            )
            base_ts += 0.5
            i += 1
            continue
        if stripped.startswith("$ "):
            cmd_body = [stripped[2:]]
            i += 1
            # Multi-line heredocs / continuations: collect lines until we hit
            # the next section marker or a blank line followed by output.
            while i < len(lines):
                nxt = lines[i].strip()
                if nxt.startswith("$ ") or nxt.startswith("> ") or nxt.startswith("→ "):
                    break
                if nxt == "" and (i + 1 >= len(lines) or not lines[i + 1].startswith(" ")):
                    break
                cmd_body.append(lines[i])
                i += 1
                # Stop once we leave the command and enter output.
                if cmd_body[0].endswith("PYEOF") or "<<" in cmd_body[0]:
                    # Multi-line heredoc — keep collecting until we see PYEOF on
                    # its own line.
                    if nxt == "PYEOF":
                        break
                else:
                    break
            command = cmd_body[0]
            # Collect the output block until the next section marker.
            output_lines: list[str] = []
            while i < len(lines):
                nxt = lines[i].strip()
                if nxt.startswith("$ ") or nxt.startswith("> ") or nxt.startswith("→ "):
                    break
                output_lines.append(lines[i])
                i += 1
            output = "\n".join(output_lines).strip()
            entries.append(
                {
                    "ts": f"+{base_ts:.1f}s",
                    "tool": "exec",
                    "elapsed_ms": 0,
                    "inputs": {"command": command[:600]},
                    "output": output[:4000] if output else None,
                    "error": None,
                }
            )
            base_ts += 1.0
            continue
        i += 1
    return entries


_SYNTH_PARSERS = {
    "codex": _parse_codex_stderr,
    "kimi": _parse_kimi_stderr,
}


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


_AGENTIC_VARIANT_RE = "^(claude_with_exec|claude_no_exec|haiku_no_exec|codex_v3|codex_no_exec|kimi)$"


@router.get("/3-agentic/{benchmark}")
async def replay_agentic(
    benchmark: str,
    speed: float = Query(3.0, ge=0.1, le=10000.0),
    min_delay_ms: float = Query(800.0, ge=0.0, le=10000.0),
    variant: str | None = Query(None, regex=_AGENTIC_VARIANT_RE),
):
    found = _find_agentic_trace(benchmark, variant)
    if not found:
        raise HTTPException(
            status_code=404,
            detail=f"No agentic trace for {benchmark} (variant={variant or 'default'})",
        )
    trace, parser_name = found
    if parser_name and parser_name in _SYNTH_PARSERS:
        entries = _SYNTH_PARSERS[parser_name](trace)
    else:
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
