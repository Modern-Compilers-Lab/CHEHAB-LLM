#!/usr/bin/env python3
"""Run Claude Code agent on VecLang benchmarks and aggregate results into JSON.

Mirrors run_codex_fhe_benchmarks.py but drives the ``claude`` CLI instead of
``codex``.  Each benchmark is sent as a prompt to ``claude``, and the agent's
JSON response is normalized into the same lite-1.0 schema used by the codex
runner so results are directly comparable.

Benchmark source: RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_BENCHMARKS_FILE = Path("./RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt")
DEFAULT_PROMPT_TEMPLATE = Path("./scripts/claude_fhe_optimizer_prompt.txt")
DEFAULT_OUTPUT_JSON = Path("./results/agentic_fhe_optimizer_results.json")
DEFAULT_RAW_DIR = Path("./results/agentic_fhe_optimizer_raw")
DEFAULT_WORKDIR = Path("./chehab-llm/agentic-approach")
DEFAULT_SCHEMA_VERSION = "lite-1.0"


@dataclass(frozen=True)
class BenchmarkCase:
    line_no: int
    name: str
    expression: str


# ---------------------------------------------------------------------------
# Benchmark loading
# ---------------------------------------------------------------------------

def load_benchmarks(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(
                    f"Invalid benchmark line {line_no}: missing ':benchmark_name' suffix."
                )
            expression, name = line.rsplit(":", 1)
            expression = expression.strip()
            name = name.strip()
            if not expression or not name:
                raise ValueError(
                    f"Invalid benchmark line {line_no}: empty expression or benchmark name."
                )
            cases.append(BenchmarkCase(line_no=line_no, name=name, expression=expression))
    return cases


# ---------------------------------------------------------------------------
# Result persistence helpers
# ---------------------------------------------------------------------------

def load_existing_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON array in {path}")
    return [item for item in payload if isinstance(item, dict)]


def write_results(path: Path, results: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def upsert_record(results: list[dict[str, Any]], record: dict[str, Any]) -> None:
    name = (record.get("benchmark_name") or "").strip()
    if not name:
        results.append(record)
        return
    for idx in range(len(results) - 1, -1, -1):
        if (results[idx].get("benchmark_name") or "").strip() == name:
            results[idx] = record
            return
    results.append(record)


def read_existing_names(path: Path) -> set[str]:
    names: set[str] = set()
    for row in load_existing_results(path):
        n = row.get("benchmark_name")
        if isinstance(n, str) and n.strip():
            names.add(n.strip())
    return names


# ---------------------------------------------------------------------------
# JSON extraction from agent output
# ---------------------------------------------------------------------------

def extract_json_payload(text: str) -> tuple[dict[str, Any] | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_message"
    # Strip markdown fences
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped).strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data, None
        return None, "message_is_not_json_object"
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data, None
    return None, "json_parse_failed"


# ---------------------------------------------------------------------------
# Sidecar / expression backfill (mirrors run_codex_fhe_benchmarks.py)
# Allows the agent to write expressions to a file and reference it, removing
# the per-message reply cap that forces inline truncation.
# ---------------------------------------------------------------------------

_EXPRESSION_REF_RE = re.compile(r"^(?P<path>[/\\].+?\.json)#(?P<pointer>[A-Za-z0-9_.\[\]]+)$")

_SIDECAR_NAME_SUFFIXES = (
    "_result.json",
    "_result_verified.json",
    "_validated.json",
    "_optimized.json",
)

_RAW_SEXP_OPS = ("Vec", "VecAdd", "VecMul", "VecMinus", "VecAddRot", "VecMulRot")
_RAW_SEXP_HEAD_RE = re.compile(
    r"^\s*\(\s*(?:" + "|".join(_RAW_SEXP_OPS) + r")\b",
)

_PLACEHOLDER_HINTS = ("same as provided", "stored in", "see ", "written to", "see /")

_CHOSEN_EXPR_RE = re.compile(
    r"Chosen\s+optimized\s+expression\s*:\s*(?P<expr>\(.+?\))\s*\n\s*(?:Verification|Metrics|$)",
    re.DOTALL | re.IGNORECASE,
)


def resolve_expression_reference(value: Any) -> tuple[str | None, bool]:
    if not isinstance(value, str):
        return None, False
    m = _EXPRESSION_REF_RE.match(value.strip())
    if not m:
        return None, False
    path = Path(m.group("path"))
    pointer = m.group("pointer")
    if not path.exists():
        return None, True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None, True
    current: Any = data
    for key in re.split(r"[.\[\]]+", pointer):
        if not key:
            continue
        if isinstance(current, dict):
            current = current.get(key)
        elif isinstance(current, list):
            try:
                current = current[int(key)]
            except (ValueError, IndexError):
                return None, True
        else:
            return None, True
    if isinstance(current, str):
        return current, True
    return None, True


def _looks_like_placeholder(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip()
    if s.startswith("(") and s.endswith(")"):
        return False
    return any(h in s.lower() for h in _PLACEHOLDER_HINTS)


def _candidate_sidecar_paths(benchmark_name: str, search_dirs: list[Path]) -> list[Path]:
    safe = sanitize_filename(benchmark_name)
    name_roots = {benchmark_name, safe}
    paths: list[Path] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        s = p.as_posix()
        if s not in seen:
            seen.add(s)
            paths.append(p)

    for d in search_dirs:
        try:
            if not d.exists():
                continue
        except OSError:
            continue
        for root in name_roots:
            for suffix in _SIDECAR_NAME_SUFFIXES:
                add(d / f"{root}{suffix}")
            subdir = d / f"{root}_vecopt"
            if subdir.is_dir():
                for suffix in _SIDECAR_NAME_SUFFIXES:
                    add(subdir / f"{root}{suffix}")
    return paths


def _load_sidecar_file(path: Path, benchmark_name: str) -> tuple[dict[str, Any], float] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    inner = data.get("benchmark_name") or data.get("benchmark_id")
    if isinstance(inner, str) and inner.strip() and inner != benchmark_name:
        return None
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return data, mtime


def _coerce_to_lite_payload(data: dict[str, Any], benchmark_name: str, source_dir: Path) -> dict[str, Any]:
    if isinstance(data.get("expressions"), dict):
        return data
    if not (isinstance(data.get("baseline"), dict) and isinstance(data.get("optimized"), dict)):
        return data
    optimized = data["optimized"]
    baseline = data["baseline"]
    expr_path_str = optimized.get("expression_path")
    optimized_expr = ""
    if isinstance(expr_path_str, str) and expr_path_str:
        candidate = Path(expr_path_str)
        if not candidate.is_absolute():
            candidate = source_dir / candidate
        if candidate.exists():
            try:
                optimized_expr = candidate.read_text(encoding="utf-8").strip()
            except Exception:
                pass
    metric_keys = ("multiplicative_depth", "expression_depth", "total_operations")
    return {
        "schema_version": "lite-1.0",
        "benchmark_name": benchmark_name,
        "status": _s(data.get("status"), "completed") or "completed",
        "expressions": {"actual_expression": "", "optimized_expression": optimized_expr},
        "metrics": {
            "symbolic": {
                "before": {k: baseline.get(k) for k in metric_keys if k in baseline},
                "after": {k: optimized.get(k) for k in metric_keys if k in optimized},
                "delta": {},
            },
            "execution": {
                "before": {"execution_time_ms": None, "remaining_noise_budget": None},
                "after": {"execution_time_ms": None, "remaining_noise_budget": None},
                "delta": {"execution_time_ms": None, "remaining_noise_budget": None},
            },
        },
        "think": _s(data.get("think")) or _s(data.get("strategy")),
    }


def find_sidecar_payload(benchmark_name: str, search_dirs: list[Path]) -> dict[str, Any] | None:
    matches: list[tuple[float, dict[str, Any], Path]] = []
    for path in _candidate_sidecar_paths(benchmark_name, search_dirs):
        loaded = _load_sidecar_file(path, benchmark_name)
        if loaded is None:
            continue
        data, mtime = loaded
        matches.append((mtime, data, path))
    if not matches:
        return None
    matches.sort(key=lambda x: x[0], reverse=True)
    _, data, path = matches[0]
    return _coerce_to_lite_payload(data, benchmark_name, path.parent)


def _follow_artifact_reference(payload: dict[str, Any], search_dirs: list[Path]) -> dict[str, Any] | None:
    for key in ("result_file", "artifact_path"):
        ref = payload.get(key)
        if not isinstance(ref, str) or not ref.strip():
            continue
        candidate = Path(ref)
        candidates = [candidate] if candidate.is_absolute() else []
        for d in search_dirs:
            candidates.append(d / candidate)
        for path in candidates:
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict):
                return data
    return None


def extract_largest_lite_json(text: str, prefer_benchmark_name: str | None = None) -> dict[str, Any] | None:
    if not text:
        return None
    decoder = json.JSONDecoder()
    best_match: dict[str, Any] | None = None
    best_match_size = 0
    best_any: dict[str, Any] | None = None
    best_any_size = 0
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("expressions"), dict):
            size = end - i
            if size > best_any_size:
                best_any = obj
                best_any_size = size
            if prefer_benchmark_name and obj.get("benchmark_name") == prefer_benchmark_name:
                if size > best_match_size:
                    best_match = obj
                    best_match_size = size
        i = max(i + 1, end)
    if prefer_benchmark_name and best_match is not None:
        return best_match
    if prefer_benchmark_name and best_any is not None:
        inner = best_any.get("benchmark_name")
        if not isinstance(inner, str) or not inner.strip():
            return best_any
        return None
    return best_any


def is_raw_sexp(text: str) -> bool:
    if not isinstance(text, str):
        return False
    head = text.strip()
    if not head.startswith("(") or not head.endswith(")"):
        return False
    return bool(_RAW_SEXP_HEAD_RE.match(head))


def build_lite_from_raw_sexp(benchmark_name: str, actual_expression: str, optimized_expression: str) -> dict[str, Any]:
    return {
        "schema_version": "lite-1.0",
        "benchmark_name": benchmark_name,
        "status": "completed",
        "expressions": {
            "actual_expression": actual_expression,
            "optimized_expression": optimized_expression.strip(),
        },
        "think": "recovered from raw S-expression message",
        "metrics": {
            "symbolic": {"before": {}, "after": {}, "delta": {}},
            "execution": {
                "before": {"execution_time_ms": None, "remaining_noise_budget": None},
                "after": {"execution_time_ms": None, "remaining_noise_budget": None},
                "delta": {"execution_time_ms": None, "remaining_noise_budget": None},
            },
        },
    }


def extract_chosen_optimized_expression(text: str) -> str | None:
    if not isinstance(text, str) or not text:
        return None
    m = _CHOSEN_EXPR_RE.search(text)
    return m.group("expr").strip() if m else None


def backfill_expressions(
    payload: dict[str, Any],
    benchmark_name: str,
    search_dirs: list[Path],
    fallback_actual_expression: str | None = None,
) -> list[str]:
    exprs = payload.get("expressions")
    if not isinstance(exprs, dict):
        exprs = {}
        payload["expressions"] = exprs

    notes: list[str] = []
    _cache: dict[str, dict[str, Any] | None] = {}

    def get(name: str, loader: Any) -> dict[str, Any] | None:
        if name not in _cache:
            _cache[name] = loader()
        return _cache[name]

    def get_artifact() -> dict[str, Any] | None:
        return get("artifact", lambda: _follow_artifact_reference(payload, search_dirs))

    def get_sidecar() -> dict[str, Any] | None:
        return get("sidecar", lambda: find_sidecar_payload(benchmark_name, search_dirs))

    def expression_from(other: dict[str, Any] | None, key: str) -> str | None:
        if not isinstance(other, dict):
            return None
        side_exprs = other.get("expressions")
        if not isinstance(side_exprs, dict):
            return None
        v = side_exprs.get(key)
        return v if isinstance(v, str) and v.strip() else None

    for key in ("actual_expression", "optimized_expression"):
        val = exprs.get(key)
        resolved, was_ref = resolve_expression_reference(val)
        if was_ref and resolved is not None:
            exprs[key] = resolved
            notes.append(f"resolved_ref:{key}")
            continue
        if was_ref or not isinstance(val, str) or not val.strip() or _looks_like_placeholder(val):
            from_artifact = expression_from(get_artifact(), key)
            if from_artifact is not None:
                exprs[key] = from_artifact
                notes.append(f"artifact:{key}")
                continue
            from_sidecar = expression_from(get_sidecar(), key)
            if from_sidecar is not None:
                exprs[key] = from_sidecar
                notes.append(f"sidecar:{key}")
                continue
            if key == "actual_expression" and isinstance(fallback_actual_expression, str) and fallback_actual_expression.strip():
                exprs[key] = fallback_actual_expression.strip()
                notes.append("fallback:actual_expression")

    return notes


# ---------------------------------------------------------------------------
# Normalization into lite-1.0 schema
# ---------------------------------------------------------------------------

def _s(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


def _d(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _f(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _i(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _delta(a: Any, b: Any) -> int | float | None:
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return None
    d = b - a
    return int(d) if isinstance(a, int) and isinstance(b, int) else float(d)


def _ensure_think(text: str) -> str:
    t = text.strip()
    if not t:
        return "<think>no optimization reasoning provided</think>"
    if t.startswith("<think>") and t.endswith("</think>"):
        return t
    return f"<think>{t}</think>"


def normalize_lite(record: dict[str, Any], schema_version: str) -> dict[str, Any]:
    """Normalize a raw record (from agent JSON or existing lite record) to lite-1.0."""

    # If the record already has expressions/metrics (lite payload), normalize in-place
    expressions = _d(record.get("expressions"))
    metrics = _d(record.get("metrics"))

    # If it came from a full actual_formal payload, extract
    formal = _d(record.get("actual_formal"))
    if formal and not expressions:
        # Check if actual_formal is itself a lite payload
        if isinstance(formal.get("expressions"), dict):
            expressions = _d(formal.get("expressions"))
            metrics = _d(formal.get("metrics"))
        else:
            expressions = {
                "actual_expression": _s(formal.get("input_expression")),
                "optimized_expression": _s(formal.get("optimized_expression")),
            }
            sym_before = _d(formal.get("baseline_metrics"))
            sym_after = _d(formal.get("optimized_metrics"))
            sym_delta = {
                "multiplicative_depth": _delta(
                    _i(sym_before.get("multiplicative_depth")),
                    _i(sym_after.get("multiplicative_depth")),
                ),
                "expression_depth": _delta(
                    _i(sym_before.get("expression_depth")),
                    _i(sym_after.get("expression_depth")),
                ),
                "total_operations": _delta(
                    _i(sym_before.get("total_operations")),
                    _i(sym_after.get("total_operations")),
                ),
            }
            exec_after = _d(formal.get("actual_metrics"))
            metrics = {
                "symbolic": {"before": sym_before, "after": sym_after, "delta": sym_delta},
                "execution": {
                    "before": {"execution_time_ms": None, "remaining_noise_budget": None},
                    "after": {
                        "execution_time_ms": _f(exec_after.get("execution_time_ms")),
                        "remaining_noise_budget": _i(exec_after.get("remaining_noise_budget")),
                    },
                    "delta": {
                        "execution_time_ms": None,
                        "remaining_noise_budget": None,
                    },
                },
            }

    # Ensure metrics sub-structure
    symbolic = _d(metrics.get("symbolic"))
    execution = _d(metrics.get("execution"))
    sym_before = _d(symbolic.get("before"))
    sym_after = _d(symbolic.get("after"))
    sym_delta = _d(symbolic.get("delta"))
    if not sym_delta:
        sym_delta = {
            "multiplicative_depth": _delta(
                _i(sym_before.get("multiplicative_depth")),
                _i(sym_after.get("multiplicative_depth")),
            ),
            "expression_depth": _delta(
                _i(sym_before.get("expression_depth")),
                _i(sym_after.get("expression_depth")),
            ),
            "total_operations": _delta(
                _i(sym_before.get("total_operations")),
                _i(sym_after.get("total_operations")),
            ),
        }
    exec_before = _d(execution.get("before"))
    exec_after = _d(execution.get("after"))
    exec_delta = _d(execution.get("delta"))
    if not exec_delta:
        exec_delta = {
            "execution_time_ms": _delta(
                _f(exec_before.get("execution_time_ms")),
                _f(exec_after.get("execution_time_ms")),
            ),
            "remaining_noise_budget": _delta(
                _i(exec_before.get("remaining_noise_budget")),
                _i(exec_after.get("remaining_noise_budget")),
            ),
        }

    think = _s(record.get("think")) or _s(formal.get("think"))

    return {
        "schema_version": schema_version,
        "run_utc": _s(record.get("run_utc")),
        "benchmark_name": _s(record.get("benchmark_name")),
        "attempts": _i(record.get("attempts")),
        "status": _s(record.get("status"), "unknown"),
        "elapsed_seconds": _f(record.get("elapsed_seconds")),
        "expressions": {
            "actual_expression": _s(expressions.get("actual_expression")),
            "optimized_expression": _s(expressions.get("optimized_expression")),
        },
        "think": _ensure_think(think),
        "metrics": {
            "symbolic": {"before": sym_before, "after": sym_after, "delta": sym_delta},
            "execution": {
                "before": {
                    "execution_time_ms": _f(exec_before.get("execution_time_ms")),
                    "remaining_noise_budget": _i(exec_before.get("remaining_noise_budget")),
                },
                "after": {
                    "execution_time_ms": _f(exec_after.get("execution_time_ms")),
                    "remaining_noise_budget": _i(exec_after.get("remaining_noise_budget")),
                },
                "delta": exec_delta,
            },
        },
    }


# ---------------------------------------------------------------------------
# CLI construction and error handling
# ---------------------------------------------------------------------------

def _collect_tool_traces(trace_dir: Path) -> dict[str, Any] | None:
    """Read tool/MCP trace JSONL files and produce a summary for the result record."""
    summary: dict[str, Any] = {"tool_calls": [], "mcp_calls": []}
    tool_counts: dict[str, int] = {}

    for jsonl_name in ("tool_trace.jsonl", "agentic_mcp_trace.jsonl"):
        jsonl_path = trace_dir / jsonl_name
        if not jsonl_path.exists():
            continue
        target = "tool_calls" if "tool_trace" in jsonl_name else "mcp_calls"
        try:
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    summary[target].append(entry)
                    tool_name = entry.get("tool", "unknown")
                    tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
                except json.JSONDecodeError:
                    pass
        except Exception:
            pass

    if not summary["tool_calls"] and not summary["mcp_calls"]:
        return None

    summary["tool_counts"] = tool_counts
    summary["total_tool_calls"] = sum(tool_counts.values())
    return summary


def sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "benchmark"


def reserve_unique_prefix(prefix: Path) -> Path:
    suffixes = (".prompt.txt", ".stdout.log", ".stderr.log", ".message.txt", ".json")
    if not any(prefix.with_suffix(s).exists() for s in suffixes):
        return prefix
    run_no = 2
    while True:
        candidate = prefix.parent / f"{prefix.name}_run{run_no:02d}"
        if not any(candidate.with_suffix(s).exists() for s in suffixes):
            return candidate
        run_no += 1


def build_claude_command(args: argparse.Namespace, message_file: Path) -> list[str]:
    # Claude Code CLI v2+: non-interactive mode uses `claude -p` (print),
    # prompt is read from stdin, output goes to stdout.
    cmd = [args.claude_bin, "-p"]
    # Skip permission prompts so the agent can run tools without interactive approval.
    if args.full_auto:
        cmd.extend(["--permission-mode", "bypassPermissions"])
    # Grant the agent access to the working directory (workdir is also the cwd).
    cmd.extend(["--add-dir", str(args.workdir)])
    if args.model:
        cmd.extend(["--model", args.model])
    cmd.extend(args.extra_arg)
    return cmd


def should_retry(exit_code: int | None, run_error: str | None, stderr_text: str) -> bool:
    if run_error and run_error.startswith("timeout_after_"):
        return True
    if exit_code in (None, 0):
        return False
    text = stderr_text.lower()
    retry_markers = [
        "stream disconnected before completion",
        "error sending request for url",
        "temporarily unavailable",
        "connection reset",
        "timed out",
        "retrying sampling request",
    ]
    return any(marker in text for marker in retry_markers)


def _ensure_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Claude Code agent on VecLang benchmarks and write JSON results.",
    )
    parser.add_argument(
        "--benchmarks-file", type=Path,
        default=DEFAULT_BENCHMARKS_FILE,
        help=f"Benchmark list file (default: {DEFAULT_BENCHMARKS_FILE})",
    )
    parser.add_argument(
        "--prompt-template", type=Path,
        default=DEFAULT_PROMPT_TEMPLATE,
        help=f"Prompt template file (default: {DEFAULT_PROMPT_TEMPLATE})",
    )
    parser.add_argument(
        "--output-json", type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Aggregated JSON output path (default: {DEFAULT_OUTPUT_JSON})",
    )
    parser.add_argument(
        "--raw-dir", type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Per-benchmark raw logs directory (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--workdir", type=Path,
        default=DEFAULT_WORKDIR,
        help="Claude working directory passed to --cd",
    )
    parser.add_argument(
        "--claude-bin", default="claude",
        help="Claude CLI executable (default: claude)",
    )
    parser.add_argument("--model", default=None, help="Optional model passed to claude -m")
    parser.add_argument("--start-line", type=int, default=1, help="1-based line to start from")
    parser.add_argument("--max-benchmarks", type=int, default=None, help="Max benchmarks to run")
    parser.add_argument(
        "--only-benchmark", action="append", default=[],
        help="Run only matching benchmark name(s); repeatable",
    )
    parser.add_argument("--name-regex", default=None, help="Regex filter on benchmark names")
    parser.add_argument(
        "--timeout-seconds", type=int, default=1800,
        help="Per-benchmark timeout (default: 1800)",
    )
    parser.add_argument("--retries", type=int, default=2, help="Retry count (default: 2)")
    parser.add_argument(
        "--retry-backoff-seconds", type=float, default=3.0,
        help="Backoff between retries (default: 3.0)",
    )
    parser.add_argument(
        "--sleep-seconds", type=float, default=0.0,
        help="Delay between benchmarks (default: 0). In parallel mode, used to stagger submissions.",
    )
    parser.add_argument(
        "--parallelism", type=int, default=1,
        help="Max concurrent claude invocations (default: 1, sequential).",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-present benchmarks")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop at first error")
    parser.add_argument("--dry-run", action="store_true", help="Show selected benchmarks and exit")
    parser.add_argument("--skip-git-repo-check", action="store_true")
    full_auto_group = parser.add_mutually_exclusive_group()
    full_auto_group.add_argument(
        "--full-auto", dest="full_auto", action="store_true", default=True,
    )
    full_auto_group.add_argument("--no-full-auto", dest="full_auto", action="store_false")
    parser.add_argument(
        "--extra-arg", action="append", default=[],
        help="Extra argument token for claude exec; repeatable",
    )
    parser.add_argument(
        "--schema-version", default=DEFAULT_SCHEMA_VERSION,
        help=f"Schema version tag (default: {DEFAULT_SCHEMA_VERSION})",
    )
    parser.add_argument(
        "--allow-duplicate-benchmarks", action="store_true",
        help="Append duplicate entries instead of replacing",
    )
    parser.add_argument(
        "--think-char-cap", type=int, default=2000,
        help=(
            "Max character length enforced on the agent's `think` field via the "
            "{think_char_cap} placeholder in the prompt template (default: 2000). "
            "Keeps final-message size small enough to avoid output-token limits."
        ),
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    args.benchmarks_file = args.benchmarks_file.resolve()
    args.prompt_template = args.prompt_template.resolve()
    args.output_json = args.output_json.resolve()
    args.raw_dir = args.raw_dir.resolve()
    args.workdir = args.workdir.resolve()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    try:
        results: list[dict[str, Any]] = load_existing_results(args.output_json)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Normalize existing records
    normalized: list[dict[str, Any]] = []
    for row in results:
        normalized.append(normalize_lite(row, args.schema_version))
    results = normalized
    write_results(args.output_json, results)

    if shutil.which(args.claude_bin) is None:
        print(f"ERROR: '{args.claude_bin}' is not in PATH.", file=sys.stderr)
        return 2

    args.raw_dir.mkdir(parents=True, exist_ok=True)

    for required in (args.benchmarks_file, args.prompt_template):
        if not required.exists():
            print(f"ERROR: Missing required file: {required}", file=sys.stderr)
            return 2

    try:
        all_cases = load_benchmarks(args.benchmarks_file)
    except Exception as exc:
        print(f"ERROR: Failed to parse benchmark file: {exc}", file=sys.stderr)
        return 2

    # Filter cases
    selected = [c for c in all_cases if c.line_no >= args.start_line]
    if args.only_benchmark:
        wanted = set(args.only_benchmark)
        selected = [c for c in selected if c.name in wanted]
    if args.name_regex:
        regex = re.compile(args.name_regex)
        selected = [c for c in selected if regex.search(c.name)]
    if args.skip_existing:
        existing_names = read_existing_names(args.output_json)
        selected = [c for c in selected if c.name not in existing_names]
    if args.max_benchmarks is not None:
        selected = selected[: args.max_benchmarks]

    print(f"Loaded {len(all_cases)} benchmarks, selected {len(selected)} to run.")
    if not selected:
        print("Nothing to run.")
        return 0

    if args.dry_run:
        for idx, case in enumerate(selected, start=1):
            print(f"{idx:03d}. line {case.line_no}: {case.name}")
        return 0

    template = args.prompt_template.read_text(encoding="utf-8")
    total = len(selected)
    state_lock = threading.Lock()

    def run_case(run_idx: int, case: BenchmarkCase) -> tuple[dict[str, Any], str]:
        safe_name = sanitize_filename(case.name)
        base_prefix = args.raw_dir / f"{run_idx:03d}_{case.line_no:04d}_{safe_name}"

        prompt = template.format(
            benchmark_name=case.name,
            expression=case.expression,
            think_char_cap=args.think_char_cap,
        )

        # Reserve filesystem slots under the lock so concurrent workers cannot
        # collide on the same prefix or trace directory.
        with state_lock:
            prefix = reserve_unique_prefix(base_prefix)
            prompt_path = prefix.with_suffix(".prompt.txt")
            prompt_path.write_text(prompt, encoding="utf-8")
            trace_dir = str(prefix.parent / f"{prefix.name}_traces")

        stdout_path = prefix.with_suffix(".stdout.log")
        stderr_path = prefix.with_suffix(".stderr.log")
        message_path = prefix.with_suffix(".message.txt")
        json_path = prefix.with_suffix(".json")

        cmd = build_claude_command(args=args, message_file=message_path)
        print(f"[{run_idx:03d}/{total:03d}] {case.name} (line {case.line_no})")

        run_env = os.environ.copy()
        run_env["AGENTIC_BENCHMARK_NAME"] = case.name
        run_env["AGENTIC_TRACE_DIR"] = trace_dir

        started = time.time()
        exit_code: int | None = None
        run_error: str | None = None
        parsed_payload: dict[str, Any] | None = None
        parse_error: str | None = None
        attempts_run = 0
        last_stdout = ""
        last_stderr = ""

        max_attempts = max(1, args.retries + 1)
        for attempt in range(1, max_attempts + 1):
            attempts_run = attempt
            run_error = None
            exit_code = None
            try:
                proc = subprocess.run(
                    cmd, input=prompt, text=True, capture_output=True,
                    timeout=args.timeout_seconds, cwd=str(args.workdir),
                    env=run_env,
                )
                exit_code = proc.returncode
                last_stdout = _ensure_text(proc.stdout)
                last_stderr = _ensure_text(proc.stderr)
            except subprocess.TimeoutExpired as exc:
                exit_code = None
                run_error = f"timeout_after_{args.timeout_seconds}s"
                last_stdout = _ensure_text(exc.stdout)
                last_stderr = _ensure_text(exc.stderr)
            except Exception as exc:
                run_error = f"subprocess_error:{type(exc).__name__}:{exc}"
                last_stdout = ""
                last_stderr = _ensure_text(exc)

            if not should_retry(exit_code=exit_code, run_error=run_error, stderr_text=last_stderr):
                break
            if attempt < max_attempts:
                delay = args.retry_backoff_seconds * attempt
                print(f"    [{case.name}] transient failure, retrying in {delay:.1f}s (attempt {attempt}/{max_attempts})")
                time.sleep(delay)

        stdout_path.write_text(last_stdout, encoding="utf-8")
        stderr_path.write_text(last_stderr, encoding="utf-8")
        elapsed = time.time() - started

        message_text = ""
        if message_path.exists():
            message_text = message_path.read_text(encoding="utf-8", errors="replace")

        if message_text:
            parsed_payload, parse_error = extract_json_payload(message_text)
        else:
            parse_error = "missing_or_empty_message_file"

        if parsed_payload is None and last_stdout.strip():
            fallback, fallback_err = extract_json_payload(last_stdout)
            if fallback is not None:
                parsed_payload = fallback
                parse_error = None
            elif parse_error == "missing_or_empty_message_file":
                parse_error = f"stdout_fallback_{fallback_err}"

        search_dirs = [args.workdir, Path("/tmp")]

        # Scan stderr/stdout for an embedded lite-1.0 result (agent may cat a sidecar).
        if parsed_payload is None:
            scanned = (
                extract_largest_lite_json(last_stderr, prefer_benchmark_name=case.name)
                or extract_largest_lite_json(last_stdout, prefer_benchmark_name=case.name)
            )
            if scanned is not None:
                parsed_payload = scanned
                parse_error = None

        # Load a sidecar file written by the agent (<name>_result.json etc.).
        if parsed_payload is None:
            sidecar = find_sidecar_payload(case.name, search_dirs)
            if sidecar is not None:
                parsed_payload = sidecar
                parse_error = None

        # Extract 'Chosen optimized expression: (...)' from free-form prose.
        if parsed_payload is None:
            chosen = extract_chosen_optimized_expression(message_text) \
                or extract_chosen_optimized_expression(last_stdout)
            if chosen:
                parsed_payload = build_lite_from_raw_sexp(
                    benchmark_name=case.name,
                    actual_expression=case.expression,
                    optimized_expression=chosen,
                )
                parse_error = None

        # Message is a bare S-expression with no JSON wrapper.
        if parsed_payload is None and is_raw_sexp(message_text):
            parsed_payload = build_lite_from_raw_sexp(
                benchmark_name=case.name,
                actual_expression=case.expression,
                optimized_expression=message_text,
            )
            parse_error = None

        # Resolve '<path>#<pointer>' refs, follow result_file/artifact_path,
        # and backfill missing expression slots from sidecar or input.
        if isinstance(parsed_payload, dict):
            backfill_expressions(
                payload=parsed_payload,
                benchmark_name=case.name,
                search_dirs=search_dirs,
                fallback_actual_expression=case.expression,
            )

        if parsed_payload is not None:
            json_path.write_text(
                json.dumps(parsed_payload, indent=2, ensure_ascii=False), encoding="utf-8",
            )

        status = ""
        if parsed_payload:
            s = parsed_payload.get("status")
            if isinstance(s, str):
                status = s
        if not status:
            if run_error and "timeout" in run_error:
                status = "claude_timeout"
            elif run_error:
                status = "claude_error"
            elif parse_error:
                status = "invalid_json_response"
            elif exit_code and exit_code != 0:
                status = "claude_nonzero_exit"
            else:
                status = "unknown"

        error_parts: list[str] = []
        if run_error:
            error_parts.append(run_error)
        if exit_code not in (None, 0):
            error_parts.append(f"claude_exit_code_{exit_code}")
        if parse_error:
            error_parts.append(parse_error)
        error_text = ";".join(error_parts)

        raw_record: dict[str, Any] = {
            "run_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark_name": case.name,
            "attempts": attempts_run,
            "status": status,
            "elapsed_seconds": round(elapsed, 3),
            "actual_formal": parsed_payload,
        }
        lite = normalize_lite(raw_record, args.schema_version)
        if error_text:
            lite["error"] = error_text

        tool_trace_summary = _collect_tool_traces(Path(trace_dir))
        if tool_trace_summary:
            lite["tool_trace"] = tool_trace_summary

        short = status
        if error_text:
            short += f" ({error_text})"
        print(f"    -> [{case.name}] {short}")

        return lite, error_text

    def commit_record(lite_record: dict[str, Any]) -> None:
        with state_lock:
            if args.allow_duplicate_benchmarks:
                results.append(lite_record)
            else:
                upsert_record(results, lite_record)
            write_results(args.output_json, results)

    parallelism = max(1, args.parallelism)
    stop = False

    if parallelism == 1:
        for run_idx, case in enumerate(selected, start=1):
            lite_record, error_text = run_case(run_idx, case)
            commit_record(lite_record)
            if args.stop_on_error and error_text:
                print("Stopping on error as requested.")
                return 1
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)
    else:
        print(f"Running with parallelism={parallelism}")
        case_iter = iter(enumerate(selected, start=1))
        future_to_case: dict[Any, tuple[int, BenchmarkCase]] = {}
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            def submit_next() -> Any:
                try:
                    run_idx, case = next(case_iter)
                except StopIteration:
                    return None
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
                fut = pool.submit(run_case, run_idx, case)
                future_to_case[fut] = (run_idx, case)
                return fut

            pending: set[Any] = set()
            for _ in range(parallelism):
                fut = submit_next()
                if fut is None:
                    break
                pending.add(fut)

            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    run_idx, case = future_to_case.pop(fut)
                    try:
                        lite_record, error_text = fut.result()
                    except Exception as exc:
                        print(f"ERROR running {case.name}: {exc}", file=sys.stderr)
                        if args.stop_on_error:
                            stop = True
                        continue
                    commit_record(lite_record)
                    if args.stop_on_error and error_text:
                        stop = True
                if not stop:
                    while len(pending) < parallelism:
                        fut = submit_next()
                        if fut is None:
                            break
                        pending.add(fut)
        if stop:
            print("Stopping on error as requested.")
            return 1

    print(f"Finished. JSON written to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())