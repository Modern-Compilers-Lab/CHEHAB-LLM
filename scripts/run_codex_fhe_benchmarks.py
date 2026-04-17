#!/usr/bin/env python3
"""Run Codex CLI on VecLang benchmarks and aggregate results into JSON."""

from __future__ import annotations

import argparse
import json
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
DEFAULT_PROMPT_TEMPLATE = Path("./scripts/codex_fhe_optimizer_prompt.txt")
DEFAULT_OUTPUT_JSON = Path("./results/codex_fhe_optimizer_results.json")
DEFAULT_RAW_DIR = Path("./results/codex_fhe_optimizer_raw")
DEFAULT_WORKDIR = Path("./chehab-llm/agentic-approach")
DEFAULT_SCHEMA_VERSION = "lite-1.0"

CANDIDATE_FIELDS = (
    "candidate_evaluations",
    "candidate_actual_metrics",
    "candidate_actual_comparison",
    "actual_candidate_metrics",
    "actual_candidate_comparison",
)


@dataclass(frozen=True)
class BenchmarkCase:
    line_no: int
    name: str
    expression: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Codex FHE optimizer for each benchmark expression and write JSON results.",
    )
    parser.add_argument(
        "--benchmarks-file",
        type=Path,
        default=DEFAULT_BENCHMARKS_FILE,
        help=f"Path to benchmark list file (default: {DEFAULT_BENCHMARKS_FILE})",
    )
    parser.add_argument(
        "--prompt-template",
        type=Path,
        default=DEFAULT_PROMPT_TEMPLATE,
        help=f"Prompt template file with placeholders (default: {DEFAULT_PROMPT_TEMPLATE})",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Aggregated JSON output path (default: {DEFAULT_OUTPUT_JSON})",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directory for per-benchmark raw logs (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=DEFAULT_WORKDIR,
        help="Codex working directory passed to --cd",
    )
    parser.add_argument(
        "--codex-bin",
        default="codex",
        help="Codex CLI executable (default: codex)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model passed to codex -m",
    )
    parser.add_argument(
        "--start-line",
        type=int,
        default=1,
        help="1-based source line to start from (default: 1)",
    )
    parser.add_argument(
        "--max-benchmarks",
        type=int,
        default=None,
        help="Maximum number of benchmarks to run",
    )
    parser.add_argument(
        "--only-benchmark",
        action="append",
        default=[],
        help="Run only matching benchmark name(s); repeatable",
    )
    parser.add_argument(
        "--name-regex",
        default=None,
        help="Run only benchmark names matching this regex",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=1800,
        help="Per-benchmark codex timeout (default: 1800)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Retry count for transient codex failures (default: 2)",
    )
    parser.add_argument(
        "--retry-backoff-seconds",
        type=float,
        default=3.0,
        help="Base backoff in seconds between retries (default: 3.0)",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Delay between benchmarks (default: 0). In parallel mode, used to stagger submissions.",
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=1,
        help="Max concurrent codex invocations (default: 1, sequential).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip benchmarks already present in output JSON",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop at first benchmark error",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show selected benchmarks and exit without running Codex",
    )
    parser.add_argument(
        "--skip-git-repo-check",
        action="store_true",
        help="Pass --skip-git-repo-check to codex exec",
    )
    full_auto_group = parser.add_mutually_exclusive_group()
    full_auto_group.add_argument(
        "--full-auto",
        dest="full_auto",
        action="store_true",
        default=True,
        help="Pass --full-auto to codex exec (default)",
    )
    full_auto_group.add_argument(
        "--no-full-auto",
        dest="full_auto",
        action="store_false",
        help="Do not pass --full-auto",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra argument token to append to codex exec command; repeatable",
    )
    parser.add_argument(
        "--schema-version",
        default=DEFAULT_SCHEMA_VERSION,
        help=f"Schema version tag for output records (default: {DEFAULT_SCHEMA_VERSION})",
    )
    parser.add_argument(
        "--run-veclang-mode",
        choices=("unknown", "direct", "egraph"),
        default="unknown",
        help="Metadata tag for chehab.run_veclang_expression mode used during this run.",
    )
    parser.add_argument(
        "--normalize-only",
        action="store_true",
        help="Normalize existing output JSON to the canonical schema and exit.",
    )
    parser.add_argument(
        "--allow-duplicate-benchmarks",
        action="store_true",
        help="Append duplicate benchmark entries instead of replacing prior ones.",
    )
    return parser.parse_args()


def load_benchmarks(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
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


def load_existing_results(output_json_path: Path) -> list[dict[str, Any]]:
    if not output_json_path.exists():
        return []
    try:
        payload = json.loads(output_json_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pylint: disable=broad-except
        raise ValueError(f"Failed to parse existing output JSON '{output_json_path}': {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError(
            f"Existing output JSON '{output_json_path}' must be a JSON array of objects."
        )
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(
                f"Existing output JSON '{output_json_path}' has non-object at index {idx}."
            )
        records.append(item)
    return records


def write_results(output_json_path: Path, results: list[dict[str, Any]]) -> None:
    output_json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def dedupe_records_by_benchmark(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    by_name_index: dict[str, int] = {}
    for row in results:
        name = ensure_string(row.get("benchmark_name")).strip()
        if not name:
            deduped.append(row)
            continue
        if name in by_name_index:
            deduped[by_name_index[name]] = row
            continue
        by_name_index[name] = len(deduped)
        deduped.append(row)
    return deduped


def upsert_record_by_benchmark(results: list[dict[str, Any]], record: dict[str, Any]) -> None:
    name = ensure_string(record.get("benchmark_name")).strip()
    if not name:
        results.append(record)
        return
    for idx in range(len(results) - 1, -1, -1):
        existing_name = ensure_string(results[idx].get("benchmark_name")).strip()
        if existing_name == name:
            results[idx] = record
            return
    results.append(record)


def reserve_unique_raw_prefix(prefix: Path) -> Path:
    suffixes = (".prompt.txt", ".stdout.log", ".stderr.log", ".message.txt", ".json")

    def has_collision(candidate: Path) -> bool:
        return any(candidate.with_suffix(suffix).exists() for suffix in suffixes)

    if not has_collision(prefix):
        return prefix

    run_no = 2
    while True:
        candidate = prefix.parent / f"{prefix.name}_run{run_no:02d}"
        if not has_collision(candidate):
            return candidate
        run_no += 1


def read_existing_benchmark_names(output_json_path: Path) -> set[str]:
    names: set[str] = set()
    for row in load_existing_results(output_json_path):
        name = row.get("benchmark_name")
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
    return names


def sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "benchmark"


def extract_json_payload(text: str) -> tuple[dict[str, Any] | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_message"
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped).strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data, None
        return None, "message_is_not_json_object"
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, char in enumerate(stripped):
            if char != "{":
                continue
            try:
                data, _end = decoder.raw_decode(stripped[idx:])
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data, None
        return None, "json_parse_failed"


def extract_largest_lite_json(
    text: str,
    prefer_benchmark_name: str | None = None,
) -> dict[str, Any] | None:
    """Scan text for embedded JSON objects and return the largest lite-1.0-looking
    dict found. Useful when codex cats a sidecar result into stdout/stderr.

    When ``prefer_benchmark_name`` is set, payloads whose inner benchmark_name
    matches are preferred over any other. This guards against parallel runs
    where one worker's stderr captures another worker's JSON.
    """
    if not text:
        return None
    decoder = json.JSONDecoder()
    best_match: dict[str, Any] | None = None
    best_match_size = 0
    best_any: dict[str, Any] | None = None
    best_any_size = 0
    i = 0
    n = len(text)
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
        # Only return an unmatched payload if its name is empty/missing; never
        # return a payload whose benchmark_name refers to a different benchmark.
        inner = best_any.get("benchmark_name")
        if not isinstance(inner, str) or not inner.strip():
            return best_any
        return None
    return best_any


_EXPRESSION_REF_RE = re.compile(r"^(?P<path>[/\\].+?\.json)#(?P<pointer>[A-Za-z0-9_.\[\]]+)$")


def resolve_expression_reference(value: Any) -> tuple[str | None, bool]:
    """If value is a '<abs_path.json>#<dotted.key>' reference, read the file and
    navigate. Returns (resolved_string_or_None, was_reference).
    """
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


_SIDECAR_NAME_SUFFIXES = (
    "_result.json",
    "_result_verified.json",
    "_validated.json",
    "_optimized.json",
)


def _candidate_sidecar_paths(benchmark_name: str, search_dirs: list[Path]) -> list[Path]:
    """Enumerate plausible sidecar JSON paths for a benchmark.

    Covers flat layout (<dir>/<name><suffix>) and codex's _vecopt subdirectory
    layout (<dir>/<name>_vecopt/<name><suffix>).
    """
    safe = sanitize_filename(benchmark_name)
    name_roots = {benchmark_name, safe}
    paths: list[Path] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        s = p.as_posix()
        if s in seen:
            return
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


def _coerce_to_lite_payload(
    data: dict[str, Any],
    benchmark_name: str,
    source_dir: Path,
) -> dict[str, Any]:
    """Convert a non-lite result.json (e.g. ``baseline``/``optimized``/
    ``expression_path`` shape) into a lite-1.0-shaped dict so the existing
    pipeline can consume it. If ``data`` already looks lite, return as-is.
    """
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
                optimized_expr = ""

    metric_keys = ("multiplicative_depth", "expression_depth", "total_operations", "operation_counts")

    def slice_metrics(d: dict[str, Any]) -> dict[str, Any]:
        return {k: d.get(k) for k in metric_keys if k in d}

    return {
        "schema_version": "lite-1.0",
        "benchmark_name": benchmark_name,
        "status": ensure_string(data.get("status"), "completed") or "completed",
        "expressions": {
            "actual_expression": "",
            "optimized_expression": optimized_expr,
        },
        "metrics": {
            "symbolic": {
                "before": slice_metrics(baseline),
                "after": slice_metrics(optimized),
                "delta": {},
            },
            "execution": {
                "before": {"execution_time_ms": None, "remaining_noise_budget": None},
                "after": {"execution_time_ms": None, "remaining_noise_budget": None},
                "delta": {"execution_time_ms": None, "remaining_noise_budget": None},
            },
        },
        "think": ensure_string(data.get("strategy")) or ensure_string(data.get("think")),
    }


def find_sidecar_payload(benchmark_name: str, search_dirs: list[Path]) -> dict[str, Any] | None:
    """Locate a sidecar JSON for ``benchmark_name`` and return it as a lite-1.0
    payload (coercing non-lite shapes when possible).

    Considers extended name suffixes (`_result.json`, `_result_verified.json`,
    `_validated.json`, `_optimized.json`) and the `<name>_vecopt/` subdirectory
    layout codex sometimes uses for large outputs. Picks the most recently
    modified matching file.
    """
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
    """If the parsed payload points at another file via ``result_file`` /
    ``artifact_path``, load that file and return its parsed dict.
    """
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


_RAW_SEXP_OPS = ("Vec", "VecAdd", "VecMul", "VecMinus", "VecAddRot", "VecMulRot")
_RAW_SEXP_HEAD_RE = re.compile(
    r"^\s*\(\s*(?:" + "|".join(_RAW_SEXP_OPS) + r")\b",
)


def is_raw_sexp(text: str) -> bool:
    """True when ``text`` looks like a bare VecLang S-expression (no JSON wrapper)."""
    if not isinstance(text, str):
        return False
    head = text.strip()
    if not head.startswith("(") or not head.endswith(")"):
        return False
    return _RAW_SEXP_HEAD_RE.match(head) is not None


def build_lite_from_raw_sexp(
    benchmark_name: str,
    actual_expression: str,
    optimized_expression: str,
) -> dict[str, Any]:
    """Wrap a raw S-expression message into a minimal lite-1.0 payload."""
    return {
        "schema_version": "lite-1.0",
        "benchmark_name": benchmark_name,
        "status": "completed",
        "expressions": {
            "actual_expression": actual_expression,
            "optimized_expression": optimized_expression.strip(),
        },
        "think": "recovered from raw S-expression message (no JSON wrapper from codex)",
        "metrics": {
            "symbolic": {"before": {}, "after": {}, "delta": {}},
            "execution": {
                "before": {"execution_time_ms": None, "remaining_noise_budget": None},
                "after": {"execution_time_ms": None, "remaining_noise_budget": None},
                "delta": {"execution_time_ms": None, "remaining_noise_budget": None},
            },
        },
    }


_CHOSEN_EXPR_RE = re.compile(
    r"Chosen\s+optimized\s+expression\s*:\s*(?P<expr>\(.+?\))\s*\n\s*(?:Verification|Metrics|$)",
    re.DOTALL | re.IGNORECASE,
)


def extract_chosen_optimized_expression(text: str) -> str | None:
    """Extract '(VecAdd …)' that follows a 'Chosen optimized expression:' header
    in a free-form message. Returns the raw S-expression or None.
    """
    if not isinstance(text, str) or not text:
        return None
    m = _CHOSEN_EXPR_RE.search(text)
    if not m:
        return None
    return m.group("expr").strip()


def backfill_expressions(
    payload: dict[str, Any],
    benchmark_name: str,
    search_dirs: list[Path],
    fallback_actual_expression: str | None = None,
) -> list[str]:
    """Backfill missing/reference expressions in ``payload.expressions``.

    Strategies, in order, per missing/reference expression:
      1. Resolve ``<path>#<pointer>`` in-band reference.
      2. Follow ``payload.result_file`` / ``payload.artifact_path``.
      3. Load a sidecar via :func:`find_sidecar_payload`.
      4. For ``actual_expression``, fall back to ``fallback_actual_expression``
         (typically ``case.expression``).

    Returns a list of short notes describing what was backfilled.
    """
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
        if isinstance(v, str) and v.strip():
            return v
        return None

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


_PLACEHOLDER_HINTS = (
    "same as provided",
    "stored in",
    "see ",
    "written to",
    "see /",
)


def _looks_like_placeholder(value: Any) -> bool:
    """Heuristic: codex sometimes returns prose like 'same as provided input
    expression' or 'stored in <file>' instead of an actual S-expression.
    """
    if not isinstance(value, str):
        return False
    s = value.strip()
    if s.startswith("(") and s.endswith(")"):
        return False
    lowered = s.lower()
    return any(h in lowered for h in _PLACEHOLDER_HINTS)


def nested_dict_value(obj: dict[str, Any] | None, *keys: str) -> Any:
    current: Any = obj
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def ensure_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def ensure_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def ensure_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def ensure_string(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def ensure_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def ensure_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def infer_run_veclang_mode(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return "unknown"
    if "egraph_result" in payload or "egraph_metadata" in payload:
        return "egraph"
    if payload.get("mode") == "veclang_seal_execution":
        return "direct"
    return "unknown"


def normalize_error_info(error_text: str) -> dict[str, str] | None:
    text = error_text.strip()
    if not text:
        return None
    first = text.split(";", 1)[0].strip()
    code = first or "unknown_error"
    lowered = code.lower()
    stage = "unknown"
    if "timeout" in lowered or "exit_code" in lowered:
        stage = "codex_exec"
    elif "json_parse" in lowered or "message" in lowered:
        stage = "response_parse"
    elif "stream_disconnected" in lowered or "network" in lowered:
        stage = "transport"
    elif "mcp" in lowered:
        stage = "mcp"
    return {
        "code": code,
        "message": text,
        "stage": stage,
    }


def normalize_candidate_item(
    item: Any,
    default_id: str,
    source_field: str,
) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {
            "id": default_id,
            "round": None,
            "status": "unknown",
            "execution_time_ms": None,
            "remaining_noise_budget": None,
            "notes": f"Non-object candidate entry from '{source_field}'",
            "source_field": source_field,
        }

    candidate_id = item.get("candidate")
    if not isinstance(candidate_id, str) or not candidate_id:
        name = item.get("name")
        if isinstance(name, str) and name:
            candidate_id = name
        else:
            existing_id = item.get("id")
            if isinstance(existing_id, str) and existing_id:
                candidate_id = existing_id
            else:
                candidate_id = default_id

    round_value = ensure_int_or_none(item.get("round"))
    status = item.get("status")
    if not isinstance(status, str) or not status:
        status = "ok" if item.get("execution_time_ms") is not None else "unknown"

    execution_time_ms = ensure_float_or_none(item.get("execution_time_ms"))
    remaining_noise_budget = ensure_int_or_none(item.get("remaining_noise_budget"))

    extras: dict[str, Any] = {}
    existing_extras = item.get("extras")
    if isinstance(existing_extras, dict):
        unwrapped = dict(existing_extras)
        while True:
            keyset = set(unwrapped.keys())
            if keyset.issubset({"id", "source_field", "extras", "notes"}) and isinstance(unwrapped.get("extras"), dict):
                unwrapped = dict(unwrapped["extras"])
                continue
            break
        if not set(unwrapped.keys()).issubset({"id", "source_field"}):
            extras.update(unwrapped)
    notes = item.get("notes")
    if isinstance(notes, str) and notes:
        extras.setdefault("notes", notes)

    recognized_keys = {
        "candidate",
        "name",
        "id",
        "round",
        "status",
        "execution_time_ms",
        "remaining_noise_budget",
        "source_field",
        "extras",
        "notes",
    }
    for key, value in item.items():
        if key in recognized_keys:
            continue
        extras[key] = value

    normalized_source = item.get("source_field")
    if not isinstance(normalized_source, str) or not normalized_source:
        normalized_source = source_field

    normalized: dict[str, Any] = {
        "id": candidate_id,
        "round": round_value,
        "status": status,
        "execution_time_ms": execution_time_ms,
        "remaining_noise_budget": remaining_noise_budget,
        "source_field": normalized_source,
    }
    if extras:
        normalized["extras"] = extras
    return normalized


def normalize_candidate_evaluations(formal: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    for field in CANDIDATE_FIELDS:
        value = formal.get(field)
        if isinstance(value, list):
            for idx, item in enumerate(value, start=1):
                candidates.append(
                    normalize_candidate_item(
                        item=item,
                        default_id=f"{field}_{idx}",
                        source_field=field,
                    )
                )
            continue
        if isinstance(value, dict):
            for key, node in value.items():
                if isinstance(node, list):
                    for idx, item in enumerate(node, start=1):
                        merged = item if isinstance(item, dict) else {"value": item}
                        if "candidate" not in merged and "name" not in merged:
                            merged = {**merged, "candidate": key}
                        candidates.append(
                            normalize_candidate_item(
                                item=merged,
                                default_id=f"{key}_{idx}",
                                source_field=field,
                            )
                        )
                    continue
                if isinstance(node, dict):
                    merged = dict(node)
                    if "candidate" not in merged and "name" not in merged:
                        merged["candidate"] = key
                    candidates.append(
                        normalize_candidate_item(
                            item=merged,
                            default_id=key,
                            source_field=field,
                        )
                    )
                    continue
                candidates.append(
                    normalize_candidate_item(
                        item={"candidate": key, "value": node},
                        default_id=key,
                        source_field=field,
                    )
                )

    for baseline_field in ("baseline_actual_metrics", "actual_baseline_metrics"):
        baseline_metrics = formal.get(baseline_field)
        if isinstance(baseline_metrics, dict):
            merged = dict(baseline_metrics)
            if "candidate" not in merged and "name" not in merged:
                merged["candidate"] = "baseline"
            candidates.append(
                normalize_candidate_item(
                    item=merged,
                    default_id="baseline",
                    source_field=baseline_field,
                )
            )

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for candidate in candidates:
        signature = (
            candidate.get("id"),
            candidate.get("round"),
            candidate.get("status"),
            candidate.get("execution_time_ms"),
            candidate.get("remaining_noise_budget"),
        )
        if signature in seen:
            continue
        seen.add(signature)
        deduped.append(candidate)
    return deduped


def normalize_actual_formal(payload: Any, benchmark_name: str) -> dict[str, Any]:
    formal = ensure_dict(payload)
    benchmark_id = formal.get("benchmark_id")
    if not isinstance(benchmark_id, str) or not benchmark_id.strip():
        benchmark_id = benchmark_name

    normalized: dict[str, Any] = {
        "status": ensure_string(formal.get("status"), "unknown"),
        "benchmark_id": benchmark_id,
        "input_expression": ensure_string(formal.get("input_expression")),
        "optimized_expression": ensure_string(formal.get("optimized_expression")),
        "baseline_metrics": ensure_dict(formal.get("baseline_metrics")),
        "optimized_metrics": ensure_dict(formal.get("optimized_metrics")),
        "delta": ensure_dict(formal.get("delta")),
        "transformation_trace": ensure_list(formal.get("transformation_trace")),
        "equivalence_report": ensure_dict(formal.get("equivalence_report")),
        "evaluation_mode": ensure_string(formal.get("evaluation_mode"), "unknown"),
        "mcp_tools_used": ensure_list(formal.get("mcp_tools_used")),
        "actual_metrics": ensure_dict(formal.get("actual_metrics")),
        "candidate_evaluations": normalize_candidate_evaluations(formal),
    }

    canonical_keys = {
        "status",
        "benchmark_id",
        "input_expression",
        "optimized_expression",
        "baseline_metrics",
        "optimized_metrics",
        "delta",
        "transformation_trace",
        "equivalence_report",
        "evaluation_mode",
        "mcp_tools_used",
        "actual_metrics",
        *CANDIDATE_FIELDS,
        "baseline_actual_metrics",
        "actual_baseline_metrics",
    }
    extensions: dict[str, Any] = {}
    for key, value in formal.items():
        if key in canonical_keys:
            continue
        extensions[key] = value
    if extensions:
        normalized["extensions"] = extensions

    return normalized


def get_git_commit(repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    return commit if commit else None


def normalize_record(
    record: dict[str, Any],
    schema_version: str,
    default_runner_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    benchmark_name = ensure_string(record.get("benchmark_name"))
    formal = normalize_actual_formal(record.get("actual_formal"), benchmark_name=benchmark_name)

    runner_metadata = ensure_dict(record.get("runner_metadata"))
    if default_runner_metadata:
        for key, value in default_runner_metadata.items():
            runner_metadata.setdefault(key, value)
    current_mode = ensure_string(runner_metadata.get("run_veclang_mode"), "unknown")
    if current_mode == "unknown":
        inferred_mode = infer_run_veclang_mode(ensure_dict(record.get("actual_formal")))
        if inferred_mode != "unknown":
            runner_metadata["run_veclang_mode"] = inferred_mode
        else:
            runner_metadata.setdefault("run_veclang_mode", current_mode)
    if "mcp_server_commit" not in runner_metadata:
        runner_metadata["mcp_server_commit"] = None

    error_text = ensure_string(record.get("error"))

    normalized = dict(record)
    normalized["schema_version"] = schema_version
    normalized["status"] = ensure_string(record.get("status"), formal.get("status", "unknown"))
    normalized["error"] = error_text
    normalized["error_info"] = normalize_error_info(error_text)
    normalized["actual_formal"] = formal
    normalized["runner_metadata"] = runner_metadata
    normalized["artifacts"] = {
        "prompt_path": ensure_string(record.get("raw_prompt_path")),
        "stdout_path": ensure_string(record.get("raw_stdout_path")),
        "stderr_path": ensure_string(record.get("raw_stderr_path")),
        "message_path": ensure_string(record.get("raw_message_path")),
        "json_path": ensure_string(record.get("raw_json_path")),
    }
    return normalized


def validate_normalized_record(record: dict[str, Any]) -> None:
    required_top = {
        "schema_version",
        "run_utc",
        "benchmark_name",
        "source_line",
        "codex_exit_code",
        "attempts",
        "elapsed_seconds",
        "status",
        "error",
        "error_info",
        "artifacts",
        "runner_metadata",
        "actual_formal",
    }
    missing_top = [key for key in required_top if key not in record]
    if missing_top:
        raise ValueError(f"Missing top-level keys: {missing_top}")

    if not isinstance(record["actual_formal"], dict):
        raise ValueError("actual_formal must be an object")
    formal = record["actual_formal"]
    required_formal = {
        "status",
        "benchmark_id",
        "input_expression",
        "optimized_expression",
        "baseline_metrics",
        "optimized_metrics",
        "delta",
        "transformation_trace",
        "equivalence_report",
        "evaluation_mode",
        "mcp_tools_used",
        "actual_metrics",
        "candidate_evaluations",
    }
    missing_formal = [key for key in required_formal if key not in formal]
    if missing_formal:
        raise ValueError(f"Missing actual_formal keys: {missing_formal}")
    if not isinstance(formal["candidate_evaluations"], list):
        raise ValueError("actual_formal.candidate_evaluations must be a list")


def compute_delta_value(before: Any, after: Any) -> int | float | None:
    if isinstance(before, bool) or isinstance(after, bool):
        return None
    if not isinstance(before, (int, float)) or not isinstance(after, (int, float)):
        return None
    delta = after - before
    if isinstance(before, int) and isinstance(after, int):
        return int(delta)
    return float(delta)


def normalize_execution_metrics(metrics: Any) -> dict[str, float | int | None]:
    payload = ensure_dict(metrics)
    return {
        "execution_time_ms": ensure_float_or_none(payload.get("execution_time_ms")),
        "remaining_noise_budget": ensure_int_or_none(payload.get("remaining_noise_budget")),
    }


def normalize_symbolic_delta(before: dict[str, Any], after: dict[str, Any], current_delta: Any) -> dict[str, int | float | None]:
    delta = ensure_dict(current_delta)
    md_before = ensure_int_or_none(before.get("multiplicative_depth"))
    md_after = ensure_int_or_none(after.get("multiplicative_depth"))
    ed_before = ensure_int_or_none(before.get("expression_depth"))
    ed_after = ensure_int_or_none(after.get("expression_depth"))
    ops_before = ensure_int_or_none(before.get("total_operations"))
    ops_after = ensure_int_or_none(after.get("total_operations"))
    return {
        "multiplicative_depth": ensure_int_or_none(delta.get("multiplicative_depth"))
        if ensure_int_or_none(delta.get("multiplicative_depth")) is not None
        else compute_delta_value(md_before, md_after),
        "expression_depth": ensure_int_or_none(delta.get("expression_depth"))
        if ensure_int_or_none(delta.get("expression_depth")) is not None
        else compute_delta_value(ed_before, ed_after),
        "total_operations": ensure_int_or_none(delta.get("total_operations"))
        if ensure_int_or_none(delta.get("total_operations")) is not None
        else compute_delta_value(ops_before, ops_after),
    }


def pick_baseline_execution_metrics(formal: dict[str, Any]) -> dict[str, float | int | None]:
    candidates = ensure_list(formal.get("candidate_evaluations"))

    def normalized_candidate_metrics(item: Any) -> dict[str, float | int | None] | None:
        if not isinstance(item, dict):
            return None
        return {
            "execution_time_ms": ensure_float_or_none(item.get("execution_time_ms")),
            "remaining_noise_budget": ensure_int_or_none(item.get("remaining_noise_budget")),
        }

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        candidate_id = ensure_string(candidate.get("id")).strip().lower()
        source = ensure_string(candidate.get("source_field")).strip().lower()
        if candidate_id == "baseline" or source in {"baseline_actual_metrics", "actual_baseline_metrics"}:
            picked = normalized_candidate_metrics(candidate)
            if picked is not None:
                return picked

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        candidate_id = ensure_string(candidate.get("id")).strip().lower()
        if "baseline" in candidate_id:
            picked = normalized_candidate_metrics(candidate)
            if picked is not None:
                return picked

    return {"execution_time_ms": None, "remaining_noise_budget": None}


def ensure_think_tag(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "<think>no optimization reasoning provided</think>"
    if stripped.startswith("<think>") and stripped.endswith("</think>"):
        return stripped
    return f"<think>{stripped}</think>"


def is_lite_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    return isinstance(payload.get("expressions"), dict) and isinstance(payload.get("metrics"), dict)


def build_lite_record_from_lite_payload(
    payload: dict[str, Any],
    *,
    schema_version: str,
    run_utc: str,
    benchmark_name: str,
    attempts: int | None,
    status: str,
    elapsed_seconds: float | None,
) -> dict[str, Any]:
    # Always trust the runner's benchmark_name — under parallelism a payload
    # scraped from stderr/stdout may belong to a different benchmark.
    seed = {
        "schema_version": ensure_string(payload.get("schema_version"), schema_version),
        "run_utc": run_utc,
        "benchmark_name": benchmark_name,
        "attempts": attempts,
        "status": ensure_string(payload.get("status"), status) or status,
        "elapsed_seconds": elapsed_seconds,
        "expressions": ensure_dict(payload.get("expressions")),
        "think": ensure_string(payload.get("think")),
        "metrics": ensure_dict(payload.get("metrics")),
    }
    return normalize_existing_lite_record(record=seed, schema_version=schema_version)


def build_think_from_formal(record: dict[str, Any], formal: dict[str, Any]) -> str:
    explicit = ensure_string(record.get("think")) or ensure_string(formal.get("think"))
    if explicit:
        return ensure_think_tag(explicit)

    trace = ensure_list(formal.get("transformation_trace"))
    fragments: list[str] = []
    for node in trace[:3]:
        if not isinstance(node, dict):
            continue
        step = ensure_int_or_none(node.get("step"))
        change = ensure_string(node.get("change")).strip()
        rationale = ensure_string(node.get("rationale")).strip()
        rejected = ensure_string(node.get("rejected_alternative")).strip()
        parts: list[str] = []
        if step is not None:
            parts.append(f"step {step}")
        if change:
            parts.append(change)
        if rationale:
            parts.append(f"why: {rationale}")
        if rejected:
            parts.append(f"rejected: {rejected}")
        if parts:
            fragments.append("; ".join(parts))
    if fragments:
        return ensure_think_tag(" | ".join(fragments))

    status = ensure_string(formal.get("status"), ensure_string(record.get("status"), "unknown"))
    return ensure_think_tag(f"optimization run finished with status {status}")


def build_lite_record_from_full(record: dict[str, Any], schema_version: str) -> dict[str, Any]:
    formal = ensure_dict(record.get("actual_formal"))
    benchmark_name = ensure_string(record.get("benchmark_name")).strip() or ensure_string(formal.get("benchmark_id")).strip()
    symbolic_before = ensure_dict(formal.get("baseline_metrics"))
    symbolic_after = ensure_dict(formal.get("optimized_metrics"))
    symbolic_delta = normalize_symbolic_delta(
        before=symbolic_before,
        after=symbolic_after,
        current_delta=formal.get("delta"),
    )

    execution_before = pick_baseline_execution_metrics(formal)
    execution_after = normalize_execution_metrics(formal.get("actual_metrics"))
    execution_delta = {
        "execution_time_ms": compute_delta_value(
            execution_before.get("execution_time_ms"),
            execution_after.get("execution_time_ms"),
        ),
        "remaining_noise_budget": compute_delta_value(
            execution_before.get("remaining_noise_budget"),
            execution_after.get("remaining_noise_budget"),
        ),
    }

    return {
        "schema_version": schema_version,
        "run_utc": ensure_string(record.get("run_utc")),
        "benchmark_name": benchmark_name,
        "attempts": ensure_int_or_none(record.get("attempts")),
        "status": ensure_string(record.get("status"), ensure_string(formal.get("status"), "unknown")),
        "elapsed_seconds": ensure_float_or_none(record.get("elapsed_seconds")),
        "expressions": {
            "actual_expression": ensure_string(formal.get("input_expression")),
            "optimized_expression": ensure_string(formal.get("optimized_expression")),
        },
        "think": build_think_from_formal(record=record, formal=formal),
        "metrics": {
            "symbolic": {
                "before": symbolic_before,
                "after": symbolic_after,
                "delta": symbolic_delta,
            },
            "execution": {
                "before": execution_before,
                "after": execution_after,
                "delta": execution_delta,
            },
        },
    }


def normalize_existing_lite_record(record: dict[str, Any], schema_version: str) -> dict[str, Any]:
    benchmark_name = ensure_string(record.get("benchmark_name"))
    expressions = ensure_dict(record.get("expressions"))
    metrics = ensure_dict(record.get("metrics"))
    symbolic = ensure_dict(metrics.get("symbolic"))
    execution = ensure_dict(metrics.get("execution"))

    symbolic_before = ensure_dict(symbolic.get("before"))
    symbolic_after = ensure_dict(symbolic.get("after"))
    symbolic_delta = normalize_symbolic_delta(
        before=symbolic_before,
        after=symbolic_after,
        current_delta=symbolic.get("delta"),
    )

    execution_before = normalize_execution_metrics(execution.get("before"))
    execution_after = normalize_execution_metrics(execution.get("after"))
    execution_delta_raw = ensure_dict(execution.get("delta"))
    execution_delta = {
        "execution_time_ms": ensure_float_or_none(execution_delta_raw.get("execution_time_ms"))
        if ensure_float_or_none(execution_delta_raw.get("execution_time_ms")) is not None
        else compute_delta_value(execution_before.get("execution_time_ms"), execution_after.get("execution_time_ms")),
        "remaining_noise_budget": ensure_int_or_none(execution_delta_raw.get("remaining_noise_budget"))
        if ensure_int_or_none(execution_delta_raw.get("remaining_noise_budget")) is not None
        else compute_delta_value(
            execution_before.get("remaining_noise_budget"),
            execution_after.get("remaining_noise_budget"),
        ),
    }

    return {
        "schema_version": schema_version,
        "run_utc": ensure_string(record.get("run_utc")),
        "benchmark_name": benchmark_name,
        "attempts": ensure_int_or_none(record.get("attempts")),
        "status": ensure_string(record.get("status"), "unknown"),
        "elapsed_seconds": ensure_float_or_none(record.get("elapsed_seconds")),
        "expressions": {
            "actual_expression": ensure_string(expressions.get("actual_expression")),
            "optimized_expression": ensure_string(expressions.get("optimized_expression")),
        },
        "think": ensure_think_tag(ensure_string(record.get("think"))),
        "metrics": {
            "symbolic": {
                "before": symbolic_before,
                "after": symbolic_after,
                "delta": symbolic_delta,
            },
            "execution": {
                "before": execution_before,
                "after": execution_after,
                "delta": execution_delta,
            },
        },
    }


def normalize_lite_record(
    record: dict[str, Any],
    schema_version: str,
    default_runner_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if "actual_formal" in record:
        payload = record.get("actual_formal")
        if is_lite_payload(payload):
            return build_lite_record_from_lite_payload(
                payload=ensure_dict(payload),
                schema_version=schema_version,
                run_utc=ensure_string(record.get("run_utc")),
                benchmark_name=ensure_string(record.get("benchmark_name")),
                attempts=ensure_int_or_none(record.get("attempts")),
                status=ensure_string(record.get("status"), "unknown"),
                elapsed_seconds=ensure_float_or_none(record.get("elapsed_seconds")),
            )
        full_record = normalize_record(
            record=record,
            schema_version=schema_version,
            default_runner_metadata=default_runner_metadata,
        )
        return build_lite_record_from_full(full_record, schema_version=schema_version)
    return normalize_existing_lite_record(record=record, schema_version=schema_version)


def validate_lite_record(record: dict[str, Any]) -> None:
    required_top = {
        "schema_version",
        "run_utc",
        "benchmark_name",
        "attempts",
        "status",
        "elapsed_seconds",
        "expressions",
        "think",
        "metrics",
    }
    missing_top = [key for key in required_top if key not in record]
    if missing_top:
        raise ValueError(f"Missing lite top-level keys: {missing_top}")

    if not isinstance(record["expressions"], dict):
        raise ValueError("expressions must be an object")
    if not isinstance(record["metrics"], dict):
        raise ValueError("metrics must be an object")
    if not isinstance(record["think"], str):
        raise ValueError("think must be a string")
    if not record["think"].startswith("<think>") or not record["think"].endswith("</think>"):
        raise ValueError("think must be wrapped with <think>...</think>")

    expressions = record["expressions"]
    for key in ("actual_expression", "optimized_expression"):
        if key not in expressions:
            raise ValueError(f"expressions missing required key: {key}")
        if not isinstance(expressions[key], str):
            raise ValueError(f"expressions.{key} must be a string")

    metrics = record["metrics"]
    for section in ("symbolic", "execution"):
        if section not in metrics or not isinstance(metrics[section], dict):
            raise ValueError(f"metrics.{section} must be an object")
        for key in ("before", "after", "delta"):
            if key not in metrics[section] or not isinstance(metrics[section][key], dict):
                raise ValueError(f"metrics.{section}.{key} must be an object")


def select_cases(args: argparse.Namespace, all_cases: list[BenchmarkCase]) -> list[BenchmarkCase]:
    selected = [case for case in all_cases if case.line_no >= args.start_line]

    if args.only_benchmark:
        wanted = set(args.only_benchmark)
        selected = [case for case in selected if case.name in wanted]

    if args.name_regex:
        regex = re.compile(args.name_regex)
        selected = [case for case in selected if regex.search(case.name)]

    if args.skip_existing:
        existing_names = read_existing_benchmark_names(args.output_json)
        selected = [case for case in selected if case.name not in existing_names]

    if args.max_benchmarks is not None:
        selected = selected[: args.max_benchmarks]

    return selected


def build_prompt(
    template: str,
    benchmark_name: str,
    expression: str,
) -> str:
    return template.format(
        benchmark_name=benchmark_name,
        expression=expression,
    )


def build_codex_command(
    args: argparse.Namespace,
    message_file: Path,
) -> list[str]:
    cmd = [args.codex_bin, "exec", "--cd", str(args.workdir)]
    if args.full_auto:
        cmd.append("--full-auto")
    if args.skip_git_repo_check:
        cmd.append("--skip-git-repo-check")
    if args.model:
        cmd.extend(["-m", args.model])
    cmd.extend(["-o", str(message_file)])
    cmd.extend(args.extra_arg)
    cmd.append("-")
    return cmd


def classify_stderr(stderr: str) -> str:
    text = stderr.lower()
    if "stream disconnected before completion" in text:
        return "stream_disconnected"
    if "error sending request for url" in text:
        return "network_request_failed"
    if "mcp startup: failed: chehab" in text:
        return "chehab_mcp_start_failed"
    if "no last agent message" in text:
        return "no_last_message"
    return ""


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


def main() -> int:
    args = parse_args()

    # Resolve all filesystem arguments once so subprocess cwd changes do not break paths.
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

    runner_defaults: dict[str, Any] = {
        "codex_workdir": str(args.workdir),
        "run_veclang_mode": args.run_veclang_mode,
    }
    normalized_existing: list[dict[str, Any]] = []
    for row in results:
        normalized_row = normalize_lite_record(
            record=row,
            schema_version=args.schema_version,
            default_runner_metadata=runner_defaults,
        )
        validate_lite_record(normalized_row)
        normalized_existing.append(normalized_row)
    results = normalized_existing
    if not args.allow_duplicate_benchmarks:
        results = dedupe_records_by_benchmark(results)
    write_results(args.output_json, results)

    if args.normalize_only:
        print(f"Normalized existing results only. JSON written to: {args.output_json}")
        return 0

    if shutil.which(args.codex_bin) is None:
        print(f"ERROR: '{args.codex_bin}' is not in PATH.", file=sys.stderr)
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

    try:
        selected_cases = select_cases(args, all_cases)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Loaded {len(all_cases)} benchmarks, selected {len(selected_cases)} to run.")

    if not selected_cases:
        print("Nothing to run.")
        return 0

    if args.dry_run:
        for idx, case in enumerate(selected_cases, start=1):
            print(f"{idx:03d}. line {case.line_no}: {case.name}")
        return 0

    template = args.prompt_template.read_text(encoding="utf-8")
    total = len(selected_cases)
    state_lock = threading.Lock()

    def run_case(run_idx: int, case: BenchmarkCase) -> tuple[dict[str, Any], str]:
        safe_name = sanitize_filename(case.name)
        base_prefix = args.raw_dir / f"{run_idx:03d}_{case.line_no:04d}_{safe_name}"
        prompt = build_prompt(
            template=template,
            benchmark_name=case.name,
            expression=case.expression,
        )

        with state_lock:
            prefix = reserve_unique_raw_prefix(base_prefix)
            prompt_path = prefix.with_suffix(".prompt.txt")
            prompt_path.write_text(prompt, encoding="utf-8")

        stdout_path = prefix.with_suffix(".stdout.log")
        stderr_path = prefix.with_suffix(".stderr.log")
        message_path = prefix.with_suffix(".message.txt")
        json_path = prefix.with_suffix(".json")

        cmd = build_codex_command(args=args, message_file=message_path)
        print(f"[{run_idx:03d}/{total:03d}] {case.name} (line {case.line_no})")

        started = time.time()
        exit_code: int | None = None
        timed_out = False
        run_error: str | None = None
        parsed_payload: dict[str, Any] | None = None
        parse_error: str | None = None
        attempts_run = 0
        last_stdout = ""
        last_stderr = ""

        max_attempts = max(1, args.retries + 1)
        for attempt in range(1, max_attempts + 1):
            attempts_run = attempt
            attempt_suffix = "" if attempt == max_attempts else f".attempt{attempt}"
            attempt_stdout_path = Path(f"{stdout_path}{attempt_suffix}")
            attempt_stderr_path = Path(f"{stderr_path}{attempt_suffix}")

            timed_out = False
            run_error = None
            exit_code = None
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=args.timeout_seconds,
                    cwd=str(args.workdir),
                )
                exit_code = proc.returncode
                last_stdout = ensure_text(proc.stdout)
                last_stderr = ensure_text(proc.stderr)
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = None
                run_error = f"timeout_after_{args.timeout_seconds}s"
                last_stdout = ensure_text(exc.stdout)
                last_stderr = ensure_text(exc.stderr)
            except Exception as exc:
                run_error = f"subprocess_error:{type(exc).__name__}:{exc}"
                last_stdout = ""
                last_stderr = ensure_text(exc)

            attempt_stdout_path.write_text(last_stdout, encoding="utf-8")
            attempt_stderr_path.write_text(last_stderr, encoding="utf-8")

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
            fallback_payload, fallback_error = extract_json_payload(last_stdout)
            if fallback_payload is not None:
                parsed_payload = fallback_payload
                parse_error = None
            elif parse_error == "missing_or_empty_message_file":
                parse_error = f"stdout_fallback_{fallback_error}"

        # Fallback: scan stderr/stdout for an embedded lite-1.0 result (codex
        # sometimes writes the full JSON via `cat <sidecar>` during its exec turn).
        # Filter by benchmark_name to avoid picking up another worker's payload.
        if parsed_payload is None:
            scanned = extract_largest_lite_json(last_stderr, prefer_benchmark_name=case.name) \
                or extract_largest_lite_json(last_stdout, prefer_benchmark_name=case.name)
            if scanned is not None:
                parsed_payload = scanned
                parse_error = None

        search_dirs = [args.workdir, Path("/tmp")]

        # Fallback: load <benchmark>_{result,result_verified,validated,optimized}.json
        # from workdir, /tmp, or a <name>_vecopt/ subdirectory.
        if parsed_payload is None:
            sidecar = find_sidecar_payload(case.name, search_dirs)
            if sidecar is not None:
                parsed_payload = sidecar
                parse_error = None

        # Fallback: codex returned a free-form message containing
        # 'Chosen optimized expression: (...)'.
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

        # Fallback: message file is a bare S-expression (no JSON wrapper).
        if parsed_payload is None and is_raw_sexp(message_text):
            parsed_payload = build_lite_from_raw_sexp(
                benchmark_name=case.name,
                actual_expression=case.expression,
                optimized_expression=message_text,
            )
            parse_error = None

        # Resolve '<path>#<pointer>' refs, follow result_file/artifact_path,
        # backfill empties from a sidecar, and finally fall back to the input
        # benchmark expression for actual_expression when nothing else was
        # found.
        backfill_notes: list[str] = []
        if isinstance(parsed_payload, dict):
            backfill_notes = backfill_expressions(
                payload=parsed_payload,
                benchmark_name=case.name,
                search_dirs=search_dirs,
                fallback_actual_expression=case.expression,
            )

        if parsed_payload is not None:
            json_path.write_text(
                json.dumps(parsed_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        status = nested_dict_value(parsed_payload, "status")
        if not isinstance(status, str):
            status = ""
        if not status:
            if timed_out:
                status = "codex_timeout"
            elif run_error:
                status = "codex_error"
            elif parse_error:
                status = "invalid_json_response"
            elif exit_code and exit_code != 0:
                status = "codex_nonzero_exit"
            else:
                status = "unknown"

        error_parts: list[str] = []
        if run_error:
            error_parts.append(run_error)
        if exit_code not in (None, 0):
            error_parts.append(f"codex_exit_code_{exit_code}")
        stderr_class = classify_stderr(last_stderr)
        if stderr_class:
            error_parts.append(stderr_class)
        if parse_error:
            error_parts.append(parse_error)
        error_text = ";".join(error_parts)

        record = {
            "run_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark_name": case.name,
            "source_line": case.line_no,
            "codex_exit_code": exit_code,
            "attempts": attempts_run,
            "elapsed_seconds": round(elapsed, 3),
            "status": status,
            "error": error_text,
            "raw_prompt_path": prompt_path.as_posix(),
            "raw_stdout_path": stdout_path.as_posix(),
            "raw_stderr_path": stderr_path.as_posix(),
            "raw_message_path": message_path.as_posix(),
            "raw_json_path": json_path.as_posix() if json_path.exists() else "",
            "actual_formal": parsed_payload,
        }
        normalized_record = normalize_record(
            record=record,
            schema_version=args.schema_version,
            default_runner_metadata=runner_defaults,
        )
        if is_lite_payload(parsed_payload):
            lite_record = build_lite_record_from_lite_payload(
                payload=ensure_dict(parsed_payload),
                schema_version=args.schema_version,
                run_utc=ensure_string(record.get("run_utc")),
                benchmark_name=case.name,
                attempts=attempts_run,
                status=status,
                elapsed_seconds=ensure_float_or_none(record.get("elapsed_seconds")),
            )
        else:
            validate_normalized_record(normalized_record)
            lite_record = build_lite_record_from_full(
                record=normalized_record,
                schema_version=args.schema_version,
            )
        validate_lite_record(lite_record)

        short_result = status
        if error_text:
            short_result += f" ({error_text})"
        if backfill_notes:
            short_result += f" [backfilled: {','.join(backfill_notes)}]"
        print(f"    -> [{case.name}] {short_result}")

        return lite_record, error_text

    def commit_record(lite_record: dict[str, Any]) -> None:
        with state_lock:
            if args.allow_duplicate_benchmarks:
                results.append(lite_record)
            else:
                upsert_record_by_benchmark(results, lite_record)
            write_results(args.output_json, results)

    parallelism = max(1, args.parallelism)
    stop = False

    if parallelism == 1:
        for run_idx, case in enumerate(selected_cases, start=1):
            lite_record, error_text = run_case(run_idx, case)
            commit_record(lite_record)
            if args.stop_on_error and error_text:
                print("Stopping on error as requested.")
                return 1
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)
    else:
        print(f"Running with parallelism={parallelism}")
        case_iter = iter(enumerate(selected_cases, start=1))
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
