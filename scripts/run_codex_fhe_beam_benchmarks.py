#!/usr/bin/env python3
"""Run Beam Search-guided Codex optimization on VecLang benchmarks.

This script intentionally does not modify the skill implementation. It is an
external controller that:
1) uses Codex calls as expression generators,
2) performs bounded beam-search frontier expansion,
3) chooses the best candidate under time/noise objective,
4) writes results in a lite schema compatible with existing comparison scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


DEFAULT_BENCHMARKS_FILE = Path("./RL/fhe_rl/datasets/benchmarks.txt")
DEFAULT_PROMPT_TEMPLATE = Path("./scripts/codex_fhe_beam_prompt.txt")
DEFAULT_OUTPUT_JSON = Path("./results/codex_fhe_optimizer_beam_results.json")
DEFAULT_RAW_DIR = Path("./results/codex_fhe_optimizer_beam_raw")
DEFAULT_WORKDIR = Path("./chehab-llm/agentic-approach")
DEFAULT_SKILL_ROOT = Path("./chehab-llm/agentic-approach/.codex/skills/fhe-optimizer")
DEFAULT_SCHEMA_VERSION = "lite-1.0"
DEFAULT_BEAM_CHECKPOINT_NAME = "beam_checkpoint.json"
DEFAULT_BEAM_CHECKPOINT_SCHEMA_VERSION = "beam-checkpoint-1.0"


@dataclass(frozen=True)
class BenchmarkCase:
    line_no: int
    name: str
    expression: str


@dataclass
class ExecutionMetrics:
    execution_time_ms: float | None = None
    remaining_noise_budget: int | None = None


@dataclass
class Node:
    key: str
    expression: str
    depth: int
    terminal: bool = False
    execution: ExecutionMetrics = field(default_factory=ExecutionMetrics)
    symbolic: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchState:
    nodes: dict[str, Node]
    root_key: str
    seen_keys: set[str]
    codex_calls: int = 0
    codex_successes: int = 0
    codex_attempts: int = 0
    baseline_time_ms: float | None = None


@dataclass(frozen=True)
class SkillTools:
    parse_sexpr: Callable[[str], Any]
    to_sexpr: Callable[[Any], str]
    compute_metrics: Callable[[Any], Any]
    verify_equivalence: Callable[..., Any]
    strict_contract: Callable[[], Any]


@dataclass
class CodexRunResult:
    status: str
    error: str
    attempts: int
    elapsed_seconds: float
    payload: dict[str, Any] | None
    optimized_expression: str
    execution_before: ExecutionMetrics
    execution_after: ExecutionMetrics
    prompt_path: Path
    stdout_path: Path
    stderr_path: Path
    message_path: Path
    json_path: Path | None


@dataclass
class ResumeSnapshot:
    state: SearchState
    round_index: int
    frontier: list[str]
    frontier_next_index: int
    branch_next_index: int
    produced_in_round: set[str]
    completed_rounds: int
    resumed: bool
    checkpoint_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Beam Search-guided Codex optimization for VecLang benchmarks.",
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
        help=f"Prompt template path (default: {DEFAULT_PROMPT_TEMPLATE})",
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
        help=f"Directory for raw per-call logs (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=DEFAULT_WORKDIR,
        help="Codex working directory passed to --cd",
    )
    parser.add_argument(
        "--skill-root",
        type=Path,
        default=DEFAULT_SKILL_ROOT,
        help=f"Skill root for importing tools (default: {DEFAULT_SKILL_ROOT})",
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
        help="Per-codex-call timeout (default: 1800)",
    )
    parser.add_argument(
        "--chehab-mcp-startup-timeout-seconds",
        type=int,
        default=120,
        help="Codex MCP startup timeout for chehab server (default: 120)",
    )
    parser.add_argument(
        "--chehab-mcp-tool-timeout-seconds",
        type=int,
        default=7200,
        help="Codex MCP tool timeout for chehab server (default: 7200)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Retry count for transient codex failures (default: 1)",
    )
    parser.add_argument(
        "--retry-backoff-seconds",
        type=float,
        default=3.0,
        help="Base backoff in seconds between retries (default: 3.0)",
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
        help="Extra argument token appended to codex exec command; repeatable",
    )
    parser.add_argument(
        "--schema-version",
        default=DEFAULT_SCHEMA_VERSION,
        help=f"Schema version tag for output records (default: {DEFAULT_SCHEMA_VERSION})",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip benchmarks already present in output JSON",
    )
    parser.add_argument(
        "--allow-duplicate-benchmarks",
        action="store_true",
        help="Append duplicate benchmark entries instead of replacing prior ones.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop at first benchmark-level error",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show selected benchmarks and exit without running Codex",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume beam search from per-benchmark checkpoints when present (default)",
    )
    resume_group.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Ignore checkpoints and start each benchmark search from scratch",
    )

    parser.add_argument(
        "--beam-rounds",
        type=int,
        default=4,
        help="Number of beam rounds per benchmark (default: 4)",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=4,
        help="Beam width (top-k frontier size) (default: 4)",
    )
    parser.add_argument(
        "--beam-max-depth",
        type=int,
        default=3,
        help="Maximum depth from root (default: 3)",
    )
    parser.add_argument(
        "--beam-expansions-per-candidate",
        type=int,
        default=2,
        help="Codex expansion calls per frontier candidate (default: 2)",
    )
    parser.add_argument(
        "--execution-runs",
        type=int,
        default=5,
        help=(
            "Number of HE runs to request via chehab.run_veclang_expression_repeated "
            "for each baseline/candidate measurement (default: 5)"
        ),
    )
    parser.add_argument(
        "--noise-floor",
        type=int,
        default=None,
        help="Minimum accepted remaining_noise_budget. Below floor receives strong penalty.",
    )
    parser.add_argument(
        "--skip-final-verify",
        action="store_true",
        help="Skip final strict equivalence verification for winning candidate",
    )
    parser.add_argument(
        "--final-verify-trials",    
        type=int,
        default=30,
        help="Random trials for final verify_equivalence (default: 30)",
    )
    parser.add_argument(
        "--final-verify-smt-timeout-ms",
        type=int,
        default=3000,
        help="SMT timeout in milliseconds for final verify_equivalence (default: 3000)",
    )
    return parser.parse_args()


def ensure_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def ensure_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def ensure_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def ensure_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def ensure_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def ensure_nonnegative_int(value: Any, default: int = 0) -> int:
    parsed = ensure_int_or_none(value)
    if parsed is None or parsed < 0:
        return default
    return parsed


def ensure_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    return default


def compute_delta_value(before: Any, after: Any) -> int | float | None:
    if isinstance(before, bool) or isinstance(after, bool):
        return None
    if not isinstance(before, (int, float)) or not isinstance(after, (int, float)):
        return None
    delta = after - before
    if isinstance(before, int) and isinstance(after, int):
        return int(delta)
    return float(delta)


def sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "benchmark"


def resolve_benchmark_raw_dir(raw_root: Path, case_index: int, case: BenchmarkCase) -> Path:
    safe_name = sanitize_filename(case.name)
    preferred = raw_root / f"{case_index:03d}_{case.line_no:04d}_{safe_name}"
    if preferred.exists():
        return preferred

    pattern = f"*_{case.line_no:04d}_{safe_name}"
    candidates = [path for path in raw_root.glob(pattern) if path.is_dir()]
    if not candidates:
        return preferred

    candidates_with_checkpoint = [
        path for path in candidates if (path / DEFAULT_BEAM_CHECKPOINT_NAME).exists()
    ]
    pool = candidates_with_checkpoint or candidates
    pool.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return pool[0]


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


def load_existing_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Existing output JSON '{path}' must be a JSON list")
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Existing output JSON '{path}' has non-object at index {idx}")
        rows.append(item)
    return rows


def write_results(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def upsert_record_by_benchmark(rows: list[dict[str, Any]], record: dict[str, Any]) -> None:
    name = ensure_text(record.get("benchmark_name")).strip()
    if not name:
        rows.append(record)
        return
    for idx in range(len(rows) - 1, -1, -1):
        existing = ensure_text(rows[idx].get("benchmark_name")).strip()
        if existing == name:
            rows[idx] = record
            return
    rows.append(record)


def dedupe_records_by_benchmark(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    by_name: dict[str, int] = {}
    for row in rows:
        name = ensure_text(row.get("benchmark_name")).strip()
        if not name:
            out.append(row)
            continue
        if name in by_name:
            out[by_name[name]] = row
            continue
        by_name[name] = len(out)
        out.append(row)
    return out


def read_existing_benchmark_names(path: Path) -> set[str]:
    names: set[str] = set()
    for row in load_existing_results(path):
        name = row.get("benchmark_name")
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
    return names


def load_benchmarks(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(f"Invalid benchmark line {line_no}: missing ':benchmark_name' suffix")
            expression, name = line.rsplit(":", 1)
            expression = expression.strip()
            name = name.strip()
            if not expression or not name:
                raise ValueError(f"Invalid benchmark line {line_no}: empty expression or benchmark name")
            cases.append(BenchmarkCase(line_no=line_no, name=name, expression=expression))
    return cases


def select_cases(args: argparse.Namespace, all_cases: list[BenchmarkCase]) -> list[BenchmarkCase]:
    selected = [case for case in all_cases if case.line_no >= args.start_line]

    if args.only_benchmark:
        wanted = set(args.only_benchmark)
        selected = [case for case in selected if case.name in wanted]

    if args.name_regex:
        regex = re.compile(args.name_regex)
        selected = [case for case in selected if regex.search(case.name)]

    if args.skip_existing:
        existing = read_existing_benchmark_names(args.output_json)
        selected = [case for case in selected if case.name not in existing]

    if args.max_benchmarks is not None:
        selected = selected[: args.max_benchmarks]
    return selected


def execution_to_dict(metrics: ExecutionMetrics) -> dict[str, Any]:
    return {
        "execution_time_ms": metrics.execution_time_ms,
        "remaining_noise_budget": metrics.remaining_noise_budget,
    }


def node_to_dict(node: Node) -> dict[str, Any]:
    return {
        "key": node.key,
        "expression": node.expression,
        "depth": node.depth,
        "terminal": node.terminal,
        "execution": execution_to_dict(node.execution),
        "symbolic": node.symbolic,
    }


def search_state_to_dict(state: SearchState) -> dict[str, Any]:
    return {
        "root_key": state.root_key,
        "nodes": [node_to_dict(state.nodes[key]) for key in sorted(state.nodes.keys())],
        "seen_keys": sorted(state.seen_keys),
        "codex_calls": state.codex_calls,
        "codex_successes": state.codex_successes,
        "codex_attempts": state.codex_attempts,
        "baseline_time_ms": state.baseline_time_ms,
    }


def node_from_dict(raw: Any) -> Node:
    payload = ensure_dict(raw)
    key = ensure_text(payload.get("key")).strip()
    if not key:
        raise ValueError("missing node.key")
    expression = ensure_text(payload.get("expression")).strip()
    if not expression:
        raise ValueError(f"missing node.expression for key '{key}'")
    return Node(
        key=key,
        expression=expression,
        depth=ensure_nonnegative_int(payload.get("depth"), default=0),
        terminal=ensure_bool(payload.get("terminal"), default=False),
        execution=normalize_execution_payload(payload.get("execution")),
        symbolic=ensure_dict(payload.get("symbolic")),
    )


def search_state_from_dict(raw: Any) -> SearchState:
    payload = ensure_dict(raw)
    nodes: dict[str, Node] = {}
    for node_raw in ensure_list(payload.get("nodes")):
        try:
            node = node_from_dict(node_raw)
        except ValueError:
            continue
        nodes[node.key] = node

    root_key = ensure_text(payload.get("root_key")).strip()
    if not root_key:
        raise ValueError("missing state.root_key")
    if root_key not in nodes:
        raise ValueError("state.root_key not found in state.nodes")

    seen_keys = {
        ensure_text(raw_key).strip()
        for raw_key in ensure_list(payload.get("seen_keys"))
        if isinstance(raw_key, str) and ensure_text(raw_key).strip() in nodes
    }
    if not seen_keys:
        seen_keys = set(nodes.keys())
    seen_keys.add(root_key)

    return SearchState(
        nodes=nodes,
        root_key=root_key,
        seen_keys=seen_keys,
        codex_calls=ensure_nonnegative_int(payload.get("codex_calls"), default=0),
        codex_successes=ensure_nonnegative_int(payload.get("codex_successes"), default=0),
        codex_attempts=ensure_nonnegative_int(payload.get("codex_attempts"), default=0),
        baseline_time_ms=ensure_float_or_none(payload.get("baseline_time_ms")),
    )


def save_beam_checkpoint(
    *,
    checkpoint_path: Path,
    case: BenchmarkCase,
    root_key: str,
    root_expression: str,
    state: SearchState,
    round_index: int,
    frontier: list[str],
    frontier_next_index: int,
    branch_next_index: int,
    produced_in_round: set[str],
    completed_rounds: int,
    target_rounds: int,
) -> None:
    payload: dict[str, Any] = {
        "checkpoint_schema_version": DEFAULT_BEAM_CHECKPOINT_SCHEMA_VERSION,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "name": case.name,
            "line_no": case.line_no,
            "root_key": root_key,
            "root_expression": root_expression,
        },
        "progress": {
            "round_index": round_index,
            "frontier": frontier,
            "frontier_next_index": frontier_next_index,
            "branch_next_index": branch_next_index,
            "produced_in_round": sorted(produced_in_round),
            "completed_rounds": completed_rounds,
            "target_rounds": target_rounds,
        },
        "state": search_state_to_dict(state),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = checkpoint_path.with_name(f"{checkpoint_path.name}.tmp")
    temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp_path.replace(checkpoint_path)


def load_beam_checkpoint(
    *,
    checkpoint_path: Path,
    case: BenchmarkCase,
    root_key: str,
    target_rounds: int,
    beam_expansions_per_candidate: int,
) -> ResumeSnapshot | None:
    if not checkpoint_path.exists():
        return None

    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    benchmark = ensure_dict(payload.get("benchmark"))
    checkpoint_name = ensure_text(benchmark.get("name")).strip()
    checkpoint_line = ensure_int_or_none(benchmark.get("line_no"))
    checkpoint_root_key = ensure_text(benchmark.get("root_key")).strip()

    if checkpoint_name and checkpoint_name != case.name:
        raise ValueError(
            f"checkpoint benchmark mismatch: expected '{case.name}' but found '{checkpoint_name}'"
        )
    if checkpoint_line is not None and checkpoint_line != case.line_no:
        raise ValueError(
            f"checkpoint line mismatch: expected {case.line_no} but found {checkpoint_line}"
        )
    if checkpoint_root_key and checkpoint_root_key != root_key:
        raise ValueError(
            f"checkpoint root mismatch: expected {root_key} but found {checkpoint_root_key}"
        )

    state = search_state_from_dict(payload.get("state"))
    if state.root_key != root_key:
        raise ValueError(
            f"checkpoint state root mismatch: expected {root_key} but found {state.root_key}"
        )

    progress = ensure_dict(payload.get("progress"))

    round_index = ensure_nonnegative_int(progress.get("round_index"), default=1)
    round_index = max(1, min(round_index, target_rounds + 1))

    frontier_raw = progress.get("frontier")
    frontier = [
        key
        for key in ensure_list(frontier_raw)
        if isinstance(key, str) and key in state.nodes
    ]
    if frontier_raw is None and round_index <= target_rounds:
        frontier = [root_key]

    frontier_next_index = ensure_nonnegative_int(progress.get("frontier_next_index"), default=1)
    frontier_next_index = max(1, frontier_next_index)
    if frontier:
        frontier_next_index = min(frontier_next_index, len(frontier) + 1)
    else:
        frontier_next_index = 1

    branch_next_index = ensure_nonnegative_int(progress.get("branch_next_index"), default=1)
    branch_next_index = max(1, branch_next_index)
    max_branch_index = max(1, beam_expansions_per_candidate + 1)
    branch_next_index = min(branch_next_index, max_branch_index)

    produced_in_round = {
        key
        for key in ensure_list(progress.get("produced_in_round"))
        if isinstance(key, str) and key in state.nodes
    }

    completed_rounds = ensure_nonnegative_int(progress.get("completed_rounds"), default=0)
    completed_rounds = min(completed_rounds, max(0, target_rounds))

    resumed = (
        completed_rounds > 0
        or state.codex_calls > 0
        or frontier_next_index > 1
        or branch_next_index > 1
        or bool(produced_in_round)
    )
    return ResumeSnapshot(
        state=state,
        round_index=round_index,
        frontier=frontier,
        frontier_next_index=frontier_next_index,
        branch_next_index=branch_next_index,
        produced_in_round=produced_in_round,
        completed_rounds=completed_rounds,
        resumed=resumed,
        checkpoint_path=checkpoint_path,
    )


def build_codex_command(args: argparse.Namespace, message_file: Path) -> list[str]:
    cmd = [args.codex_bin, "exec", "--cd", str(args.workdir)]
    cmd.extend(
        [
            "-c",
            f"mcp_servers.chehab.startup_timeout_sec={args.chehab_mcp_startup_timeout_seconds}",
            "-c",
            f"mcp_servers.chehab.tool_timeout_sec={args.chehab_mcp_tool_timeout_seconds}",
        ]
    )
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


def load_skill_tools(skill_root: Path) -> SkillTools:
    root = skill_root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Skill root does not exist: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # pylint: disable=import-outside-toplevel
    from tools.ast import to_sexpr
    from tools.contracts import strict_contract
    from tools.metrics import compute_metrics
    from tools.parser import parse_sexpr
    from tools.verify import verify_equivalence

    return SkillTools(
        parse_sexpr=parse_sexpr,
        to_sexpr=to_sexpr,
        compute_metrics=compute_metrics,
        verify_equivalence=verify_equivalence,
        strict_contract=strict_contract,
    )


def canonicalize_expression(expr_text: str, tools: SkillTools) -> tuple[str, str]:
    expr = tools.parse_sexpr(expr_text)
    canonical = tools.to_sexpr(expr)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return canonical, digest


def expression_to_symbolic_metrics(expr_text: str, tools: SkillTools) -> dict[str, Any]:
    expr = tools.parse_sexpr(expr_text)
    m = tools.compute_metrics(expr)
    return {
        "multiplicative_depth": int(m.multiplicative_depth),
        "expression_depth": int(m.expression_depth),
        "total_operations": int(m.total_operations),
        "operation_counts": dict(m.operation_counts),
    }


def normalize_execution_payload(raw: Any) -> ExecutionMetrics:
    payload = ensure_dict(raw)
    return ExecutionMetrics(
        execution_time_ms=ensure_float_or_none(payload.get("execution_time_ms")),
        remaining_noise_budget=ensure_int_or_none(payload.get("remaining_noise_budget")),
    )


def extract_baseline_metrics_from_candidates(candidates: list[Any]) -> ExecutionMetrics:
    for candidate in candidates:
        row = ensure_dict(candidate)
        cid = ensure_text(row.get("id")).strip().lower()
        source_field = ensure_text(row.get("source_field")).strip().lower()
        if cid == "baseline" or source_field in {"baseline_actual_metrics", "actual_baseline_metrics"}:
            return normalize_execution_payload(row)
    for candidate in candidates:
        row = ensure_dict(candidate)
        cid = ensure_text(row.get("id")).strip().lower()
        if "baseline" in cid:
            return normalize_execution_payload(row)
    return ExecutionMetrics()


def extract_execution_metrics(payload: dict[str, Any], side: str) -> ExecutionMetrics:
    # lite schema path
    metrics = ensure_dict(payload.get("metrics"))
    execution = ensure_dict(metrics.get("execution"))
    side_payload = ensure_dict(execution.get(side))
    if side_payload:
        return normalize_execution_payload(side_payload)

    # full schema path
    formal = ensure_dict(payload.get("actual_formal"))
    if side == "after":
        after = normalize_execution_payload(formal.get("actual_metrics"))
        if after.execution_time_ms is not None or after.remaining_noise_budget is not None:
            return after
    if side == "before":
        candidates = ensure_list(formal.get("candidate_evaluations"))
        baseline = extract_baseline_metrics_from_candidates(candidates)
        if baseline.execution_time_ms is not None or baseline.remaining_noise_budget is not None:
            return baseline

    return ExecutionMetrics()


def extract_optimized_expression(payload: dict[str, Any]) -> str:
    expressions = ensure_dict(payload.get("expressions"))
    if isinstance(expressions.get("optimized_expression"), str):
        return ensure_text(expressions.get("optimized_expression")).strip()

    formal = ensure_dict(payload.get("actual_formal"))
    if isinstance(formal.get("optimized_expression"), str):
        return ensure_text(formal.get("optimized_expression")).strip()

    for key in ("optimized_expression", "candidate_expression", "expression"):
        value = payload.get(key)
        if isinstance(value, str):
            return value.strip()

    candidates = ensure_list(payload.get("candidates"))
    for candidate in candidates:
        row = ensure_dict(candidate)
        value = row.get("expression")
        if isinstance(value, str):
            return value.strip()

    return ""


def ensure_think_tag(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "<think>no reasoning provided</think>"
    if stripped.startswith("<think>") and stripped.endswith("</think>"):
        return stripped
    return f"<think>{stripped}</think>"


def build_prompt(
    template: str,
    *,
    benchmark_name: str,
    expression: str,
    round_index: int,
    frontier_index: int,
    node_depth: int,
    branch_index: int,
    execution_runs: int,
    noise_floor: int | None,
    seen_preview: list[str],
) -> str:
    preview = "none"
    if seen_preview:
        preview = "\n".join(f"- {item}" for item in seen_preview)
    values = {
        "benchmark_name": benchmark_name,
        "expression": expression,
        "round_index": round_index,
        "frontier_index": frontier_index,
        "node_depth": node_depth,
        "branch_index": branch_index,
        "execution_runs": execution_runs,
        "noise_floor": "none" if noise_floor is None else str(noise_floor),
        "seen_signatures": preview,
    }
    return template.format(**values)


def run_codex_call(
    args: argparse.Namespace,
    *,
    prompt: str,
    call_prefix: Path,
) -> CodexRunResult:
    prompt_path = call_prefix.with_suffix(".prompt.txt")
    stdout_path = call_prefix.with_suffix(".stdout.log")
    stderr_path = call_prefix.with_suffix(".stderr.log")
    message_path = call_prefix.with_suffix(".message.txt")
    json_path = call_prefix.with_suffix(".json")

    prompt_path.write_text(prompt, encoding="utf-8")

    cmd = build_codex_command(args=args, message_file=message_path)

    started = time.time()
    attempts_run = 0
    exit_code: int | None = None
    run_error: str | None = None
    timed_out = False
    parse_error: str | None = None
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
        except Exception as exc:  # pylint: disable=broad-except
            run_error = f"subprocess_error:{type(exc).__name__}:{exc}"
            last_stdout = ""
            last_stderr = ensure_text(exc)

        attempt_stdout_path.write_text(last_stdout, encoding="utf-8")
        attempt_stderr_path.write_text(last_stderr, encoding="utf-8")

        if not should_retry(exit_code=exit_code, run_error=run_error, stderr_text=last_stderr):
            break
        if attempt < max_attempts:
            delay = args.retry_backoff_seconds * attempt
            time.sleep(delay)

    stdout_path.write_text(last_stdout, encoding="utf-8")
    stderr_path.write_text(last_stderr, encoding="utf-8")

    elapsed = time.time() - started
    message_text = ""
    if message_path.exists():
        message_text = message_path.read_text(encoding="utf-8", errors="replace")

    parsed_payload: dict[str, Any] | None = None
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

    if parsed_payload is not None:
        json_path.write_text(json.dumps(parsed_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        json_path_exists: Path | None = json_path
    else:
        json_path_exists = None

    status = ""
    if isinstance(parsed_payload, dict):
        payload_status = parsed_payload.get("status")
        if isinstance(payload_status, str):
            status = payload_status.strip()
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

    optimized_expression = ""
    execution_before = ExecutionMetrics()
    execution_after = ExecutionMetrics()
    if parsed_payload is not None:
        optimized_expression = extract_optimized_expression(parsed_payload)
        execution_before = extract_execution_metrics(parsed_payload, "before")
        execution_after = extract_execution_metrics(parsed_payload, "after")

    return CodexRunResult(
        status=status,
        error=error_text,
        attempts=attempts_run,
        elapsed_seconds=round(elapsed, 3),
        payload=parsed_payload,
        optimized_expression=optimized_expression,
        execution_before=execution_before,
        execution_after=execution_after,
        prompt_path=prompt_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        message_path=message_path,
        json_path=json_path_exists,
    )


def node_noise_feasible(node: Node, noise_floor: int | None) -> bool:
    if noise_floor is None:
        return True
    noise = node.execution.remaining_noise_budget
    if noise is None:
        return False
    return noise >= noise_floor


def objective_score(node: Node, state: SearchState, noise_floor: int | None) -> float:
    score = 0.0
    t = node.execution.execution_time_ms
    noise = node.execution.remaining_noise_budget
    if t is not None and t > 0:
        if state.baseline_time_ms is not None and state.baseline_time_ms > 0:
            score += (state.baseline_time_ms - t) / state.baseline_time_ms
        else:
            # Baseline runtime can be absent in some payloads; still reward lower absolute time.
            score += 1.0 / (1.0 + (t / 1000.0))
    else:
        # No proxy fallback: if runtime is missing, treat as low-quality evidence.
        score -= 1.0

    if noise_floor is not None:
        if noise is None:
            score -= 0.75
        elif noise < noise_floor:
            gap = noise_floor - noise
            score -= 3.0 + (0.25 * float(gap))
        else:
            score += 0.02 * float(min(noise - noise_floor, 50))
    elif noise is not None:
        score += 0.001 * float(min(noise, 300))

    return score


def merge_execution(existing: ExecutionMetrics, incoming: ExecutionMetrics) -> None:
    if existing.execution_time_ms is None and incoming.execution_time_ms is not None:
        existing.execution_time_ms = incoming.execution_time_ms
    if existing.remaining_noise_budget is None and incoming.remaining_noise_budget is not None:
        existing.remaining_noise_budget = incoming.remaining_noise_budget


def build_seen_preview(state: SearchState, limit: int = 4) -> list[str]:
    preview: list[str] = []
    count = 0
    for key in sorted(state.seen_keys):
        if count >= limit:
            break
        expr = state.nodes.get(key)
        if expr is None:
            continue
        text = expr.expression
        if len(text) > 180:
            text = text[:180] + "..."
        preview.append(text)
        count += 1
    return preview


def _ranking_tuple(node: Node, state: SearchState, noise_floor: int | None) -> tuple[int, int, float, int]:
    feasible = 1 if node_noise_feasible(node, noise_floor) else 0
    has_runtime = 1 if (node.execution.execution_time_ms is not None) else 0
    score = objective_score(node=node, state=state, noise_floor=noise_floor)
    # Prefer feasible -> has_runtime -> score -> shallower depth.
    return (feasible, has_runtime, score, -node.depth)


def select_best_candidate(state: SearchState, noise_floor: int | None) -> Node:
    ranked = sorted(
        state.nodes.values(),
        key=lambda node: _ranking_tuple(node, state, noise_floor),
        reverse=True,
    )
    return ranked[0]


def select_top_frontier(
    candidate_keys: set[str],
    state: SearchState,
    noise_floor: int | None,
    beam_width: int,
) -> list[str]:
    ranked_keys = sorted(
        candidate_keys,
        key=lambda key: _ranking_tuple(state.nodes[key], state, noise_floor),
        reverse=True,
    )
    return ranked_keys[:beam_width]


def expand_frontier_candidate(
    *,
    args: argparse.Namespace,
    state: SearchState,
    parent: Node,
    case: BenchmarkCase,
    tools: SkillTools,
    prompt_template: str,
    benchmark_raw_dir: Path,
    round_index: int,
    frontier_index: int,
    start_branch_index: int = 1,
    save_checkpoint: Callable[[int], None] | None = None,
    produced_accumulator: set[str] | None = None,
) -> set[str]:
    produced: set[str] = set()

    def flush_checkpoint(next_branch_index: int) -> None:
        if save_checkpoint is not None:
            save_checkpoint(next_branch_index)

    if parent.terminal or parent.depth >= args.beam_max_depth:
        parent.terminal = True
        flush_checkpoint(start_branch_index)
        return produced
    if args.beam_expansions_per_candidate <= 0:
        parent.terminal = True
        flush_checkpoint(start_branch_index)
        return produced

    branch_start = max(1, start_branch_index)
    if branch_start > args.beam_expansions_per_candidate:
        flush_checkpoint(start_branch_index)
        return produced

    for branch_index in range(branch_start, args.beam_expansions_per_candidate + 1):
        state.codex_calls += 1
        call_id = state.codex_calls
        call_prefix = benchmark_raw_dir / (
            "round"
            f"{round_index:03d}_frontier{frontier_index:03d}_depth{parent.depth:02d}_"
            f"call{call_id:05d}_branch{branch_index:02d}"
        )
        prompt = build_prompt(
            template=prompt_template,
            benchmark_name=case.name,
            expression=parent.expression,
            round_index=round_index,
            frontier_index=frontier_index,
            node_depth=parent.depth,
            branch_index=branch_index,
            execution_runs=args.execution_runs,
            noise_floor=args.noise_floor,
            seen_preview=build_seen_preview(state),
        )
        run = run_codex_call(args=args, prompt=prompt, call_prefix=call_prefix)
        state.codex_attempts += run.attempts
        if run.payload is not None:
            state.codex_successes += 1

        merge_execution(parent.execution, run.execution_before)
        if state.baseline_time_ms is None and parent.key == state.root_key:
            if run.execution_before.execution_time_ms is not None:
                state.baseline_time_ms = run.execution_before.execution_time_ms

        if not run.optimized_expression:
            flush_checkpoint(branch_index + 1)
            continue

        try:
            canonical, child_key = canonicalize_expression(run.optimized_expression, tools)
        except Exception:
            flush_checkpoint(branch_index + 1)
            continue
        if child_key == parent.key:
            flush_checkpoint(branch_index + 1)
            continue

        child_depth = parent.depth + 1
        if child_key not in state.nodes:
            try:
                child_symbolic = expression_to_symbolic_metrics(canonical, tools)
            except Exception:
                flush_checkpoint(branch_index + 1)
                continue
            child_node = Node(
                key=child_key,
                expression=canonical,
                depth=child_depth,
                execution=ExecutionMetrics(
                    execution_time_ms=run.execution_after.execution_time_ms,
                    remaining_noise_budget=run.execution_after.remaining_noise_budget,
                ),
                symbolic=child_symbolic,
            )
            state.nodes[child_key] = child_node
            state.seen_keys.add(child_key)
        else:
            child_node = state.nodes[child_key]
            merge_execution(child_node.execution, run.execution_after)
            if child_depth < child_node.depth:
                child_node.depth = child_depth

        if child_node.depth >= args.beam_max_depth:
            child_node.terminal = True
        produced.add(child_key)
        if produced_accumulator is not None:
            produced_accumulator.add(child_key)
        flush_checkpoint(branch_index + 1)

    return produced


def dict_symbolic_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int | float | None]:
    return {
        "multiplicative_depth": compute_delta_value(
            ensure_int_or_none(before.get("multiplicative_depth")),
            ensure_int_or_none(after.get("multiplicative_depth")),
        ),
        "expression_depth": compute_delta_value(
            ensure_int_or_none(before.get("expression_depth")),
            ensure_int_or_none(after.get("expression_depth")),
        ),
        "total_operations": compute_delta_value(
            ensure_int_or_none(before.get("total_operations")),
            ensure_int_or_none(after.get("total_operations")),
        ),
    }


def dict_execution_delta(before: ExecutionMetrics, after: ExecutionMetrics) -> dict[str, int | float | None]:
    return {
        "execution_time_ms": compute_delta_value(before.execution_time_ms, after.execution_time_ms),
        "remaining_noise_budget": compute_delta_value(
            before.remaining_noise_budget,
            after.remaining_noise_budget,
        ),
    }


def run_single_benchmark(
    *,
    case: BenchmarkCase,
    case_index: int,
    args: argparse.Namespace,
    tools: SkillTools,
    prompt_template: str,
) -> dict[str, Any]:
    if args.resume:
        benchmark_raw_dir = resolve_benchmark_raw_dir(args.raw_dir, case_index, case)
    else:
        safe_name = sanitize_filename(case.name)
        benchmark_raw_dir = args.raw_dir / f"{case_index:03d}_{case.line_no:04d}_{safe_name}"
    benchmark_raw_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = benchmark_raw_dir / DEFAULT_BEAM_CHECKPOINT_NAME

    started = time.time()
    root_expr, root_key = canonicalize_expression(case.expression, tools)
    root_symbolic = expression_to_symbolic_metrics(root_expr, tools)

    initial_root_node = Node(
        key=root_key,
        expression=root_expr,
        depth=0,
        symbolic=root_symbolic,
    )
    state = SearchState(
        nodes={root_key: initial_root_node},
        root_key=root_key,
        seen_keys={root_key},
    )
    round_index = 1
    frontier: list[str] = [root_key]
    frontier_next_index = 1
    branch_next_index = 1
    produced_in_round: set[str] = set()
    completed_rounds = 0
    resumed_from_checkpoint = False
    resumed_completed_rounds = 0

    if args.resume:
        try:
            snapshot = load_beam_checkpoint(
                checkpoint_path=checkpoint_path,
                case=case,
                root_key=root_key,
                target_rounds=args.beam_rounds,
                beam_expansions_per_candidate=args.beam_expansions_per_candidate,
            )
        except Exception as exc:  # pylint: disable=broad-except
            snapshot = None
            print(
                f"    warning: ignoring checkpoint '{checkpoint_path}': {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
        if snapshot is not None:
            state = snapshot.state
            round_index = snapshot.round_index
            frontier = snapshot.frontier
            frontier_next_index = snapshot.frontier_next_index
            branch_next_index = snapshot.branch_next_index
            produced_in_round = set(snapshot.produced_in_round)
            completed_rounds = snapshot.completed_rounds
            resumed_completed_rounds = snapshot.completed_rounds
            resumed_from_checkpoint = snapshot.resumed

            root_from_state = state.nodes[state.root_key]
            root_from_state.expression = root_expr
            if not root_from_state.symbolic:
                root_from_state.symbolic = root_symbolic
            state.seen_keys.add(state.root_key)
            if state.baseline_time_ms is None and root_from_state.execution.execution_time_ms is not None:
                state.baseline_time_ms = root_from_state.execution.execution_time_ms

            if resumed_from_checkpoint:
                print(
                    "    resumed checkpoint "
                    f"(completed_rounds={completed_rounds}/{args.beam_rounds}, "
                    f"next_round={round_index}, "
                    f"frontier_idx={frontier_next_index}, branch_idx={branch_next_index}, "
                    f"nodes={len(state.nodes)}, codex_calls={state.codex_calls})"
                )

    def write_checkpoint() -> None:
        try:
            save_beam_checkpoint(
                checkpoint_path=checkpoint_path,
                case=case,
                root_key=root_key,
                root_expression=root_expr,
                state=state,
                round_index=round_index,
                frontier=frontier,
                frontier_next_index=frontier_next_index,
                branch_next_index=branch_next_index,
                produced_in_round=produced_in_round,
                completed_rounds=completed_rounds,
                target_rounds=args.beam_rounds,
            )
        except Exception as exc:  # pylint: disable=broad-except
            print(
                f"    warning: failed to write checkpoint '{checkpoint_path}': "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    write_checkpoint()

    while round_index <= args.beam_rounds:
        if not frontier:
            break

        if frontier_next_index > len(frontier):
            completed_rounds = max(completed_rounds, round_index)
            if produced_in_round:
                frontier = select_top_frontier(
                    candidate_keys=produced_in_round,
                    state=state,
                    noise_floor=args.noise_floor,
                    beam_width=args.beam_width,
                )
            else:
                frontier = []
            round_index += 1
            frontier_next_index = 1
            branch_next_index = 1
            produced_in_round = set()
            write_checkpoint()
            continue

        parent_key = frontier[frontier_next_index - 1]
        parent = state.nodes.get(parent_key)
        if parent is None:
            frontier_next_index += 1
            branch_next_index = 1
            write_checkpoint()
            continue

        frontier_index = frontier_next_index

        def save_candidate_checkpoint(next_branch: int) -> None:
            nonlocal branch_next_index
            branch_next_index = max(1, next_branch)
            write_checkpoint()

        produced_now = expand_frontier_candidate(
            args=args,
            state=state,
            parent=parent,
            case=case,
            tools=tools,
            prompt_template=prompt_template,
            benchmark_raw_dir=benchmark_raw_dir,
            round_index=round_index,
            frontier_index=frontier_index,
            start_branch_index=branch_next_index,
            save_checkpoint=save_candidate_checkpoint,
            produced_accumulator=produced_in_round,
        )
        produced_in_round |= produced_now
        frontier_next_index += 1
        branch_next_index = 1
        write_checkpoint()

    write_checkpoint()

    best_node = select_best_candidate(state=state, noise_floor=args.noise_floor)
    root = state.nodes[state.root_key]

    verify_status = "skipped"
    verify_message = "final verification skipped"
    optimized_expression = best_node.expression
    selected_node = best_node
    if not args.skip_final_verify and best_node.key != root.key:
        try:
            verify = tools.verify_equivalence(
                root.expression,
                best_node.expression,
                contract=tools.strict_contract(),
                trials=args.final_verify_trials,
                smt_timeout_ms=args.final_verify_smt_timeout_ms,
                proof_output_dir=None,
            )
            verify_status = ensure_text(getattr(verify, "status", "unknown"))
            verify_message = ensure_text(getattr(verify, "message", ""))
            if verify_status != "proved":
                optimized_expression = root.expression
                selected_node = root
        except Exception as exc:  # pylint: disable=broad-except
            verify_status = "error"
            verify_message = f"verify_exception:{type(exc).__name__}:{exc}"
            optimized_expression = root.expression
            selected_node = root
    elif best_node.key == root.key:
        verify_status = "not_needed"
        verify_message = "best candidate is baseline expression"

    write_checkpoint()

    elapsed = round(time.time() - started, 3)
    symbolic_before = root.symbolic
    symbolic_after = selected_node.symbolic
    execution_before = root.execution
    execution_after = selected_node.execution

    root_score = objective_score(node=root, state=state, noise_floor=args.noise_floor)
    best_score = objective_score(node=selected_node, state=state, noise_floor=args.noise_floor)
    improved = selected_node.key != root.key and best_score > root_score + 1e-9

    if args.beam_rounds == 0:
        status = "no_more_actions"
    elif state.codex_successes == 0:
        status = "codex_error"
    elif selected_node.key == root.key and not improved:
        status = "no_more_actions"
    elif verify_status in {"invalid", "disproved", "error"}:
        status = "unsafe_trace_rejected"
    elif verify_status == "inconclusive":
        status = "unsafe_trace_rejected"
    else:
        status = "completed"

    think_text = (
        f"Beam rounds={completed_rounds}/{args.beam_rounds}, width={args.beam_width}, "
        f"nodes={len(state.nodes)}, "
        f"codex_calls={state.codex_calls}, codex_successes={state.codex_successes}. "
        f"baseline_time_ms={execution_before.execution_time_ms}, "
        f"best_time_ms={execution_after.execution_time_ms}, "
        f"baseline_noise={execution_before.remaining_noise_budget}, "
        f"best_noise={execution_after.remaining_noise_budget}, "
        f"noise_floor={args.noise_floor}. "
        f"resumed={resumed_from_checkpoint}. "
        f"verify_status={verify_status}. "
        f"{verify_message}"
    )

    record: dict[str, Any] = {
        "schema_version": args.schema_version,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_name": case.name,
        "attempts": state.codex_attempts,
        "status": status,
        "elapsed_seconds": elapsed,
        "expressions": {
            "actual_expression": root.expression,
            "optimized_expression": optimized_expression,
        },
        "think": ensure_think_tag(think_text),
        "metrics": {
            "symbolic": {
                "before": symbolic_before,
                "after": symbolic_after,
                "delta": dict_symbolic_delta(symbolic_before, symbolic_after),
            },
            "execution": {
                "before": {
                    "execution_time_ms": execution_before.execution_time_ms,
                    "remaining_noise_budget": execution_before.remaining_noise_budget,
                },
                "after": {
                    "execution_time_ms": execution_after.execution_time_ms,
                    "remaining_noise_budget": execution_after.remaining_noise_budget,
                },
                "delta": dict_execution_delta(execution_before, execution_after),
            },
        },
        "beam": {
            "root_key": root.key,
            "selected_key": selected_node.key,
            "selected_depth": selected_node.depth,
            "nodes": len(state.nodes),
            "codex_calls": state.codex_calls,
            "codex_successes": state.codex_successes,
            "rounds": args.beam_rounds,
            "width": args.beam_width,
            "baseline_score": root_score,
            "selected_score": best_score,
            "noise_floor": args.noise_floor,
            "verify_status": verify_status,
            "verify_message": verify_message,
            "completed_rounds": completed_rounds,
            "target_rounds": args.beam_rounds,
            "resumed_from_checkpoint": resumed_from_checkpoint,
            "resumed_completed_rounds": resumed_completed_rounds,
            "checkpoint_file": checkpoint_path.as_posix(),
            "raw_dir": benchmark_raw_dir.as_posix(),
        },
    }
    return record


def main() -> int:
    args = parse_args()
    args.benchmarks_file = args.benchmarks_file.resolve()
    args.prompt_template = args.prompt_template.resolve()
    args.output_json = args.output_json.resolve()
    args.raw_dir = args.raw_dir.resolve()
    args.workdir = args.workdir.resolve()
    args.skill_root = args.skill_root.resolve()

    if args.beam_rounds < 0:
        print("ERROR: --beam-rounds must be >= 0", file=sys.stderr)
        return 2
    if args.beam_width <= 0:
        print("ERROR: --beam-width must be > 0", file=sys.stderr)
        return 2
    if args.beam_max_depth < 0:
        print("ERROR: --beam-max-depth must be >= 0", file=sys.stderr)
        return 2
    if args.beam_expansions_per_candidate < 0:
        print("ERROR: --beam-expansions-per-candidate must be >= 0", file=sys.stderr)
        return 2
    if args.execution_runs < 2:
        print("ERROR: --execution-runs must be >= 2", file=sys.stderr)
        return 2

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which(args.codex_bin) is None:
        print(f"ERROR: '{args.codex_bin}' is not in PATH.", file=sys.stderr)
        return 2

    for required in (args.benchmarks_file, args.prompt_template, args.skill_root):
        if not required.exists():
            print(f"ERROR: Missing required path: {required}", file=sys.stderr)
            return 2

    try:
        tools = load_skill_tools(args.skill_root)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR: Failed to import skill tools: {exc}", file=sys.stderr)
        return 2

    try:
        prompt_template = args.prompt_template.read_text(encoding="utf-8")
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR: Failed to read prompt template: {exc}", file=sys.stderr)
        return 2

    try:
        all_cases = load_benchmarks(args.benchmarks_file)
        selected_cases = select_cases(args, all_cases)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR: Failed to prepare benchmark list: {exc}", file=sys.stderr)
        return 2

    try:
        results = load_existing_results(args.output_json)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR: Failed to read existing output JSON: {exc}", file=sys.stderr)
        return 2

    if not args.allow_duplicate_benchmarks:
        results = dedupe_records_by_benchmark(results)
        write_results(args.output_json, results)

    print(f"Loaded {len(all_cases)} benchmarks, selected {len(selected_cases)} to run.")
    if not selected_cases:
        print("Nothing to run.")
        return 0

    if args.dry_run:
        for idx, case in enumerate(selected_cases, start=1):
            print(f"{idx:03d}. line {case.line_no}: {case.name}")
        return 0

    for run_idx, case in enumerate(selected_cases, start=1):
        print(f"[{run_idx:03d}/{len(selected_cases):03d}] {case.name} (line {case.line_no})")
        try:
            record = run_single_benchmark(
                case=case,
                case_index=run_idx,
                args=args,
                tools=tools,
                prompt_template=prompt_template,
            )
        except Exception as exc:  # pylint: disable=broad-except
            record = {
                "schema_version": args.schema_version,
                "run_utc": datetime.now(timezone.utc).isoformat(),
                "benchmark_name": case.name,
                "attempts": 0,
                "status": "codex_error",
                "elapsed_seconds": 0.0,
                "expressions": {
                    "actual_expression": case.expression,
                    "optimized_expression": case.expression,
                },
                "think": ensure_think_tag(
                    f"Beam runner exception for benchmark '{case.name}': {type(exc).__name__}: {exc}"
                ),
                "metrics": {
                    "symbolic": {"before": {}, "after": {}, "delta": {}},
                    "execution": {"before": {}, "after": {}, "delta": {}},
                },
                "beam": {"error": f"{type(exc).__name__}:{exc}"},
            }

        if args.allow_duplicate_benchmarks:
            results.append(record)
        else:
            upsert_record_by_benchmark(results, record)
        write_results(args.output_json, results)

        print(f"    -> {record.get('status')}")
        if args.stop_on_error and ensure_text(record.get("status")) in {
            "codex_error",
            "unsafe_trace_rejected",
        }:
            print("Stopping on error as requested.")
            return 1

    print(f"Finished. JSON written to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
