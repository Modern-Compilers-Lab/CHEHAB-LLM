#!/usr/bin/env python3
"""Compare Codex-optimized expressions against egraph-optimized expressions."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MCP_SRC = REPO_ROOT / "mcp" / "src"
if str(MCP_SRC) not in sys.path:
    sys.path.insert(0, str(MCP_SRC))

from adapter.chehab_runner_impl import ChehabRunner  # type: ignore[import-not-found]  # noqa: E402
from adapter.chehab_runner_impl.parsing import (  # type: ignore[import-not-found]  # noqa: E402
    extract_egraph_stdout_payload,
)
from config import ServerConfig  # type: ignore[import-not-found]  # noqa: E402


DEFAULT_INPUT_JSON = Path("./results/codex_fhe_optimizer_results.json")
DEFAULT_OUTPUT_CSV = Path("./results/codex_vs_egraph_comparison.csv")
DEFAULT_RUNS_CSV = Path("./results/codex_vs_egraph_runs.csv")


@dataclass(frozen=True)
class BenchmarkCase:
    benchmark_name: str
    source_status: str
    actual_expression: str
    optimized_expression: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run repeated HE executions for Codex optimized expressions and compare "
            "against egraph-optimized expressions."
        )
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=DEFAULT_INPUT_JSON,
        help=f"Input JSON from Codex optimizer runs (default: {DEFAULT_INPUT_JSON})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Summary comparison CSV path (default: {DEFAULT_OUTPUT_CSV})",
    )
    parser.add_argument(
        "--runs-csv",
        type=Path,
        default=DEFAULT_RUNS_CSV,
        help=f"Per-run detail CSV path (default: {DEFAULT_RUNS_CSV})",
    )
    parser.add_argument(
        "--skip-runs-csv",
        action="store_true",
        help="Do not write per-run detail CSV.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Measured runs per variant (default: 5).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Warmup runs per variant that are excluded from stats (default: 1).",
    )
    parser.add_argument(
        "--only-benchmark",
        action="append",
        default=[],
        help="Run only matching benchmark name(s); repeatable.",
    )
    parser.add_argument(
        "--name-regex",
        default=None,
        help="Run only benchmark names matching this regex.",
    )
    parser.add_argument(
        "--max-benchmarks",
        type=int,
        default=None,
        help="Maximum number of benchmarks to process.",
    )
    parser.add_argument(
        "--include-non-completed",
        action="store_true",
        help="Include records whose source status is not 'completed'.",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path("."),
        help="Workspace root for Chehab runner (default: current directory).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Build directory (default: <workspace-root>/build).",
    )
    parser.add_argument(
        "--egraphs-dir",
        type=Path,
        default=None,
        help="Egraphs directory (default: <workspace-root>/egraphs).",
    )
    parser.add_argument(
        "--vector-width",
        type=int,
        default=None,
        help="Vector width for egraph optimization (default: inferred per benchmark).",
    )
    parser.add_argument(
        "--input-slot-count",
        type=int,
        default=None,
        help="Input slot count for runtime execution (default: inferred per benchmark).",
    )
    parser.add_argument(
        "--initial-ruleset",
        type=int,
        default=2,
        help="Initial ruleset used by egraph optimizer (default: 2).",
    )
    parser.add_argument(
        "--default-input-value",
        type=int,
        default=1,
        help="Default input value for generated inputs (default: 1).",
    )
    parser.add_argument(
        "--egraph-timeout-seconds",
        type=float,
        default=1200.0,
        help="Timeout per egraph optimization call in seconds (default: 1200).",
    )
    parser.add_argument(
        "--run-timeout-seconds",
        type=float,
        default=1800.0,
        help="Timeout per run_veclang_expression call in seconds (default: 1800).",
    )
    parser.add_argument(
        "--prepare-build",
        action="store_true",
        help="Auto-run CMake configure/build if veclang runtime executable is missing.",
    )
    parser.add_argument(
        "--force-build",
        action="store_true",
        help="Force configure/build before running, even if runtime executable exists.",
    )
    parser.add_argument(
        "--build-timeout-seconds",
        type=float,
        default=3600.0,
        help="Timeout for configure/build steps in seconds (default: 3600).",
    )
    parser.add_argument(
        "--build-jobs",
        type=int,
        default=None,
        help="Optional parallel jobs for CMake build.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on first benchmark failure.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show selected benchmarks and inferred parameters, then exit.",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be >= 0")
    if args.vector_width is not None and args.vector_width < 1:
        parser.error("--vector-width must be >= 1")
    if args.input_slot_count is not None and args.input_slot_count < 1:
        parser.error("--input-slot-count must be >= 1")
    if args.initial_ruleset < 0:
        parser.error("--initial-ruleset must be >= 0")
    return args


def ensure_string(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def compact_error(exc: Exception, max_len: int = 360) -> str:
    text = " ".join(str(exc).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def load_cases(path: Path, include_non_completed: bool) -> list[BenchmarkCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Input JSON must be an array: {path}")

    latest_by_name: dict[str, BenchmarkCase] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        benchmark_name = ensure_string(item.get("benchmark_name")).strip()
        if not benchmark_name:
            continue
        source_status = ensure_string(item.get("status"), "unknown").strip() or "unknown"
        if (not include_non_completed) and source_status != "completed":
            continue

        expressions = item.get("expressions")
        actual_expression = ""
        optimized_expression = ""
        if isinstance(expressions, dict):
            actual_expression = ensure_string(expressions.get("actual_expression")).strip()
            optimized_expression = ensure_string(expressions.get("optimized_expression")).strip()

        if not actual_expression or not optimized_expression:
            formal = item.get("actual_formal")
            if isinstance(formal, dict):
                actual_expression = actual_expression or ensure_string(formal.get("input_expression")).strip()
                optimized_expression = optimized_expression or ensure_string(formal.get("optimized_expression")).strip()

        if not actual_expression or not optimized_expression:
            continue

        latest_by_name[benchmark_name] = BenchmarkCase(
            benchmark_name=benchmark_name,
            source_status=source_status,
            actual_expression=actual_expression,
            optimized_expression=optimized_expression,
        )

    return list(latest_by_name.values())


def select_cases(args: argparse.Namespace, cases: list[BenchmarkCase]) -> list[BenchmarkCase]:
    selected = list(cases)
    if args.only_benchmark:
        wanted = set(args.only_benchmark)
        selected = [case for case in selected if case.benchmark_name in wanted]
    if args.name_regex:
        regex = re.compile(args.name_regex)
        selected = [case for case in selected if regex.search(case.benchmark_name)]
    selected.sort(key=lambda case: case.benchmark_name)
    if args.max_benchmarks is not None:
        selected = selected[: args.max_benchmarks]
    return selected


def infer_slot_count_from_name(benchmark_name: str) -> int | None:
    exact = re.search(r"_(\d+)$", benchmark_name)
    if exact:
        return int(exact.group(1))
    tree_poly = re.search(r"tree_\d+-\d+-(\d+)_poly$", benchmark_name)
    if tree_poly:
        return int(tree_poly.group(1))
    return None


def infer_vec_arity(expression: str) -> int | None:
    text = expression.strip()
    if not text.startswith("("):
        return None

    idx = 1
    while idx < len(text) and text[idx].isspace():
        idx += 1
    symbol_start = idx
    while idx < len(text) and not text[idx].isspace() and text[idx] != ")":
        idx += 1
    head_symbol = text[symbol_start:idx]
    if head_symbol != "Vec":
        return None

    depth = 1
    in_atom = False
    count = 0
    while idx < len(text):
        char = text[idx]
        if char == "(":
            if depth == 1:
                count += 1
            depth += 1
            in_atom = False
        elif char == ")":
            if depth == 1 and in_atom:
                count += 1
                in_atom = False
            depth -= 1
            if depth == 0:
                break
        elif char.isspace():
            if depth == 1 and in_atom:
                count += 1
                in_atom = False
        else:
            if depth == 1 and not in_atom:
                in_atom = True
        idx += 1

    if count > 0:
        return count
    return None


def bounded_value(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def infer_slot_count(args: argparse.Namespace, case: BenchmarkCase) -> int:
    if args.input_slot_count is not None:
        return args.input_slot_count
    for candidate in (
        infer_slot_count_from_name(case.benchmark_name),
        infer_vec_arity(case.actual_expression),
        infer_vec_arity(case.optimized_expression),
    ):
        if candidate is not None and candidate >= 1:
            return bounded_value(candidate, 1, 8192)
    return 1


def infer_vector_width(args: argparse.Namespace, case: BenchmarkCase, slot_count: int) -> int:
    if args.vector_width is not None:
        return args.vector_width
    for candidate in (
        infer_slot_count_from_name(case.benchmark_name),
        infer_vec_arity(case.actual_expression),
        infer_vec_arity(case.optimized_expression),
        slot_count,
    ):
        if candidate is not None and candidate >= 1:
            return bounded_value(candidate, 1, 2048)
    return 1


def build_runner(args: argparse.Namespace) -> tuple[ChehabRunner, ServerConfig]:
    workspace_root = args.workspace_root.resolve()
    build_dir = args.build_dir.resolve() if args.build_dir else None
    egraphs_dir = args.egraphs_dir.resolve() if args.egraphs_dir else None
    config = ServerConfig.create(
        workspace_root=workspace_root,
        build_dir=build_dir,
        egraphs_dir=egraphs_dir,
    )
    return ChehabRunner(config), config


def ensure_runtime_executable(
    runner: ChehabRunner,
    config: ServerConfig,
    args: argparse.Namespace,
) -> Path:
    runtime_exe = config.build_dir / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    should_prepare = args.force_build or (args.prepare_build and not runtime_exe.exists())

    if should_prepare:
        print("Preparing build (configure + build veclang_runtime)...")
        runner.configure_build(
            cmake_args=[],
            build_dir=None,
            timeout_seconds=args.build_timeout_seconds,
        )
        runner.build(
            target="veclang_runtime",
            jobs=args.build_jobs,
            build_dir=None,
            timeout_seconds=args.build_timeout_seconds,
        )

    if runtime_exe.exists():
        return runtime_exe

    raise RuntimeError(
        f"Missing runtime executable: {runtime_exe}. "
        "Build it manually, or rerun with --prepare-build."
    )


def run_egraph_optimization(
    runner: ChehabRunner,
    expression: str,
    vector_width: int,
    initial_ruleset: int,
    timeout_seconds: float,
) -> tuple[str, dict[str, Any], float]:
    started = time.perf_counter()
    result = runner.egraph_optimize(
        vector_width=vector_width,
        initial_ruleset=initial_ruleset,
        input_file=None,
        expression=expression,
        timeout_seconds=timeout_seconds,
    )
    elapsed = time.perf_counter() - started
    stdout = ensure_string(result.get("result", {}).get("stdout"))
    egraph_expression, _metadata_line, metadata = extract_egraph_stdout_payload(stdout)
    return egraph_expression.strip(), metadata, elapsed


def run_variant(
    runner: ChehabRunner,
    benchmark_name: str,
    variant: str,
    expression: str,
    vector_width: int,
    initial_ruleset: int,
    input_slot_count: int,
    default_input_value: int,
    warmup_runs: int,
    repeats: int,
    timeout_seconds: float,
) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    total_runs = warmup_runs + repeats

    for run_idx in range(1, total_runs + 1):
        phase = "warmup" if run_idx <= warmup_runs else "measured"
        measured_run_index = run_idx - warmup_runs if phase == "measured" else None
        row: dict[str, Any] = {
            "benchmark_name": benchmark_name,
            "variant": variant,
            "phase": phase,
            "run_index": run_idx,
            "measured_run_index": measured_run_index,
            "status": "error",
            "execution_time_ms": None,
            "remaining_noise_budget": None,
            "wall_time_seconds": None,
            "run_id": "",
            "error": "",
        }

        started = time.perf_counter()
        try:
            result = runner.run_veclang_expression(
                expression=expression,
                vector_width=vector_width,
                initial_ruleset=initial_ruleset,
                input_slot_count=input_slot_count,
                default_input_value=default_input_value,
                input_values={},
                timeout_seconds=timeout_seconds,
            )
            elapsed = time.perf_counter() - started
            metrics = result.get("he_metrics", {}) if isinstance(result, dict) else {}
            execution_time_ms = metrics.get("execution_time_ms")
            remaining_noise_budget = metrics.get("remaining_noise_budget")

            row["wall_time_seconds"] = round(elapsed, 6)
            row["run_id"] = ensure_string(result.get("run_id", ""))
            row["execution_time_ms"] = float(execution_time_ms) if isinstance(execution_time_ms, (int, float)) else None
            row["remaining_noise_budget"] = (
                int(remaining_noise_budget)
                if isinstance(remaining_noise_budget, int)
                else None
            )
            row["status"] = "ok" if row["execution_time_ms"] is not None else "missing_metrics"
        except Exception as exc:  # pylint: disable=broad-except
            elapsed = time.perf_counter() - started
            row["wall_time_seconds"] = round(elapsed, 6)
            row["status"] = "error"
            row["error"] = compact_error(exc)

        all_rows.append(row)

    return all_rows


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.mean(values)


def _safe_median(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def _safe_stdev(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def _safe_min(values: list[float]) -> float | None:
    if not values:
        return None
    return min(values)


def _safe_max(values: list[float]) -> float | None:
    if not values:
        return None
    return max(values)


def summarize_variant(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [row for row in rows if row.get("phase") == "measured"]
    ok_rows = [
        row
        for row in measured
        if row.get("status") == "ok" and isinstance(row.get("execution_time_ms"), float)
    ]
    times = [row["execution_time_ms"] for row in ok_rows]
    noises = [
        row["remaining_noise_budget"]
        for row in ok_rows
        if isinstance(row.get("remaining_noise_budget"), int)
    ]

    return {
        "measured_runs": len(measured),
        "successful_runs": len(ok_rows),
        "failed_runs": len(measured) - len(ok_rows),
        "median_execution_time_ms": _safe_median(times),
        "mean_execution_time_ms": _safe_mean(times),
        "stdev_execution_time_ms": _safe_stdev(times),
        "min_execution_time_ms": _safe_min(times),
        "max_execution_time_ms": _safe_max(times),
        "median_noise_budget": _safe_median([float(v) for v in noises]) if noises else None,
        "mean_noise_budget": _safe_mean([float(v) for v in noises]) if noises else None,
    }


def build_summary_row(
    case: BenchmarkCase,
    input_slot_count: int,
    vector_width: int,
    initial_ruleset: int,
    egraph_metadata: dict[str, Any],
    egraph_optimize_status: str,
    egraph_optimize_error: str,
    egraph_optimize_elapsed_seconds: float | None,
    optimized_summary: dict[str, Any],
    egraph_summary: dict[str, Any],
) -> dict[str, Any]:
    opt_median = optimized_summary.get("median_execution_time_ms")
    egr_median = egraph_summary.get("median_execution_time_ms")

    winner = "insufficient_data"
    median_delta_ms = None
    optimized_vs_egraph_speedup = None
    if isinstance(opt_median, (int, float)) and isinstance(egr_median, (int, float)):
        median_delta_ms = float(opt_median) - float(egr_median)
        if opt_median < egr_median:
            winner = "optimized"
        elif egr_median < opt_median:
            winner = "egraph"
        else:
            winner = "tie"
        if opt_median != 0:
            optimized_vs_egraph_speedup = float(egr_median) / float(opt_median)

    return {
        "benchmark_name": case.benchmark_name,
        "source_status": case.source_status,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "input_slot_count": input_slot_count,
        "vector_width": vector_width,
        "initial_ruleset": initial_ruleset,
        "actual_expression_length": len(case.actual_expression),
        "optimized_expression_length": len(case.optimized_expression),
        "egraph_iteration": egraph_metadata.get("egraph_iteration"),
        "egraph_stop_reached": egraph_metadata.get("stop_reached"),
        "egraph_optimize_status": egraph_optimize_status,
        "egraph_optimize_error": egraph_optimize_error,
        "egraph_optimize_elapsed_seconds": egraph_optimize_elapsed_seconds,
        "optimized_measured_runs": optimized_summary["measured_runs"],
        "optimized_successful_runs": optimized_summary["successful_runs"],
        "optimized_failed_runs": optimized_summary["failed_runs"],
        "optimized_median_execution_time_ms": optimized_summary["median_execution_time_ms"],
        "optimized_mean_execution_time_ms": optimized_summary["mean_execution_time_ms"],
        "optimized_stdev_execution_time_ms": optimized_summary["stdev_execution_time_ms"],
        "optimized_min_execution_time_ms": optimized_summary["min_execution_time_ms"],
        "optimized_max_execution_time_ms": optimized_summary["max_execution_time_ms"],
        "optimized_median_noise_budget": optimized_summary["median_noise_budget"],
        "optimized_mean_noise_budget": optimized_summary["mean_noise_budget"],
        "egraph_measured_runs": egraph_summary["measured_runs"],
        "egraph_successful_runs": egraph_summary["successful_runs"],
        "egraph_failed_runs": egraph_summary["failed_runs"],
        "egraph_median_execution_time_ms": egraph_summary["median_execution_time_ms"],
        "egraph_mean_execution_time_ms": egraph_summary["mean_execution_time_ms"],
        "egraph_stdev_execution_time_ms": egraph_summary["stdev_execution_time_ms"],
        "egraph_min_execution_time_ms": egraph_summary["min_execution_time_ms"],
        "egraph_max_execution_time_ms": egraph_summary["max_execution_time_ms"],
        "egraph_median_noise_budget": egraph_summary["median_noise_budget"],
        "egraph_mean_noise_budget": egraph_summary["mean_noise_budget"],
        "median_delta_ms_optimized_minus_egraph": median_delta_ms,
        "optimized_vs_egraph_speedup": optimized_vs_egraph_speedup,
        "winner_by_median_execution_time": winner,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    args.input_json = args.input_json.resolve()
    args.output_csv = args.output_csv.resolve()
    if args.runs_csv is not None:
        args.runs_csv = args.runs_csv.resolve()

    if not args.input_json.exists():
        print(f"ERROR: Input JSON does not exist: {args.input_json}", file=sys.stderr)
        return 2

    try:
        all_cases = load_cases(args.input_json, include_non_completed=args.include_non_completed)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR: Failed to load cases from {args.input_json}: {exc}", file=sys.stderr)
        return 2

    selected = select_cases(args, all_cases)
    print(f"Loaded {len(all_cases)} eligible benchmarks; selected {len(selected)}.")
    if not selected:
        print("Nothing to run.")
        return 0

    if args.dry_run:
        for idx, case in enumerate(selected, start=1):
            slot_count = infer_slot_count(args, case)
            vector_width = infer_vector_width(args, case, slot_count=slot_count)
            print(
                f"{idx:03d}. {case.benchmark_name} "
                f"(slot_count={slot_count}, vector_width={vector_width})"
            )
        return 0

    try:
        runner, config = build_runner(args)
        runtime_exe = ensure_runtime_executable(runner, config, args)
        print(f"Using runtime executable: {runtime_exe}")
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR: Build/runtime preparation failed: {compact_error(exc, max_len=600)}", file=sys.stderr)
        return 2

    summary_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []

    total = len(selected)
    for idx, case in enumerate(selected, start=1):
        slot_count = infer_slot_count(args, case)
        vector_width = infer_vector_width(args, case, slot_count=slot_count)
        print(
            f"[{idx:03d}/{total:03d}] {case.benchmark_name} "
            f"(slot_count={slot_count}, vector_width={vector_width})"
        )

        egraph_expression = ""
        egraph_metadata: dict[str, Any] = {}
        egraph_optimize_status = "ok"
        egraph_optimize_error = ""
        egraph_optimize_elapsed_seconds: float | None = None

        try:
            egraph_expression, egraph_metadata, egraph_optimize_elapsed_seconds = run_egraph_optimization(
                runner=runner,
                expression=case.actual_expression,
                vector_width=vector_width,
                initial_ruleset=args.initial_ruleset,
                timeout_seconds=args.egraph_timeout_seconds,
            )
        except Exception as exc:  # pylint: disable=broad-except
            egraph_optimize_status = "error"
            egraph_optimize_error = compact_error(exc)
            if args.fail_fast:
                print(
                    f"ERROR: egraph optimization failed for {case.benchmark_name}: {egraph_optimize_error}",
                    file=sys.stderr,
                )
                return 1

        optimized_runs = run_variant(
            runner=runner,
            benchmark_name=case.benchmark_name,
            variant="optimized",
            expression=case.optimized_expression,
            vector_width=vector_width,
            initial_ruleset=args.initial_ruleset,
            input_slot_count=slot_count,
            default_input_value=args.default_input_value,
            warmup_runs=args.warmup_runs,
            repeats=args.repeats,
            timeout_seconds=args.run_timeout_seconds,
        )
        run_rows.extend(optimized_runs)

        egraph_runs: list[dict[str, Any]] = []
        if egraph_expression:
            egraph_runs = run_variant(
                runner=runner,
                benchmark_name=case.benchmark_name,
                variant="egraph",
                expression=egraph_expression,
                vector_width=vector_width,
                initial_ruleset=args.initial_ruleset,
                input_slot_count=slot_count,
                default_input_value=args.default_input_value,
                warmup_runs=args.warmup_runs,
                repeats=args.repeats,
                timeout_seconds=args.run_timeout_seconds,
            )
            run_rows.extend(egraph_runs)

        optimized_summary = summarize_variant(optimized_runs)
        egraph_summary = summarize_variant(egraph_runs)
        summary_row = build_summary_row(
            case=case,
            input_slot_count=slot_count,
            vector_width=vector_width,
            initial_ruleset=args.initial_ruleset,
            egraph_metadata=egraph_metadata,
            egraph_optimize_status=egraph_optimize_status,
            egraph_optimize_error=egraph_optimize_error,
            egraph_optimize_elapsed_seconds=egraph_optimize_elapsed_seconds,
            optimized_summary=optimized_summary,
            egraph_summary=egraph_summary,
        )
        summary_rows.append(summary_row)

        print(
            "    optimized median(ms)="
            f"{summary_row['optimized_median_execution_time_ms']} | "
            "egraph median(ms)="
            f"{summary_row['egraph_median_execution_time_ms']} | "
            f"winner={summary_row['winner_by_median_execution_time']}"
        )

    write_csv(args.output_csv, summary_rows)
    print(f"Summary CSV written to: {args.output_csv}")

    if not args.skip_runs_csv:
        write_csv(args.runs_csv, run_rows)
        print(f"Per-run CSV written to: {args.runs_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
