#!/usr/bin/env python3
"""Run FHE-Evolve on VecLang benchmarks and aggregate results into JSON.

For each benchmark in the dataset, this script:
  1. Writes the reference expression to a temporary .vec file.
  2. Invokes FHE-Evolve (via its CLI) with the configured YAML and evaluator.
  3. Reads the best expression from the output directory.
  4. Normalizes the result into the shared lite-1.0 schema so it is directly
     comparable with the agentic / codex results.

Benchmark source: RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt
Config:           chehab-llm/fhe-evolve/test_run/test_config.yaml
Evaluator:        chehab-llm/fhe-evolve/evaluate_veclang.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


DEFAULT_BENCHMARKS_FILE = Path("./RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt")
DEFAULT_OUTPUT_JSON = Path("./results/fhe_evolve_optimizer_results.json")
DEFAULT_RAW_DIR = Path("./results/fhe_evolve_optimizer_raw")
DEFAULT_CONFIG = Path("./chehab-llm/fhe-evolve/test_run/test_config.yaml")
DEFAULT_EVALUATOR = Path("./chehab-llm/fhe-evolve/evaluate_veclang.py")
DEFAULT_SCHEMA_VERSION = "lite-1.0"

# Regex to parse benchmark_name into bench_name + slot_count / tree params
SLOT_SUFFIX_RE = re.compile(r"^(.+?)_(\d+)$")
TREE_RE = re.compile(r"^tree_(\d+-\d+)-(\d+)_poly$")


@dataclass(frozen=True)
class BenchmarkCase:
    line_no: int
    name: str
    expression: str


# ---------------------------------------------------------------------------
# Benchmark loading (same format as other runners)
# ---------------------------------------------------------------------------

def load_benchmarks(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(f"Invalid benchmark line {line_no}: missing ':benchmark_name' suffix.")
            expression, name = line.rsplit(":", 1)
            expression = expression.strip()
            name = name.strip()
            if not expression or not name:
                raise ValueError(f"Invalid benchmark line {line_no}: empty expression or name.")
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


def sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "benchmark"


def find_output_dir_by_name(raw_dir: Path, name: str) -> Optional[Path]:
    """Locate an existing NNN_<safe_name> output directory by benchmark name.

    Used by the re-extract flow, where run_idx numbering is not known up front.
    """
    if not raw_dir.is_dir():
        return None
    safe = sanitize_filename(name)
    pattern = re.compile(r"^\d{3}_(.+)$")
    for candidate in sorted(raw_dir.iterdir()):
        if not candidate.is_dir():
            continue
        match = pattern.match(candidate.name)
        if match and match.group(1) == safe:
            return candidate
    return None


# ---------------------------------------------------------------------------
# Infer slot count / vector width from benchmark name
# ---------------------------------------------------------------------------

def infer_slot_count(benchmark_name: str) -> int:
    tree_match = TREE_RE.match(benchmark_name)
    if tree_match:
        return 1  # tree benchmarks use slot_count=1
    suffix_match = SLOT_SUFFIX_RE.match(benchmark_name)
    if suffix_match:
        return int(suffix_match.group(2))
    return 1


# ---------------------------------------------------------------------------
# Read best expression from fhe-evolve output directory
# ---------------------------------------------------------------------------

def read_best_expression(output_dir: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Read the best expression, metrics, and evolution summary from an fhe-evolve output dir.

    FHE-Evolve stores results in:
      - <output_dir>/best/best_program.vec          (best expression)
      - <output_dir>/best/best_program_info.json    (best metrics)
      - <output_dir>/checkpoints/checkpoint_N/      (periodic snapshots)
      - <output_dir>/evolution_summary.json          (run-level summary)

    Returns (expression_text, metrics_dict, evolution_summary_dict).
    """
    expression = ""

    # Primary: best/ directory (written at end of evolution)
    best_dir = output_dir / "best"
    for ext in (".vec", ".txt", ""):
        candidate = best_dir / f"best_program{ext}"
        if candidate.exists():
            expression = candidate.read_text(encoding="utf-8").strip()
            break

    # Fallback: root-level best_program.vec (legacy path)
    if not expression:
        best_vec = output_dir / "best_program.vec"
        if best_vec.exists():
            expression = best_vec.read_text(encoding="utf-8").strip()

    # Fallback: latest checkpoint
    if not expression:
        checkpoints_dir = output_dir / "checkpoints"
        if checkpoints_dir.is_dir():
            checkpoint_dirs = sorted(
                [d for d in checkpoints_dir.iterdir() if d.is_dir()],
                key=lambda d: d.name,
                reverse=True,
            )
            for cp in checkpoint_dirs:
                for ext in (".vec", ".txt", ""):
                    candidate = cp / f"best_program{ext}"
                    if candidate.exists():
                        expression = candidate.read_text(encoding="utf-8").strip()
                        break
                if expression:
                    break

    # --- Metrics ---
    metrics: dict[str, Any] = {}

    # Primary: best/best_program_info.json (contains full metrics dict)
    best_info = best_dir / "best_program_info.json"
    if best_info.exists():
        try:
            data = json.loads(best_info.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                metrics = data.get("metrics", {})
                if not expression:
                    expression = data.get("code", "") or ""
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: root-level best_metrics.json (legacy path)
    if not metrics:
        best_metrics_json = output_dir / "best_metrics.json"
        if best_metrics_json.exists():
            try:
                metrics = json.loads(best_metrics_json.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, ValueError):
                pass

    # Fallback: latest checkpoint best_program_info.json
    if not metrics:
        checkpoints_dir = output_dir / "checkpoints"
        if checkpoints_dir.is_dir():
            checkpoint_dirs = sorted(
                [d for d in checkpoints_dir.iterdir() if d.is_dir()],
                key=lambda d: d.name,
                reverse=True,
            )
            for cp in checkpoint_dirs:
                cp_info = cp / "best_program_info.json"
                if cp_info.exists():
                    try:
                        data = json.loads(cp_info.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            metrics = data.get("metrics", {})
                    except (json.JSONDecodeError, ValueError):
                        pass
                    if metrics:
                        break

    # --- Evolution summary ---
    evolution_summary: dict[str, Any] = {}
    summary_path = output_dir / "evolution_summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                evolution_summary = data
                if not metrics:
                    metrics = data.get("best_metrics", {})
                if not expression:
                    expression = data.get("best_code", "") or ""
        except (json.JSONDecodeError, ValueError):
            pass

    return expression, metrics, evolution_summary


# ---------------------------------------------------------------------------
# Evolution trace summarization
# ---------------------------------------------------------------------------

def summarize_trace(trace_path: Path) -> dict[str, Any]:
    """Parse evolution_trace.jsonl and compute compact per-run statistics.

    Aggregates model/mutation usage, timing, success rate, and a sparse
    convergence curve (one point per improvement). Safe to call on
    missing or partially-written traces.
    """
    if not trace_path.exists() or not trace_path.is_file():
        return {}

    total = 0
    successful = 0
    model_counts: dict[str, int] = {}
    mutation_counts: dict[str, int] = {}
    island_counts: dict[str, int] = {}
    iteration_times: list[float] = []
    llm_times: list[float] = []
    eval_times: list[float] = []

    best_so_far = float("-inf")
    first_hit_best_iteration: int | None = None
    first_hit_best_wall_clock: float | None = None
    t0: float | None = None
    convergence_curve: list[dict[str, Any]] = []

    try:
        with trace_path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict):
                    continue

                total += 1

                ts = entry.get("timestamp")
                if t0 is None and isinstance(ts, (int, float)):
                    t0 = float(ts)

                meta = entry.get("metadata") or {}
                if isinstance(meta, dict):
                    model = meta.get("model_used")
                    if isinstance(model, str):
                        model_counts[model] = model_counts.get(model, 0) + 1
                    mtype = meta.get("mutation_type")
                    if isinstance(mtype, str):
                        mutation_counts[mtype] = mutation_counts.get(mtype, 0) + 1
                    for key, bucket in (
                        ("iteration_time", iteration_times),
                        ("llm_generation_time", llm_times),
                        ("evaluation_time", eval_times),
                    ):
                        v = meta.get(key)
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            bucket.append(float(v))

                island = entry.get("island_id")
                if isinstance(island, int):
                    key = f"island_{island}"
                    island_counts[key] = island_counts.get(key, 0) + 1

                child = entry.get("child_metrics") or {}
                if not isinstance(child, dict):
                    continue
                correctness = child.get("correctness")
                score = child.get("combined_score")
                iteration = entry.get("iteration")

                if correctness == 1.0 and isinstance(score, (int, float)) and not isinstance(score, bool):
                    successful += 1
                    score_f = float(score)
                    if score_f > best_so_far:
                        best_so_far = score_f
                        if isinstance(iteration, int):
                            first_hit_best_iteration = iteration
                            convergence_curve.append({
                                "iteration": iteration,
                                "best_score": round(score_f, 6),
                            })
                        if isinstance(ts, (int, float)) and t0 is not None:
                            first_hit_best_wall_clock = float(ts) - t0
    except (OSError, UnicodeDecodeError):
        return {}

    def _mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None

    summary: dict[str, Any] = {
        "total_trace_entries": total,
        "successful_mutations": successful,
        "success_rate": round(successful / total, 4) if total else None,
        "model_usage_counts": model_counts,
        "mutation_type_counts": mutation_counts,
        "island_activity_counts": island_counts,
        "mean_iteration_time_s": _mean(iteration_times),
        "mean_llm_generation_time_s": _mean(llm_times),
        "mean_evaluation_time_s": _mean(eval_times),
        "total_evolution_time_s": round(sum(iteration_times), 3) if iteration_times else None,
        "first_hit_best_iteration": first_hit_best_iteration,
        "first_hit_best_wall_clock_s": (
            round(first_hit_best_wall_clock, 3)
            if first_hit_best_wall_clock is not None
            else None
        ),
        "best_score_reached": round(best_so_far, 6) if best_so_far > float("-inf") else None,
        "convergence_curve": convergence_curve,
    }
    return summary


# ---------------------------------------------------------------------------
# Build lite-1.0 record from fhe-evolve results
# ---------------------------------------------------------------------------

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


def build_lite_record(
    benchmark_name: str,
    input_expression: str,
    optimized_expression: str,
    evolve_metrics: dict[str, Any],
    elapsed_seconds: float,
    status: str,
    error: str,
    schema_version: str,
    evolution_summary: dict[str, Any] | None = None,
    trace_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a lite-1.0 record from fhe-evolve output metrics."""

    # FHE-Evolve metrics keys: combined_score, correctness, raw_weighted_cost,
    # raw_mul_depth, raw_rotation_count, raw_total_ops, raw_expression_depth,
    # execution_time_ms, remaining_noise_budget, reference_execution_time_ms, etc.

    sym_after: dict[str, Any] = {}
    if evolve_metrics:
        md = _i(evolve_metrics.get("raw_mul_depth"))
        ed = _i(evolve_metrics.get("raw_expression_depth"))
        ops = _i(evolve_metrics.get("raw_total_ops"))
        if md is not None:
            sym_after["multiplicative_depth"] = md
        if ed is not None:
            sym_after["expression_depth"] = ed
        if ops is not None:
            sym_after["total_operations"] = ops

    exec_after: dict[str, float | int | None] = {
        "execution_time_ms": _f(evolve_metrics.get("execution_time_ms")),
        "remaining_noise_budget": _i(evolve_metrics.get("remaining_noise_budget")),
    }

    record: dict[str, Any] = {
        "schema_version": schema_version,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_name": benchmark_name,
        "attempts": 1,
        "status": status,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "expressions": {
            "actual_expression": input_expression,
            "optimized_expression": optimized_expression,
        },
        "think": f"<think>fhe-evolve run: combined_score={evolve_metrics.get('combined_score', 'N/A')}</think>",
        "metrics": {
            "symbolic": {
                "before": {},
                "after": sym_after,
                "delta": {},
            },
            "execution": {
                "before": {"execution_time_ms": None, "remaining_noise_budget": None},
                "after": exec_after,
                "delta": {"execution_time_ms": None, "remaining_noise_budget": None},
            },
        },
    }
    if error:
        record["error"] = error

    # Add fhe-evolve-specific metrics (flat; nested structures preserved in evolution_summary)
    op_counts = evolve_metrics.get("operation_counts")
    compiler_evaluated = evolve_metrics.get("compiler_evaluated")
    record["fhe_evolve_metrics"] = {
        "combined_score": _f(evolve_metrics.get("combined_score")),
        "correctness": _f(evolve_metrics.get("correctness")),
        "compiler_evaluated": bool(compiler_evaluated) if compiler_evaluated is not None else None,
        "raw_weighted_cost": _f(evolve_metrics.get("raw_weighted_cost")),
        "raw_rotation_count": _i(evolve_metrics.get("raw_rotation_count")),
        "raw_total_ops": _i(evolve_metrics.get("raw_total_ops")),
        "raw_mul_depth": _f(evolve_metrics.get("raw_mul_depth")),
        "raw_expression_depth": _f(evolve_metrics.get("raw_expression_depth")),
        "vectorization_ratio": _f(evolve_metrics.get("vectorization_ratio")),
        "rotation_share": _f(evolve_metrics.get("rotation_share")),
        "runtime_cv": _f(evolve_metrics.get("runtime_cv")),
        "execution_time_ms": _f(evolve_metrics.get("execution_time_ms")),
        "robust_execution_time_ms": _f(evolve_metrics.get("robust_execution_time_ms")),
        "reference_execution_time_ms": _f(evolve_metrics.get("reference_execution_time_ms")),
        "runtime_component": _f(evolve_metrics.get("runtime_component")),
        "runtime_confidence": _f(evolve_metrics.get("runtime_confidence")),
        "remaining_noise_budget": _i(evolve_metrics.get("remaining_noise_budget")),
        "operation_counts": op_counts if isinstance(op_counts, dict) else None,
    }

    # Add evolution summary (iterations, improvements, convergence data)
    if evolution_summary:
        record["evolution_summary"] = evolution_summary

    # Add trace summary (per-iteration stats, convergence curve, model usage)
    if trace_summary:
        record["trace_summary"] = trace_summary

    return record


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FHE-Evolve on VecLang benchmarks and write JSON results.",
    )
    parser.add_argument(
        "--benchmarks-file", type=Path,
        default=DEFAULT_BENCHMARKS_FILE,
        help=f"Benchmark list file (default: {DEFAULT_BENCHMARKS_FILE})",
    )
    parser.add_argument(
        "--config", type=Path,
        default=DEFAULT_CONFIG,
        help=f"FHE-Evolve config YAML (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--evaluator", type=Path,
        default=DEFAULT_EVALUATOR,
        help=f"Evaluator script (default: {DEFAULT_EVALUATOR})",
    )
    parser.add_argument(
        "--output-json", type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Aggregated JSON output path (default: {DEFAULT_OUTPUT_JSON})",
    )
    parser.add_argument(
        "--raw-dir", type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Per-benchmark output directory (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--iterations", type=int, default=None,
        help="Override max_iterations from config",
    )
    parser.add_argument("--start-line", type=int, default=1, help="1-based line to start from")
    parser.add_argument("--max-benchmarks", type=int, default=None, help="Max benchmarks to run")
    parser.add_argument(
        "--only-benchmark", action="append", default=[],
        help="Run only matching benchmark name(s); repeatable",
    )
    parser.add_argument("--name-regex", default=None, help="Regex filter on benchmark names")
    parser.add_argument(
        "--timeout-seconds", type=int, default=7200,
        help="Per-benchmark timeout (default: 7200 = 2h)",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-present benchmarks")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop at first error")
    parser.add_argument("--dry-run", action="store_true", help="Show selected benchmarks and exit")
    parser.add_argument(
        "--keep-output-dirs", action="store_true", default=True,
        help="Keep per-benchmark fhe-evolve output directories (default: True, required for graphs)",
    )
    parser.add_argument(
        "--no-keep-output-dirs", dest="keep_output_dirs", action="store_false",
        help="Remove per-benchmark output directories after extracting results",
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
        "--api-base", default=None,
        help="Override LLM API base URL",
    )
    parser.add_argument(
        "--primary-model", default=None,
        help="Override primary LLM model name",
    )
    parser.add_argument(
        "--log-level", default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="FHE-Evolve log level",
    )
    parser.add_argument(
        "--reextract-only", action="store_true",
        help=(
            "Skip running fhe-evolve entirely; re-parse existing per-benchmark "
            "output directories and refresh their rows in the JSON (metrics, "
            "evolution_summary, trace_summary). Preserves original "
            "status/error/elapsed/run_utc from existing rows."
        ),
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    args.benchmarks_file = args.benchmarks_file.resolve()
    args.config = args.config.resolve()
    args.evaluator = args.evaluator.resolve()
    args.output_json = args.output_json.resolve()
    args.raw_dir = args.raw_dir.resolve()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    for required in (args.benchmarks_file, args.config, args.evaluator):
        if not required.exists():
            print(f"ERROR: Missing required file: {required}", file=sys.stderr)
            return 2

    try:
        results: list[dict[str, Any]] = load_existing_results(args.output_json)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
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

    fhe_evolve_dir = repo_root / "chehab-llm" / "fhe-evolve"

    for run_idx, case in enumerate(selected, start=1):
        safe_name = sanitize_filename(case.name)

        # ---- Re-extract mode: skip subprocess, just re-parse existing dir ----
        if args.reextract_only:
            existing = next(
                (r for r in results
                 if (r.get("benchmark_name") or "").strip() == case.name),
                None,
            )
            if existing is None:
                # No prior row for this benchmark — nothing to refresh.
                continue

            benchmark_output_dir = find_output_dir_by_name(args.raw_dir, case.name)
            if benchmark_output_dir is None or not benchmark_output_dir.is_dir():
                print(f"[{run_idx:03d}/{len(selected):03d}] {case.name}: no output dir, skipping")
                continue

            print(f"[{run_idx:03d}/{len(selected):03d}] {case.name} <- {benchmark_output_dir.name}")

            try:
                optimized_expression, evolve_metrics, evolution_summary = read_best_expression(benchmark_output_dir)
            except Exception as exc:
                print(f"    -> reextract_error: {type(exc).__name__}: {exc}")
                continue

            trace_summary = summarize_trace(benchmark_output_dir / "evolution_trace.jsonl")

            # Preserve the original run's status, error, elapsed time, and run_utc.
            preserved_status = existing.get("status", "completed") or "completed"
            preserved_error = existing.get("error", "") or ""
            try:
                preserved_elapsed = float(existing.get("elapsed_seconds", 0.0) or 0.0)
            except (TypeError, ValueError):
                preserved_elapsed = 0.0

            record = build_lite_record(
                benchmark_name=case.name,
                input_expression=case.expression,
                optimized_expression=optimized_expression,
                evolve_metrics=evolve_metrics,
                elapsed_seconds=preserved_elapsed,
                status=preserved_status,
                error=preserved_error,
                schema_version=args.schema_version,
                evolution_summary=evolution_summary or None,
                trace_summary=trace_summary or None,
            )
            # Keep original timestamp so re-extract doesn't masquerade as a fresh run.
            if existing.get("run_utc"):
                record["run_utc"] = existing["run_utc"]

            upsert_record(results, record)
            write_results(args.output_json, results)

            score = evolve_metrics.get("combined_score") if isinstance(evolve_metrics, dict) else None
            score_str = f", score={score:.2f}" if isinstance(score, (int, float)) else ""
            print(f"    -> reextracted (status={preserved_status}{score_str})")
            continue

        # ---- Normal run path ----
        benchmark_output_dir = args.raw_dir / f"{run_idx:03d}_{safe_name}"
        print(f"[{run_idx:03d}/{len(selected):03d}] {case.name} (line {case.line_no})")

        started = time.time()
        error_text = ""
        status = "unknown"
        optimized_expression = ""
        evolve_metrics: dict[str, Any] = {}
        evolution_summary: dict[str, Any] = {}

        # Write reference expression to a temporary .vec file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".vec", prefix=f"{safe_name}_ref_", delete=False,
        ) as ref_file:
            ref_file.write(case.expression + "\n")
            ref_path = Path(ref_file.name)

        try:
            # Determine slot count for environment variables
            slot_count = infer_slot_count(case.name)

            # Build environment for the evaluator
            env = os.environ.copy()
            env["REFERENCE_EXPRESSION_PATH"] = str(ref_path)
            env["CHEHAB_WORKSPACE_ROOT"] = str(repo_root)
            env["CHEHAB_BUILD_DIR"] = str(repo_root / "build")
            env["VECLANG_INPUT_SLOT_COUNT"] = str(slot_count)
            # Let the evaluator infer vector width from expression

            # Build fhe-evolve CLI command
            cmd: list[str] = [
                sys.executable, "-m", "fhe_evolve.cli",
                str(ref_path),
                str(args.evaluator),
                "--config", str(args.config),
                "--output", str(benchmark_output_dir),
            ]
            if args.iterations is not None:
                cmd.extend(["--iterations", str(args.iterations)])
            if args.api_base:
                cmd.extend(["--api-base", args.api_base])
            if args.primary_model:
                cmd.extend(["--primary-model", args.primary_model])
            if args.log_level:
                cmd.extend(["--log-level", args.log_level])

            proc = subprocess.run(
                cmd,
                cwd=str(fhe_evolve_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout_seconds,
            )

            # Save stdout/stderr
            (benchmark_output_dir / "stdout.log").parent.mkdir(parents=True, exist_ok=True)
            (benchmark_output_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
            (benchmark_output_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")

            if proc.returncode != 0:
                error_text = f"fhe_evolve_exit_code_{proc.returncode}"
                status = "fhe_evolve_error"
                # Still try to read any partial results
            else:
                status = "completed"

            # Read best expression from output
            optimized_expression, evolve_metrics, evolution_summary = read_best_expression(benchmark_output_dir)

            if not optimized_expression:
                if not error_text:
                    error_text = "no_best_expression_found"
                    status = "fhe_evolve_no_result"

        except subprocess.TimeoutExpired:
            error_text = f"timeout_after_{args.timeout_seconds}s"
            status = "fhe_evolve_timeout"
            # Try to read partial results
            if benchmark_output_dir.is_dir():
                optimized_expression, evolve_metrics, evolution_summary = read_best_expression(benchmark_output_dir)
        except Exception as exc:
            error_text = f"subprocess_error:{type(exc).__name__}:{exc}"
            status = "fhe_evolve_error"
        finally:
            # Clean up reference file
            try:
                ref_path.unlink(missing_ok=True)
            except Exception:
                pass

        elapsed = time.time() - started

        trace_summary = summarize_trace(benchmark_output_dir / "evolution_trace.jsonl")

        record = build_lite_record(
            benchmark_name=case.name,
            input_expression=case.expression,
            optimized_expression=optimized_expression,
            evolve_metrics=evolve_metrics,
            elapsed_seconds=elapsed,
            status=status,
            error=error_text,
            schema_version=args.schema_version,
            evolution_summary=evolution_summary or None,
            trace_summary=trace_summary or None,
        )

        if args.allow_duplicate_benchmarks:
            results.append(record)
        else:
            upsert_record(results, record)
        write_results(args.output_json, results)

        short = f"{status}"
        score = evolve_metrics.get("combined_score")
        if score is not None:
            short += f" (score={score:.2f})"
        if error_text:
            short += f" [{error_text}]"
        print(f"    -> {short}")

        # Optionally clean up output dir
        if not args.keep_output_dirs and benchmark_output_dir.is_dir():
            shutil.rmtree(benchmark_output_dir, ignore_errors=True)

        if args.stop_on_error and error_text:
            print("Stopping on error as requested.")
            return 1

    print(f"Finished. JSON written to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())