#!/usr/bin/env python3
"""Evaluate GRPO optimization results on the CHEHAB FHE compiler.

For each benchmark in a GRPO results JSON, this script:
1. Collects all intermediate expressions (expr_after at each step)
2. Strips <ID:N> tags to produce valid VecLang expressions
3. Runs each expression through veclang_runtime -> HE codegen -> HE execution
4. Measures remaining noise budget and execution time
5. Selects the best expression per benchmark (highest noise budget, then lowest time)
6. Writes a JSON report with per-benchmark results and per-step metrics

Requires:
- The project built with cmake (including veclang_runtime)
- The he_template files from the khaled/fhe-evolve branch
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OPERATIONS = ["add", "sub", "multiply_plain", "rotate_rows", "negate", "multiply"]

SLOT_SUFFIX_RE = re.compile(r"^(.+?)_(\d+)$")
TREE_RE = re.compile(r"^tree_(\d+-\d+)-(\d+)_poly$")
ID_TAG_RE = re.compile(r"\s*<ID:\d+>")
# Matches leaf nodes wrapped in parens after ID stripping: (symbol) -> symbol
UNWRAP_LEAF_RE = re.compile(r"\(([A-Za-z0-9_.-]+)\)")

EXEC_RE = re.compile(r"execution_time_\(ms\):\s*([0-9]+(?:\.[0-9]+)?)")
NOISE_RE = re.compile(r"Remaining_noise_budget:\s*(-?\d+)")
TEMPLATE_NOISE_RE = re.compile(
    r"^[^:\s]+:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$",
    re.MULTILINE,
)

SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
RESERVED_SYMBOLS = {
    "Vec", "VecAdd", "VecMul", "VecMinus", "VecNeg",
    "VecAddRot", "VecMulRot", "VecMinusRot", "Rot", "SumVec",
}

EXCEPTIONS = {"max", "sort", "discrete_cosin_transform", "poly_derivative"}

HE_TEMPLATE_FILES = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class StepMetrics:
    step: int
    rule: str
    cost_before: float
    cost_after: float
    expression: str
    noise_budget: Optional[int] = None
    execution_time_ms: Optional[float] = None
    op_counts: Optional[dict[str, int]] = None
    error: Optional[str] = None


@dataclass
class BenchmarkResult:
    benchmark_name: str
    bench_dir: str
    slot_count: int
    initial_cost: float
    final_cost: float
    steps_taken: int
    best_step: Optional[int] = None
    best_expression: Optional[str] = None
    best_noise_budget: Optional[int] = None
    best_execution_time_ms: Optional[float] = None
    best_cost: Optional[float] = None
    best_op_counts: Optional[dict[str, int]] = None
    step_metrics: list[StepMetrics] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Expression cleaning
# ---------------------------------------------------------------------------

def strip_id_tags(expr: str) -> str:
    """Remove all <ID:N> tags and unwrap parenthesized leaf nodes.

    GRPO expressions have leaf nodes as ``(symbol <ID:N>)``.  After stripping
    the ID tag we get ``(symbol)`` which the VecLang parser cannot handle —
    leaf symbols must appear bare.  We iteratively unwrap until no single-token
    parens remain (handles nested cases).
    """
    cleaned = ID_TAG_RE.sub("", expr)
    # Iteratively unwrap (leaf) -> leaf until stable
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = UNWRAP_LEAF_RE.sub(r"\1", cleaned)
    return cleaned


def extract_expression_symbols(expression: str) -> list[str]:
    """Extract non-reserved symbol names from an expression."""
    symbols: list[str] = []
    seen: set[str] = set()
    for token in SYMBOL_RE.findall(expression):
        if token in RESERVED_SYMBOLS or token in seen:
            continue
        seen.add(token)
        symbols.append(token)
    return symbols


# ---------------------------------------------------------------------------
# Benchmark case parsing
# ---------------------------------------------------------------------------

def parse_benchmark_name(name: str) -> tuple[str, int, Optional[str], Optional[int]]:
    """Parse benchmark name -> (bench_dir, slot_count, tree_regime, tree_depth)."""
    tree_match = TREE_RE.match(name)
    if tree_match:
        regime = tree_match.group(1)
        depth = int(tree_match.group(2))
        return "polynomials_coyote", 1, regime, depth

    suffix_match = SLOT_SUFFIX_RE.match(name)
    if suffix_match:
        return suffix_match.group(1), int(suffix_match.group(2)), None, None

    raise ValueError(f"Cannot parse benchmark name: {name}")


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------

def run_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=timeout,
    )


def make_env(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    venv_bin = repo_root / ".venv_rl" / "bin"
    if venv_bin.exists():
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    py_path = f"{repo_root / 'RL'}:{repo_root / 'RL' / 'pytrs'}"
    env["PYTHONPATH"] = (
        f"{py_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_path
    )
    env["MPLCONFIGDIR"] = "/tmp/matplotlib-chehab"
    return env


# ---------------------------------------------------------------------------
# IO and inputs preparation
# ---------------------------------------------------------------------------

def prepare_runtime_files(
    expression: str,
    source_io_path: Path,
    run_root: Path,
    bench_dir: Path,
    slot_count: int,
) -> int:
    """Write vectorized_code.txt, inputs.txt, and fhe_io_example.txt for the runtime."""
    io_lines = source_io_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not io_lines:
        raise ValueError(f"Empty IO file: {source_io_path}")

    header_tokens = io_lines[0].split()
    if len(header_tokens) < 3:
        raise ValueError(f"Malformatted IO header in {source_io_path}")

    file_slot_count = int(header_tokens[0])
    nb_inputs = int(header_tokens[1])
    nb_outputs = int(header_tokens[2])

    input_lines = list(io_lines[1 : 1 + nb_inputs])
    output_lines = io_lines[1 + nb_inputs : 1 + nb_inputs + nb_outputs]

    # Parse input names and types
    input_names: list[str] = []
    name_to_type: dict[str, int] = {}
    for line in input_lines:
        tokens = line.split()
        if len(tokens) < 3:
            continue
        name = tokens[0]
        input_names.append(name)
        try:
            name_to_type[name] = int(tokens[1])
        except ValueError:
            name_to_type[name] = 1

    # Add any symbols referenced in the expression but missing from inputs
    for symbol in extract_expression_symbols(expression):
        if symbol not in name_to_type:
            zeros = " ".join("0" for _ in range(file_slot_count))
            input_lines.append(f"{symbol} 1 0 {zeros}")
            input_names.append(symbol)
            name_to_type[symbol] = 1

    # Write updated IO file
    updated_header = f"{file_slot_count} {len(input_lines)} {len(output_lines)}"
    copied_io_lines = [updated_header, *input_lines, *output_lines]
    (bench_dir / "fhe_io_example.txt").write_text(
        "\n".join(copied_io_lines) + "\n", encoding="utf-8"
    )

    # Write inputs.txt
    input_types = [str(name_to_type[n]) for n in input_names]
    (run_root / "inputs.txt").write_text(
        " ".join(input_names) + "\n" + " ".join(input_types) + "\n",
        encoding="utf-8",
    )

    # Write vectorized_code.txt
    vector_width = slot_count
    metadata_line = f"{vector_width} {vector_width} 1 0"
    (run_root / "vectorized_code.txt").write_text(
        expression.strip() + "\n" + metadata_line + "\n",
        encoding="utf-8",
    )

    return vector_width


# ---------------------------------------------------------------------------
# HE execution and metric parsing
# ---------------------------------------------------------------------------

def parse_exec_and_noise(
    stdout_text: str, stderr_text: str
) -> tuple[Optional[float], Optional[int]]:
    text = f"{stdout_text}\n{stderr_text}"

    execution_time_ms: Optional[float] = None
    remaining_noise_budget: Optional[int] = None

    exec_match = EXEC_RE.search(text)
    if exec_match:
        execution_time_ms = float(exec_match.group(1))

    noise_match = NOISE_RE.search(text)
    if noise_match:
        remaining_noise_budget = int(noise_match.group(1))
    else:
        template_matches = TEMPLATE_NOISE_RE.findall(text)
        if template_matches:
            remaining_noise_budget = min(int(entry[1]) for entry in template_matches)

    return execution_time_ms, remaining_noise_budget


def count_operations(gen_he_cpp_path: Path) -> dict[str, int]:
    content = gen_he_cpp_path.read_text(encoding="utf-8", errors="replace")
    return {op: len(re.findall(rf"\b{op}", content)) for op in OPERATIONS}


# ---------------------------------------------------------------------------
# Single expression evaluation
# ---------------------------------------------------------------------------

def evaluate_expression(
    expression: str,
    bench_name: str,
    slot_count: int,
    run_dir: Path,
    source_io_path: Path,
    runtime_exe: Path,
    template_dir: Path,
    env: dict[str, str],
    timeout: int,
    he_runs: int = 3,
) -> tuple[Optional[int], Optional[float], Optional[dict[str, int]], Optional[str]]:
    """Run one expression through the full pipeline.

    Returns (noise_budget, execution_time_ms, op_counts, error).
    """
    if run_dir.exists():
        shutil.rmtree(run_dir)
    bench_dir = run_dir / "bench"
    he_dir = bench_dir / "he"
    he_dir.mkdir(parents=True, exist_ok=True)

    # Prepare runtime files
    try:
        prepare_runtime_files(
            expression=expression,
            source_io_path=source_io_path,
            run_root=run_dir,
            bench_dir=bench_dir,
            slot_count=slot_count,
        )
    except Exception as exc:
        return None, None, None, f"prepare_failed: {exc}"

    # Copy vectorized_code.txt and inputs.txt into bench_dir (where veclang_runtime runs)
    for fname in ("vectorized_code.txt", "inputs.txt"):
        src = run_dir / fname
        dst = bench_dir / fname
        if src.exists():
            shutil.copy2(src, dst)

    # Copy HE template files
    for filename in HE_TEMPLATE_FILES:
        shutil.copy2(template_dir / filename, he_dir / filename)

    # Run veclang_runtime (codegen)
    try:
        run_cmd([str(runtime_exe)], cwd=bench_dir, env=env, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.strip() or exc.stdout.strip() or "codegen_failed"
        return None, None, None, f"codegen_failed: {err}"
    except subprocess.TimeoutExpired:
        return None, None, None, "codegen_timeout"

    # Count operations
    gen_he_cpp = he_dir / "_gen_he_fhe.cpp"
    op_counts = count_operations(gen_he_cpp) if gen_he_cpp.exists() else None

    # Build HE code
    try:
        run_cmd(["cmake", "-S", ".", "-B", "build"], cwd=he_dir, env=env, timeout=timeout)
        run_cmd(["cmake", "--build", "build"], cwd=he_dir, env=env, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.strip() or exc.stdout.strip() or "he_build_failed"
        return None, None, op_counts, f"he_build_failed: {err}"
    except subprocess.TimeoutExpired:
        return None, None, op_counts, "he_build_timeout"

    # Run HE binary (multiple times, skip warmup run)
    he_main = he_dir / "build" / "main"
    if not he_main.exists():
        return None, None, op_counts, f"he_main_not_found: {he_main}"

    best_noise: Optional[int] = None
    exec_times: list[float] = []

    for counter in range(he_runs):
        try:
            proc = run_cmd([str(he_main)], cwd=he_main.parent, env=env, timeout=timeout)
        except subprocess.CalledProcessError as exc:
            err = exc.stderr.strip() or exc.stdout.strip() or "he_run_failed"
            return best_noise, None, op_counts, f"he_run_failed: {err}"
        except subprocess.TimeoutExpired:
            return best_noise, None, op_counts, "he_run_timeout"

        if counter == 0:
            # Warmup run - still capture noise budget
            _, noise = parse_exec_and_noise(proc.stdout, proc.stderr)
            if noise is not None:
                best_noise = noise
            continue

        exec_ms, noise = parse_exec_and_noise(proc.stdout, proc.stderr)
        if exec_ms is not None:
            exec_times.append(exec_ms)
        if noise is not None:
            best_noise = noise

    avg_exec = sum(exec_times) / len(exec_times) if exec_times else None
    return best_noise, avg_exec, op_counts, None


# ---------------------------------------------------------------------------
# Best expression selection
# ---------------------------------------------------------------------------

def select_best_step(metrics: list[StepMetrics]) -> Optional[int]:
    """Select the best step index.

    Criteria (in order):
    1. Must have a valid noise budget (> 0)
    2. Highest noise budget (more headroom = safer)
    3. On tie: lowest execution time
    4. On tie: lowest cost
    """
    valid = [
        m for m in metrics
        if m.noise_budget is not None and m.noise_budget > 0 and m.error is None
    ]
    if not valid:
        # Fall back to any step with successful execution
        valid = [m for m in metrics if m.error is None and m.execution_time_ms is not None]
    if not valid:
        return None

    valid.sort(
        key=lambda m: (
            -(m.noise_budget or 0),
            m.execution_time_ms or float("inf"),
            m.cost_after,
        )
    )
    return valid[0].step


# ---------------------------------------------------------------------------
# Input generation
# ---------------------------------------------------------------------------

def maybe_generate_inputs(
    bench_name: str,
    slot_count: int,
    build_path: Path,
    env: dict[str, str],
) -> None:
    if bench_name in EXCEPTIONS:
        return
    generator = build_path / f"generate_{bench_name}.py"
    if generator.exists():
        run_cmd(
            ["python3", str(generator), "--slot_count", str(slot_count)],
            cwd=build_path,
            env=env,
        )


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate_benchmark(
    benchmark: dict,
    repo_root: Path,
    env: dict[str, str],
    runtime_exe: Path,
    template_dir: Path,
    work_dir: Path,
    timeout: int,
    he_runs: int,
    evaluate_initial: bool,
) -> BenchmarkResult:
    name = benchmark["name"]
    bench_name, slot_count, tree_regime, tree_depth = parse_benchmark_name(name)

    result = BenchmarkResult(
        benchmark_name=name,
        bench_dir=bench_name,
        slot_count=slot_count,
        initial_cost=benchmark["initial_cost"],
        final_cost=benchmark["final_cost"],
        steps_taken=benchmark["steps_taken"],
    )

    build_path = repo_root / "build" / "benchmarks" / bench_name
    if not build_path.is_dir():
        result.errors.append(f"missing_build_path: {build_path}")
        return result

    # Generate IO file if needed
    try:
        maybe_generate_inputs(bench_name, slot_count, build_path, env)
    except Exception as exc:
        result.errors.append(f"generate_inputs_failed: {exc}")
        return result

    source_io_path = build_path / "fhe_io_example.txt"
    if not source_io_path.exists():
        result.errors.append(f"missing_io_file: {source_io_path}")
        return result

    # Collect expressions to evaluate: optionally initial + all step expr_after
    expressions_to_eval: list[tuple[int, str, float, float, str]] = []
    # (step_number, rule, cost_before, cost_after, expression)

    if evaluate_initial:
        expressions_to_eval.append(
            (0, "initial", benchmark["initial_cost"], benchmark["initial_cost"], benchmark["initial_expr"])
        )

    for step_data in benchmark["steps"]:
        expressions_to_eval.append((
            step_data["step"],
            step_data["rule"],
            step_data["cost_before"],
            step_data["cost_after"],
            step_data["expr_after"],
        ))

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    benchmark_work_dir = work_dir / safe_name

    for step_num, rule, cost_before, cost_after, raw_expr in expressions_to_eval:
        clean_expr = strip_id_tags(raw_expr)
        run_dir = benchmark_work_dir / f"step_{step_num:03d}"

        print(f"    Step {step_num} ({rule}): cost {cost_before:.1f} -> {cost_after:.1f} ...", end=" ", flush=True)

        noise, exec_ms, op_counts, error = evaluate_expression(
            expression=clean_expr,
            bench_name=bench_name,
            slot_count=slot_count,
            run_dir=run_dir,
            source_io_path=source_io_path,
            runtime_exe=runtime_exe,
            template_dir=template_dir,
            env=env,
            timeout=timeout,
            he_runs=he_runs,
        )

        step_metric = StepMetrics(
            step=step_num,
            rule=rule,
            cost_before=cost_before,
            cost_after=cost_after,
            expression=clean_expr,
            noise_budget=noise,
            execution_time_ms=exec_ms,
            op_counts=op_counts,
            error=error,
        )
        result.step_metrics.append(step_metric)

        if error:
            print(f"ERROR: {error}", flush=True)
        else:
            noise_str = f"noise={noise}" if noise is not None else "noise=N/A"
            exec_str = f"exec={exec_ms:.1f}ms" if exec_ms is not None else "exec=N/A"
            print(f"{noise_str}, {exec_str}", flush=True)

    # Select best step
    best_idx = select_best_step(result.step_metrics)
    if best_idx is not None:
        for m in result.step_metrics:
            if m.step == best_idx:
                result.best_step = m.step
                result.best_expression = m.expression
                result.best_noise_budget = m.noise_budget
                result.best_execution_time_ms = m.execution_time_ms
                result.best_cost = m.cost_after
                result.best_op_counts = m.op_counts
                break

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Evaluate GRPO optimization results on the CHEHAB FHE compiler.",
    )
    parser.add_argument(
        "--grpo-json",
        type=Path,
        default=repo_root / "results" / "opt_loop_multi_grpo_new_reward_constrained" / "opt_loop_multi_1.json",
        help="Path to GRPO results JSON.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=repo_root / "results" / "grpo_chehab_evaluation.json",
        help="Output JSON path for evaluation results.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=repo_root / "build" / "grpo_evaluation",
        help="Working directory for intermediate build artifacts.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout in seconds for each subprocess step (default: 600).",
    )
    parser.add_argument(
        "--he-runs",
        type=int,
        default=3,
        help="Number of HE execution runs per expression (first is warmup, default: 3).",
    )
    parser.add_argument(
        "--evaluate-initial",
        action="store_true",
        help="Also evaluate the initial (unoptimized) expression for comparison.",
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        default=[],
        help="Only run selected benchmark name(s); repeatable.",
    )
    parser.add_argument(
        "--max-benchmarks",
        type=int,
        default=None,
        help="Maximum number of benchmarks to evaluate.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip cmake configure/build at repository root.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop at first benchmark-level error.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected benchmarks and exit without running.",
    )
    return parser.parse_args()


def ensure_root_build(repo_root: Path, env: dict[str, str]) -> None:
    print("Building project...", flush=True)
    run_cmd(["cmake", "-S", ".", "-B", "build"], cwd=repo_root, env=env)
    run_cmd(["cmake", "--build", "build"], cwd=repo_root, env=env, timeout=600)
    print("Build complete.", flush=True)


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    env = make_env(repo_root)

    # Validate prerequisites
    runtime_exe = repo_root / "build" / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    template_dir = repo_root / "benchmarks" / "veclang_runtime" / "he_template"

    if not args.skip_build:
        ensure_root_build(repo_root, env)

    if not runtime_exe.exists():
        print(f"ERROR: veclang_runtime not found at {runtime_exe}", file=sys.stderr)
        print("Make sure the project is built and veclang_runtime exists.", file=sys.stderr)
        print("You may need to checkout the veclang_runtime from the khaled/fhe-evolve branch.", file=sys.stderr)
        return 1

    if not template_dir.exists():
        print(f"ERROR: HE template dir not found at {template_dir}", file=sys.stderr)
        print("You may need to checkout he_template from the khaled/fhe-evolve branch.", file=sys.stderr)
        return 1

    for f in HE_TEMPLATE_FILES:
        if not (template_dir / f).exists():
            print(f"ERROR: Missing template file: {template_dir / f}", file=sys.stderr)
            return 1

    # Load GRPO results
    print(f"Loading GRPO results from {args.grpo_json} ...", flush=True)
    grpo_data = json.loads(args.grpo_json.read_text(encoding="utf-8"))
    benchmarks = grpo_data["benchmarks"]
    print(f"Found {len(benchmarks)} benchmarks.", flush=True)

    # Filter benchmarks
    if args.benchmark:
        allowed = set(args.benchmark)
        benchmarks = [b for b in benchmarks if b["name"] in allowed]
    if args.max_benchmarks is not None:
        benchmarks = benchmarks[: args.max_benchmarks]

    print(f"Will evaluate {len(benchmarks)} benchmark(s):", flush=True)
    for b in benchmarks:
        total_steps = b["steps_taken"]
        print(f"  - {b['name']} ({total_steps} steps, cost {b['initial_cost']:.1f} -> {b['final_cost']:.1f})", flush=True)

    if args.dry_run:
        return 0

    # Ensure work directory
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate each benchmark
    all_results: list[dict] = []
    summary_stats = {"total": len(benchmarks), "succeeded": 0, "failed": 0}

    for idx, benchmark in enumerate(benchmarks, start=1):
        name = benchmark["name"]
        print(f"\n[{idx}/{len(benchmarks)}] {name}", flush=True)

        try:
            result = evaluate_benchmark(
                benchmark=benchmark,
                repo_root=repo_root,
                env=env,
                runtime_exe=runtime_exe,
                template_dir=template_dir,
                work_dir=args.work_dir,
                timeout=args.timeout,
                he_runs=args.he_runs,
                evaluate_initial=args.evaluate_initial,
            )

            result_dict = asdict(result)
            all_results.append(result_dict)

            if result.best_step is not None:
                summary_stats["succeeded"] += 1
                print(
                    f"  Best: step {result.best_step}, "
                    f"noise={result.best_noise_budget}, "
                    f"exec={result.best_execution_time_ms:.1f}ms, "
                    f"cost={result.best_cost:.1f}",
                    flush=True,
                )
            else:
                summary_stats["failed"] += 1
                print(f"  No valid expression found.", flush=True)

            # Write incremental output after each benchmark
            output = {
                "grpo_source": str(args.grpo_json),
                "summary": summary_stats,
                "results": all_results,
            }
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(output, indent=2, default=str), encoding="utf-8"
            )

        except Exception as exc:
            summary_stats["failed"] += 1
            print(f"  ERROR: {exc}", flush=True)
            all_results.append({
                "benchmark_name": name,
                "error": str(exc),
            })
            if args.stop_on_error:
                raise

    # Final output
    output = {
        "grpo_source": str(args.grpo_json),
        "summary": summary_stats,
        "results": all_results,
    }
    args.output_json.write_text(
        json.dumps(output, indent=2, default=str), encoding="utf-8"
    )

    print(f"\nDone. Results written to {args.output_json}", flush=True)
    print(
        f"Summary: {summary_stats['succeeded']} succeeded, "
        f"{summary_stats['failed']} failed out of {summary_stats['total']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
