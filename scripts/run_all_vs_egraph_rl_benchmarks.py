#!/usr/bin/env python3
"""Compare ALL approaches (egraph, RL, codex, agentic, fhe-evolve) using the
shared VecLang runtime path.

This script extends run_codex_vs_egraph_rl_benchmarks.py to include all five
optimization approaches.  For each benchmark:

  1. **egraph** and **rl**: compile via the CHEHAB benchmark binary with
     optimization_method 0 / 1 respectively.
  2. **codex**: read optimized expression from codex_fhe_optimizer_results.json.
  3. **agentic**: read optimized expression from agentic_fhe_optimizer_results.json.
  4. **fhe-evolve**: read optimized expression from fhe_evolve_optimizer_results.json.

All five variants are evaluated through the same veclang_runtime + he_template
path so execution times and noise budgets are directly comparable (hardware-
agnostic relative comparison).

Benchmark source: RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt

Behavior aligned with run_benchmarks.py:
- Outer loop over ``iterations`` for each benchmark/variant.
- Compile/codegen + HE build on each outer iteration.
- On the final outer iteration, run HE ``iterations`` times and record only
  runs with counter > 0.
- Aggregate medians and export CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


OPERATIONS = ["add", "sub", "multiply_plain", "rotate_rows", "negate", "multiply"]
EXCEPTIONS = {"max", "sort", "discrete_cosin_transform", "poly_derivative", "polynomials_coyote"}
TREE_RE = re.compile(r"^tree_(\d+-\d+)-(\d+)_poly$")
SLOT_SUFFIX_RE = re.compile(r"^(.+?)_(\d+)$")
DEPTH_RE = re.compile(r"max:\s*\((\d+),\s*(\d+)\)")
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

# All benchmark folders from run_benchmarks.py
RUN_BENCHMARK_BENCHMARK_FOLDERS = [
    "max", "sort", "box_blur", "lin_reg", "hamming_dist", "poly_reg",
    "l2_distance", "dot_product", "gx_kernel", "gy_kernel",
    "roberts_cross", "matrix_mul",
]
RUN_BENCHMARK_SLOT_COUNTS = [3, 4, 5, 8, 16, 32]
RUN_BENCHMARK_EXCEPTION_SLOT_COUNTS = {
    "max": [3, 4, 5],
    "sort": [3, 4],
    "discrete_cosin_transform": [1],
    "poly_derivative": [1],
}
RUN_BENCHMARK_TREE_DEPTHS = [5, 10]
RUN_BENCHMARK_TREE_REGIMES = ["50-50", "100-50", "100-100"]

# The five variants to compare
ALL_VARIANTS = ("egraph", "rl", "codex", "agentic", "fhe_evolve")


@dataclass(frozen=True)
class BenchmarkCase:
    benchmark_name: str
    bench_name: str
    slot_count: int
    tree_regime: Optional[str]
    tree_depth: Optional[int]
    expressions: dict[str, str]  # variant -> optimized expression

    @property
    def is_tree(self) -> bool:
        return self.bench_name == "polynomials_coyote"


@dataclass(frozen=True)
class CompileResult:
    expression_lines: tuple[str, ...]
    compile_ms: Optional[float]
    depth: Optional[int]
    mult_depth: Optional[int]
    vector_width: Optional[int]


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Compare all approaches (egraph, RL, codex, agentic, fhe-evolve) via shared runtime.",
    )
    parser.add_argument(
        "--codex-json", type=Path,
        default=repo_root / "results" / "codex_fhe_optimizer_results.json",
        help="Path to Codex results JSON.",
    )
    parser.add_argument(
        "--agentic-json", type=Path,
        default=repo_root / "results" / "agentic_fhe_optimizer_results.json",
        help="Path to agentic (Claude Code) results JSON.",
    )
    parser.add_argument(
        "--fhe-evolve-json", type=Path,
        default=repo_root / "results" / "fhe_evolve_optimizer_results.json",
        help="Path to FHE-Evolve results JSON.",
    )
    parser.add_argument(
        "--benchmarks-file", type=Path,
        default=repo_root / "RL" / "fhe_rl" / "datasets" / "benchmarks_run_benchmarks_full.txt",
        help="Full benchmark list file.",
    )
    parser.add_argument(
        "--output-csv", type=Path,
        default=repo_root / "results" / "all_vs_egraph_rl_benchmarks.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--iterations", type=int, default=2,
        help="Outer iterations and HE run count (minimum 2).",
    )
    parser.add_argument("--window-size", type=int, default=0)
    parser.add_argument("--compile-timeout-seconds", type=int, default=7200)
    parser.add_argument("--vectorize-code", type=int, default=1)
    parser.add_argument("--call-quantifier", type=int, default=1)
    parser.add_argument("--cse-enabled", type=int, default=1)
    parser.add_argument("--const-folding", type=int, default=1)
    parser.add_argument(
        "--benchmark", action="append", default=[],
        help="Only run selected benchmark name(s); repeatable.",
    )
    parser.add_argument("--max-benchmarks", type=int, default=None)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--variants", nargs="+", default=list(ALL_VARIANTS),
        choices=ALL_VARIANTS,
        help=f"Which variants to run (default: all). Choices: {ALL_VARIANTS}",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Environment and command helpers
# ---------------------------------------------------------------------------

def make_env(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    venv_bin = repo_root / ".venv_rl" / "bin"
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    py_path = f"{repo_root / 'RL'}:{repo_root / 'RL' / 'pytrs'}"
    env["PYTHONPATH"] = f"{py_path}:{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else py_path
    env["MPLCONFIGDIR"] = "/tmp/matplotlib-chehab"
    return env


def run_cmd(
    cmd: list[str], cwd: Path, env: dict[str, str], timeout: Optional[int] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=str(cwd), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, check=True, timeout=timeout,
    )


def _ensure_text(value: object) -> str:
    return value if isinstance(value, str) else ""


# ---------------------------------------------------------------------------
# Load optimized expressions from JSON results files
# ---------------------------------------------------------------------------

def _load_expressions_from_results(path: Path) -> dict[str, str]:
    """Load benchmark_name -> optimized_expression mapping from a results JSON."""
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(payload, list):
        return {}

    latest: dict[str, tuple[str, str]] = {}  # name -> (run_utc, expression)
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = ""
        if isinstance(row.get("benchmark_name"), str):
            name = row["benchmark_name"].strip()
        if not name:
            continue

        expr = ""
        # lite-1.0 schema: expressions.optimized_expression
        expressions = row.get("expressions")
        if isinstance(expressions, dict):
            expr = _ensure_text(expressions.get("optimized_expression")).strip()
        # full schema fallback: actual_formal.optimized_expression
        if not expr:
            formal = row.get("actual_formal")
            if isinstance(formal, dict):
                expr = _ensure_text(formal.get("optimized_expression")).strip()

        if not expr:
            continue

        run_utc = _ensure_text(row.get("run_utc")).strip()
        prev = latest.get(name)
        if prev is None or (run_utc and run_utc > prev[0]):
            latest[name] = (run_utc, expr)

    return {name: entry[1] for name, entry in latest.items()}


# ---------------------------------------------------------------------------
# Load benchmark cases from the full benchmark file + all result JSONs
# ---------------------------------------------------------------------------

def load_benchmark_cases(
    benchmarks_file: Path,
    codex_exprs: dict[str, str],
    agentic_exprs: dict[str, str],
    evolve_exprs: dict[str, str],
) -> list[BenchmarkCase]:
    """Load all benchmarks from file and attach any available optimized expressions."""
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()

    with benchmarks_file.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            _, name = line.rsplit(":", 1)
            name = name.strip()
            if not name or name in seen:
                continue
            seen.add(name)

            tree_match = TREE_RE.match(name)
            if tree_match:
                regime = tree_match.group(1)
                depth = int(tree_match.group(2))
                cases.append(BenchmarkCase(
                    benchmark_name=name,
                    bench_name="polynomials_coyote",
                    slot_count=1,
                    tree_regime=regime,
                    tree_depth=depth,
                    expressions={
                        "codex": codex_exprs.get(name, ""),
                        "agentic": agentic_exprs.get(name, ""),
                        "fhe_evolve": evolve_exprs.get(name, ""),
                    },
                ))
                continue

            suffix_match = SLOT_SUFFIX_RE.match(name)
            if not suffix_match:
                continue
            bench_name = suffix_match.group(1)
            slot_count = int(suffix_match.group(2))
            cases.append(BenchmarkCase(
                benchmark_name=name,
                bench_name=bench_name,
                slot_count=slot_count,
                tree_regime=None,
                tree_depth=None,
                expressions={
                    "codex": codex_exprs.get(name, ""),
                    "agentic": agentic_exprs.get(name, ""),
                    "fhe_evolve": evolve_exprs.get(name, ""),
                },
            ))
    return cases


def run_benchmarks_case_order() -> list[str]:
    names: list[str] = []
    for bench in RUN_BENCHMARK_BENCHMARK_FOLDERS:
        slots = RUN_BENCHMARK_EXCEPTION_SLOT_COUNTS.get(bench, RUN_BENCHMARK_SLOT_COUNTS)
        for slot in slots:
            names.append(f"{bench}_{slot}")
    for regime in RUN_BENCHMARK_TREE_REGIMES:
        for depth in RUN_BENCHMARK_TREE_DEPTHS:
            names.append(f"tree_{regime}-{depth}_poly")
    return names


# ---------------------------------------------------------------------------
# Parsing helpers (same as run_codex_vs_egraph_rl_benchmarks.py)
# ---------------------------------------------------------------------------

def parse_compile_ms(stdout_text: str) -> Optional[float]:
    for line in stdout_text.splitlines():
        if " ms" not in line:
            continue
        parts = line.split()
        if not parts:
            continue
        try:
            return float(parts[0])
        except ValueError:
            continue
    return None


def parse_depth(stdout_text: str) -> tuple[Optional[int], Optional[int]]:
    match = DEPTH_RE.search(stdout_text)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def parse_exec_and_noise(stdout_text: str, stderr_text: str) -> tuple[Optional[float], Optional[int]]:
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


def init_operation_stats() -> dict[str, list[float | int]]:
    stats: dict[str, list[float | int]] = {
        "Depth": [],
        "Multplicative Depth": [],
        "compile_time (s)": [],
        "execution_time (s)": [],
        "Remaining_noise_budget": [],
    }
    for op in OPERATIONS:
        stats[op] = []
    return stats


def summarize_median(values: list[float | int], key: str) -> str:
    if not values:
        return "N/A"
    median_value = statistics.median(values)
    if key in {"compile_time (s)", "execution_time (s)"}:
        return format(float(median_value) / 1000.0, ".3f")
    if isinstance(median_value, float) and median_value.is_integer():
        return str(int(median_value))
    return str(median_value)


# ---------------------------------------------------------------------------
# Expression symbol extraction + runtime I/O preparation
# ---------------------------------------------------------------------------

def extract_expression_symbols(expression: str) -> list[str]:
    symbols: list[str] = []
    seen: set[str] = set()
    for token in SYMBOL_RE.findall(expression):
        if token in RESERVED_SYMBOLS or token in seen:
            continue
        seen.add(token)
        symbols.append(token)
    return symbols


def parse_io_input_lines(input_lines: list[str]) -> tuple[list[str], dict[str, int]]:
    names: list[str] = []
    name_to_type: dict[str, int] = {}
    for line in input_lines:
        tokens = line.split()
        if len(tokens) < 3:
            continue
        name = tokens[0]
        names.append(name)
        try:
            name_to_type[name] = int(tokens[1])
        except ValueError:
            name_to_type[name] = 1
    return names, name_to_type


def prepare_runtime_io_and_inputs(
    expression_lines: list[str],
    source_io_path: Path,
    run_root: Path,
    bench_dir: Path,
    vector_width: Optional[int] = None,
) -> int:
    io_lines = source_io_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not io_lines:
        raise ValueError(f"empty io file: {source_io_path}")

    header_tokens = io_lines[0].split()
    if len(header_tokens) != 3:
        raise ValueError(f"malformatted io header in {source_io_path}")

    slot_count = int(header_tokens[0])
    nb_inputs = int(header_tokens[1])
    nb_outputs = int(header_tokens[2])

    input_lines = list(io_lines[1: 1 + nb_inputs])
    output_lines = io_lines[1 + nb_inputs: 1 + nb_inputs + nb_outputs]

    input_names, name_to_type = parse_io_input_lines(input_lines)
    required_symbols: list[str] = []
    seen_symbols: set[str] = set()
    for expression in expression_lines:
        for symbol in extract_expression_symbols(expression):
            if symbol in seen_symbols:
                continue
            seen_symbols.add(symbol)
            required_symbols.append(symbol)
    missing_symbols = [sym for sym in required_symbols if sym not in name_to_type]
    if missing_symbols:
        zeros = " ".join("0" for _ in range(slot_count))
        for symbol in missing_symbols:
            input_lines.append(f"{symbol} 1 0 {zeros}")
            input_names.append(symbol)
            name_to_type[symbol] = 1

    updated_header = f"{slot_count} {len(input_lines)} {len(output_lines)}"
    copied_io_lines = [updated_header, *input_lines, *output_lines]
    (bench_dir / "fhe_io_example.txt").write_text("\n".join(copied_io_lines) + "\n", encoding="utf-8")

    input_types = [str(name_to_type[name]) for name in input_names]
    (run_root / "inputs.txt").write_text(
        " ".join(input_names) + "\n" + " ".join(input_types) + "\n", encoding="utf-8",
    )

    metadata_width = vector_width if vector_width and vector_width > 0 else slot_count
    metadata_line = f"{metadata_width} {metadata_width} 1 0"
    (run_root / "vectorized_code.txt").write_text(
        "\n".join(line.strip() for line in expression_lines if line.strip()) + "\n" + metadata_line + "\n",
        encoding="utf-8",
    )
    return metadata_width


# ---------------------------------------------------------------------------
# Input generation
# ---------------------------------------------------------------------------

def maybe_generate_inputs(bench_name: str, slot_count: int, build_path: Path, env: dict[str, str]) -> None:
    if bench_name in EXCEPTIONS:
        return
    generator = build_path / f"generate_{bench_name}.py"
    if generator.exists():
        run_cmd(["python3", str(generator), "--slot_count", str(slot_count)], cwd=build_path, env=env)


# ---------------------------------------------------------------------------
# Vectorized output parsing
# ---------------------------------------------------------------------------

def parse_latest_vectorized_output(repo_root: Path) -> tuple[tuple[str, ...], Optional[int]]:
    vectorized = repo_root / "build" / "benchmarks" / "vectorized_code.txt"
    if not vectorized.exists():
        raise FileNotFoundError(f"missing vectorized output file: {vectorized}")
    lines = [
        line.strip()
        for line in vectorized.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"No expression line found in {vectorized}")

    vector_width: Optional[int] = None
    tail_tokens = lines[-1].split()
    if tail_tokens:
        try:
            vector_width = int(tail_tokens[0])
        except ValueError:
            vector_width = None

    if vector_width is not None and len(lines) > 1:
        expression_lines = tuple(lines[:-1])
    else:
        expression_lines = (lines[0],)
    return expression_lines, vector_width


# ---------------------------------------------------------------------------
# HE execution
# ---------------------------------------------------------------------------

def run_he_main_with_benchmark_logic(
    he_main: Path,
    stats: dict[str, list[float | int]],
    iterations: int,
    env: dict[str, str],
    errors: list[str],
) -> None:
    for counter in range(iterations):
        try:
            proc = run_cmd([str(he_main)], cwd=he_main.parent, env=env)
        except subprocess.CalledProcessError as exc:
            errors.append(f"he_main_failed:{exc.stderr.strip() or exc.stdout.strip()}")
            continue
        if counter <= 0:
            continue
        execution_time_ms, remaining_noise_budget = parse_exec_and_noise(proc.stdout, proc.stderr)
        if execution_time_ms is not None:
            stats["execution_time (s)"].append(execution_time_ms)
        if remaining_noise_budget is not None:
            stats["Remaining_noise_budget"].append(remaining_noise_budget)


# ---------------------------------------------------------------------------
# Compile via CHEHAB benchmark binary (egraph / rl)
# ---------------------------------------------------------------------------

def compile_optimizer_expression(
    case: BenchmarkCase,
    optimization_method: int,
    repo_root: Path,
    build_path: Path,
    env: dict[str, str],
    args: argparse.Namespace,
) -> CompileResult:
    if case.is_tree:
        if case.tree_depth is None or case.tree_regime is None:
            raise ValueError(f"missing tree metadata for {case.benchmark_name}")
        compile_cmd = [
            f"./{case.bench_name}",
            str(case.tree_depth), "1", str(case.tree_regime),
            str(args.vectorize_code), str(optimization_method),
        ]
    else:
        compile_cmd = [
            f"./{case.bench_name}",
            str(args.vectorize_code), str(case.slot_count),
            str(optimization_method), str(args.window_size),
            str(args.call_quantifier), str(args.cse_enabled),
            str(args.const_folding),
        ]

    proc = run_cmd(compile_cmd, cwd=build_path, env=env, timeout=args.compile_timeout_seconds)
    expression_lines, vector_width = parse_latest_vectorized_output(repo_root)
    compile_ms = parse_compile_ms(proc.stdout)
    depth, mult_depth = parse_depth(proc.stdout)
    return CompileResult(
        expression_lines=expression_lines,
        compile_ms=compile_ms, depth=depth, mult_depth=mult_depth,
        vector_width=vector_width,
    )


# ---------------------------------------------------------------------------
# Shared runtime variant execution
# ---------------------------------------------------------------------------

def run_variant_with_shared_runtime(
    case: BenchmarkCase,
    variant: str,
    repo_root: Path,
    env: dict[str, str],
    args: argparse.Namespace,
    forced_vector_width: Optional[int] = None,
) -> tuple[dict[str, list[float | int]], bool, list[str], Optional[int]]:
    stats = init_operation_stats()
    errors: list[str] = []
    compilation_timed_out = False
    observed_vector_width: Optional[int] = None

    build_path = repo_root / "build" / "benchmarks" / case.bench_name
    if not build_path.is_dir():
        return stats, True, [f"missing_build_path:{build_path}"], observed_vector_width

    source_io_path = build_path / "fhe_io_example.txt"
    if not source_io_path.exists():
        return stats, True, [f"missing_source_io:{source_io_path}"], observed_vector_width

    runtime_exe = repo_root / "build" / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    if not runtime_exe.exists():
        return stats, True, [f"missing_runtime_executable:{runtime_exe}"], observed_vector_width

    template_dir = repo_root / "benchmarks" / "veclang_runtime" / "he_template"
    template_files = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")
    missing_templates = [name for name in template_files if not (template_dir / name).exists()]
    if missing_templates:
        return stats, True, [f"missing_templates:{','.join(missing_templates)}"], observed_vector_width

    safe_case = re.sub(r"[^A-Za-z0-9._-]+", "_", case.benchmark_name)
    run_base = repo_root / "build" / "all_shared_runtime" / safe_case / variant

    for iteration in range(args.iterations):
        expression_lines: list[str] = []
        runtime_vector_width: Optional[int] = None

        if variant in {"egraph", "rl"}:
            optimization_method = 0 if variant == "egraph" else 1
            try:
                compile_result = compile_optimizer_expression(
                    case=case, optimization_method=optimization_method,
                    repo_root=repo_root, build_path=build_path, env=env, args=args,
                )
                expression_lines = list(compile_result.expression_lines)
                runtime_vector_width = compile_result.vector_width
                if runtime_vector_width is None or runtime_vector_width <= 0:
                    errors.append(f"missing_vector_width:{variant}:iteration_{iteration + 1}")
                    continue
                if observed_vector_width is None:
                    observed_vector_width = runtime_vector_width
                if compile_result.compile_ms is not None:
                    stats["compile_time (s)"].append(compile_result.compile_ms)
                if compile_result.depth is not None:
                    stats["Depth"].append(compile_result.depth)
                if compile_result.mult_depth is not None:
                    stats["Multplicative Depth"].append(compile_result.mult_depth)
            except subprocess.TimeoutExpired:
                errors.append(f"compile_timeout:{variant}:iteration_{iteration + 1}")
                compilation_timed_out = True
                break
            except subprocess.CalledProcessError as exc:
                err = exc.stderr.strip() or exc.stdout.strip() or "compile_failed"
                errors.append(f"compile_failed:{variant}:iteration_{iteration + 1}:{err}")
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"compile_failed:{variant}:iteration_{iteration + 1}:{exc}")
                continue
        else:
            # codex / agentic / fhe_evolve: use pre-computed expression
            expr = case.expressions.get(variant, "")
            if not expr:
                errors.append(f"missing_expression:{variant}")
                break
            expression_lines = [expr]
            runtime_vector_width = forced_vector_width
            if runtime_vector_width is None or runtime_vector_width <= 0:
                errors.append(f"missing_reference_vector_width:{variant}")
                break

        run_root = run_base / f"iter_{iteration + 1:02d}"
        if run_root.exists():
            shutil.rmtree(run_root)
        bench_dir = run_root / "bench"
        he_dir = bench_dir / "he"
        he_dir.mkdir(parents=True, exist_ok=True)

        try:
            prepare_runtime_io_and_inputs(
                expression_lines=expression_lines,
                source_io_path=source_io_path,
                run_root=run_root,
                bench_dir=bench_dir,
                vector_width=runtime_vector_width,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"runtime_prepare_failed:{variant}:iteration_{iteration + 1}:{exc}")
            continue

        for filename in template_files:
            shutil.copy2(template_dir / filename, he_dir / filename)

        try:
            t0 = time.perf_counter()
            proc = run_cmd([str(runtime_exe)], cwd=bench_dir, env=env, timeout=args.compile_timeout_seconds)
            runtime_compile_ms = parse_compile_ms(proc.stdout)
            if runtime_compile_ms is None:
                runtime_compile_ms = (time.perf_counter() - t0) * 1000.0

            if variant not in {"egraph", "rl"}:
                stats["compile_time (s)"].append(runtime_compile_ms)
        except subprocess.TimeoutExpired:
            errors.append(f"runtime_codegen_timeout:{variant}:iteration_{iteration + 1}")
            compilation_timed_out = True
            break
        except subprocess.CalledProcessError as exc:
            err = exc.stderr.strip() or exc.stdout.strip() or "runtime_codegen_failed"
            errors.append(f"runtime_codegen_failed:{variant}:iteration_{iteration + 1}:{err}")
            continue

        try:
            run_cmd(["cmake", "-S", ".", "-B", "build"], cwd=he_dir, env=env, timeout=args.compile_timeout_seconds)
            run_cmd(["cmake", "--build", "build"], cwd=he_dir, env=env, timeout=args.compile_timeout_seconds)
        except subprocess.TimeoutExpired:
            errors.append(f"he_build_timeout:{variant}:iteration_{iteration + 1}")
            compilation_timed_out = True
            break
        except subprocess.CalledProcessError as exc:
            err = exc.stderr.strip() or exc.stdout.strip() or "he_build_failed"
            errors.append(f"he_build_failed:{variant}:iteration_{iteration + 1}:{err}")
            continue

        gen_he_cpp_path = he_dir / "_gen_he_fhe.cpp"
        if gen_he_cpp_path.exists():
            op_counts = count_operations(gen_he_cpp_path)
            for op in OPERATIONS:
                stats[op].append(op_counts.get(op, 0))
        else:
            errors.append(f"missing_generated_cpp:{variant}:iteration_{iteration + 1}")

        if iteration == args.iterations - 1:
            he_main = he_dir / "build" / "main"
            if not he_main.exists():
                errors.append(f"missing_he_main:{variant}:iteration_{iteration + 1}:{he_main}")
                continue
            run_he_main_with_benchmark_logic(
                he_main=he_main, stats=stats, iterations=args.iterations, env=env, errors=errors,
            )

    return stats, compilation_timed_out, errors, observed_vector_width


# ---------------------------------------------------------------------------
# Root build
# ---------------------------------------------------------------------------

def ensure_root_build(repo_root: Path, env: dict[str, str]) -> None:
    run_cmd(["cmake", "-S", ".", "-B", "build"], cwd=repo_root, env=env)
    run_cmd(["cmake", "--build", "build"], cwd=repo_root, env=env)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    env = make_env(repo_root)

    if args.iterations < 2:
        raise ValueError("iterations must be >= 2 to preserve run_benchmarks-style warmup/measured behavior")

    if not args.skip_build:
        print("Running root configure/build ...", flush=True)
        ensure_root_build(repo_root=repo_root, env=env)

    # Load pre-computed expressions from all result JSONs
    codex_exprs = _load_expressions_from_results(args.codex_json)
    agentic_exprs = _load_expressions_from_results(args.agentic_json)
    evolve_exprs = _load_expressions_from_results(args.fhe_evolve_json)

    print(
        f"Loaded expressions: codex={len(codex_exprs)}, agentic={len(agentic_exprs)}, "
        f"fhe_evolve={len(evolve_exprs)}",
        flush=True,
    )

    # Load benchmark cases from the full benchmark file
    cases = load_benchmark_cases(
        benchmarks_file=args.benchmarks_file,
        codex_exprs=codex_exprs,
        agentic_exprs=agentic_exprs,
        evolve_exprs=evolve_exprs,
    )

    # Order by the standard run_benchmarks order where possible
    supported_order = run_benchmarks_case_order()
    case_map = {c.benchmark_name: c for c in cases}
    ordered_cases: list[BenchmarkCase] = []
    for name in supported_order:
        if name in case_map:
            ordered_cases.append(case_map.pop(name))
    # Append any remaining cases not in the standard order
    for c in cases:
        if c.benchmark_name in case_map:
            ordered_cases.append(c)
            case_map.pop(c.benchmark_name, None)
    cases = ordered_cases

    if args.benchmark:
        allowed = set(args.benchmark)
        cases = [c for c in cases if c.benchmark_name in allowed]
    if args.max_benchmarks is not None:
        cases = cases[: args.max_benchmarks]

    active_variants = tuple(args.variants)

    print(f"Selected {len(cases)} benchmark case(s), variants: {active_variants}", flush=True)
    for case in cases:
        avail = []
        for v in ("codex", "agentic", "fhe_evolve"):
            if case.expressions.get(v):
                avail.append(v)
        print(
            f"  - {case.benchmark_name} -> bench={case.bench_name}, slot={case.slot_count}, "
            f"expressions_available={avail or 'none (egraph/rl only)'}",
            flush=True,
        )
    if args.dry_run:
        return 0

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "benchmark", "variant", "bench_name", "slot_count",
        "add", "sub", "multiply_plain", "rotate_rows", "negate", "multiply",
        "Depth", "Multplicative Depth",
        "compile_time (s)", "execution_time (s)", "Remaining_noise_budget",
        "compile_samples", "execution_samples", "noise_samples",
        "timed_out", "error",
    ]

    with args.output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] {case.benchmark_name}", flush=True)
            try:
                build_path = repo_root / "build" / "benchmarks" / case.bench_name
                if not build_path.is_dir():
                    raise FileNotFoundError(f"missing benchmark build path: {build_path}")

                if not case.is_tree:
                    maybe_generate_inputs(
                        bench_name=case.bench_name, slot_count=case.slot_count,
                        build_path=build_path, env=env,
                    )

                reference_vector_width: Optional[int] = None

                for variant_name in active_variants:
                    # For expression-based variants, pass reference width from egraph/rl
                    forced_width = reference_vector_width if variant_name not in {"egraph", "rl"} else None

                    # Skip variants without expressions
                    if variant_name in {"codex", "agentic", "fhe_evolve"}:
                        if not case.expressions.get(variant_name):
                            row = {
                                "benchmark": case.benchmark_name,
                                "variant": variant_name,
                                "bench_name": case.bench_name,
                                "slot_count": case.slot_count,
                                "compile_samples": 0,
                                "execution_samples": 0,
                                "noise_samples": 0,
                                "timed_out": 0,
                                "error": f"no_expression_available:{variant_name}",
                            }
                            for op in OPERATIONS:
                                row[op] = "N/A"
                            for k in ("Depth", "Multplicative Depth", "compile_time (s)",
                                      "execution_time (s)", "Remaining_noise_budget"):
                                row[k] = "N/A"
                            writer.writerow(row)
                            fh.flush()
                            print(f"  {variant_name}: skipped (no expression)", flush=True)
                            continue

                    stats, timed_out, errors, observed_width = run_variant_with_shared_runtime(
                        case=case, variant=variant_name,
                        repo_root=repo_root, env=env, args=args,
                        forced_vector_width=forced_width,
                    )
                    if reference_vector_width is None and observed_width is not None:
                        reference_vector_width = observed_width

                    row = {
                        "benchmark": case.benchmark_name,
                        "variant": variant_name,
                        "bench_name": case.bench_name,
                        "slot_count": case.slot_count,
                        "compile_samples": len(stats["compile_time (s)"]),
                        "execution_samples": len(stats["execution_time (s)"]),
                        "noise_samples": len(stats["Remaining_noise_budget"]),
                        "timed_out": int(timed_out),
                        "error": " | ".join(errors),
                    }
                    for op in OPERATIONS:
                        row[op] = summarize_median(stats[op], op)
                    row["Depth"] = summarize_median(stats["Depth"], "Depth")
                    row["Multplicative Depth"] = summarize_median(stats["Multplicative Depth"], "Multplicative Depth")
                    row["compile_time (s)"] = summarize_median(stats["compile_time (s)"], "compile_time (s)")
                    row["execution_time (s)"] = summarize_median(stats["execution_time (s)"], "execution_time (s)")
                    row["Remaining_noise_budget"] = summarize_median(stats["Remaining_noise_budget"], "Remaining_noise_budget")
                    writer.writerow(row)
                    fh.flush()

                    if errors:
                        print(f"  {variant_name}: completed with issues ({len(errors)}).", flush=True)
                    else:
                        print(f"  {variant_name}: ok", flush=True)

            except Exception as exc:  # noqa: BLE001
                print(f"  ERROR: {exc}", flush=True)
                if args.stop_on_error:
                    raise

    print(f"Done. CSV written to {args.output_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())