#!/usr/bin/env python3
"""Compare baseline, egraph, and agentic for the new benchmark families.

Baseline and agentic metrics come from results/new_benchmarks_agentic_results.json.
Egraph is computed fresh: runs the C++ fheco binary with optimization_method=0
(TRS → equality saturation → TRS), reads the resulting expression from
build/benchmarks/vectorized_code.txt, and evaluates it through the shared
veclang_runtime + he_template pipeline.

Usage:
    python3 scripts/run_new_benchmarks_comparison.py [--benchmark NAME ...] [--skip-build]

Outputs:
    results/new_benchmarks_comparison.csv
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
import tempfile
import time
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Benchmark registry
# Each entry: (benchmark_name, binary_name, n_param)
# n_param is passed as the second argv to the benchmark binary (slot_count / n / side)
# ---------------------------------------------------------------------------
BENCHMARK_CONFIGS: list[tuple[str, str, int]] = [
    ("covariance_numerator_n4",  "covariance_numerator", 4),
    ("covariance_numerator_n8",  "covariance_numerator", 8),
    ("covariance_numerator_n16", "covariance_numerator", 16),
    ("covariance_numerator_n32", "covariance_numerator", 32),
    ("covariance_numerator_n64", "covariance_numerator", 64),
    ("single_conv_layer_4x4",    "single_conv_layer", 4),
    ("single_conv_layer_8x8",    "single_conv_layer", 8),
    ("single_conv_layer_16x16",  "single_conv_layer", 16),
    ("variance_numerator_n4",    "variance_numerator", 4),
    ("variance_numerator_n8",    "variance_numerator", 8),
    ("variance_numerator_n16",   "variance_numerator", 16),
    ("variance_numerator_n32",   "variance_numerator", 32),
    ("variance_numerator_n64",   "variance_numerator", 64),
    ("fc_poly_relu_d4",          "fc_poly_relu", 4),
    ("fc_poly_relu_d8",          "fc_poly_relu", 8),
    ("fc_poly_relu_d16",         "fc_poly_relu", 16),
    ("fc_poly_relu_d32",         "fc_poly_relu", 32),
    ("harris_response_4x4",      "harris_response", 4),
    ("harris_response_8x8",      "harris_response", 8),
]

OPERATIONS = ["add", "sub", "multiply_plain", "rotate_rows", "negate", "multiply"]
RESERVED_SYMBOLS = {
    "Vec", "VecAdd", "VecMul", "VecMinus", "VecNeg",
    "VecAddRot", "VecMulRot", "VecMinusRot", "Rot", "SumVec",
}
SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
EXEC_RE = re.compile(r"execution_time_\(ms\):\s*([0-9]+(?:\.[0-9]+)?)")
NOISE_RE = re.compile(r"Remaining_noise_budget:\s*(-?\d+)")
TEMPLATE_NOISE_RE = re.compile(
    r"^[^:\s]+:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Helpers shared with run_all_vs_egraph_rl_benchmarks.py
# ---------------------------------------------------------------------------

def run_cmd(cmd: list[str], cwd: Path, env: dict, timeout: Optional[int] = None,
            check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, check=check, timeout=timeout,
    )


def make_env(repo_root: Path) -> dict:
    env = os.environ.copy()
    venv_bin = os.environ.get("RL_VENV_BIN") or str(repo_root / ".venv_rl" / "bin")
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    py_path = f"{repo_root / 'RL'}:{repo_root / 'RL' / 'pytrs'}"
    env["PYTHONPATH"] = f"{py_path}:{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else py_path
    env["MPLCONFIGDIR"] = "/tmp/matplotlib-chehab"
    return env


def extract_expression_symbols(expression: str) -> list[str]:
    symbols: list[str] = []
    seen: set[str] = set()
    for token in SYMBOL_RE.findall(expression):
        if token in RESERVED_SYMBOLS or token in seen:
            continue
        # Skip purely numeric-looking tokens that got through the regex
        if re.fullmatch(r'\d+', token):
            continue
        seen.add(token)
        symbols.append(token)
    return symbols


def count_operations(gen_he_cpp_path: Path) -> dict[str, int]:
    content = gen_he_cpp_path.read_text(encoding="utf-8", errors="replace")
    return {op: len(re.findall(rf"\b{op}", content)) for op in OPERATIONS}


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


# ---------------------------------------------------------------------------
# Egraph binary runner
# ---------------------------------------------------------------------------

def run_egraph_binary(
    binary_name: str,
    n_param: int,
    bench_build_dir: Path,
    repo_root: Path,
    env: dict,
    timeout: int = 600,
) -> tuple[Optional[list[str]], Optional[int], str]:
    """Run the C++ benchmark binary with optimization_method=0 (egraph).

    Returns (expression_lines, vector_width, error_message).
    vectorized_code.txt is written before format_vectorized_code is called,
    so we read it even if the binary crashes during the subsequent step.
    """
    vectorized_code_path = repo_root / "build" / "benchmarks" / "vectorized_code.txt"

    binary = bench_build_dir / binary_name
    if not binary.exists():
        return None, None, f"binary not found: {binary}"

    # vectorize_code=1, n=n_param, optimization_method=0, window=0, call_quantifier=0, cse=1, const_folding=1
    cmd = [str(binary), "1", str(n_param), "0", "0", "0", "1", "1"]
    try:
        proc = run_cmd(cmd, cwd=bench_build_dir, env=env, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return None, None, f"timeout after {timeout}s"
    except Exception as exc:
        return None, None, f"run error: {exc}"

    # vectorized_code.txt is written before format_vectorized_code, so check for it
    if not vectorized_code_path.exists():
        return None, None, "vectorized_code.txt not written"

    lines = [
        line.strip()
        for line in vectorized_code_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        return None, None, "vectorized_code.txt is empty"

    # Last line is the footer: "vector_width vector_width 1 0" or "vector_width vector_width 1 N"
    vector_width: Optional[int] = None
    footer_tokens = lines[-1].split()
    if footer_tokens:
        try:
            vector_width = int(footer_tokens[0])
        except ValueError:
            vector_width = None

    if vector_width is not None and len(lines) > 1:
        expression_lines = lines[:-1]
    else:
        expression_lines = [lines[0]]

    return expression_lines, vector_width, ""


# ---------------------------------------------------------------------------
# Runtime I/O preparation (adapted from run_all_vs_egraph_rl_benchmarks.py)
# ---------------------------------------------------------------------------

def prepare_runtime_io_and_inputs(
    expression_lines: list[str],
    vector_width: int,
    run_root: Path,
    bench_dir: Path,
) -> None:
    """Write vectorized_code.txt, fhe_io_example.txt, inputs.txt for veclang_runtime."""
    # Collect all symbols from all expression lines
    all_symbols: list[str] = []
    seen: set[str] = set()
    for expr in expression_lines:
        for sym in extract_expression_symbols(expr):
            if sym not in seen:
                seen.add(sym)
                all_symbols.append(sym)

    slot_count = vector_width if vector_width > 0 else 1
    zeros = " ".join("0" for _ in range(slot_count))

    # fhe_io_example.txt: needed by veclang_runtime to build fhe_io_example_adapted.txt
    io_lines = [f"{slot_count} {len(all_symbols)} 1"]
    for sym in all_symbols:
        io_lines.append(f"{sym} 1 1 {zeros}")
    io_lines.append(f"output 1 {zeros}")
    (bench_dir / "fhe_io_example.txt").write_text("\n".join(io_lines) + "\n", encoding="utf-8")

    # inputs.txt: symbol names + types (all ciphertexts = type 1)
    (run_root / "inputs.txt").write_text(
        " ".join(all_symbols) + "\n" + " ".join("1" for _ in all_symbols) + "\n",
        encoding="utf-8",
    )

    # vectorized_code.txt: expression + footer
    footer = f"{slot_count} {slot_count} 1 0"
    (run_root / "vectorized_code.txt").write_text(
        "\n".join(expr.strip() for expr in expression_lines) + "\n" + footer + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# HE execution via veclang_runtime
# ---------------------------------------------------------------------------

def run_via_veclang_runtime(
    expression_lines: list[str],
    vector_width: int,
    repo_root: Path,
    run_base: Path,
    env: dict,
    warmup: int,
    measurements: int,
    compile_timeout: int,
    he_run_timeout: int = 300,
) -> tuple[Optional[float], Optional[int], dict[str, int], list[str]]:
    """Build and run the HE binary for the given expression via veclang_runtime.

    Returns (median_exec_ms, median_noise_budget, op_counts, errors).
    """
    errors: list[str] = []

    runtime_exe = repo_root / "build" / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    if not runtime_exe.exists():
        return None, None, {}, [f"missing veclang_runtime: {runtime_exe}"]

    template_dir = repo_root / "benchmarks" / "veclang_runtime" / "he_template"
    template_files = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")
    missing = [f for f in template_files if not (template_dir / f).exists()]
    if missing:
        return None, None, {}, [f"missing templates: {missing}"]

    if run_base.exists():
        shutil.rmtree(run_base)
    bench_dir = run_base / "bench"
    he_dir = bench_dir / "he"
    he_dir.mkdir(parents=True, exist_ok=True)

    # Write runtime I/O files
    prepare_runtime_io_and_inputs(
        expression_lines=expression_lines,
        vector_width=vector_width,
        run_root=run_base,
        bench_dir=bench_dir,
    )

    # Copy HE template files
    for fname in template_files:
        shutil.copy2(template_dir / fname, he_dir / fname)

    # Run veclang_runtime (generates HE code)
    try:
        run_cmd([str(runtime_exe)], cwd=bench_dir, env=env, timeout=compile_timeout)
    except subprocess.TimeoutExpired:
        return None, None, {}, ["veclang_runtime timeout"]
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.strip() or exc.stdout.strip() or "veclang_runtime failed"
        return None, None, {}, [f"veclang_runtime failed: {err}"]

    # Build HE binary
    try:
        run_cmd(["cmake", "-S", ".", "-B", "build"], cwd=he_dir, env=env, timeout=compile_timeout)
        run_cmd(["cmake", "--build", "build"], cwd=he_dir, env=env, timeout=compile_timeout)
    except subprocess.TimeoutExpired:
        return None, None, {}, ["he_build timeout"]
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.strip() or exc.stdout.strip() or "he_build failed"
        return None, None, {}, [f"he_build failed: {err}"]

    gen_he_cpp = he_dir / "_gen_he_fhe.cpp"
    op_counts = count_operations(gen_he_cpp) if gen_he_cpp.exists() else {}

    he_main = he_dir / "build" / "main"
    if not he_main.exists():
        return None, None, op_counts, ["he_main not built"]

    # Run HE binary: warmup + measurements
    exec_times: list[float] = []
    noise_budgets: list[int] = []
    total_runs = warmup + measurements
    for i in range(total_runs):
        try:
            proc = run_cmd([str(he_main)], cwd=he_main.parent, env=env, timeout=he_run_timeout)
        except subprocess.TimeoutExpired:
            errors.append(f"he_run_{i}_timeout: exceeded {he_run_timeout}s")
            break
        except subprocess.CalledProcessError as exc:
            errors.append(f"he_run_{i}_failed: {exc.stderr.strip()[:100]}")
            continue
        exec_ms, noise = parse_exec_and_noise(proc.stdout, proc.stderr)
        if i < warmup:
            continue  # discard warmup
        if exec_ms is not None:
            exec_times.append(exec_ms)
        if noise is not None:
            noise_budgets.append(noise)

    median_exec = statistics.median(exec_times) if exec_times else None
    median_noise = int(statistics.median(noise_budgets)) if noise_budgets else None
    return median_exec, median_noise, op_counts, errors


# ---------------------------------------------------------------------------
# Load agentic results JSON
# ---------------------------------------------------------------------------

def load_agentic_results(path: Path) -> dict[str, dict]:
    """Load benchmark_name -> result dict from new_benchmarks_agentic_results.json."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    results = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        name = row.get("benchmark_name", "").strip()
        if name:
            results[name] = row
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Run new benchmark egraph vs agentic comparison.")
    p.add_argument("--benchmark", action="append", default=[],
                   help="Only run selected benchmark names (repeatable).")
    p.add_argument("--skip-build", action="store_true",
                   help="Skip root cmake build.")
    p.add_argument("--he-warmup", type=int, default=2,
                   help="HE warmup runs (default 2).")
    p.add_argument("--he-measurements", type=int, default=5,
                   help="HE measurement runs (default 5).")
    p.add_argument("--compile-timeout", type=int, default=600,
                   help="Timeout in seconds for compilation steps (default 600).")
    p.add_argument("--egraph-timeout", type=int, default=None,
                   help="Timeout in seconds for the egraph C++ binary (default: same as --compile-timeout).")
    p.add_argument("--he-run-timeout", type=int, default=300,
                   help="Timeout in seconds per single HE binary run (default 300).")
    p.add_argument("--output-csv", type=Path,
                   default=repo_root / "results" / "new_benchmarks_comparison.csv")
    p.add_argument("--agentic-json", type=Path,
                   default=repo_root / "results" / "new_benchmarks_agentic_results.json")
    p.add_argument("--run-agentic", action="store_true",
                   help="Also re-run agentic expressions through the HE pipeline.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    env = make_env(repo_root)

    if not args.skip_build:
        print("Configuring and building ...", flush=True)
        subprocess.run(["cmake", "-S", ".", "-B", "build"], cwd=str(repo_root), env=env, check=True)
        subprocess.run(["cmake", "--build", "build", "-j", str(os.cpu_count() or 4)],
                       cwd=str(repo_root), env=env, check=True)

    agentic_results = load_agentic_results(args.agentic_json)
    print(f"Loaded agentic results for {len(agentic_results)} benchmarks.", flush=True)

    configs = BENCHMARK_CONFIGS
    if args.benchmark:
        allowed = set(args.benchmark)
        configs = [(n, b, p) for n, b, p in configs if n in allowed]

    run_root_base = repo_root / "build" / "new_bench_comparison"

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "benchmark", "variant",
        "add", "sub", "multiply_plain", "rotate_rows", "negate", "multiply",
        "execution_time_ms", "remaining_noise_budget",
        "exec_samples", "noise_samples", "error",
    ]

    # Load existing rows so incremental runs don't lose previous results.
    existing_rows: dict[tuple[str, str], dict] = {}
    if args.output_csv.exists():
        with args.output_csv.open(newline="", encoding="utf-8") as fh_in:
            for row in csv.DictReader(fh_in):
                existing_rows[(row["benchmark"], row["variant"])] = row

    # Collect new rows; write everything (existing + new) at the end.
    new_rows: list[dict] = []

    class _MergingWriter:
        """Accumulates rows; final write merges with existing CSV."""
        def writerow(self, row: dict) -> None:
            new_rows.append(row)

    writer = _MergingWriter()

    for benchmark_name, binary_name, n_param in configs:
            print(f"\n[{benchmark_name}]", flush=True)
            bench_build_dir = repo_root / "build" / "benchmarks" / binary_name

            # ----------------------------------------------------------------
            # 1. Baseline: from agentic results JSON (metrics.execution.before)
            # ----------------------------------------------------------------
            agentic_row = agentic_results.get(benchmark_name)
            if agentic_row:
                exec_m = agentic_row.get("metrics", {}).get("execution", {})
                before = exec_m.get("before", {})
                after_m = exec_m.get("after", {})

                row = {
                    "benchmark": benchmark_name,
                    "variant": "baseline",
                    "execution_time_ms": before.get("execution_time_ms", "N/A"),
                    "remaining_noise_budget": before.get("remaining_noise_budget", "N/A"),
                    "exec_samples": 1,
                    "noise_samples": 1,
                    "error": "",
                }
                for op in OPERATIONS:
                    row[op] = "N/A"
                writer.writerow(row)
                print(f"  baseline: {before.get('execution_time_ms', 'N/A')} ms "
                      f"(noise={before.get('remaining_noise_budget', 'N/A')})", flush=True)

                # Agentic (from JSON)
                row_agentic = {
                    "benchmark": benchmark_name,
                    "variant": "agentic",
                    "execution_time_ms": after_m.get("execution_time_ms", "N/A"),
                    "remaining_noise_budget": after_m.get("remaining_noise_budget", "N/A"),
                    "exec_samples": 1,
                    "noise_samples": 1,
                    "error": "",
                }
                for op in OPERATIONS:
                    row_agentic[op] = "N/A"
                writer.writerow(row_agentic)
                print(f"  agentic: {after_m.get('execution_time_ms', 'N/A')} ms "
                      f"(noise={after_m.get('remaining_noise_budget', 'N/A')})", flush=True)
            else:
                print(f"  baseline/agentic: no results in JSON", flush=True)

            # ----------------------------------------------------------------
            # 2. Egraph: run binary + veclang_runtime pipeline
            # ----------------------------------------------------------------
            print(f"  egraph: running {binary_name} n={n_param} ...", flush=True)
            expr_lines, vector_width, bin_error = run_egraph_binary(
                binary_name=binary_name,
                n_param=n_param,
                bench_build_dir=bench_build_dir,
                repo_root=repo_root,
                env=env,
                timeout=args.egraph_timeout if args.egraph_timeout is not None else args.compile_timeout,
            )

            if expr_lines is None:
                print(f"  egraph: FAILED: {bin_error}", flush=True)
                row_eg = {
                    "benchmark": benchmark_name,
                    "variant": "egraph",
                    "execution_time_ms": "N/A",
                    "remaining_noise_budget": "N/A",
                    "exec_samples": 0,
                    "noise_samples": 0,
                    "error": bin_error,
                }
                for op in OPERATIONS:
                    row_eg[op] = "N/A"
                writer.writerow(row_eg)
                continue

            print(f"  egraph: expression obtained (vector_width={vector_width}), running HE ...", flush=True)
            run_dir = run_root_base / f"{benchmark_name}_egraph"
            exec_ms, noise, op_counts, he_errors = run_via_veclang_runtime(
                expression_lines=expr_lines,
                vector_width=vector_width or 1,
                repo_root=repo_root,
                run_base=run_dir,
                env=env,
                warmup=args.he_warmup,
                measurements=args.he_measurements,
                compile_timeout=args.compile_timeout,
                he_run_timeout=args.he_run_timeout,
            )

            row_eg = {
                "benchmark": benchmark_name,
                "variant": "egraph",
                "execution_time_ms": round(exec_ms, 3) if exec_ms is not None else "N/A",
                "remaining_noise_budget": noise if noise is not None else "N/A",
                "exec_samples": args.he_measurements if exec_ms is not None else 0,
                "noise_samples": args.he_measurements if noise is not None else 0,
                "error": " | ".join(he_errors),
            }
            for op in OPERATIONS:
                row_eg[op] = op_counts.get(op, 0)
            writer.writerow(row_eg)

            if he_errors:
                print(f"  egraph: {exec_ms} ms (errors: {he_errors})", flush=True)
            else:
                print(f"  egraph: {exec_ms} ms (noise={noise})", flush=True)

            # ----------------------------------------------------------------
            # 3. Optionally re-run agentic expression through HE pipeline
            # ----------------------------------------------------------------
            if args.run_agentic and agentic_row:
                expr_text = agentic_row.get("expressions", {}).get("optimized_expression", "")
                if expr_text:
                    print(f"  agentic_he: running expression through HE ...", flush=True)
                    run_dir_a = run_root_base / f"{benchmark_name}_agentic_he"
                    exec_ms_a, noise_a, op_counts_a, he_errors_a = run_via_veclang_runtime(
                        expression_lines=[expr_text],
                        vector_width=vector_width or 1,
                        repo_root=repo_root,
                        run_base=run_dir_a,
                        env=env,
                        warmup=args.he_warmup,
                        measurements=args.he_measurements,
                        compile_timeout=args.compile_timeout,
                        he_run_timeout=args.he_run_timeout,
                    )
                    row_a_he = {
                        "benchmark": benchmark_name,
                        "variant": "agentic_he_rerun",
                        "execution_time_ms": round(exec_ms_a, 3) if exec_ms_a is not None else "N/A",
                        "remaining_noise_budget": noise_a if noise_a is not None else "N/A",
                        "exec_samples": args.he_measurements if exec_ms_a is not None else 0,
                        "noise_samples": args.he_measurements if noise_a is not None else 0,
                        "error": " | ".join(he_errors_a),
                    }
                    for op in OPERATIONS:
                        row_a_he[op] = op_counts_a.get(op, 0)
                    writer.writerow(row_a_he)
                    print(f"  agentic_he: {exec_ms_a} ms (noise={noise_a})", flush=True)

    # Merge new rows into existing, then write full CSV.
    for row in new_rows:
        existing_rows[(row["benchmark"], row["variant"])] = row

    # Preserve ordering: existing order first, then any truly new keys.
    ordered = list(existing_rows.values())
    with args.output_csv.open("w", newline="", encoding="utf-8") as fh_out:
        writer_out = csv.DictWriter(fh_out, fieldnames=fieldnames, extrasaction="ignore")
        writer_out.writeheader()
        for row in ordered:
            writer_out.writerow(row)

    print(f"\nDone. CSV written to {args.output_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
