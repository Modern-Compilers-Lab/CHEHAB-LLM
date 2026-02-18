#!/usr/bin/env python3
"""Generate a full benchmark dataset aligned with run_benchmarks.py coverage.

Output format matches RL/fhe_rl/datasets/benchmarks.txt:
  <expression>:<benchmark_name>
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path


RUN_BENCHMARK_BENCHMARK_FOLDERS = [
    "max",
    "sort",
    "box_blur",
    "lin_reg",
    "hamming_dist",
    "poly_reg",
    "l2_distance",
    "dot_product",
    "gx_kernel",
    "gy_kernel",
    "roberts_cross",
    "matrix_mul",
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
TREE_RE = re.compile(r"^tree_(\d+-\d+)-(\d+)_poly$")
SKIP_INPUT_GENERATION = {"max", "sort", "discrete_cosin_transform", "poly_derivative", "polynomials_coyote"}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build a full benchmark expression file covering run_benchmarks.py cases.",
    )
    parser.add_argument(
        "--source-file",
        type=Path,
        default=repo_root / "RL" / "fhe_rl" / "datasets" / "benchmarks.txt",
        help="Existing benchmark file used as source/fallback.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=repo_root / "RL" / "fhe_rl" / "datasets" / "benchmarks_run_benchmarks_full.txt",
        help="Generated benchmark file path.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=7200,
        help="Timeout for each benchmark compile command.",
    )
    parser.add_argument(
        "--force-regenerate-existing",
        action="store_true",
        help="Regenerate expressions even if present in source file.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write partial output even if some cases fail.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap for quick tests.",
    )
    parser.add_argument(
        "--only-case",
        action="append",
        default=[],
        help="Generate only specific benchmark case name(s); repeatable.",
    )
    return parser.parse_args()


def run_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: int,
) -> None:
    subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=timeout,
    )


def load_benchmark_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Invalid benchmark line {line_no}: missing ':name' suffix")
        expression, name = line.rsplit(":", 1)
        expression = expression.strip()
        name = name.strip()
        if not expression or not name:
            raise ValueError(f"Invalid benchmark line {line_no}: empty expression or benchmark name")
        mapping[name] = expression
    return mapping


def expected_case_order() -> list[str]:
    names: list[str] = []
    for bench in RUN_BENCHMARK_BENCHMARK_FOLDERS:
        slots = RUN_BENCHMARK_EXCEPTION_SLOT_COUNTS.get(bench, RUN_BENCHMARK_SLOT_COUNTS)
        for slot in slots:
            names.append(f"{bench}_{slot}")
    for regime in RUN_BENCHMARK_TREE_REGIMES:
        for depth in RUN_BENCHMARK_TREE_DEPTHS:
            names.append(f"tree_{regime}-{depth}_poly")
    return names


def read_expression(path: Path) -> str:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    raise ValueError(f"No expression found in {path}")


def maybe_generate_inputs(bench_name: str, slot_count: int, build_path: Path, env: dict[str, str]) -> None:
    if bench_name in SKIP_INPUT_GENERATION:
        return
    gen_script = build_path / f"generate_{bench_name}.py"
    if not gen_script.exists():
        return
    run_cmd(
        ["python3", str(gen_script), "--slot_count", str(slot_count)],
        cwd=build_path,
        env=env,
        timeout=600,
    )


def generate_non_tree_expression(
    benchmark_name: str,
    bench_name: str,
    slot_count: int,
    repo_root: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> str:
    build_path = repo_root / "build" / "benchmarks" / bench_name
    if not build_path.is_dir():
        raise FileNotFoundError(f"Missing build path for {benchmark_name}: {build_path}")

    maybe_generate_inputs(bench_name=bench_name, slot_count=slot_count, build_path=build_path, env=env)

    run_cmd(
        [
            f"./{bench_name}",
            "1",  # vectorize_code
            str(slot_count),
            "0",  # optimization_method: egraph
            "0",  # window_size
            "1",  # call_quantifier
            "1",  # cse
            "1",  # const_folding
        ],
        cwd=build_path,
        env=env,
        timeout=timeout_seconds,
    )

    expr_path = repo_root / "build" / "benchmarks" / "expression.txt"
    return read_expression(expr_path)


def generate_tree_expression(
    benchmark_name: str,
    regime: str,
    depth: int,
    repo_root: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> str:
    build_path = repo_root / "build" / "benchmarks" / "polynomials_coyote"
    if not build_path.is_dir():
        raise FileNotFoundError(f"Missing build path for {benchmark_name}: {build_path}")

    run_cmd(
        [
            "./polynomials_coyote",
            str(depth),
            "1",  # instance
            regime,
            "1",  # vectorize_code
            "0",  # optimization_method: egraph
        ],
        cwd=build_path,
        env=env,
        timeout=timeout_seconds,
    )

    expr_path = repo_root / "build" / "benchmarks" / "expression.txt"
    return read_expression(expr_path)


def parse_case_name(case_name: str) -> tuple[str, int] | tuple[str, str, int]:
    tree_match = TREE_RE.match(case_name)
    if tree_match:
        return ("polynomials_coyote", tree_match.group(1), int(tree_match.group(2)))

    pos = case_name.rfind("_")
    if pos <= 0:
        raise ValueError(f"Invalid case name: {case_name}")
    bench = case_name[:pos]
    slot_count = int(case_name[pos + 1 :])
    return bench, slot_count


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    existing_map = load_benchmark_map(args.source_file)

    cases = expected_case_order()
    if args.only_case:
        selected = set(args.only_case)
        cases = [case for case in cases if case in selected]
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    generated_rows: list[tuple[str, str]] = []
    failed: list[tuple[str, str]] = []
    reused = 0
    regenerated = 0

    for index, case_name in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case_name}", flush=True)
        try:
            if case_name in existing_map and not args.force_regenerate_existing:
                expression = existing_map[case_name]
                reused += 1
            else:
                parsed = parse_case_name(case_name)
                if len(parsed) == 2:
                    bench_name, slot_count = parsed
                    expression = generate_non_tree_expression(
                        benchmark_name=case_name,
                        bench_name=str(bench_name),
                        slot_count=int(slot_count),
                        repo_root=repo_root,
                        env=env,
                        timeout_seconds=args.timeout_seconds,
                    )
                else:
                    _bench_name, regime, depth = parsed
                    try:
                        expression = generate_tree_expression(
                            benchmark_name=case_name,
                            regime=str(regime),
                            depth=int(depth),
                            repo_root=repo_root,
                            env=env,
                            timeout_seconds=args.timeout_seconds,
                        )
                    except Exception:
                        if case_name in existing_map:
                            expression = existing_map[case_name]
                        else:
                            raise
                regenerated += 1

            generated_rows.append((expression, case_name))
        except Exception as exc:  # noqa: BLE001
            failed.append((case_name, str(exc)))
            print(f"  FAIL: {exc}", flush=True)

    if failed and not args.allow_partial:
        print("\nGeneration failed for the following cases:", flush=True)
        for name, error in failed:
            print(f"  - {name}: {error}", flush=True)
        print("\nUse --allow-partial to write partial output.", flush=True)
        return 1

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("w", encoding="utf-8") as fh:
        for expression, name in generated_rows:
            fh.write(f"{expression}:{name}\n")

    print("\nDone.", flush=True)
    print(f"Output: {args.output_file}", flush=True)
    print(f"Rows written: {len(generated_rows)}", flush=True)
    print(f"Reused from source: {reused}", flush=True)
    print(f"Regenerated: {regenerated}", flush=True)
    print(f"Failures: {len(failed)}", flush=True)
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
