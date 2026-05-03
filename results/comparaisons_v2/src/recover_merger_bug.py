"""Recover the metric columns the upstream merger lost for rows tagged
`codegen_status=merger_bug__expression_present`.

The upstream merger ([scripts/run_all_vs_egraph_rl_benchmarks.py]) writes
`error=no_expression_available` for some rows even though the agent JSON does
contain an `optimized_expression`. We can recover those rows without re-running
the agent: take the expression from the agent JSON, hand it to the same
codegen+execution pipeline the merger uses, capture the metrics.

Output: patches/merger_bug_recovery.csv — same column shape as the legacy
comparison CSVs. The agentic_json adapter applies it as an override on top of
metric_source.

Run:
    python3 -m src.recover_merger_bug                 # uses latest/ build
    python3 -m src.recover_merger_bug --benchmarks box_blur_16 box_blur_32
    python3 -m src.recover_merger_bug --dry-run        # list what would run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V2_ROOT.parent.parent  # results/comparaisons_v2 -> chehab/

# Make the upstream runner importable.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# v2 slug -> the variant name the upstream runner uses internally.
# `case.expressions` is keyed on these legacy names.
SLUG_TO_UPSTREAM_VARIANT = {
    "claude_sonnet__without_execution": "agentic_without_execution",
    "claude_sonnet__real_execution":    "agentic_real_execution",
    "haiku__without_execution":         "agentic_without_execution",
    "codex__v3":                        "agentic_real_execution",
    "opencode_kimi":                    "agentic_real_execution",
}

# Minimum measurement knobs — keep this short, recovery is supposed to be cheap.
DEFAULT_ITERATIONS = 2
DEFAULT_HE_WARMUP = 2
DEFAULT_HE_MEASUREMENTS = 5
DEFAULT_COMPILE_TIMEOUT = 600

# Bench parsing: benchmark = bench_name + "_" + slot_count, with tree variants
# named tree_<regime>-<depth>_poly. This mirrors the upstream parsing.
SLOT_SUFFIX_RE = re.compile(r"^(.+?)_(\d+)$")
TREE_RE = re.compile(r"^tree_(\d+-\d+)-(\d+)_poly$")


def parse_benchmark(name: str) -> tuple[str, int, str | None, int | None]:
    """Return (bench_name, slot_count, tree_regime, tree_depth)."""
    m = TREE_RE.match(name)
    if m:
        return ("polynomials_coyote", 1, m.group(1), int(m.group(2)))
    m = SLOT_SUFFIX_RE.match(name)
    if not m:
        raise ValueError(f"cannot parse benchmark name: {name}")
    return (m.group(1), int(m.group(2)), None, None)


def _rewrite_arity(expr: str) -> str:
    """Rewrite agent-emitted arity-violating constructs into the binary form
    fheco expects. Two patterns get fixed:

      ( + x )        -> x                 (unary plus is a no-op; unwrap it)
      ( + a b c )    -> ( + ( + a b ) c ) (left-associate to binary)
      ( - a b c )    -> ( - ( - a b ) c )
      ( * a b c )    -> ( * ( * a b ) c )

    fheco's `decompose_vector_op` only handles 2-operand cases; on unary it
    leaves vec_ops2 empty and process_composed_vectors then crashes with
    SIGFPE (i % 0). This pre-rewrite sidesteps the bug entirely without
    needing to patch fheco itself.
    """
    if not expr:
        return expr

    # Tokenize into ( ) and atoms
    tokens = re.findall(r"\(|\)|[^\s()]+", expr)
    if not tokens:
        return expr

    def parse(idx: int):
        """Parse one s-expression starting at `idx`. Returns (tree, next_idx).
        A tree is either a string (atom) or a list [op, arg1, arg2, ...].
        """
        if tokens[idx] != "(":
            return tokens[idx], idx + 1
        idx += 1  # consume (
        op = tokens[idx]
        idx += 1
        args = []
        while idx < len(tokens) and tokens[idx] != ")":
            child, idx = parse(idx)
            args.append(child)
        if idx < len(tokens):
            idx += 1  # consume )
        return [op, *args], idx

    def serialize(tree) -> str:
        if isinstance(tree, str):
            return tree
        op = tree[0]
        args = tree[1:]
        return "( " + op + " " + " ".join(serialize(a) for a in args) + " )"

    def rewrite(tree):
        """Apply arity-fix rewrites bottom-up."""
        if isinstance(tree, str):
            return tree
        op = tree[0]
        # Recursively rewrite children first
        children = [rewrite(c) for c in tree[1:]]
        # Unary plus: (+ x) -> x
        if op == "+" and len(children) == 1:
            return children[0]
        # 3+-ary +/-/* : left-associate to binary
        if op in ("+", "-", "*") and len(children) > 2:
            acc = children[0]
            for child in children[1:]:
                acc = [op, acc, child]
            return acc
        return [op, *children]

    tree, _ = parse(0)
    rewritten = rewrite(tree)
    return serialize(rewritten)


def normalize_expression(expr: str) -> str:
    """Clean up an agent-emitted S-expression before handing to veclang.

    - Replace literal '\\n' / '\\t' / '\\r' (2-char escape sequences that some
      agents over-escape into JSON strings) with spaces.
    - Collapse all real whitespace runs (newlines, tabs, multiple spaces) to
      single spaces. veclang's tokenizer splits on whitespace, but stray
      newlines in the expression have caused tokenization edge cases.
    - Rewrite arity-violating +/-/* constructs (unary, ternary, n-ary) into
      the binary form fheco expects. Without this, expressions like
      `( + x )` and `( - a b c )` crash fheco with SIGFPE during codegen.
    """
    if not expr:
        return expr
    # 2-char literal escape sequences -> spaces
    for esc in ("\\n", "\\t", "\\r"):
        expr = expr.replace(esc, " ")
    # collapse real whitespace
    expr = re.sub(r"\s+", " ", expr).strip()
    # arity normalization
    expr = _rewrite_arity(expr)
    return expr


def load_optimized_expression(agent_json_path: Path, benchmark_name: str) -> str | None:
    """Pull the optimized expression for `benchmark_name` from an agent JSON.
    Normalizes whitespace and over-escaped newlines before returning."""
    items = json.loads(agent_json_path.read_text())
    if not isinstance(items, list):
        return None
    for item in items:
        if item.get("benchmark_name") != benchmark_name:
            continue
        expr = ((item.get("expressions") or {}).get("optimized_expression") or "").strip()
        if expr:
            return normalize_expression(expr)
    return None


def load_affected_rows(date_dir: Path, restrict_benchmarks: list[str] | None = None) -> list[dict]:
    """Read all_methods.csv from the given date folder and return rows tagged
    merger_bug__expression_present, EXCLUDING rows whose agent expression is
    truncated/unfit for codegen (agent_status=output_size_limit).
    """
    src = date_dir / "all_methods.csv"
    if not src.exists():
        raise SystemExit(f"missing {src} — run `make merge` first")
    rows = list(csv.DictReader(open(src)))
    affected = [
        r for r in rows
        if r["codegen_status"] == "merger_bug__expression_present"
        and r.get("agent_status") != "output_size_limit"
    ]
    if restrict_benchmarks:
        affected = [r for r in affected if r["benchmark"] in set(restrict_benchmarks)]
    return affected


def build_runner_args(args) -> argparse.Namespace:
    """Construct the argparse.Namespace shape that run_variant_with_shared_runtime
    expects. We only fill the fields it actually reads.
    """
    return argparse.Namespace(
        iterations=args.iterations,
        he_warmup=args.he_warmup,
        he_measurements=args.he_measurements,
        compile_timeout_seconds=args.compile_timeout,
        window_size=0,
        vectorize_code=1,
        call_quantifier=1,
        cse_enabled=1,
        const_folding=1,
        skip_build=True,
        stop_on_error=False,
        dry_run=False,
    )


def median_or_na(xs):
    return f"{statistics.median(xs):.3f}" if xs else "N/A"


def run_one(row: dict, date_dir: Path, runner_args: argparse.Namespace, env: dict[str, str]):
    """Run the upstream codegen+exec pipeline for one (variant, benchmark) row.

    Returns a dict that matches the v2 schema's metric columns.
    """
    from scripts.run_all_vs_egraph_rl_benchmarks import (
        BenchmarkCase, run_variant_with_shared_runtime, OPERATIONS, summarize_median,
    )

    slug = row["variant"]
    benchmark_name = row["benchmark"]
    upstream_variant = SLUG_TO_UPSTREAM_VARIANT[slug]

    # Source agent JSON lives at raw_inputs/by_variant/<slug>/agent.json.
    # For merged variants (e.g. opencode_kimi) we look in subfolders for each
    # seed and take the first non-empty optimized_expression.
    expr = None
    candidates = [
        date_dir / "raw_inputs" / "by_variant" / slug / "agent.json",
        date_dir / "raw_inputs" / "by_variant" / slug / "seed_a" / "agent.json",
        date_dir / "raw_inputs" / "by_variant" / slug / "seed_b" / "agent.json",
    ]
    agent_json = None
    for c in candidates:
        if not c.exists():
            continue
        e = load_optimized_expression(c, benchmark_name)
        if e:
            agent_json, expr = c, e
            break
    if agent_json is None:
        return {"benchmark": benchmark_name, "variant": slug,
                "error": f"missing_agent_json_for:{slug}/{benchmark_name}"}
    if not expr:
        return {"benchmark": benchmark_name, "variant": slug, "error": "no_expression_in_agent_json"}

    # Guard against placeholder expressions. Some agents (notably haiku) store
    # very large S-expressions as a `[stored in /path/foo.vec]` reference or
    # `[identical to actual_expression]` rather than inline. We cannot codegen
    # from these — return a clear error instead of feeding garbage to veclang.
    if expr.startswith("[") and (
        "stored in" in expr or "identical to" in expr
    ) and ("(" not in expr.split("]")[0]):
        return {"benchmark": benchmark_name, "variant": slug,
                "error": f"placeholder_expression_in_agent_json:{expr[:100]}"}

    bench_name, slot_count, tree_regime, tree_depth = parse_benchmark(benchmark_name)

    case = BenchmarkCase(
        benchmark_name=benchmark_name,
        bench_name=bench_name,
        slot_count=slot_count,
        tree_regime=tree_regime,
        tree_depth=tree_depth,
        expressions={upstream_variant: expr},
    )

    print(f"  -> running codegen+exec: {slug}/{benchmark_name} (upstream variant={upstream_variant})", flush=True)
    stats, timed_out, errors, observed_width = run_variant_with_shared_runtime(
        case=case, variant=upstream_variant,
        repo_root=REPO_ROOT, env=env, args=runner_args, forced_vector_width=None,
    )

    out = {
        "benchmark": benchmark_name,
        "variant": slug,
        "bench_name": bench_name,
        "slot_count": str(slot_count),
        "compile_samples": str(len(stats.get("compile_time (s)", []))),
        "execution_samples": str(len(stats.get("execution_time (s)", []))),
        "noise_samples": str(len(stats.get("Remaining_noise_budget", []))),
        "timed_out": "1" if timed_out else "0",
        "error": " | ".join(errors) if errors else "",
    }
    # Use the upstream's summarize_median so unit conventions (ms→s for
    # compile_time/execution_time) match the legacy CSV exactly.
    for op in OPERATIONS:
        out[op] = summarize_median(stats.get(op, []), op)
    for k in ("Depth", "Multplicative Depth", "compile_time (s)",
              "execution_time (s)", "Remaining_noise_budget"):
        out[k] = summarize_median(stats.get(k, []), k)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--date-dir", default=str(V2_ROOT / "latest"),
                   help="Path to a date folder (default: comparaisons_v2/latest).")
    p.add_argument("--benchmarks", nargs="+", default=None,
                   help="Restrict to specific benchmark names (default: all merger_bug rows).")
    p.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    p.add_argument("--he-warmup", type=int, default=DEFAULT_HE_WARMUP)
    p.add_argument("--he-measurements", type=int, default=DEFAULT_HE_MEASUREMENTS)
    p.add_argument("--compile-timeout", type=int, default=DEFAULT_COMPILE_TIMEOUT)
    p.add_argument("--out", default=str(V2_ROOT / "patches" / "merger_bug_recovery.csv"),
                   help="Output patches CSV path.")
    p.add_argument("--dry-run", action="store_true",
                   help="List affected rows but don't run codegen.")
    p.add_argument("--rebuild-root", action="store_true",
                   help="Force `cmake -B build && cmake --build build` at chehab/ before running.")
    p.add_argument(
        "--target", action="append", default=[], metavar="VARIANT=BENCHMARK",
        help=("Force-recover an arbitrary (variant, benchmark) pair, regardless "
              "of its codegen_status in the latest build. Repeat to add more. "
              "Useful when a row failed for a reason other than the merger bug "
              "(e.g. missing_reference_vector_width that has since been fixed)."),
    )
    args = p.parse_args(argv)

    date_dir = Path(args.date_dir).resolve()
    affected = load_affected_rows(date_dir, restrict_benchmarks=args.benchmarks)

    # Add explicit --target VARIANT=BENCHMARK pairs from the CLI. These bypass
    # the merger_bug filter — useful for force-rerunning rows that failed for
    # other reasons.
    if args.target:
        all_csv_rows = list(csv.DictReader(open(date_dir / "all_methods.csv")))
        existing = {(r["variant"], r["benchmark"]) for r in affected}
        for spec in args.target:
            v, _, b = spec.partition("=")
            v, b = v.strip(), b.strip()
            if not v or not b:
                raise SystemExit(f"--target expects VARIANT=BENCHMARK, got {spec!r}")
            if (v, b) in existing:
                continue
            match = next(
                (r for r in all_csv_rows if r["variant"] == v and r["benchmark"] == b),
                None,
            )
            if match is None:
                raise SystemExit(f"--target {spec}: no such (variant, benchmark) in all_methods.csv")
            affected.append(match)
            existing.add((v, b))

    if not affected:
        print("no rows to recover")
        return 0

    print(f"rows to recover: {len(affected)}")
    for r in affected:
        print(f"  {r['variant']:40s} {r['benchmark']}")
    if args.dry_run:
        return 0

    from scripts.run_all_vs_egraph_rl_benchmarks import make_env, OPERATIONS

    runner_args = build_runner_args(args)
    env = make_env(REPO_ROOT)
    # Skipping ensure_root_build — the recovery script assumes the project has
    # already been built (which is required to have produced the merger_bug
    # rows in the first place). Pass --rebuild-root to force.
    if getattr(args, "rebuild_root", False):
        from scripts.run_all_vs_egraph_rl_benchmarks import ensure_root_build
        ensure_root_build(REPO_ROOT, env)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "benchmark", "variant", "bench_name", "slot_count",
        *OPERATIONS,
        "Depth", "Multplicative Depth",
        "compile_time (s)", "execution_time (s)", "Remaining_noise_budget",
        "compile_samples", "execution_samples", "noise_samples",
        "timed_out", "error",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in affected:
            try:
                result = run_one(r, date_dir, runner_args, env)
            except Exception as exc:  # noqa: BLE001
                result = {
                    "benchmark": r["benchmark"], "variant": r["variant"],
                    "error": f"recover_failed:{exc!r}",
                }
            w.writerow({c: result.get(c, "") for c in cols})
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
