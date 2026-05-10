"""Aggregate per-run fhe-evolve outputs into per-version (and per-config)
results JSONs the web demo serves at ``/api/results/4-evolve``.

Per the experiment layout the user described:

    v1 (baseline)
        results/fhe-evolve/fhe_evolve_optimizer_raw/<NNN_bench>/...
        --> already shipped as results/fhe-evolve/fhe_evolve_optimizer_results.json
        --> NOT regenerated here (the existing rich file is canonical for v1).

    v2 c3 (main demo set; reflection on, everything else off)
        chehab-llm/fhe-evolve-v2/results/mutation_crossover_reflection/<bench>/[seed_*/]
        chehab-llm/fhe-evolve-v2/results/v1_validation_2axis/c3/<bench>/
        chehab-llm/fhe-evolve-v2/results/v1_validation_2axis/c3hvfix/<bench>/
        --> merged + deduped by best run -> fhe_evolve_v2_optimizer_results.json
            (target: 71 entries, matching v1's coverage).

    v2 ablations (one JSON per config, used by the cached config picker)
        phase7/c7/<bench>/                      --> ..._c7.json
        phase7/c45/<bench>/                     --> ..._c45.json (merged with v1_validation_2axis/c45)
        v1_validation_2axis/c4/<bench>/         --> ..._c4.json
        v1_validation_2axis/c5/<bench>/         --> ..._c5.json
        v1_validation_2axis/c6/<bench>/         --> ..._c6.json

For benchmarks that appear in multiple sources within the same config we pick
the best run (lowest ``raw_weighted_cost`` among runs with ``correctness ==
1.0``; tiebreak by lowest ``execution_time_ms``).

Usage:
    python scripts/build_evolve_aggregates.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

V2_RESULTS = ROOT / "chehab-llm" / "fhe-evolve-v2" / "results"
BENCHMARKS_FILE = ROOT / "RL" / "fhe_rl" / "datasets" / "benchmarks_run_benchmarks_full.txt"

OUT_DIR = ROOT / "results" / "fhe-evolve-v2"
OUT_C3 = OUT_DIR / "fhe_evolve_v2_optimizer_results.json"
OUT_BY_CONFIG = {
    # config_label -> (output filename, list of source roots to scan)
    "c4": (OUT_DIR / "fhe_evolve_v2_optimizer_results_c4.json", [V2_RESULTS / "v1_validation_2axis" / "c4"]),
    "c5": (OUT_DIR / "fhe_evolve_v2_optimizer_results_c5.json", [V2_RESULTS / "v1_validation_2axis" / "c5"]),
    "c6": (OUT_DIR / "fhe_evolve_v2_optimizer_results_c6.json", [V2_RESULTS / "v1_validation_2axis" / "c6"]),
    "c45": (
        OUT_DIR / "fhe_evolve_v2_optimizer_results_c45.json",
        [V2_RESULTS / "v1_validation_2axis" / "c45", V2_RESULTS / "phase7" / "c45"],
    ),
    "c7": (OUT_DIR / "fhe_evolve_v2_optimizer_results_c7.json", [V2_RESULTS / "phase7" / "c7"]),
}

# Sources merged for the v2 main (c3) JSON. v1_validation/ and
# v1_validation_2axis/c3 are the canonical c3 runs; mutation_crossover_reflection
# holds the older combined seeds. Best-run dedup picks across all three.
C3_SOURCES = [
    V2_RESULTS / "mutation_crossover_reflection",
    V2_RESULTS / "v1_validation" / "c3",
    V2_RESULTS / "v1_validation_2axis" / "c3",
    V2_RESULTS / "v1_validation_2axis" / "c3hvfix",
]

# v1 aggregation: the canonical raw run + all named-seed reruns. The
# `_long_timeout` and `_hard_*` JSONs are intentionally excluded because they
# use non-default budgets/configs that bias the comparison.
V1_RESULTS_DIR = ROOT / "results" / "fhe-evolve"
V1_JSON_SOURCES = [
    V1_RESULTS_DIR / "fhe_evolve_optimizer_results.json",
    V1_RESULTS_DIR / "fhe_evolve_optimizer_results_seed_a.json",
    V1_RESULTS_DIR / "fhe_evolve_optimizer_results_seed_b.json",
    V1_RESULTS_DIR / "fhe_evolve_optimizer_results_seed_rc3.json",
]
OUT_V1 = V1_RESULTS_DIR / "fhe_evolve_optimizer_results_merged.json"

SCHEMA_VERSION = "v2-cached-2"

# A "seed" subdir wraps multiple replicates of the same benchmark; the
# benchmark name is the parent of the seed dir, not the seed dir itself.
SEED_RE = re.compile(r"^seed_[a-z0-9]+$", re.IGNORECASE)

# Backup snapshots taken before a code change (e.g. "<bench>_pre_skillmem_fix")
# are kept on disk for provenance but are NOT new benchmarks. Skip them so
# they don't pollute the benchmark set.
BACKUP_RE = re.compile(r"_pre_[a-z0-9_]+_fix$", re.IGNORECASE)


# ---------- helpers ---------------------------------------------------------


def _load_benchmark_expressions() -> dict[str, str]:
    out: dict[str, str] = {}
    if not BENCHMARKS_FILE.exists():
        return out
    for raw in BENCHMARKS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        expr, name = line.rsplit(":", 1)
        out[name.strip()] = expr.strip()
    return out


def _read_trace(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path.exists():
        return []
    out: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _resolve_benchmark_name(summary_path: Path, source_root: Path) -> str:
    """Return the benchmark name a summary belongs to.

    The summary file lives at one of:
        <root>/<bench>/evolution_summary.json
        <root>/<bench>/<seed_*>/evolution_summary.json
    Walk up from the summary, skipping ``seed_*`` directories, and return
    the first non-seed component above ``source_root``.
    """
    parent = summary_path.parent
    while parent != source_root and parent.parent != parent:
        if not SEED_RE.match(parent.name):
            return parent.name
        parent = parent.parent
    return summary_path.parent.name


def _walk_summaries(source_root: Path) -> Iterable[tuple[str, Path]]:
    """Yield ``(benchmark_name, run_dir)`` for every summary under root."""
    if not source_root.exists():
        return
    for summary in source_root.rglob("evolution_summary.json"):
        bench = _resolve_benchmark_name(summary, source_root)
        if BACKUP_RE.search(bench):
            continue
        yield bench, summary.parent


def _walk_trace_only(source_root: Path) -> Iterable[tuple[str, Path]]:
    """Yield run dirs that have a trace but no summary.

    These are runs that crashed or were interrupted before
    ``EvolutionTracer.close()`` wrote ``evolution_summary.json``. We can
    still salvage a per-iteration best from the trace, so the aggregator
    surfaces them rather than silently dropping the benchmark.
    """
    if not source_root.exists():
        return
    for trace in source_root.rglob("evolution_trace.jsonl"):
        run_dir = trace.parent
        if (run_dir / "evolution_summary.json").exists():
            continue
        bench = _resolve_benchmark_name(trace, source_root)
        if BACKUP_RE.search(bench):
            continue
        yield bench, run_dir


def _synthesize_summary_from_trace(trace: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Build a minimal evolution_summary.json equivalent from an interrupted
    run's trace. Picks the trace entry whose ``child_metrics`` has the lowest
    ``raw_weighted_cost`` (correctness == 1.0 preferred) and treats it as the
    best program.

    Returns ``None`` if the trace lacks any usable child_metrics."""
    if not trace:
        return None
    best: dict[str, Any] | None = None
    best_key = (float("inf"), float("inf"))
    for e in trace:
        cm = e.get("child_metrics") or {}
        cost = cm.get("raw_weighted_cost")
        if not isinstance(cost, (int, float)):
            continue
        et = cm.get("execution_time_ms")
        # Prefer correct candidates by giving incorrect runs a +cost penalty.
        correct = cm.get("correctness") == 1.0
        key = (
            float(cost) + (0.0 if correct else 1e9),
            float(et) if isinstance(et, (int, float)) else float("inf"),
        )
        if key < best_key:
            best_key = key
            best = e
    if best is None:
        return None
    cm = best.get("child_metrics") or {}
    return {
        "best_code": best.get("child_code"),
        "best_metrics": cm,
        "best_iteration": best.get("iteration"),
        "best_generation": best.get("generation"),
        "best_program_id": best.get("child_id"),
        "max_iterations": max((e.get("iteration") or 0) for e in trace),
        "total_programs": len(trace),
        "saved_at": None,
        # NOTE: archive_size, island_sizes, num_islands, checkpoint_interval
        # are not derivable from the trace alone. Leave them absent so the
        # frontend's null-handling kicks in.
    }


# ---------- per-run --> entry shape ----------------------------------------


def _baseline_from_trace(trace: list[dict[str, Any]]) -> dict[str, Any] | None:
    earliest_iter: int | None = None
    out: dict[str, Any] | None = None
    for e in trace:
        it = e.get("iteration")
        pm = e.get("parent_metrics")
        if it is None or pm is None:
            continue
        if earliest_iter is None or it < earliest_iter:
            earliest_iter = it
            out = pm
    return out


def _symbolic_block(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {}
    return {
        "multiplicative_depth": metrics.get("raw_mul_depth"),
        "total_operations": metrics.get("raw_total_ops"),
        "weighted_proxy_cost": metrics.get("raw_weighted_cost"),
        "expression_depth": metrics.get("raw_expression_depth"),
        "rotation_count": metrics.get("raw_rotation_count"),
        "operation_counts": metrics.get("operation_counts") or {},
    }


def _execution_block(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {}
    return {
        "execution_time_ms": metrics.get("execution_time_ms"),
        "remaining_noise_budget": metrics.get("remaining_noise_budget"),
    }


_EMPTY_TRACE_SUMMARY: dict[str, Any] = {
    "total_trace_entries": 0,
    "successful_mutations": 0,
    "success_rate": 0.0,
    "best_score_reached": None,
    "first_hit_best_iteration": 0,
    "first_hit_best_wall_clock_s": 0.0,
    "total_evolution_time_s": 0.0,
    "mean_iteration_time_s": 0.0,
    "mean_evaluation_time_s": 0.0,
    "mean_llm_generation_time_s": 0.0,
    "convergence_curve": [],
    "island_activity_counts": {},
    "model_usage_counts": {},
    "mutation_type_counts": {},
}


def _trace_summary(trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a full-shape trace_summary dict. Always emits every field
    (with sensible zeros when the trace is missing/empty) so the frontend's
    ``foo.toFixed(1)`` accesses never see ``undefined``."""
    if not trace:
        return dict(_EMPTY_TRACE_SUMMARY)

    convergence: list[dict[str, Any]] = []
    best_so_far = float("-inf")
    best_at_iter = 0
    best_wall_clock = 0.0
    successful = 0
    iter_times: list[float] = []
    eval_times: list[float] = []
    llm_times: list[float] = []
    island_counts: Counter[int] = Counter()
    model_counts: Counter[str] = Counter()
    mut_counts: Counter[str] = Counter()
    total_wall_clock = 0.0

    sorted_trace = sorted(trace, key=lambda e: e.get("iteration", 0))

    for e in sorted_trace:
        it = e.get("iteration", 0)
        cm = e.get("child_metrics") or {}
        score = cm.get("combined_score")
        if not isinstance(score, (int, float)):
            cost = cm.get("raw_weighted_cost")
            if isinstance(cost, (int, float)):
                score = -float(cost)
        if isinstance(score, (int, float)):
            if score > best_so_far:
                best_so_far = float(score)
                best_at_iter = int(it)
                wc = e.get("wall_clock") or e.get("timestamp") or 0.0
                if isinstance(wc, (int, float)):
                    best_wall_clock = float(wc)
            convergence.append({"iteration": int(it), "best_score": best_so_far})
        if cm.get("compiler_evaluated"):
            successful += 1
        for src, sink in (
            ("iteration_time_seconds", iter_times),
            ("evaluation_time_seconds", eval_times),
            ("llm_generation_time_seconds", llm_times),
        ):
            v = e.get(src)
            if isinstance(v, (int, float)):
                sink.append(float(v))
        island_id = e.get("island_id")
        if isinstance(island_id, int):
            island_counts[island_id] += 1
        meta = e.get("metadata") or {}
        model = meta.get("model_used")
        if isinstance(model, str):
            model_counts[model] += 1
        mut = meta.get("mutation_type")
        if isinstance(mut, str):
            mut_counts[mut] += 1
        wc = e.get("wall_clock")
        if isinstance(wc, (int, float)):
            total_wall_clock = max(total_wall_clock, float(wc))

    n = len(sorted_trace)
    return {
        "total_trace_entries": n,
        "successful_mutations": successful,
        "success_rate": (successful / n) if n else 0.0,
        "best_score_reached": best_so_far if best_so_far > float("-inf") else None,
        "first_hit_best_iteration": best_at_iter,
        "first_hit_best_wall_clock_s": best_wall_clock,
        "total_evolution_time_s": total_wall_clock,
        "mean_iteration_time_s": (sum(iter_times) / len(iter_times)) if iter_times else 0.0,
        "mean_evaluation_time_s": (sum(eval_times) / len(eval_times)) if eval_times else 0.0,
        "mean_llm_generation_time_s": (sum(llm_times) / len(llm_times)) if llm_times else 0.0,
        "convergence_curve": convergence,
        "island_activity_counts": dict(island_counts),
        "model_usage_counts": dict(model_counts),
        "mutation_type_counts": dict(mut_counts),
    }


def _build_entry(
    benchmark_name: str,
    summary: dict[str, Any],
    trace: list[dict[str, Any]],
    actual_expression: str | None,
    source_dir: Path,
) -> dict[str, Any]:
    after_metrics = summary.get("best_metrics") or {}
    baseline = _baseline_from_trace(trace)
    ts = _trace_summary(trace)
    elapsed = ts.get("total_evolution_time_s") or None
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_name": benchmark_name,
        "status": "ok" if summary.get("best_code") else "missing",
        "elapsed_seconds": elapsed,
        "run_utc": summary.get("saved_at"),
        "attempts": 1,
        # Provenance: which run dir won the merge dedup. Useful for
        # reproducibility and for the user to spot-check ablation pulls.
        "source_dir": str(source_dir.relative_to(ROOT)).replace("\\", "/"),
        "expressions": {
            "actual_expression": actual_expression,
            "optimized_expression": summary.get("best_code"),
        },
        "metrics": {
            "symbolic": {
                "before": _symbolic_block(baseline),
                "after": _symbolic_block(after_metrics),
            },
            "execution": {
                "before": _execution_block(baseline),
                "after": _execution_block(after_metrics),
            },
        },
        "fhe_evolve_metrics": after_metrics,
        "evolution_summary": {
            k: summary.get(k)
            for k in (
                "archive_size",
                "best_code",
                "best_generation",
                "best_iteration",
                "best_metrics",
                "best_program_id",
                "checkpoint_interval",
                "island_sizes",
                "max_iterations",
                "num_islands",
                "saved_at",
                "total_programs",
            )
            if k in summary
        },
        "trace_summary": ts,
        "think": None,
    }


# ---------- merge + dedup ---------------------------------------------------


def _is_correct(summary: dict[str, Any]) -> bool:
    bm = summary.get("best_metrics") or {}
    return bm.get("correctness") == 1.0


def _quality(summary: dict[str, Any]) -> tuple[float, float]:
    """Sort key for picking the best run. Lower is better.

    Primary: ``raw_weighted_cost`` (algorithmic cost target).
    Tiebreak: ``execution_time_ms`` (lower wall-clock is preferred).
    Missing fields fall back to +inf so they sort last.
    """
    bm = summary.get("best_metrics") or {}
    cost = bm.get("raw_weighted_cost")
    et = bm.get("execution_time_ms")
    return (
        float(cost) if isinstance(cost, (int, float)) else float("inf"),
        float(et) if isinstance(et, (int, float)) else float("inf"),
    )


def _aggregate(sources: list[Path]) -> list[dict[str, Any]]:
    """Walk every source root and emit one entry per benchmark name.

    For benchmarks present in multiple runs we pick the run with the lowest
    ``raw_weighted_cost`` among correct runs; if no run is correct we still
    emit one (the lowest-cost incorrect attempt) so the UI doesn't silently
    drop benchmarks.
    """
    expressions = _load_benchmark_expressions()

    # bench -> list of (summary, trace, source_dir)
    runs: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]], Path]]] = {}
    for root in sources:
        if not root.exists():
            print(f"[warn] {root} does not exist — skipping", file=sys.stderr)
            continue
        for bench, run_dir in _walk_summaries(root):
            try:
                summary = json.loads(
                    (run_dir / "evolution_summary.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[warn] {run_dir}: bad summary ({exc})", file=sys.stderr)
                continue
            trace = _read_trace(run_dir / "evolution_trace.jsonl")
            runs.setdefault(bench, []).append((summary, trace, run_dir))
        # Salvage interrupted runs that never reached EvolutionTracer.close()
        # and therefore have no summary file. Synthesizing from the trace
        # gives us a best-effort entry rather than dropping the benchmark.
        for bench, run_dir in _walk_trace_only(root):
            trace = _read_trace(run_dir / "evolution_trace.jsonl")
            synth = _synthesize_summary_from_trace(trace)
            if synth is None:
                continue
            runs.setdefault(bench, []).append((synth, trace, run_dir))

    out: list[dict[str, Any]] = []
    for bench in sorted(runs):
        candidates = runs[bench]
        # Prefer correct runs; fall back to all if none are correct.
        correct = [c for c in candidates if _is_correct(c[0])]
        pool = correct if correct else candidates
        pool.sort(key=lambda c: _quality(c[0]))
        summary, trace, run_dir = pool[0]
        out.append(_build_entry(bench, summary, trace, expressions.get(bench), run_dir))
    return out


def _entry_quality(entry: dict[str, Any]) -> tuple[float, float]:
    """Sort key for picking the best already-aggregated entry. Lower is better.

    Reads from the entry's `fhe_evolve_metrics` block (raw_weighted_cost first,
    execution_time_ms tiebreak), matching the run-level `_quality()` rule.
    """
    fm = entry.get("fhe_evolve_metrics") or {}
    cost = fm.get("raw_weighted_cost")
    et = fm.get("execution_time_ms")
    return (
        float(cost) if isinstance(cost, (int, float)) else float("inf"),
        float(et) if isinstance(et, (int, float)) else float("inf"),
    )


def _entry_correct(entry: dict[str, Any]) -> bool:
    fm = entry.get("fhe_evolve_metrics") or {}
    return fm.get("correctness") == 1.0


def _merge_v1_json_aggregates(sources: list[Path]) -> list[dict[str, Any]]:
    """Merge already-aggregated per-benchmark JSON arrays into one best-of-N
    list. Each source is `[{benchmark_name, fhe_evolve_metrics, ...}, ...]`.
    """
    by_bench: dict[str, list[dict[str, Any]]] = {}
    for src in sources:
        if not src.exists():
            print(f"[warn] {src} does not exist — skipping", file=sys.stderr)
            continue
        try:
            entries = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[warn] {src}: bad JSON ({exc})", file=sys.stderr)
            continue
        for e in entries if isinstance(entries, list) else []:
            name = e.get("benchmark_name")
            if name:
                by_bench.setdefault(name, []).append(e)

    out: list[dict[str, Any]] = []
    for bench in sorted(by_bench):
        candidates = by_bench[bench]
        correct = [c for c in candidates if _entry_correct(c)]
        pool = correct if correct else candidates
        pool.sort(key=_entry_quality)
        out.append(pool[0])
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # v1 — best-of merge across the raw run and the named-seed reruns. Skips
    # `_long_timeout` and `_hard_*` JSONs (different config budgets).
    v1 = _merge_v1_json_aggregates(V1_JSON_SOURCES)
    OUT_V1.write_text(json.dumps(v1, indent=2), encoding="utf-8")
    print(f"[ok] v1 merged: {len(v1)} entries -> {OUT_V1.relative_to(ROOT)}")

    # v2 main (c3-equivalent) — merge of the four c3 sources.
    c3 = _aggregate(C3_SOURCES)
    OUT_C3.write_text(json.dumps(c3, indent=2), encoding="utf-8")
    print(f"[ok] v2 c3: {len(c3)} entries -> {OUT_C3.relative_to(ROOT)}")

    # v2 ablations — one JSON per config.
    for label, (out_path, srcs) in OUT_BY_CONFIG.items():
        rows = _aggregate(srcs)
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"[ok] v2 {label}: {len(rows)} entries -> {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
