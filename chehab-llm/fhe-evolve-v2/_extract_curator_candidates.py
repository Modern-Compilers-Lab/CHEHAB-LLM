"""Manual curator extraction over completed evolution traces.

Mimics the in-pipeline curator's gating rules exactly:
    - admitted/Pareto-promoted (`metadata.accepted == True`)
    - child_execution_time_ms < parent_execution_time_ms * (1 - min_improvement_pct/100)
      with min_improvement_pct = 5.0 (matches default_config.yaml)
    - max 5 candidates per 50-iter window (matches max_curator_calls_per_window=5
      and meta_pattern_window=50)

For each surviving (parent, child) pair we print enough information to
decide create_pattern / update_pattern / skip and to author the
SKILL.md body manually.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("d:/chehab/chehab-llm/fhe-evolve-v2/results/v1_validation_2axis/c6")
BENCHES = ["matrix_mul_3", "matrix_mul_4", "matrix_mul_5", "matrix_mul_8"]

MIN_IMPROVEMENT_PCT = 5.0
MAX_CALLS_PER_WINDOW = 5
WINDOW_SIZE = 50


def is_improvement(parent_t: float, child_t: float) -> bool:
    if parent_t is None or child_t is None or parent_t <= 0 or child_t <= 0:
        return False
    return child_t < parent_t * (1.0 - MIN_IMPROVEMENT_PCT / 100.0)


def extract(bench: str) -> list:
    """Return list of (iteration, parent_code, child_code, parent_t, child_t,
    pct, parent_metrics, child_metrics) tuples that pass curator gating."""
    trace_path = ROOT / bench / "evolution_trace.jsonl"
    if not trace_path.exists():
        return []

    candidates = []
    window_start = 0
    calls_in_window = 0

    with open(trace_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            it = rec.get("iteration")
            md = rec.get("metadata") or {}
            if not md.get("accepted"):
                continue
            pm = rec.get("parent_metrics") or {}
            cm = rec.get("child_metrics") or {}
            pt = pm.get("execution_time_ms")
            ct = cm.get("execution_time_ms")
            if not is_improvement(pt, ct):
                continue
            # Window-based rate limit, mirrors Curator.reset_window driven
            # by iteration count.
            if it - window_start >= WINDOW_SIZE:
                window_start = (it // WINDOW_SIZE) * WINDOW_SIZE
                calls_in_window = 0
            if calls_in_window >= MAX_CALLS_PER_WINDOW:
                continue
            calls_in_window += 1
            improvement_pct = (pt - ct) / pt * 100.0
            candidates.append({
                "iteration": it,
                "parent_code": rec.get("parent_code", ""),
                "child_code": rec.get("child_code", ""),
                "parent_t": pt,
                "child_t": ct,
                "improvement_pct": improvement_pct,
                "parent_metrics": pm,
                "child_metrics": cm,
                "delta": rec.get("improvement_delta") or {},
            })
    return candidates


def main() -> None:
    print(f"Curator gating: child_t < parent_t * 0.95, max {MAX_CALLS_PER_WINDOW}/{WINDOW_SIZE} iters\n")
    for bench in BENCHES:
        cands = extract(bench)
        print(f"=== {bench} ===  {len(cands)} curator-eligible (parent, child) pairs")
        for c in cands:
            d = c["delta"]
            print(f"  iter={c['iteration']:>3}  "
                  f"parent_t={c['parent_t']:>8.1f}  "
                  f"child_t={c['child_t']:>8.1f}  "
                  f"({c['improvement_pct']:>5.1f}%)  "
                  f"d_cost={d.get('raw_weighted_cost', 0):>+9.0f}  "
                  f"d_ops={d.get('raw_total_ops', 0):>+5.0f}  "
                  f"d_rot={d.get('raw_rotation_count', 0):>+3.0f}  "
                  f"d_vec={d.get('vectorization_ratio', 0):>+5.2f}")
        print()


if __name__ == "__main__":
    main()
