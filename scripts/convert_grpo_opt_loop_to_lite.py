#!/usr/bin/env python3
"""Convert a GRPO opt_loop_multi results JSON to the lite-1.0 schema consumed
by ``run_all_vs_egraph_rl_benchmarks.py``.

Input (GRPO opt_loop_multi_1.json):

    {
      "total_benchmarks": 71,
      "benchmarks": [
        {"name": "box_blur_3", "initial_expr": "...", "final_expr": "...",
         "initial_cost": ..., "final_cost": ..., "steps_taken": ..., ...}
      ]
    }

Output (lite-1.0, same shape as results/fhe-evolve/fhe_evolve_optimizer_results.json):

    [
      {"benchmark_name": "box_blur_3",
       "run_utc": "2026-04-17T20:35:00Z",
       "expressions": {"optimized_expression": "(Vec ...)"}},
      ...
    ]

The lite-1.0 consumer (``_load_expressions_from_results`` in
run_all_vs_egraph_rl_benchmarks.py) picks the latest ``run_utc`` per
``benchmark_name`` and reads ``expressions.optimized_expression``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def convert(in_path: Path, out_path: Path, run_utc: str | None = None) -> int:
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    benchmarks = payload.get("benchmarks") if isinstance(payload, dict) else None
    if not isinstance(benchmarks, list):
        print(f"ERROR: {in_path} does not contain a 'benchmarks' list", file=sys.stderr)
        return 1

    stamp = run_utc or datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows: list[dict] = []
    skipped = 0
    for b in benchmarks:
        if not isinstance(b, dict):
            skipped += 1
            continue
        name = b.get("name")
        final_expr = b.get("final_expr") or b.get("initial_expr")
        if not name or not final_expr:
            skipped += 1
            continue
        rows.append({
            "benchmark_name": str(name).strip(),
            "run_utc": stamp,
            "expressions": {
                "optimized_expression": str(final_expr).strip(),
            },
            # Extra metadata — harmless for the consumer (it ignores unknown keys)
            "grpo_meta": {
                "initial_cost": b.get("initial_cost"),
                "final_cost": b.get("final_cost"),
                "cost_delta": b.get("cost_delta"),
                "steps_taken": b.get("steps_taken"),
                "stopped_reason": b.get("stopped_reason"),
            },
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(
        f"Wrote {len(rows)} rows to {out_path} "
        f"(skipped={skipped}, source={in_path})"
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--in", dest="in_path", type=Path, required=True,
                   help="Path to GRPO opt_loop_multi_*.json")
    p.add_argument("--out", dest="out_path", type=Path, required=True,
                   help="Path to write the lite-1.0 converted JSON")
    p.add_argument("--run-utc", dest="run_utc", default=None,
                   help="Optional fixed run_utc stamp (ISO-8601); defaults to now.")
    args = p.parse_args()
    return convert(args.in_path, args.out_path, args.run_utc)


if __name__ == "__main__":
    sys.exit(main())
