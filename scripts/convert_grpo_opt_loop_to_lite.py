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

Only ``final_expr`` is exported — no fallback to ``initial_expr``, no
intermediate step expressions from the ``steps`` trace. A benchmark with
a missing/empty ``final_expr`` is reported as a skip and never written,
so the downstream CSV reflects only benchmarks where GRPO actually
emitted a final expression.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


_ID_TOKEN_RE = re.compile(r"\s*<ID:\d+>")
_LEAF_PAREN_RE = re.compile(r"\(\s*([^()\s]+)\s*\)")


def _grpo_to_chehab_expr(expr: str) -> str:
    """Convert a GRPO-emitted S-expression into the plain CHEHAB form.

    GRPO decorates every node with an ``<ID:N>`` metadata token and wraps
    every leaf in its own pair of parens (e.g. ``(o3 <ID:5>)``, ``(1 <ID:7>)``).
    CHEHAB's ``format_vectorized_code`` parser expects neither — it tokenizes
    on whitespace around bare parens and reads leaves as bare atoms. Feeding
    it the raw GRPO string makes the parser misinterpret every ``<ID:N>`` as
    an operand and every ``(leaf)`` as a 0-arity call, which either garbles
    the output tree or pushes the pipeline into pathological codegen.

    Fix: strip ``<ID:N>`` tokens, then collapse any remaining ``(atom)``
    wrapper into ``atom`` (leaf wrappers only — operator nodes always have
    >=1 child argument and therefore contain whitespace).
    """
    cleaned = _ID_TOKEN_RE.sub("", expr)
    # Collapse all single-atom parens. Iterating handles the case where a
    # leaf unwrap exposes another single-atom paren (shouldn't happen in
    # GRPO output, but belt-and-braces since the cost of a no-op pass is
    # trivial).
    while True:
        new_cleaned = _LEAF_PAREN_RE.sub(r"\1", cleaned)
        if new_cleaned == cleaned:
            break
        cleaned = new_cleaned
    # Normalize whitespace.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def convert(in_path: Path, out_path: Path, run_utc: str | None = None) -> int:
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    benchmarks = payload.get("benchmarks") if isinstance(payload, dict) else None
    if not isinstance(benchmarks, list):
        print(f"ERROR: {in_path} does not contain a 'benchmarks' list", file=sys.stderr)
        return 1

    stamp = run_utc or datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows: list[dict] = []
    skipped_bad_shape = 0
    skipped_no_name = 0
    skipped_no_final = 0
    seen_names: set[str] = set()
    duplicate_names: list[str] = []
    for b in benchmarks:
        if not isinstance(b, dict):
            skipped_bad_shape += 1
            print(f"WARNING: skipping non-dict benchmark entry", file=sys.stderr)
            continue
        raw_name = b.get("name")
        name = str(raw_name).strip() if isinstance(raw_name, str) else ""
        if not name:
            skipped_no_name += 1
            print(f"WARNING: skipping benchmark entry with no 'name' field", file=sys.stderr)
            continue
        # Only run the GRPO final expression — no fallback to initial_expr,
        # no intermediate step expressions. If a benchmark's final_expr is
        # missing, that's a real signal (the GRPO eval did not produce a
        # result) and should be reported, not silently substituted.
        final_expr = b.get("final_expr")
        if not isinstance(final_expr, str) or not final_expr.strip():
            skipped_no_final += 1
            print(f"WARNING: '{name}' has no final_expr — skipping", file=sys.stderr)
            continue
        if name in seen_names:
            duplicate_names.append(name)
            print(f"WARNING: duplicate benchmark '{name}' — keeping first", file=sys.stderr)
            continue
        seen_names.add(name)

        plain_expr = _grpo_to_chehab_expr(final_expr)
        if not plain_expr:
            skipped_no_final += 1
            print(f"WARNING: '{name}' cleaned to empty expression — skipping", file=sys.stderr)
            continue

        rows.append({
            "benchmark_name": name,
            "run_utc": stamp,
            "expressions": {
                "optimized_expression": plain_expr,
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
        f"(source={in_path}, "
        f"skipped_bad_shape={skipped_bad_shape}, "
        f"skipped_no_name={skipped_no_name}, "
        f"skipped_no_final={skipped_no_final}, "
        f"duplicates_ignored={len(duplicate_names)})"
    )
    # Hard failure: if there were no rows written, the downstream runner
    # will silently skip every GRPO benchmark ("no_expression_available"),
    # which masks a broken conversion. Surface it as a non-zero exit.
    if not rows:
        print("ERROR: no rows written — GRPO JSON produced no usable expressions", file=sys.stderr)
        return 1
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
