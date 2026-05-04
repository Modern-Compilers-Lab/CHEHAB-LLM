#!/usr/bin/env python3
"""Convert an fhe-evolve-v2 results directory to lite-1.0 JSON(s).

Each cell under <results-dir>/<benchmark>/ holds either:

  <benchmark>/best/best_program.vec        (single-seed run)
  <benchmark>/seed_a/best/best_program.vec (paired-seed run, A)
  <benchmark>/seed_b/best/best_program.vec (paired-seed run, B)

The lite-1.0 schema consumed by ``scripts/run_all_vs_egraph_rl_benchmarks.py``
is a list of ``{benchmark_name, run_utc, expressions: {optimized_expression}}``
entries, deduped per benchmark_name to the latest run_utc. That means a
benchmark cannot carry two seeds in a single JSON. We split:

  * primary JSON  — one entry per benchmark, preferring seed_a (or single)
                    over seed_b. Falls back to seed_b if only seed_b
                    exists. Total = one row per benchmark with any
                    best_program.vec.

  * seed_b JSON   — only the multi-seed benchmarks where seed_b coexists
                    with seed_a. Used to register a separate variant so
                    both seeds end up in the comparison CSV.

The HPC runner ingests one JSON per variant; each variant produces its
own row in the CSV with source=<variant_name>. Pair the two variants
post-hoc to get per-benchmark seed variance.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def _read_vec(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def _utc_isoz(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cell_mtime_utc(cell_root: Path) -> str:
    summary = cell_root / "evolution_summary.json"
    candidate = summary if summary.exists() else cell_root
    try:
        ts = candidate.stat().st_mtime
    except OSError:
        return _utc_isoz(datetime.now(timezone.utc))
    return _utc_isoz(datetime.fromtimestamp(ts, tz=timezone.utc))


def _entry(benchmark_name: str, run_utc: str, expression: str) -> dict:
    return {
        "benchmark_name": benchmark_name,
        "run_utc": run_utc,
        "expressions": {"optimized_expression": expression},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Parent dir holding per-benchmark cells (e.g. "
        "chehab-llm/fhe-evolve-v2/results/mutation_crossover_reflection).",
    )
    p.add_argument(
        "--out-primary",
        type=Path,
        required=True,
        help="Output JSON for the primary (single-seed + seed_a) variant.",
    )
    p.add_argument(
        "--out-seedb",
        type=Path,
        default=None,
        help="Output JSON for the seed_b-only variant. Omit to skip.",
    )
    args = p.parse_args()

    root: Path = args.results_dir.resolve()
    if not root.is_dir():
        print(f"ERROR: results-dir not found: {root}", file=sys.stderr)
        return 2

    primary: list[dict] = []
    seedb: list[dict] = []

    skipped: list[str] = []
    multi_seed_pairs: list[str] = []

    for cell in sorted(root.iterdir()):
        if not cell.is_dir():
            continue
        bench = cell.name

        single = cell / "best" / "best_program.vec"
        s_a = cell / "seed_a" / "best" / "best_program.vec"
        s_b = cell / "seed_b" / "best" / "best_program.vec"

        if single.exists():
            expr = _read_vec(single)
            if expr is None:
                skipped.append(f"{bench} (empty best/best_program.vec)")
                continue
            primary.append(_entry(bench, _cell_mtime_utc(cell), expr))
            continue

        # Multi-seed cell. Seed A wins the primary slot when present.
        primary_expr: str | None = None
        primary_seed_root: Path | None = None
        if s_a.exists():
            primary_expr = _read_vec(s_a)
            primary_seed_root = s_a.parent.parent
        elif s_b.exists():
            primary_expr = _read_vec(s_b)
            primary_seed_root = s_b.parent.parent

        if primary_expr is None or primary_seed_root is None:
            skipped.append(f"{bench} (no best_program.vec under best/, seed_a, or seed_b)")
            continue
        primary.append(
            _entry(bench, _cell_mtime_utc(primary_seed_root), primary_expr)
        )

        # Seed B as its own variant entry — only when both coexist (otherwise
        # we'd duplicate the primary entry and the variants would be identical
        # for that benchmark).
        if s_a.exists() and s_b.exists():
            expr_b = _read_vec(s_b)
            if expr_b is not None:
                seedb.append(_entry(bench, _cell_mtime_utc(s_b.parent.parent), expr_b))
                multi_seed_pairs.append(bench)

    args.out_primary.parent.mkdir(parents=True, exist_ok=True)
    args.out_primary.write_text(
        json.dumps(primary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.out_seedb is not None:
        args.out_seedb.parent.mkdir(parents=True, exist_ok=True)
        args.out_seedb.write_text(
            json.dumps(seedb, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(f"primary: {len(primary)} entries -> {args.out_primary}")
    if args.out_seedb is not None:
        print(f"seed_b:  {len(seedb)} entries  -> {args.out_seedb}")
    if multi_seed_pairs:
        print(f"multi-seed pairs (a/b both ran): {', '.join(multi_seed_pairs)}")
    if skipped:
        print("skipped:")
        for s in skipped:
            print(f"  - {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
