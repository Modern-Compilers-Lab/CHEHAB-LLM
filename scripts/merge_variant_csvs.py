#!/usr/bin/env python3
"""Concatenate multiple run_all-style variant CSVs into one, deduping by
(benchmark, variant).

Used when you've measured different variants across separate invocations
(e.g. GRPO via run_grpo_execute_outputs.sbatch, the other methods via a
prior run_all_rl_egraph.sbatch) and want a single combined CSV for the
plot script.

Usage:

    python scripts/merge_variant_csvs.py \\
        --out results/grpo_all_vs_egraph.csv \\
        results/comparaisons/fhe_evolve-claude_agentic-rl-egraph/all_vs_egraph_rl_benchmarks.csv \\
        results/grpo/nocod_retrain_stable/grpo_nocod_constrained_vs_egraph.csv

The dedup key is (benchmark, variant). If two input CSVs have a row for
the same pair, the LAST one on the command line wins — so put the CSV
you most trust (e.g. the one produced by your most recent run) last.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("inputs", nargs="+", type=Path,
                   help="Input CSV paths (same schema). Later inputs override earlier on duplicates.")
    p.add_argument("--out", required=True, type=Path, help="Output CSV path.")
    args = p.parse_args()

    merged: dict[tuple[str, str], dict[str, str]] = {}
    fieldnames: list[str] = []
    for path in args.inputs:
        if not path.exists():
            print(f"ERROR: {path} does not exist")
            return 1
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if not fieldnames:
                fieldnames = list(reader.fieldnames or [])
            else:
                # Widen schema if a later CSV introduces new columns
                for fn in reader.fieldnames or []:
                    if fn not in fieldnames:
                        fieldnames.append(fn)
            count_before = len(merged)
            count_overrides = 0
            for row in reader:
                key = (row.get("benchmark", "").strip(),
                       row.get("variant", "").strip())
                if key in merged:
                    count_overrides += 1
                merged[key] = row
            print(f"{path}: +{len(merged) - count_before + count_overrides} rows "
                  f"({count_overrides} overrode earlier entries)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(merged):
            writer.writerow(merged[key])
    print(f"Wrote {len(merged)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
