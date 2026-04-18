#!/usr/bin/env python3
"""Augment a run_all-style variant CSV with compile metrics pulled from
each expression-variant's source JSON.

``run_all_vs_egraph_rl_benchmarks.py`` only records compile metrics
(``Depth``, ``Multplicative Depth``) for the built-in compile variants
(egraph, rl) because it recomputes those through CHEHAB's analyzer.
Expression-based variants (agentic_*, fhe_evolve_*) leave those cells
``N/A`` — even though the agentic and fhe-evolve source JSONs already
stored those metrics during their own optimization runs.

This script reads the source JSONs, extracts per-benchmark compile
metrics, and writes them into the CSV cells that were previously N/A.
Existing non-N/A values are preserved (never overwritten).

Supported variants + schema:

  agentic_real_execution / agentic_without_execution:
      row['metrics']['symbolic']['after']['multiplicative_depth']
      row['metrics']['symbolic']['after']['expression_depth']
      row['metrics']['symbolic']['after']['total_operations']
      row['metrics']['execution']['after']['execution_time_ms']
      row['metrics']['execution']['after']['remaining_noise_budget']

  fhe_evolve_raw / fhe_evolve_raw_long_timeout:
      row['fhe_evolve_metrics']['raw_mul_depth']
      row['fhe_evolve_metrics']['raw_expression_depth']
      row['fhe_evolve_metrics']['raw_total_ops']
      row['fhe_evolve_metrics']['operation_counts']  (add/multiply/rotate)

Usage:
    python scripts/augment_csv_from_variant_jsons.py \\
        --csv    results/grpo/nocod_retrain_stable/grpo_all_vs_egraph.csv \\
        --out    results/grpo/nocod_retrain_stable/grpo_all_vs_egraph_augmented.csv \\
        --repo   .
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


EXPRESSION_VARIANT_JSON: dict[str, str] = {
    "agentic_real_execution":
        "results/fhe-agentic-claude/fhe-agentic-claude-real-execution/agentic_fhe_optimizer_tools_only_results.json",
    "agentic_without_execution":
        "results/fhe-agentic-claude/fhe-agentic-claude-without-execution/agentic_fhe_optimizer_results.json",
    "fhe_evolve_raw":
        "results/fhe-evolve/fhe_evolve_optimizer_results.json",
    "fhe_evolve_raw_long_timeout":
        "results/fhe-evolve/fhe_evolve_optimizer_results_long_timeout.json",
}


def is_na(value: str | None) -> bool:
    if value is None:
        return True
    s = str(value).strip()
    return not s or s.upper() == "N/A"


def _agentic_metrics(row: dict) -> dict[str, object]:
    """Extract per-benchmark metrics from an agentic JSON row."""
    out: dict[str, object] = {}
    metrics = row.get("metrics") or {}
    symbolic = (metrics.get("symbolic") or {})
    after_sym = symbolic.get("after") or {}
    if "multiplicative_depth" in after_sym:
        out["Multplicative Depth"] = after_sym["multiplicative_depth"]
    if "expression_depth" in after_sym:
        out["Depth"] = after_sym["expression_depth"]
    # Operation counts — agentic doesn't break out add/mul, so skip those.
    exec_metrics = (metrics.get("execution") or {}).get("after") or {}
    return out


def _fhe_evolve_metrics(row: dict) -> dict[str, object]:
    """Extract per-benchmark metrics from an fhe_evolve JSON row."""
    out: dict[str, object] = {}
    m = row.get("fhe_evolve_metrics") or {}
    if "raw_mul_depth" in m:
        out["Multplicative Depth"] = int(m["raw_mul_depth"])
    if "raw_expression_depth" in m:
        out["Depth"] = int(m["raw_expression_depth"])
    # fhe_evolve's operation_counts uses Vec* opcodes — not directly
    # comparable to the SEAL-level counters (add/sub/multiply/rotate)
    # the run_all pipeline records, so we don't inject those to avoid
    # misleading side-by-side comparisons.
    return out


VARIANT_EXTRACTORS = {
    "agentic_real_execution":     _agentic_metrics,
    "agentic_without_execution":  _agentic_metrics,
    "fhe_evolve_raw":             _fhe_evolve_metrics,
    "fhe_evolve_raw_long_timeout": _fhe_evolve_metrics,
}


def load_variant_metrics(repo: Path) -> dict[str, dict[str, dict[str, object]]]:
    """Return {variant: {benchmark_name: extracted_metrics_dict}}."""
    per_variant: dict[str, dict[str, dict[str, object]]] = {}
    for variant, rel_path in EXPRESSION_VARIANT_JSON.items():
        path = repo / rel_path
        if not path.exists():
            print(f"  [skip] {variant}: {path} does not exist")
            per_variant[variant] = {}
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  [skip] {variant}: cannot parse {path} ({e})")
            per_variant[variant] = {}
            continue
        if not isinstance(payload, list):
            print(f"  [skip] {variant}: {path} is not a list")
            per_variant[variant] = {}
            continue

        extractor = VARIANT_EXTRACTORS[variant]
        latest: dict[str, tuple[str, dict[str, object]]] = {}  # name -> (run_utc, metrics)
        for row in payload:
            if not isinstance(row, dict):
                continue
            name = row.get("benchmark_name")
            if not isinstance(name, str) or not name.strip():
                continue
            name = name.strip()
            run_utc = str(row.get("run_utc") or "").strip()
            extracted = extractor(row)
            if not extracted:
                continue
            prev = latest.get(name)
            if prev is None or (run_utc and run_utc > prev[0]):
                latest[name] = (run_utc, extracted)
        per_variant[variant] = {name: metrics for name, (_, metrics) in latest.items()}
        print(f"  [load] {variant}: {len(per_variant[variant])} benchmarks with extractable metrics")
    return per_variant


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--csv", required=True, type=Path, help="Input CSV (merged).")
    p.add_argument("--out", required=True, type=Path, help="Output CSV (augmented).")
    p.add_argument("--repo", default=Path(".").resolve(), type=Path,
                   help="Repo root containing results/... (default: cwd).")
    args = p.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}")

    print(f"Loading variant JSONs from repo root: {args.repo}")
    per_variant = load_variant_metrics(args.repo)

    print(f"Reading CSV: {args.csv}")
    with args.csv.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    patched = 0
    preserved = 0
    per_variant_counts: dict[str, int] = {v: 0 for v in per_variant}
    for row in rows:
        variant = (row.get("variant") or "").strip()
        benchmark = (row.get("benchmark") or "").strip()
        metrics = per_variant.get(variant, {}).get(benchmark)
        if not metrics:
            continue
        for col, val in metrics.items():
            if col not in fieldnames:
                fieldnames.append(col)
            if is_na(row.get(col)):
                row[col] = str(val)
                patched += 1
                per_variant_counts[variant] = per_variant_counts.get(variant, 0) + 1
            else:
                preserved += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print()
    print(f"Wrote {len(rows)} rows to {args.out}")
    print(f"  cells patched:    {patched}")
    print(f"  cells preserved:  {preserved} (non-N/A values never overwritten)")
    for v, n in sorted(per_variant_counts.items()):
        print(f"    {v:30s} +{n} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
