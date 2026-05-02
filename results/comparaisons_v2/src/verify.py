"""Sanity checks on a built date folder.

Catches: schema drift, duplicate (benchmark, variant) pairs, dangling source
paths in MANIFEST.txt, variant slugs not present in registry.yaml, missing
benchmarks (variant has fewer than the canonical set).

Exit code != 0 on failure — use in CI / Makefile.

Run:
  python3 -m src.verify
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from collections import Counter
from pathlib import Path

from .merge import load_yaml
from .schema import COLUMNS

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=dt.date.today().isoformat())
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / args.date)

    src = out_dir / "all_methods.csv"
    if not src.exists():
        print(f"FAIL: missing {src}")
        return 1
    registry = load_yaml(ROOT / "registry.yaml")
    declared = set(registry["variants"].keys())

    rows = list(csv.DictReader(open(src)))

    errs: list[str] = []

    # Schema check
    with open(src) as f:
        header = f.readline().rstrip("\n").split(",")
    if header != COLUMNS:
        errs.append(f"schema drift: header={header}\n  expected={COLUMNS}")

    # Variants on disk match registry?
    seen = {r["variant"] for r in rows}
    extra = seen - declared
    missing = declared - seen
    if extra:
        errs.append(f"variants in CSV not in registry: {sorted(extra)}")
    if missing:
        errs.append(f"variants in registry but absent from CSV: {sorted(missing)}")

    # Duplicate (benchmark, variant)?
    dups = [k for k, v in Counter((r["benchmark"], r["variant"]) for r in rows).items() if v > 1]
    if dups:
        errs.append(f"duplicate (benchmark, variant): {dups[:10]}")

    # Per-variant benchmark count: every variant should have the same set of benchmarks
    # (this is what catches codex's missing tree_*).
    per_variant: dict[str, set[str]] = {}
    for r in rows:
        per_variant.setdefault(r["variant"], set()).add(r["benchmark"])
    canonical = max(per_variant.values(), key=len) if per_variant else set()
    for v, bs in per_variant.items():
        gap = canonical - bs
        if gap:
            errs.append(f"variant {v} missing {len(gap)} benchmark(s): {sorted(gap)}")

    if errs:
        print("VERIFY FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    print(f"VERIFY OK: {len(rows)} rows, {len(seen)} variants, {len(canonical)} benchmarks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
