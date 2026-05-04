"""Split all_methods.csv into per-method slices.

Output: <date>/per_method/<variant>.csv — one CSV per variant slug.

Run:
  python3 -m src.slice
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from collections import defaultdict
from pathlib import Path

from .schema import COLUMNS

ROOT = Path(__file__).resolve().parent.parent


def build(out_dir: Path) -> None:
    src = out_dir / "all_methods.csv"
    if not src.exists():
        raise SystemExit(f"missing {src} — run merge first")
    rows = list(csv.DictReader(open(src)))
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(r)

    pm = out_dir / "per_method"
    pm.mkdir(exist_ok=True)
    for variant, vrows in by_variant.items():
        out = pm / f"{variant}.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for r in vrows:
                w.writerow({c: r.get(c, "") for c in COLUMNS})
    print(f"wrote {len(by_variant)} per-method CSVs into {pm}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=dt.date.today().isoformat())
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / args.date)
    build(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
