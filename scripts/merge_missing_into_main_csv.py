#!/usr/bin/env python3
"""Selectively merge re-run rows from one or more "missing" CSVs into the
main all_vs_egraph_rl_benchmarks.csv.

Unlike scripts/merge_variant_csvs.py (which blindly last-wins on duplicate
(benchmark, variant) keys), this script only overwrites a main-CSV row when
the corresponding row in a missing CSV actually contains data — i.e. its
`error` column is empty AND its primary metric column (`add`) is not N/A.
This protects against re-runs that themselves failed (e.g. a fix-A egraph
re-run that timed out again) silently clobbering a working row.

Typical workflow:

    # After run_all_rl_egraph_missing*.sbatch jobs finish, merge each fix CSV
    # into the main one. Each call is idempotent and only updates rows that
    # have real new data.

    python scripts/merge_missing_into_main_csv.py \\
        --main results/comparaisons/fhe_evolve-claude_agentic-rl-egraph/all_vs_egraph_rl_benchmarks.csv \\
        --missing results/all_vs_egraph_rl_benchmarks_missing.csv \\
        --missing results/all_vs_egraph_rl_benchmarks_missing_fix_a.csv \\
        --missing results/all_vs_egraph_rl_benchmarks_missing_fix_b.csv \\
        --missing results/all_vs_egraph_rl_benchmarks_missing_fix_c.csv

The main CSV is rewritten in place. A .bak copy is created beside it before
overwrite. Use --dry-run to preview which rows would change without
touching the file.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Iterable


# Treat a row as "has real data" iff `error` is empty and the primary
# metric (`add`) is a non-N/A value. This matches how the runner records
# successful vs failed iterations: failed cases have `error` populated
# AND/OR every metric column set to "N/A".
PRIMARY_METRIC = "add"
ERROR_COL = "error"


def _clean(s: str | None) -> str:
    # Strip NULL bytes too: at least one historical missing CSV has a row
    # whose first field is prefixed with hundreds of \x00 bytes (looks like
    # a partial/crashed write). str.strip() leaves NULs intact, so the row
    # would be misclassified as a new (benchmark, variant) key.
    if s is None:
        return ""
    return s.replace("\x00", "").strip()


def _row_has_data(row: dict[str, str]) -> bool:
    # "Has data" means the primary metric column is a real value (not N/A,
    # not blank). The `error` column is metadata, not a validity check —
    # the runner records partial-success rows that have *both* real metrics
    # AND an error string when some iterations failed but others succeeded
    # (e.g. egraph compile_failed on iteration_1 but iterations 2/3 ran).
    # Such rows are still worth merging in.
    add = _clean(row.get(PRIMARY_METRIC))
    if not add or add.upper() == "N/A":
        return False
    return True


def _key(row: dict[str, str]) -> tuple[str, str]:
    return (_clean(row.get("benchmark")), _clean(row.get("variant")))


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def merge(
    main_path: Path,
    missing_paths: Iterable[Path],
    dry_run: bool,
    allow_overwrite_success: bool,
) -> int:
    main_fields, main_rows = _read(main_path)
    if not main_fields:
        print(f"ERROR: main CSV {main_path} has no header")
        return 1

    # Index main rows by (benchmark, variant) so we can patch in place.
    by_key: dict[tuple[str, str], int] = {_key(r): i for i, r in enumerate(main_rows)}

    # Track widening schema (in case a missing CSV introduces a new column).
    fields = list(main_fields)

    total_replaced = 0
    total_added = 0
    total_skipped_no_data = 0
    total_skipped_no_change = 0
    total_skipped_main_already_ok = 0

    for mpath in missing_paths:
        if not mpath.exists():
            print(f"WARN: skipping non-existent missing CSV: {mpath}")
            continue
        m_fields, m_rows = _read(mpath)
        for fn in m_fields:
            if fn not in fields:
                fields.append(fn)

        replaced = 0
        added = 0
        skipped_no_data = 0
        skipped_no_change = 0
        skipped_main_already_ok = 0

        for row in m_rows:
            key = _key(row)
            if not _row_has_data(row):
                skipped_no_data += 1
                continue
            if key in by_key:
                idx = by_key[key]
                if main_rows[idx] == row:
                    skipped_no_change += 1
                    continue
                if not allow_overwrite_success and _row_has_data(main_rows[idx]):
                    skipped_main_already_ok += 1
                    continue
                main_rows[idx] = row
                replaced += 1
            else:
                main_rows.append(row)
                by_key[key] = len(main_rows) - 1
                added += 1

        print(f"{mpath.name}: replaced={replaced} added={added} "
              f"skipped_no_data={skipped_no_data} "
              f"skipped_no_change={skipped_no_change} "
              f"skipped_main_already_ok={skipped_main_already_ok}")
        total_replaced += replaced
        total_added += added
        total_skipped_no_data += skipped_no_data
        total_skipped_no_change += skipped_no_change
        total_skipped_main_already_ok += skipped_main_already_ok

    print(f"\nTOTAL: replaced={total_replaced} added={total_added} "
          f"skipped_no_data={total_skipped_no_data} "
          f"skipped_no_change={total_skipped_no_change} "
          f"skipped_main_already_ok={total_skipped_main_already_ok}")
    if total_skipped_main_already_ok and not allow_overwrite_success:
        print("(Pass --allow-overwrite-success to also overwrite already-working "
              "main rows with newer re-measurements.)")

    if dry_run:
        print("\n[dry-run] main CSV NOT modified.")
        return 0

    if total_replaced == 0 and total_added == 0:
        print("\nNo changes — main CSV left untouched.")
        return 0

    backup = main_path.with_suffix(main_path.suffix + ".bak")
    shutil.copy2(main_path, backup)
    print(f"\nBackup written to: {backup}")

    with main_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in main_rows:
            writer.writerow(row)
    print(f"Updated: {main_path} ({len(main_rows)} rows)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--main", required=True, type=Path,
                   help="Main CSV to update in place.")
    p.add_argument("--missing", required=True, type=Path, action="append",
                   help="Missing/fix CSV to merge in. Repeat for multiple.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would change without writing the main CSV.")
    p.add_argument("--allow-overwrite-success", action="store_true",
                   help="Also overwrite main-CSV rows that already have valid data "
                        "(default: only patch rows that are currently failures in main).")
    args = p.parse_args()
    return merge(args.main, args.missing, args.dry_run,
                 args.allow_overwrite_success)


if __name__ == "__main__":
    raise SystemExit(main())
