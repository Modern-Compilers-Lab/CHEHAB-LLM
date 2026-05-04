"""Merge c3 (4ax) + c3 (2ax) + c3hvfix into one folder.

Sources (read-only, do NOT modify):
  - results/v1_validation/c3/                (4ax archive, c3_bare_reflection)
  - results/v1_validation_2axis/c3/          (2ax archive, c3_bare_reflection)
  - results/v1_validation_2axis/c3hvfix/     (2ax archive, c3hvfix_static_ref)

Target:
  - results/mutation_crossover_reflection/<benchmark>/[seed_<x>/]<cell contents>

When a benchmark appears in more than one source, each source becomes a seed
subfolder (seed_a, seed_b, seed_c). Single-source benchmarks are placed
directly under <benchmark>/ for ergonomics.

Also writes:
  - mutation_crossover_reflection/_manifest.csv
  - mutation_crossover_reflection/_manifest.json
  - mutation_crossover_reflection/_README.md
"""
from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent / "results"
DEST = ROOT / "mutation_crossover_reflection"

SOURCES = [
    # (label, archive, regime, source_path)
    ("v1_validation/c3 (4ax)",          "4ax",  "c3",        ROOT / "v1_validation"        / "c3"),
    ("v1_validation_2axis/c3 (2ax)",    "2ax",  "c3",        ROOT / "v1_validation_2axis"  / "c3"),
    ("v1_validation_2axis/c3hvfix",     "2ax",  "c3hvfix",   ROOT / "v1_validation_2axis"  / "c3hvfix"),
]

FULL_BENCHMARKS_FILE = Path("D:/chehab/RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt")


def load_full_benchmark_set() -> set[str]:
    names = set()
    with FULL_BENCHMARKS_FILE.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # format is "expr:name"
            name = line.rsplit(":", 1)[-1]
            names.add(name)
    return names


def discover_cells() -> dict[str, list[dict]]:
    """benchmark -> list of {label, archive, regime, src_path}."""
    by_bench: dict[str, list[dict]] = {}
    for label, archive, regime, src_root in SOURCES:
        if not src_root.exists():
            continue
        for cell in sorted(src_root.iterdir()):
            if not cell.is_dir():
                continue
            by_bench.setdefault(cell.name, []).append({
                "label":   label,
                "archive": archive,
                "regime":  regime,
                "src":     cell,
            })
    return by_bench


def read_summary(cell: Path) -> dict:
    """Pull a flat summary dict from evolution_summary.json (if present)."""
    p = cell / "evolution_summary.json"
    if not p.exists():
        return {"summary_present": False}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:                       # pragma: no cover
        return {"summary_present": False, "summary_parse_error": str(exc)}
    bm = data.get("best_metrics") or {}
    return {
        "summary_present":      True,
        "best_iteration":       data.get("best_iteration"),
        "best_generation":      data.get("best_generation"),
        "total_programs":       data.get("total_programs"),
        "archive_size":         data.get("archive_size"),
        "num_islands":          data.get("num_islands"),
        "max_iterations":       data.get("max_iterations"),
        "raw_weighted_cost":    bm.get("raw_weighted_cost"),
        "raw_mul_depth":        bm.get("raw_mul_depth"),
        "raw_rotation_count":   bm.get("raw_rotation_count"),
        "raw_total_ops":        bm.get("raw_total_ops"),
        "vectorization_ratio":  bm.get("vectorization_ratio"),
        "rotation_share":       bm.get("rotation_share"),
        "execution_time_ms":    bm.get("execution_time_ms"),
        "reference_time_ms":    bm.get("reference_execution_time_ms"),
        "remaining_noise_budget": bm.get("remaining_noise_budget"),
        "correctness":          bm.get("correctness"),
        "saved_at":             data.get("saved_at"),
    }


def cell_status(cell: Path, summary: dict) -> str:
    if summary.get("summary_present"):
        return "done"
    # No summary => either failed mid-run or in-flight
    log = cell / "run.log"
    if log.exists():
        return "no_summary"
    return "missing"


def copy_cell(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    full_set = load_full_benchmark_set()
    by_bench = discover_cells()

    rows: list[dict] = []
    seed_letters = ["seed_a", "seed_b", "seed_c", "seed_d"]

    for bench in sorted(by_bench.keys()):
        cells = by_bench[bench]
        # Stable seed ordering: c3 4ax first, then c3 2ax, then c3hvfix
        priority = {
            "v1_validation/c3 (4ax)":       0,
            "v1_validation_2axis/c3 (2ax)": 1,
            "v1_validation_2axis/c3hvfix":  2,
        }
        cells.sort(key=lambda c: priority.get(c["label"], 99))

        multi = len(cells) > 1
        for i, cell in enumerate(cells):
            seed = seed_letters[i] if multi else "seed_a"
            rel = f"{bench}/{seed}" if multi else bench
            dst = DEST / rel
            print(f"[copy] {cell['src']}  ->  {dst}")
            copy_cell(cell["src"], dst)

            summary = read_summary(cell["src"])
            status = cell_status(cell["src"], summary)
            row = {
                "benchmark":   bench,
                "seed":        seed,
                "regime":      cell["regime"],
                "archive":     cell["archive"],
                "source":      cell["label"],
                "rel_path":    rel,
                "status":      status,
                **summary,
            }
            rows.append(row)

    # Missing-benchmark coverage
    covered = set(by_bench.keys())
    missing = sorted(full_set - covered)

    # CSV
    csv_path = DEST / "_manifest.csv"
    fieldnames = [
        "benchmark", "seed", "regime", "archive", "source", "rel_path",
        "status", "raw_weighted_cost", "best_iteration", "best_generation",
        "total_programs", "archive_size", "num_islands", "max_iterations",
        "raw_mul_depth", "raw_rotation_count", "raw_total_ops",
        "vectorization_ratio", "rotation_share",
        "execution_time_ms", "reference_time_ms",
        "remaining_noise_budget", "correctness", "saved_at",
        "summary_present",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # JSON (with the missing list)
    json_path = DEST / "_manifest.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": [
            {"label": l, "archive": a, "regime": r, "src": str(p)}
            for (l, a, r, p) in SOURCES
        ],
        "n_full_benchmark_set":        len(full_set),
        "n_unique_benchmarks_covered": len(covered),
        "n_cells_total":               len(rows),
        "missing_benchmarks":          missing,
        "duplicates": {
            b: [c["label"] for c in cs]
            for b, cs in by_bench.items() if len(cs) > 1
        },
        "cells": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # README
    readme = DEST / "_README.md"
    readme.write_text(
        "# mutation_crossover_reflection (merged c3 + c3hvfix)\n\n"
        "This folder merges three sources, all of which run the **c3 algorithmic\n"
        "baseline** (mutation + crossover + reflection — `c3_bare_reflection.yaml`\n"
        "or its `c3hvfix_static_ref.yaml` hot-fix sibling). They are treated as one\n"
        "run for analysis purposes.\n\n"
        "Sources merged:\n"
        + "\n".join(f"- `{l}` ({a}) [{r}]" for (l, a, r, _) in SOURCES) + "\n\n"
        "## Layout\n"
        "- `<benchmark>/` if the benchmark only appears in one source.\n"
        "- `<benchmark>/seed_a/`, `<benchmark>/seed_b/`, ... when the benchmark was\n"
        "  run under multiple sources. `seed_a` = oldest source first (4ax c3,\n"
        "  then 2ax c3, then c3hvfix).\n\n"
        "## Files\n"
        "- `_manifest.csv` — one row per (benchmark, seed); cost / iter / wall / archive / source.\n"
        "- `_manifest.json` — same data plus `missing_benchmarks`, `duplicates`, sources.\n",
        encoding="utf-8",
    )

    # Console summary
    print()
    print(f"Wrote {len(rows)} cell rows.")
    print(f"Unique benchmarks covered : {len(covered)} / {len(full_set)}")
    print(f"Duplicates (multi-seed)   : {sum(1 for cs in by_bench.values() if len(cs) > 1)}")
    if missing:
        print(f"Missing benchmarks        : {missing}")
    else:
        print("Missing benchmarks        : (none — full coverage)")
    print(f"\nCSV  : {csv_path}")
    print(f"JSON : {json_path}")


if __name__ == "__main__":
    main()
