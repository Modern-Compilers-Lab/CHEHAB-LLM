#!/usr/bin/env python3
"""Generate a CHEHAB-RL-style semi-log execution-time comparison plot."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

# Avoid cache-dir permission warnings in sandboxed environments.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


DEFAULT_COMPARISON_CSV = Path("results/codex_vs_egraph_comparison.csv")
DEFAULT_OUTPUT_PNG = Path("results/codex_vs_egraph_execution_semilog.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot per-benchmark median execution time (semi-log scale) for "
            "Codex-optimized code vs egraph-optimized code."
        )
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=DEFAULT_COMPARISON_CSV,
        help=f"Input comparison CSV (default: {DEFAULT_COMPARISON_CSV})",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=DEFAULT_OUTPUT_PNG,
        help=f"Output PNG path (default: {DEFAULT_OUTPUT_PNG})",
    )
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=None,
        help="Optional output PDF path.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output image DPI (default: 300).",
    )
    return parser.parse_args()


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _geometric_mean(values: list[float]) -> float | None:
    if not values:
        return None
    if any(v <= 0 for v in values):
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _human_benchmark_name(raw: str) -> str:
    return raw.replace("_", " ")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV has no rows: {path}")
    return rows


def build_plot(rows: list[dict[str, str]], output_png: Path, output_pdf: Path | None, dpi: int) -> None:
    benchmark_names: list[str] = []
    codex_values: list[float] = []
    egraph_values: list[float] = []
    codex_missing: list[bool] = []
    egraph_missing: list[bool] = []
    measured_values: list[float] = []
    valid_speedups: list[float] = []

    for row in rows:
        benchmark_name = row.get("benchmark_name", "").strip()
        if not benchmark_name:
            continue

        codex_time = _parse_float(row.get("optimized_median_execution_time_ms"))
        egraph_time = _parse_float(row.get("egraph_median_execution_time_ms"))
        speedup = _parse_float(row.get("optimized_vs_egraph_speedup"))

        if speedup is not None and speedup > 0:
            valid_speedups.append(speedup)
        if codex_time is not None and codex_time > 0:
            measured_values.append(codex_time)
        if egraph_time is not None and egraph_time > 0:
            measured_values.append(egraph_time)

        benchmark_names.append(benchmark_name)
        codex_values.append(codex_time if codex_time is not None and codex_time > 0 else math.nan)
        egraph_values.append(egraph_time if egraph_time is not None and egraph_time > 0 else math.nan)
        codex_missing.append(not (codex_time is not None and codex_time > 0))
        egraph_missing.append(not (egraph_time is not None and egraph_time > 0))

    if not benchmark_names:
        raise ValueError("No benchmark rows with names were found.")
    if not measured_values:
        raise ValueError("No positive execution-time values found to plot.")

    na_height = max(measured_values) * 1.35
    codex_plot_values = [na_height if missing else value for value, missing in zip(codex_values, codex_missing)]
    egraph_plot_values = [na_height if missing else value for value, missing in zip(egraph_values, egraph_missing)]

    x = list(range(len(benchmark_names)))
    width = 0.38
    egraph_positions = [i - width / 2 for i in x]
    codex_positions = [i + width / 2 for i in x]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig_width = max(14.0, 0.45 * len(benchmark_names))
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))

    egraph_bars = ax.bar(
        egraph_positions,
        egraph_plot_values,
        width,
        color="#1f5be5",
        label="egraph",
        zorder=3,
    )
    codex_bars = ax.bar(
        codex_positions,
        codex_plot_values,
        width,
        color="#f2a023",
        label="Codex optimized",
        zorder=3,
    )

    for bar, missing in zip(egraph_bars, egraph_missing):
        if missing:
            bar.set_hatch("///")
            bar.set_facecolor("#e8e8e8")
            bar.set_edgecolor("#6b6b6b")
            bar.set_linewidth(1.0)

    for bar, missing in zip(codex_bars, codex_missing):
        if missing:
            bar.set_hatch("///")
            bar.set_facecolor("#e8e8e8")
            bar.set_edgecolor("#6b6b6b")
            bar.set_linewidth(1.0)

    geomean_speedup = _geometric_mean(valid_speedups)
    if geomean_speedup is None:
        title = "Semi-log execution-time comparison per benchmark"
    else:
        title = (
            "Semi-log execution-time comparison per benchmark "
            f"(geomean egraph/Codex: {geomean_speedup:.2f}x)"
        )
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_ylabel("Execution Time (ms)")
    ax.set_yscale("log")
    ax.set_ylim(min(measured_values) * 0.85, na_height * 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [_human_benchmark_name(name) for name in benchmark_names],
        rotation=50,
        ha="right",
        fontsize=8,
    )
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.7, alpha=0.6, zorder=0)
    ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.4, alpha=0.4, zorder=0)

    legend_handles = [
        Patch(facecolor="#1f5be5", edgecolor="#1f5be5", label="egraph"),
        Patch(facecolor="#f2a023", edgecolor="#f2a023", label="Codex optimized"),
        Patch(
            facecolor="#e8e8e8",
            edgecolor="#6b6b6b",
            hatch="///",
            label="N/A (missing/failed runs)",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper left", ncol=3, frameon=False, fontsize=9)

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi, bbox_inches="tight")
    if output_pdf is not None:
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    rows = load_rows(args.comparison_csv.resolve())
    build_plot(rows, args.output_png.resolve(), args.output_pdf.resolve() if args.output_pdf else None, args.dpi)
    print(f"Wrote: {args.output_png.resolve()}")
    if args.output_pdf:
        print(f"Wrote: {args.output_pdf.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
