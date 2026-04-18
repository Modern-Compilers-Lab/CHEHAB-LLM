#!/usr/bin/env python3
"""Plot all-vs-egraph-rl variants plus OpenCode Kimi 2 Thinking and Codex.

Extends `plot_all_vs_egraph_rl_with_opencode_kimi2.py` by also folding in the
`agentic_real_execution` rows from the Codex benchmark CSV, relabeled as a
distinct, eighth series.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


OPENCODE_VARIANT_KEY = "opencode_kimi2_real_execution"
CODEX_VARIANT_KEY = "codex_real_execution"

CANONICAL_VARIANT_ORDER = (
    "egraph",
    "rl",
    "agentic_real_execution",
    "agentic_without_execution",
    OPENCODE_VARIANT_KEY,
    CODEX_VARIANT_KEY,
    "fhe_evolve_raw",
    "fhe_evolve_raw_long_timeout",
)

CANONICAL_BENCHMARK_ORDER = [
    "max_3", "max_4", "max_5",
    "sort_3", "sort_4",
    "box_blur_3", "box_blur_4", "box_blur_5", "box_blur_8", "box_blur_16", "box_blur_32",
    "lin_reg_3", "lin_reg_4", "lin_reg_5", "lin_reg_8", "lin_reg_16", "lin_reg_32",
    "hamming_dist_3", "hamming_dist_4", "hamming_dist_5", "hamming_dist_8", "hamming_dist_16", "hamming_dist_32",
    "poly_reg_3", "poly_reg_4", "poly_reg_5", "poly_reg_8", "poly_reg_16", "poly_reg_32",
    "l2_distance_3", "l2_distance_4", "l2_distance_5", "l2_distance_8", "l2_distance_16", "l2_distance_32",
    "dot_product_3", "dot_product_4", "dot_product_5", "dot_product_8", "dot_product_16", "dot_product_32",
    "gx_kernel_3", "gx_kernel_4", "gx_kernel_5", "gx_kernel_8", "gx_kernel_16", "gx_kernel_32",
    "gy_kernel_3", "gy_kernel_4", "gy_kernel_5", "gy_kernel_8", "gy_kernel_16", "gy_kernel_32",
    "roberts_cross_3", "roberts_cross_4", "roberts_cross_5", "roberts_cross_8", "roberts_cross_16", "roberts_cross_32",
    "matrix_mul_3", "matrix_mul_4", "matrix_mul_5", "matrix_mul_8", "matrix_mul_16", "matrix_mul_32",
    "tree_50-50-5_poly", "tree_50-50-10_poly",
    "tree_100-50-5_poly", "tree_100-50-10_poly",
    "tree_100-100-5_poly", "tree_100-100-10_poly",
]

VARIANT_LABELS = {
    "egraph": "EGraph",
    "rl": "CHEHAB RL",
    "agentic_real_execution": "Agentic (real exec)",
    "agentic_without_execution": "Agentic (no exec)",
    "fhe_evolve_raw": "FHE-Evolve (raw)",
    "fhe_evolve_raw_long_timeout": "FHE-Evolve (long timeout)",
    OPENCODE_VARIANT_KEY: "OpenCode Kimi 2 Thinking (real exec)",
    CODEX_VARIANT_KEY: "Codex (real exec)",
}

VARIANT_COLORS = {
    "egraph": "#1f3bff",
    "rl": "#f6a000",
    "agentic_real_execution": "#2ca02c",
    "agentic_without_execution": "#8c564b",
    "fhe_evolve_raw": "#d62728",
    "fhe_evolve_raw_long_timeout": "#9467bd",
    OPENCODE_VARIANT_KEY: "#17becf",
    CODEX_VARIANT_KEY: "#e377c2",
}

BENCHMARK_LABEL_PREFIX = {
    "max": "Max",
    "sort": "Sort",
    "box_blur": "Box Blur",
    "lin_reg": "Linear Reg.",
    "hamming_dist": "Hamm. Dist.",
    "poly_reg": "Poly. Reg.",
    "l2_distance": "L2 Distance",
    "dot_product": "Dot Product",
    "gx_kernel": "Gx",
    "gy_kernel": "Gy",
    "roberts_cross": "Rob. Cross",
    "matrix_mul": "Mat. Mul.",
    "polynomials_coyote": "Coyote Poly",
}

MATRIX_STYLE_BENCHES = {"box_blur", "gx_kernel", "gy_kernel", "roberts_cross", "matrix_mul"}


METRIC_SPECS: dict[str, dict[str, Any]] = {
    "execution_time": {
        "column": "execution_time (s)",
        "ylabel": "Execution Time (s)",
        "log": True,
    },
    "compile_time": {
        "column": "compile_time (s)",
        "ylabel": "Compile Time (s)",
        "log": True,
    },
    "noise_budget": {
        "column": "Remaining_noise_budget",
        "ylabel": "Remaining Noise Budget",
        "log": False,
    },
    "multiplicative_depth": {
        "column": "Multplicative Depth",
        "ylabel": "Multiplicative Depth",
        "log": False,
    },
    "depth": {
        "column": "Depth",
        "ylabel": "Depth",
        "log": False,
    },
    "multiply": {
        "column": "multiply",
        "ylabel": "# multiply ops",
        "log": False,
    },
    "rotate_rows": {
        "column": "rotate_rows",
        "ylabel": "# rotate_rows ops",
        "log": False,
    },
}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    target_dir = (
        repo_root
        / "results"
        / "comparaisons"
        / "fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph"
    )
    parser = argparse.ArgumentParser(
        description="Plot all-vs-egraph-rl variants plus OpenCode Kimi 2 Thinking and Codex real exec.",
    )
    parser.add_argument(
        "--all-csv",
        type=Path,
        default=repo_root / "results" / "comparaisons" / "fhe_evolve-claude_agentic-rl-egraph"
        / "all_vs_egraph_rl_benchmarks.csv",
        help="Path to the all-vs-egraph-rl CSV (all six base variants).",
    )
    parser.add_argument(
        "--opencode-csv",
        type=Path,
        default=repo_root / "results" / "comparaisons"
        / "fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-rl-egraph"
        / "opencode_seed_b_vs_egraph_rl_benchmarks.csv",
        help="Path to the OpenCode (Kimi 2 Thinking) CSV. Only the "
        "`agentic_real_execution` rows are used.",
    )
    parser.add_argument(
        "--codex-csv",
        type=Path,
        default=repo_root / "results" / "codex_v3_vs_egraph_rl_benchmarks.csv",
        help="Path to the Codex CSV. Only the `agentic_real_execution` rows are used.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=target_dir / "all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv",
        help="Output merged CSV path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=target_dir / "all_vs_egraph_rl_noise.png",
        help="Output figure path (png/pdf/svg).",
    )
    parser.add_argument(
        "--metric",
        choices=sorted(METRIC_SPECS.keys()),
        default="noise_budget",
        help="Which column to plot.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Restrict to these variants (default: all present, in canonical order).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="Figure DPI.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure window in addition to saving.",
    )
    return parser.parse_args()


def parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def as_bool(value: Any) -> bool:
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def benchmark_label(name: str) -> str:
    if name.startswith("tree_") and name.endswith("_poly"):
        core = name[len("tree_"): -len("_poly")]
        return f"Tree {core}"
    parts = name.rsplit("_", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        return name
    base, slot = parts[0], parts[1]
    prefix = BENCHMARK_LABEL_PREFIX.get(base, base.replace("_", " ").title())
    if base in MATRIX_STYLE_BENCHES:
        return f"{prefix} {slot} x {slot}"
    return f"{prefix} {slot}"


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_relabeled_rows(csv_path: Path, new_variant_key: str) -> list[dict[str, str]]:
    """Pick only `agentic_real_execution` rows and relabel the variant."""
    rows: list[dict[str, str]] = []
    for row in load_rows(csv_path):
        if row.get("variant", "").strip() != "agentic_real_execution":
            continue
        new_row = dict(row)
        new_row["variant"] = new_variant_key
        rows.append(new_row)
    return rows


def ordered_variants(rows: list[dict[str, str]], requested: list[str] | None) -> list[str]:
    present = {row["variant"].strip() for row in rows if row.get("variant")}
    if requested:
        missing = [v for v in requested if v not in present]
        if missing:
            print(f"Warning: requested variants not in CSV: {missing}")
        return [v for v in requested if v in present]
    ordered = [v for v in CANONICAL_VARIANT_ORDER if v in present]
    ordered += sorted(present - set(ordered))
    return ordered


def ordered_benchmarks(rows: list[dict[str, str]]) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for row in rows:
        b = row.get("benchmark", "").strip()
        if b and b not in seen_set:
            seen.append(b)
            seen_set.add(b)

    ordered = [b for b in CANONICAL_BENCHMARK_ORDER if b in seen_set]
    ordered += [b for b in seen if b not in set(ordered)]
    return ordered


def key_for_row(row: dict[str, str]) -> tuple[str, str]:
    return row["benchmark"].strip(), row["variant"].strip()


def collect_metric_values(
    rows_by_key: dict[tuple[str, str], dict[str, str]],
    benchmarks: list[str],
    variants: list[str],
    column: str,
) -> tuple[dict[str, list[float | None]], dict[str, list[bool]]]:
    values: dict[str, list[float | None]] = {variant: [] for variant in variants}
    missing: dict[str, list[bool]] = {variant: [] for variant in variants}

    for benchmark in benchmarks:
        for variant in variants:
            row = rows_by_key.get((benchmark, variant))
            if row is None:
                values[variant].append(None)
                missing[variant].append(True)
                continue
            value = parse_optional_float(row.get(column))
            timed_out = as_bool(row.get("timed_out", "0"))
            if value is None:
                values[variant].append(None)
                missing[variant].append(True)
            else:
                values[variant].append(value)
                missing[variant].append(timed_out)
    return values, missing


def build_handles(
    variants: list[str],
    include_hatch: bool,
    hatch_label: str,
) -> list[Patch]:
    handles = [
        Patch(
            facecolor=VARIANT_COLORS.get(variant, "#444444"),
            label=VARIANT_LABELS.get(variant, variant),
        )
        for variant in variants
    ]
    if include_hatch:
        handles.append(Patch(facecolor="white", edgecolor="0.55", hatch="//", label=hatch_label))
    return handles


def draw_grouped_bars(
    ax: Any,
    benchmarks: list[str],
    labels: list[str],
    variants: list[str],
    values: dict[str, list[float | None]],
    missing: dict[str, list[bool]],
    ylabel: str,
    use_log_scale: bool,
    hatch_label: str,
) -> None:
    x = np.arange(len(benchmarks))
    width = 0.85 / max(len(variants), 1)

    positive_values = [
        value
        for variant in variants
        for value in values[variant]
        if value is not None and value > 0
    ]

    if use_log_scale:
        if positive_values:
            lower = 10 ** (math.floor(math.log10(min(positive_values))) - 1)
            upper = 10 ** math.ceil(math.log10(max(positive_values)))
        else:
            lower, upper = 1e-3, 1e1
        placeholder = upper
        ax.set_yscale("log")
        ax.set_ylim(lower, upper)
    else:
        upper = max(positive_values) * 1.15 if positive_values else 1.0
        placeholder = upper
        ax.set_ylim(0.0, upper)

    has_hatched = False
    for i, variant in enumerate(variants):
        offset = (i - (len(variants) - 1) / 2.0) * width
        heights: list[float] = []
        mask: list[bool] = []
        for value, is_missing in zip(values[variant], missing[variant]):
            if value is None or (use_log_scale and value <= 0):
                heights.append(placeholder)
                mask.append(True)
            else:
                heights.append(value)
                mask.append(is_missing)

        bars = ax.bar(
            x + offset,
            heights,
            width,
            color=VARIANT_COLORS.get(variant, "#444444"),
            linewidth=0.7,
        )
        for bar, masked in zip(bars, mask):
            if masked:
                bar.set_facecolor("none")
                bar.set_edgecolor("0.55")
                bar.set_hatch("//")
                bar.set_linewidth(0.8)
                has_hatched = True

    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlim(-0.7, len(benchmarks) - 0.3)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7)

    handles = build_handles(variants=variants, include_hatch=has_hatched, hatch_label=hatch_label)
    ax.legend(handles=handles, loc="upper center", ncol=min(len(handles), 4), fontsize=8, frameon=True)


def write_merged_csv(rows: list[dict[str, str]], output_csv: Path) -> None:
    if not rows:
        raise SystemExit("No rows to write.")
    fieldnames = list(rows[0].keys())
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"Wrote merged CSV to {output_csv} ({len(rows)} rows)")


def main() -> None:
    args = parse_args()
    base_rows = load_rows(args.all_csv)
    if not base_rows:
        raise SystemExit(f"No rows found in {args.all_csv}")

    opencode_rows = load_relabeled_rows(args.opencode_csv, OPENCODE_VARIANT_KEY)
    if not opencode_rows:
        print(f"Warning: no `agentic_real_execution` rows in {args.opencode_csv}")

    codex_rows = load_relabeled_rows(args.codex_csv, CODEX_VARIANT_KEY)
    if not codex_rows:
        print(f"Warning: no `agentic_real_execution` rows in {args.codex_csv}")

    rows = base_rows + opencode_rows + codex_rows

    write_merged_csv(rows, args.output_csv)

    spec = METRIC_SPECS[args.metric]
    variants = ordered_variants(rows, args.variants)
    if not variants:
        raise SystemExit("No variants to plot.")

    rows_by_key = {key_for_row(row): row for row in rows}
    benchmarks = ordered_benchmarks(rows)
    if not benchmarks:
        raise SystemExit("No benchmarks found in CSV.")

    labels = [benchmark_label(name) for name in benchmarks]

    values, missing = collect_metric_values(
        rows_by_key=rows_by_key,
        benchmarks=benchmarks,
        variants=variants,
        column=spec["column"],
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    width = max(16, min(0.42 * len(benchmarks) + 6, 40))
    fig, ax = plt.subplots(1, 1, figsize=(width, 3.6))
    draw_grouped_bars(
        ax=ax,
        benchmarks=benchmarks,
        labels=labels,
        variants=variants,
        values=values,
        missing=missing,
        ylabel=spec["ylabel"],
        use_log_scale=spec["log"],
        hatch_label="N/A (failed or missing run)",
    )
    fig.tight_layout(pad=0.8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved figure to {args.output}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
