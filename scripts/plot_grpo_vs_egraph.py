#!/usr/bin/env python3
"""Plot GRPO-vs-egraph comparison bars from the execute-outputs CSV.

Mirrors plot_all_vs_egraph_rl_benchmarks.py's style / palette / canonical
benchmark ordering but is dedicated to the GRPO variants so users don't
have to pass --variants explicitly and get the same color every time.

Input CSV: produced by slurm_jobs/jobs/run_grpo_execute_outputs.sbatch
(one row per (benchmark, variant)).

Usage examples:

    # Default: execution_time, nocod + egraph, writes PNG next to CSV
    python scripts/plot_grpo_vs_egraph.py \\
        --csv results/grpo_nocod_constrained_vs_egraph.csv

    # Noise budget (log=False) — mirrors all_vs_egraph_rl_noise.png
    python scripts/plot_grpo_vs_egraph.py \\
        --csv results/grpo_nocod_constrained_vs_egraph.csv \\
        --metric noise_budget \\
        --output results/grpo_nocod_constrained_vs_egraph_noise.png

    # Batch-produce ALL metrics for a given CSV in one invocation
    python scripts/plot_grpo_vs_egraph.py \\
        --csv results/grpo_nocod_constrained_vs_egraph.csv \\
        --all-metrics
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


# ---------------------------------------------------------------------------
# Canonical orderings — kept in sync with plot_all_vs_egraph_rl_benchmarks.py
# ---------------------------------------------------------------------------

CANONICAL_VARIANT_ORDER = (
    "egraph",
    "rl",
    "agentic_real_execution",
    "agentic_without_execution",
    "fhe_evolve_raw",
    "fhe_evolve_raw_long_timeout",
    "grpo_nocod_constrained",
    "grpo_cod_constrained",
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
    "egraph":                     "EGraph",
    "rl":                         "CHEHAB RL",
    "agentic_real_execution":     "Agentic (real exec)",
    "agentic_without_execution":  "Agentic (no exec)",
    "fhe_evolve_raw":             "FHE-Evolve (raw)",
    "fhe_evolve_raw_long_timeout": "FHE-Evolve (long TO)",
    "grpo_nocod_constrained":     "GRPO (no-CoD)",
    "grpo_cod_constrained":       "GRPO (CoD)",
}

VARIANT_COLORS = {
    "egraph":                     "#1f3bff",
    "rl":                         "#f6a000",
    "agentic_real_execution":     "#8c564b",
    "agentic_without_execution":  "#bcbd22",
    "fhe_evolve_raw":             "#e377c2",
    "fhe_evolve_raw_long_timeout": "#7f7f7f",
    "grpo_nocod_constrained":     "#2ca02c",
    "grpo_cod_constrained":       "#d62728",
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
        "suffix": "execution_time",
    },
    "compile_time": {
        "column": "compile_time (s)",
        "ylabel": "Compile Time (s)",
        "log": True,
        "suffix": "compile_time",
    },
    "noise_budget": {
        "column": "Remaining_noise_budget",
        "ylabel": "Remaining Noise Budget",
        "log": False,
        "suffix": "noise",
    },
    "multiplicative_depth": {
        "column": "Multplicative Depth",
        "ylabel": "Multiplicative Depth",
        "log": False,
        "suffix": "mult_depth",
    },
    "depth": {
        "column": "Depth",
        "ylabel": "Depth",
        "log": False,
        "suffix": "depth",
    },
    "multiply": {
        "column": "multiply",
        "ylabel": "# multiply ops",
        "log": False,
        "suffix": "multiply_ops",
    },
    "rotate_rows": {
        "column": "rotate_rows",
        "ylabel": "# rotate_rows ops",
        "log": False,
        "suffix": "rotate_ops",
    },
    "ops_total": {
        "column": None,  # computed = add + sub + multiply_plain + rotate + negate + multiply
        "ylabel": "# SEAL ops (total)",
        "log": False,
        "suffix": "ops_total",
    },
}

OPS_COLUMNS = ("add", "sub", "multiply_plain", "rotate_rows", "negate", "multiply")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, required=True,
                        help="Path to GRPO-vs-egraph execute-outputs CSV.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output image path. Defaults to <csv-stem>_<metric>.png next to the CSV.")
    parser.add_argument("--metric", choices=sorted(METRIC_SPECS.keys()),
                        default="execution_time",
                        help="Which metric to plot (default: execution_time).")
    parser.add_argument("--all-metrics", action="store_true",
                        help="Ignore --metric/--output and write one PNG per metric.")
    parser.add_argument("--variants", nargs="+", default=None,
                        help="Override variants (default: all present in canonical order).")
    parser.add_argument("--dpi", type=int, default=220, help="Figure DPI.")
    parser.add_argument("--title", default=None,
                        help="Optional plot title. Defaults to a generated one.")
    parser.add_argument("--show", action="store_true", help="Also display interactively.")
    return parser.parse_args()


def parse_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        v = float(text)
    except ValueError:
        return None
    if math.isnan(v):
        return None
    return v


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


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
        return f"{prefix} {slot}x{slot}"
    return f"{prefix} {slot}"


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def row_ops_total(row: dict[str, str]) -> float | None:
    total = 0.0
    saw_any = False
    for col in OPS_COLUMNS:
        v = parse_optional_float(row.get(col))
        if v is None:
            continue
        total += v
        saw_any = True
    return total if saw_any else None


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


def collect_metric(
    rows_by_key: dict[tuple[str, str], dict[str, str]],
    benchmarks: list[str],
    variants: list[str],
    metric: str,
) -> tuple[dict[str, list[float | None]], dict[str, list[bool]]]:
    spec = METRIC_SPECS[metric]
    column = spec["column"]
    values: dict[str, list[float | None]] = {v: [] for v in variants}
    flagged: dict[str, list[bool]] = {v: [] for v in variants}
    for b in benchmarks:
        for v in variants:
            row = rows_by_key.get((b, v))
            if row is None:
                values[v].append(None); flagged[v].append(True); continue
            if metric == "ops_total":
                val = row_ops_total(row)
            else:
                val = parse_optional_float(row.get(column))
            timed_out = as_bool(row.get("timed_out", "0"))
            if val is None:
                values[v].append(None); flagged[v].append(True)
            else:
                values[v].append(val); flagged[v].append(timed_out)
    return values, flagged


def draw_grouped_bars(
    ax: Any,
    benchmarks: list[str],
    labels: list[str],
    variants: list[str],
    values: dict[str, list[float | None]],
    flagged: dict[str, list[bool]],
    ylabel: str,
    log_scale: bool,
    title: str,
) -> None:
    x = np.arange(len(benchmarks))
    width = 0.85 / max(len(variants), 1)

    for i, variant in enumerate(variants):
        ys = [v if v is not None else 0.0 for v in values[variant]]
        offset = (i - (len(variants) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, ys,
            width=width,
            color=VARIANT_COLORS.get(variant, "#444444"),
            edgecolor="#222",
            linewidth=0.3,
            label=VARIANT_LABELS.get(variant, variant),
            zorder=2,
        )
        # Mark missing / timed-out with hatched/white overlay on the bar
        for j, (v, flag) in enumerate(zip(values[variant], flagged[variant])):
            if v is None or flag:
                ax.bar(x[j] + offset, max(ys) if max(ys) > 0 else 1.0,
                       width=width, facecolor="white", edgecolor="0.55",
                       hatch="//", linewidth=0.3, alpha=0.55, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, zorder=0)
    if log_scale:
        # Avoid log(0) crashes
        all_pos = [v for vs in values.values() for v in vs if v is not None and v > 0]
        if all_pos:
            ax.set_yscale("log")
            ax.set_ylim(bottom=max(min(all_pos) * 0.5, 1e-6))

    # Build legend separately so hatched "missing" patch can be included
    handles = [
        Patch(facecolor=VARIANT_COLORS.get(v, "#444444"),
              edgecolor="#222", label=VARIANT_LABELS.get(v, v))
        for v in variants
    ]
    handles.append(Patch(facecolor="white", edgecolor="0.55", hatch="//",
                         label="missing / timed out"))
    ax.legend(handles=handles, loc="upper left",
              ncol=min(len(handles), 4), fontsize=8, framealpha=0.9)


def plot_one_metric(
    csv_path: Path,
    output_path: Path,
    metric: str,
    requested_variants: list[str] | None,
    title_override: str | None,
    dpi: int,
    show: bool,
) -> None:
    rows = load_rows(csv_path)
    if not rows:
        raise SystemExit(f"No rows in {csv_path}")

    variants = ordered_variants(rows, requested_variants)
    benchmarks = ordered_benchmarks(rows)
    rows_by_key = {(r["benchmark"].strip(), r["variant"].strip()): r for r in rows}

    values, flagged = collect_metric(rows_by_key, benchmarks, variants, metric)
    labels = [benchmark_label(b) for b in benchmarks]

    spec = METRIC_SPECS[metric]
    # Wider for more benchmarks; 0.28 per bench is close to the reference style.
    fig_w = max(14, 0.28 * len(benchmarks))
    fig, ax = plt.subplots(figsize=(fig_w, 6.0))

    if title_override:
        title = title_override
    else:
        var_names = " vs ".join(VARIANT_LABELS.get(v, v) for v in variants)
        title = f"{spec['ylabel']} — {var_names}"

    draw_grouped_bars(
        ax,
        benchmarks, labels, variants,
        values, flagged,
        ylabel=spec["ylabel"],
        log_scale=spec["log"],
        title=title,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"Wrote {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}")

    metrics = sorted(METRIC_SPECS.keys()) if args.all_metrics else [args.metric]
    for metric in metrics:
        if args.output and not args.all_metrics:
            out = args.output
        else:
            suffix = METRIC_SPECS[metric]["suffix"]
            out = args.csv.with_name(f"{args.csv.stem}_{suffix}.png")
        plot_one_metric(
            csv_path=args.csv,
            output_path=out,
            metric=metric,
            requested_variants=args.variants,
            title_override=args.title,
            dpi=args.dpi,
            show=args.show,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
