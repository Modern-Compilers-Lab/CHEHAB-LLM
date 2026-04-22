#!/usr/bin/env python3
"""Per-agent vs RL vs EGraph plots (noise budget + execution time).

Produces four figures, each containing two subplots (noise budget on top,
execution time on the bottom):

  1. Claude agentic (real-exec + no-exec) vs RL vs EGraph
  2. Codex agentic (real-exec)            vs RL vs EGraph
  3. Haiku agentic (no-exec)              vs RL vs EGraph
  4. OpenCode Kimi-K2 (real-exec)         vs RL vs EGraph

Sources:
  - all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv
        provides RL, EGraph, Claude (real + no exec), OpenCode Kimi K2,
        and Codex (codex_real_execution) rows.
  - codex_v3_vs_egraph_rl_benchmarks.csv (in fhe-agentic-codex/)
        used as the canonical Codex source per the user's request; its
        agentic_real_execution rows are relabeled `codex_real_execution`.
  - all_vs_egraph_rl_benchmarks_haiku.csv
        provides Haiku rows (variant `agentic_without_execution` relabeled
        `haiku_without_execution`); RL/EGraph rows are taken from the big
        merged CSV to keep them consistent across plots.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


REPO = Path(__file__).resolve().parents[1]

BIG_CSV = (
    REPO
    / "results/comparaisons/fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph"
    / "all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv"
)
CODEX_CSV = REPO / "results/fhe-agentic/fhe-agentic-codex/codex_v3_vs_egraph_rl_benchmarks.csv"
# "version final" Codex run that fills the sort_4 gap missing from codex_v3 CSV.
CODEX_FINAL_SORT4_JSON = (
    REPO
    / "results/fhe-agentic-codex/codex_fhe_optimizer_raw_final"
    / "codex_fhe_optimizer_raw_v3/001_0005_sort_4_run02.json"
)
# Newer Codex run that produced tree-poly outputs that were missing from
# codex_v3 CSV. Four of six trees have valid numbers; the two deepest still
# do not.
CODEX_TREE_DIR = (
    REPO
    / "results/fhe-agentic/fhe-agentic-codex"
    / "codex_fhe_optimizer_raw/codex_fhe_optimizer_raw"
)
CODEX_TREE_JSONS = [
    ("tree_50-50-5_poly",   "010_0043_tree_50-50-5_poly.json"),
    ("tree_50-50-10_poly",  "001_0044_tree_50-50-10_poly.json"),
    ("tree_100-50-5_poly",  "002_0045_tree_100-50-5_poly.json"),
    ("tree_100-50-10_poly", "003_0046_tree_100-50-10_poly.json"),
    ("tree_100-100-5_poly", "004_0047_tree_100-100-5_poly.json"),
    ("tree_100-100-10_poly","005_0048_tree_100-100-10_poly.json"),
]
HAIKU_CSV = (
    REPO
    / "results/comparaisons/fhe_evolve-claude_sonnet_haiku_agentic-opencode_kimi_thinking_agentic_codex_agentic-rl-egraph"
    / "all_vs_egraph_rl_benchmarks_haiku.csv"
)

OUT_DIR = REPO / "baghdadi/Fhe-agentic"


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

BENCHMARK_LABEL_PREFIX = {
    "max": "Max", "sort": "Sort", "box_blur": "Box Blur",
    "lin_reg": "Linear Reg.", "hamming_dist": "Hamm. Dist.", "poly_reg": "Poly. Reg.",
    "l2_distance": "L2 Distance", "dot_product": "Dot Product",
    "gx_kernel": "Gx", "gy_kernel": "Gy", "roberts_cross": "Rob. Cross",
    "matrix_mul": "Mat. Mul.",
}
MATRIX_STYLE_BENCHES = {"box_blur", "gx_kernel", "gy_kernel", "roberts_cross", "matrix_mul"}

VARIANT_LABELS = {
    "egraph": "EGraph",
    "rl": "CHEHAB RL",
    "agentic_real_execution": "Claude Agentic (real exec)",
    "agentic_without_execution": "Claude Agentic (no exec)",
    "codex_real_execution": "Codex (real exec)",
    "opencode_kimi2_real_execution": "OpenCode Kimi-K2 (real exec)",
    "haiku_without_execution": "Haiku Agentic (no exec)",
}

VARIANT_COLORS = {
    "egraph": "#1f3bff",
    "rl": "#f6a000",
    "agentic_real_execution": "#2ca02c",
    "agentic_without_execution": "#8c564b",
    "codex_real_execution": "#e377c2",
    "opencode_kimi2_real_execution": "#17becf",
    "haiku_without_execution": "#9467bd",
}


def parse_optional_float(value: Any) -> float | None:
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
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def benchmark_label(name: str) -> str:
    if name.startswith("tree_") and name.endswith("_poly"):
        return f"Tree {name[len('tree_'):-len('_poly')]}"
    parts = name.rsplit("_", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        return name
    base, slot = parts
    prefix = BENCHMARK_LABEL_PREFIX.get(base, base.replace("_", " ").title())
    if base in MATRIX_STYLE_BENCHES:
        return f"{prefix} {slot}x{slot}"
    return f"{prefix} {slot}"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def patch_codex_sort4(rows: list[dict[str, str]], variant_to_patch: str) -> None:
    """Fill in sort_4 noise/exec time from the Codex `version final` json.

    The codex_v3 CSV has sort_4 as N/A because the original run failed; the
    `_run02` retry under codex_fhe_optimizer_raw_final/ completed, so we
    splice those metrics back in. Mutates rows in place.
    """
    import json
    if not CODEX_FINAL_SORT4_JSON.exists():
        print(f"Warning: codex final sort_4 json not found at {CODEX_FINAL_SORT4_JSON}")
        return
    with CODEX_FINAL_SORT4_JSON.open() as fh:
        data = json.load(fh)
    after = data.get("metrics", {}).get("execution", {}).get("after", {}) or {}
    exec_ms = after.get("execution_time_ms")
    noise = after.get("remaining_noise_budget")
    if exec_ms is None or noise is None:
        print("Warning: codex final sort_4 json missing exec/noise metrics")
        return
    exec_s = exec_ms / 1000.0
    patched = 0
    for row in rows:
        if row.get("benchmark", "").strip() == "sort_4" and row.get("variant", "").strip() == variant_to_patch:
            row["execution_time (s)"] = f"{exec_s:.6f}"
            row["Remaining_noise_budget"] = f"{noise:g}"
            row["timed_out"] = "0"
            row["error"] = ""
            patched += 1
    if patched:
        print(f"Patched {patched} {variant_to_patch} sort_4 row(s) with codex final results "
              f"(exec={exec_s:.3f}s, noise={noise})")


def _new_codex_row(bench: str, variant: str, exec_s: float, noise: float) -> dict[str, str]:
    """Construct a minimal CSV-style row from a per-bench Codex JSON."""
    return {
        "benchmark": bench,
        "variant": variant,
        "bench_name": bench,
        "slot_count": "",
        "add": "", "sub": "", "multiply_plain": "", "rotate_rows": "",
        "negate": "", "multiply": "", "Depth": "", "Multplicative Depth": "",
        "compile_time (s)": "",
        "execution_time (s)": f"{exec_s:.6f}",
        "Remaining_noise_budget": f"{noise:g}",
        "compile_samples": "", "execution_samples": "", "noise_samples": "",
        "timed_out": "0", "error": "",
    }


def patch_codex_trees(rows: list[dict[str, str]], variant_to_patch: str) -> None:
    """Insert/overwrite Codex tree rows from the per-bench JSONs.

    Mutates `rows` in place: existing rows for (bench, variant) are updated;
    missing ones are appended. Trees whose JSON has no valid exec/noise are
    skipped (the row stays as an N/A / hatched-bar missing marker).
    """
    import json
    by_key = {(r.get("benchmark", "").strip(), r.get("variant", "").strip()): r for r in rows}
    patched = added = 0
    for bench, fname in CODEX_TREE_JSONS:
        path = CODEX_TREE_DIR / fname
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        after = data.get("metrics", {}).get("execution", {}).get("after", {}) or {}
        t_ms = after.get("execution_time_ms")
        n = after.get("remaining_noise_budget")
        if t_ms is None or n is None:
            continue  # still no valid output for this tree
        exec_s = t_ms / 1000.0
        row = by_key.get((bench, variant_to_patch))
        if row is not None:
            row["execution_time (s)"] = f"{exec_s:.6f}"
            row["Remaining_noise_budget"] = f"{n:g}"
            row["timed_out"] = "0"
            row["error"] = ""
            patched += 1
        else:
            new_row = _new_codex_row(bench, variant_to_patch, exec_s, float(n))
            rows.append(new_row)
            by_key[(bench, variant_to_patch)] = new_row
            added += 1
    if patched or added:
        print(f"Patched {patched} + added {added} {variant_to_patch} tree row(s) "
              f"from {CODEX_TREE_DIR.name}/")


def select(rows: list[dict[str, str]], variant: str, *, relabel: str | None = None) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if row.get("variant", "").strip() != variant:
            continue
        if relabel is None:
            out.append(row)
        else:
            new_row = dict(row)
            new_row["variant"] = relabel
            out.append(new_row)
    return out


def ordered_benchmarks(rows: list[dict[str, str]]) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for r in rows:
        b = r.get("benchmark", "").strip()
        if b and b not in seen_set:
            seen.append(b)
            seen_set.add(b)
    ordered = [b for b in CANONICAL_BENCHMARK_ORDER if b in seen_set]
    ordered += [b for b in seen if b not in set(ordered)]
    return ordered


def collect_metric(
    rows: list[dict[str, str]],
    benchmarks: list[str],
    variants: list[str],
    column: str,
) -> tuple[dict[str, list[float | None]], dict[str, list[bool]]]:
    by_key = {(r["benchmark"].strip(), r["variant"].strip()): r for r in rows}
    values: dict[str, list[float | None]] = {v: [] for v in variants}
    missing: dict[str, list[bool]] = {v: [] for v in variants}
    for b in benchmarks:
        for v in variants:
            r = by_key.get((b, v))
            if r is None:
                values[v].append(None)
                missing[v].append(True)
                continue
            val = parse_optional_float(r.get(column))
            timed_out = as_bool(r.get("timed_out", "0"))
            if val is None:
                values[v].append(None)
                missing[v].append(True)
            else:
                values[v].append(val)
                missing[v].append(timed_out)
    return values, missing


def draw_bars(
    ax: Any,
    benchmarks: list[str],
    labels: list[str],
    variants: list[str],
    values: dict[str, list[float | None]],
    missing: dict[str, list[bool]],
    ylabel: str,
    log: bool,
) -> None:
    x = np.arange(len(benchmarks))
    width = 0.85 / max(len(variants), 1)

    pos = [v for var in variants for v in values[var] if v is not None and v > 0]
    if log:
        if pos:
            lower = 10 ** (math.floor(math.log10(min(pos))) - 1)
            upper = 10 ** math.ceil(math.log10(max(pos)))
        else:
            lower, upper = 1e-3, 1e1
        placeholder = upper
        ax.set_yscale("log")
        ax.set_ylim(lower, upper)
    else:
        upper = max(pos) * 1.15 if pos else 1.0
        placeholder = upper
        ax.set_ylim(0.0, upper)

    has_hatched = False
    for i, variant in enumerate(variants):
        offset = (i - (len(variants) - 1) / 2.0) * width
        heights, mask = [], []
        for val, is_missing in zip(values[variant], missing[variant]):
            if val is None or (log and val <= 0):
                heights.append(placeholder)
                mask.append(True)
            else:
                heights.append(val)
                mask.append(is_missing)
        bars = ax.bar(
            x + offset, heights, width,
            color=VARIANT_COLORS.get(variant, "#444"),
            linewidth=0.6,
        )
        for bar, m in zip(bars, mask):
            if m:
                bar.set_facecolor("none")
                bar.set_edgecolor("0.55")
                bar.set_hatch("//")
                bar.set_linewidth(0.7)
                has_hatched = True

    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlim(-0.7, len(benchmarks) - 0.3)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7)

    handles = [
        Patch(facecolor=VARIANT_COLORS.get(v, "#444"), label=VARIANT_LABELS.get(v, v))
        for v in variants
    ]
    if has_hatched:
        handles.append(Patch(facecolor="white", edgecolor="0.55", hatch="//", label="N/A (failed/missing)"))
    ax.legend(handles=handles, loc="upper center",
              ncol=min(len(handles), 5), fontsize=8, frameon=True)


def _save_single(
    rows: list[dict[str, str]],
    variants: list[str],
    column: str,
    ylabel: str,
    log: bool,
    title: str,
    out_path: Path,
) -> None:
    benchmarks = ordered_benchmarks(rows)
    labels = [benchmark_label(b) for b in benchmarks]
    values, missing = collect_metric(rows, benchmarks, variants, column)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    })
    width = max(16, min(0.42 * len(benchmarks) + 6, 40))
    fig, ax = plt.subplots(1, 1, figsize=(width, 4.2))
    draw_bars(ax, benchmarks, labels, variants, values, missing, ylabel, log=log)
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.tight_layout(pad=0.8, rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path.relative_to(REPO)}")


def make_figure(rows: list[dict[str, str]], variants: list[str], title: str, stem: Path) -> None:
    """Emit two PNGs at `<stem>_noise.png` and `<stem>_time.png`."""
    _save_single(
        rows, variants,
        column="Remaining_noise_budget",
        ylabel="Remaining Noise Budget",
        log=False,
        title=f"{title} — Remaining Noise Budget",
        out_path=stem.with_name(stem.name + "_noise.png"),
    )
    _save_single(
        rows, variants,
        column="execution_time (s)",
        ylabel="Execution Time (s)",
        log=True,
        title=f"{title} — Execution Time (s)",
        out_path=stem.with_name(stem.name + "_time.png"),
    )


def summarize(
    rows: list[dict[str, str]],
    variants: list[str],
    metric_key: str,
    baselines: list[str],
) -> dict[str, Any]:
    """Per-variant min/median/mean/max + pairwise wins vs each baseline."""
    column = "Remaining_noise_budget" if metric_key == "noise" else "execution_time (s)"
    benchmarks = ordered_benchmarks(rows)
    values, _ = collect_metric(rows, benchmarks, variants, column)

    out: dict[str, Any] = {}
    for v in variants:
        xs = [x for x in values[v] if x is not None]
        out[v] = {
            "n": len(xs),
            "median": float(np.median(xs)) if xs else None,
            "mean": float(np.mean(xs)) if xs else None,
            "min": float(np.min(xs)) if xs else None,
            "max": float(np.max(xs)) if xs else None,
        }

    higher_is_better = (metric_key == "noise")
    candidates = [v for v in variants if v not in baselines]
    pairwise: dict[str, Any] = {}
    for cand in candidates:
        for base in baselines:
            if base not in variants:
                continue
            wins = losses = ties = missing = 0
            for i in range(len(benchmarks)):
                a, b = values[cand][i], values[base][i]
                if a is None or b is None:
                    missing += 1
                elif a == b:
                    ties += 1
                elif (a > b) if higher_is_better else (a < b):
                    wins += 1
                else:
                    losses += 1
            pairwise[f"{cand}_vs_{base}"] = {
                "wins": wins, "losses": losses, "ties": ties,
                "missing_either": missing,
                "coverage": f"{wins + losses + ties}/{len(benchmarks)}",
            }
    if pairwise:
        out["_pairwise"] = pairwise
    return out


def main() -> None:
    import json

    big_rows = load_rows(BIG_CSV)
    codex_rows_src = load_rows(CODEX_CSV)
    haiku_rows_src = load_rows(HAIKU_CSV)

    # Splice the sort_4 result from the Codex "version final" run into both
    # the codex_v3 CSV (variant `agentic_real_execution`) and the merged big
    # CSV (already relabeled to `codex_real_execution`).
    patch_codex_sort4(codex_rows_src, "agentic_real_execution")
    patch_codex_sort4(big_rows, "codex_real_execution")

    # Splice the newer per-bench Codex tree-poly JSONs (4 of 6 trees now have
    # valid output; the two deepest trees are still missing). Mutates both
    # row-lists in place.
    patch_codex_trees(codex_rows_src, "agentic_real_execution")
    patch_codex_trees(big_rows, "codex_real_execution")

    egraph = select(big_rows, "egraph")
    rl = select(big_rows, "rl")

    specs = [
        # (folder, rows, variants, title, baselines_for_pairwise)
        (
            "claude_vs_egraph_rl",
            egraph + rl
            + select(big_rows, "agentic_real_execution")
            + select(big_rows, "agentic_without_execution"),
            ["egraph", "rl", "agentic_real_execution", "agentic_without_execution"],
            "Claude Agentic (real-exec + no-exec) vs CHEHAB RL vs EGraph",
            ["egraph", "rl"],
        ),
        (
            "codex_vs_egraph_rl",
            egraph + rl
            + select(codex_rows_src, "agentic_real_execution", relabel="codex_real_execution"),
            ["egraph", "rl", "codex_real_execution"],
            "Codex Agentic (real-exec) vs CHEHAB RL vs EGraph",
            ["egraph", "rl"],
        ),
        (
            "haiku_vs_egraph_rl",
            egraph + rl
            + select(haiku_rows_src, "agentic_without_execution", relabel="haiku_without_execution"),
            ["egraph", "rl", "haiku_without_execution"],
            "Haiku Agentic (no-exec) vs CHEHAB RL vs EGraph",
            ["egraph", "rl"],
        ),
        (
            "opencode_kimi2_vs_egraph_rl",
            egraph + rl + select(big_rows, "opencode_kimi2_real_execution"),
            ["egraph", "rl", "opencode_kimi2_real_execution"],
            "OpenCode Kimi-K2 (real-exec) vs CHEHAB RL vs EGraph",
            ["egraph", "rl"],
        ),
        (
            "agents_cross_comparison",
            select(codex_rows_src, "agentic_real_execution", relabel="codex_real_execution")
            + select(big_rows, "agentic_real_execution")
            + select(haiku_rows_src, "agentic_without_execution", relabel="haiku_without_execution")
            + select(big_rows, "opencode_kimi2_real_execution"),
            [
                "codex_real_execution",
                "agentic_real_execution",
                "haiku_without_execution",
                "opencode_kimi2_real_execution",
            ],
            "Codex vs Claude vs Haiku vs OpenCode Kimi-K2",
            # Cross-agent: pairwise win counts pivot around Claude (real-exec)
            # since it has the broadest coverage.
            ["agentic_real_execution"],
        ),
    ]

    all_stats: dict[str, Any] = {}
    for folder, rows, variants, title, baselines in specs:
        stem = OUT_DIR / folder / folder
        make_figure(rows, variants, title, stem)
        for metric in ("time", "noise"):
            all_stats[f"{folder}/{metric}"] = summarize(rows, variants, metric, baselines)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "stats.json").open("w", encoding="utf-8") as fh:
        json.dump(all_stats, fh, indent=2, default=str)
    print(f"Wrote {(OUT_DIR / 'stats.json').relative_to(REPO)}")


if __name__ == "__main__":
    main()
