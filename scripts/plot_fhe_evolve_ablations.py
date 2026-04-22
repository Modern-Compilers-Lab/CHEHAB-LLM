#!/usr/bin/env python3
"""Plot FHE-Evolve ablations vs EGraph/RL baselines.

Produces four plot sets under ``baghdadi/Fhe-evolve/`` plus aggregated stats:

  1. raw_vs_egraph_rl/               — raw FHE-Evolve vs EGraph vs RL (71 benches)
  2. long_timeout_vs_raw_vs_egraph_rl/ — long-timeout re-runs of 3 benches that timed out in raw
  3. hard_config_vs_raw/             — hard-config runs vs the same-bench raw runs
  4. multi_seed_vs_raw/              — multi-seed re-runs vs the same-bench raw runs

Data sources (all relative to repo root):
  results/fhe-evolve/fhe_evolve_optimizer_results*.json           — per-variant FHE-Evolve
  results/comparaisons/.../all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv — baselines
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
EVOLVE_DIR = REPO / "results" / "fhe-evolve"
BASELINES_CSV = (
    REPO
    / "results"
    / "comparaisons"
    / "fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph"
    / "all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv"
)
OUT = REPO / "baghdadi" / "Fhe-evolve"

# --- canonical benchmark order (as used by fhe-agentic plots) ------------------

ORDERED_BENCHES = [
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


# --- loaders -------------------------------------------------------------------

def load_evolve(suffix: str) -> dict[str, dict]:
    """Return {bench_name: {time_s, noise}} from a single variant results JSON."""
    path = EVOLVE_DIR / f"fhe_evolve_optimizer_results{suffix}.json"
    out = {}
    for row in json.load(open(path)):
        name = row["benchmark_name"]
        after = row["metrics"]["execution"]["after"]
        t_ms = after.get("execution_time_ms")
        n = after.get("remaining_noise_budget")
        out[name] = {
            "time_s": (t_ms / 1000.0) if t_ms is not None else None,
            "noise": n,
            "elapsed_s": row.get("elapsed_seconds"),
            "status": row.get("status"),
        }
    return out


def load_baselines() -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (egraph_map, rl_map) keyed by benchmark name."""
    egraph, rl = {}, {}
    with open(BASELINES_CSV) as f:
        for r in csv.DictReader(f):
            try:
                t = float(r["execution_time (s)"])
                n = float(r["Remaining_noise_budget"])
            except (ValueError, TypeError):
                continue
            rec = {"time_s": t, "noise": n}
            if r["variant"] == "egraph":
                egraph[r["benchmark"]] = rec
            elif r["variant"] == "rl":
                rl[r["benchmark"]] = rec
    return egraph, rl


# --- plotting ------------------------------------------------------------------

def _coverage_mean(vals: list[float | None]) -> tuple[float, int]:
    present = [v for v in vals if v is not None]
    if not present:
        return float("nan"), 0
    return sum(present) / len(present), len(present)


def _bar_plot(
    out_path: Path,
    benches: list[str],
    series: list[tuple[str, list[float | None], str]],
    ylabel: str,
    title: str,
    log_y: bool = False,
    figsize: tuple[float, float] | None = None,
) -> None:
    n = len(benches)
    w = 0.8 / max(len(series), 1)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=figsize or (max(12, 0.28 * n), 6))
    for i, (label, vals, colour) in enumerate(series):
        heights = []
        hatches = []
        for v in vals:
            if v is None:
                # tiny hatched bar for missing
                heights.append(0.0)
                hatches.append("//")
            else:
                heights.append(v)
                hatches.append(None)
        offsets = x + (i - (len(series) - 1) / 2) * w
        bars = ax.bar(offsets, heights, w, label=label, color=colour, edgecolor="black", linewidth=0.4)
        for bar, h in zip(bars, hatches):
            if h is not None:
                bar.set_hatch(h)
                bar.set_facecolor("white")
                bar.set_edgecolor(colour)
    ax.set_xticks(x)
    ax.set_xticklabels(benches, rotation=90, fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --- analyses ------------------------------------------------------------------

def pairwise(a: list[float | None], b: list[float | None], *, lower_is_better: bool) -> tuple[int, int, int, int]:
    wins = losses = ties = covered = 0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        covered += 1
        if x == y:
            ties += 1
        elif (x < y) == lower_is_better:
            wins += 1
        else:
            losses += 1
    return wins, losses, ties, covered


def summary_stats(label: str, times: list[float | None], noises: list[float | None]) -> dict:
    t_mean, t_cov = _coverage_mean(times)
    n_mean, n_cov = _coverage_mean(noises)
    t_vals = [v for v in times if v is not None]
    n_vals = [v for v in noises if v is not None]
    return {
        "variant": label,
        "coverage_time": t_cov,
        "coverage_noise": n_cov,
        "mean_time_s": None if not t_vals else round(t_mean, 3),
        "worst_time_s": None if not t_vals else round(max(t_vals), 3),
        "mean_noise": None if not n_vals else round(n_mean, 2),
        "worst_noise": None if not n_vals else int(min(n_vals)),
    }


# --- plot 1: raw vs egraph vs rl -----------------------------------------------

def plot_raw_vs_baseline() -> dict:
    egraph, rl = load_baselines()
    raw = load_evolve("")
    times_raw = [raw.get(b, {}).get("time_s") for b in ORDERED_BENCHES]
    times_eg = [egraph.get(b, {}).get("time_s") for b in ORDERED_BENCHES]
    times_rl = [rl.get(b, {}).get("time_s") for b in ORDERED_BENCHES]
    noise_raw = [raw.get(b, {}).get("noise") for b in ORDERED_BENCHES]
    noise_eg = [egraph.get(b, {}).get("noise") for b in ORDERED_BENCHES]
    noise_rl = [rl.get(b, {}).get("noise") for b in ORDERED_BENCHES]

    out = OUT / "raw_vs_egraph_rl"
    _bar_plot(
        out / "raw_vs_egraph_rl_time.png",
        ORDERED_BENCHES,
        [
            ("EGraph", times_eg, "#8c8c8c"),
            ("RL", times_rl, "#1f77b4"),
            ("FHE-Evolve raw", times_raw, "#d62728"),
        ],
        "execution_time (s, log)",
        "FHE-Evolve (raw) vs EGraph vs RL — execution time (lower is better)",
        log_y=True,
    )
    _bar_plot(
        out / "raw_vs_egraph_rl_noise.png",
        ORDERED_BENCHES,
        [
            ("EGraph", noise_eg, "#8c8c8c"),
            ("RL", noise_rl, "#1f77b4"),
            ("FHE-Evolve raw", noise_raw, "#d62728"),
        ],
        "remaining_noise_budget",
        "FHE-Evolve (raw) vs EGraph vs RL — noise budget (higher is better)",
    )

    stats = {
        "agents": [
            summary_stats("EGraph", times_eg, noise_eg),
            summary_stats("RL", times_rl, noise_rl),
            summary_stats("FHE-Evolve raw", times_raw, noise_raw),
        ],
        "pairwise_raw_vs_egraph_time":
            dict(zip(["wins", "losses", "ties", "covered"],
                    pairwise(times_raw, times_eg, lower_is_better=True))),
        "pairwise_raw_vs_egraph_noise":
            dict(zip(["wins", "losses", "ties", "covered"],
                    pairwise(noise_raw, noise_eg, lower_is_better=False))),
        "pairwise_raw_vs_rl_time":
            dict(zip(["wins", "losses", "ties", "covered"],
                    pairwise(times_raw, times_rl, lower_is_better=True))),
        "pairwise_raw_vs_rl_noise":
            dict(zip(["wins", "losses", "ties", "covered"],
                    pairwise(noise_raw, noise_rl, lower_is_better=False))),
    }
    return stats


# --- plot 2: long_timeout vs raw (restrict to the re-run benches) --------------

def plot_long_timeout() -> dict:
    raw = load_evolve("")
    lt = load_evolve("_long_timeout")
    # benches actually re-run under long-timeout
    benches = [b for b in ORDERED_BENCHES if b in lt]

    t_raw = [raw[b]["time_s"] for b in benches]
    t_lt = [lt[b]["time_s"] for b in benches]
    n_raw = [raw[b]["noise"] for b in benches]
    n_lt = [lt[b]["noise"] for b in benches]

    out = OUT / "long_timeout_vs_raw_vs_egraph_rl"
    _bar_plot(
        out / "long_timeout_vs_raw_time.png",
        benches,
        [
            ("Raw (timed-out)", t_raw, "#d62728"),
            ("Long-timeout", t_lt, "#2ca02c"),
        ],
        "execution_time (s)",
        "Long-timeout vs raw (time, lower is better)",
        figsize=(6, 5),
    )
    _bar_plot(
        out / "long_timeout_vs_raw_noise.png",
        benches,
        [
            ("Raw (timed-out)", n_raw, "#d62728"),
            ("Long-timeout", n_lt, "#2ca02c"),
        ],
        "remaining_noise_budget",
        "Long-timeout vs raw (noise, higher is better)",
        figsize=(6, 5),
    )
    return {
        "benches": benches,
        "raw_status": {b: raw[b]["status"] for b in benches},
        "raw_elapsed_s": {b: raw[b]["elapsed_s"] for b in benches},
        "long_timeout_elapsed_s": {b: lt[b]["elapsed_s"] for b in benches},
        "raw_time_s": dict(zip(benches, t_raw)),
        "long_timeout_time_s": dict(zip(benches, t_lt)),
        "raw_noise": dict(zip(benches, n_raw)),
        "long_timeout_noise": dict(zip(benches, n_lt)),
    }


# --- plot 3: hard-config vs raw ------------------------------------------------

def plot_hard_config() -> dict:
    raw = load_evolve("")
    hard_max = load_evolve("_hard_max")    # max_3, max_4, max_5
    hard_mm8 = load_evolve("_hard_mm8")    # matrix_mul_8
    hard_seed1 = load_evolve("_hard_seed1")  # box_blur_8 (hard config + one seed)

    # union of benches that received a hard-config run
    hard_map: dict[str, dict] = {}
    hard_map.update(hard_max)
    hard_map.update(hard_mm8)
    hard_map.update(hard_seed1)

    benches = [b for b in ORDERED_BENCHES if b in hard_map]
    t_raw = [raw[b]["time_s"] for b in benches]
    t_hard = [hard_map[b]["time_s"] for b in benches]
    n_raw = [raw[b]["noise"] for b in benches]
    n_hard = [hard_map[b]["noise"] for b in benches]

    out = OUT / "hard_config_vs_raw"
    _bar_plot(
        out / "hard_config_vs_raw_time.png",
        benches,
        [
            ("Raw config", t_raw, "#d62728"),
            ("Hard config", t_hard, "#9467bd"),
        ],
        "execution_time (s)",
        "Hard config vs raw — execution time (lower is better)",
        figsize=(7, 5),
    )
    _bar_plot(
        out / "hard_config_vs_raw_noise.png",
        benches,
        [
            ("Raw config", n_raw, "#d62728"),
            ("Hard config", n_hard, "#9467bd"),
        ],
        "remaining_noise_budget",
        "Hard config vs raw — noise budget (higher is better)",
        figsize=(7, 5),
    )
    return {
        "benches": benches,
        "raw_time_s": dict(zip(benches, t_raw)),
        "hard_time_s": dict(zip(benches, t_hard)),
        "raw_noise": dict(zip(benches, n_raw)),
        "hard_noise": dict(zip(benches, n_hard)),
        "hard_elapsed_s": {b: hard_map[b]["elapsed_s"] for b in benches},
        "raw_elapsed_s": {b: raw[b]["elapsed_s"] for b in benches},
    }


# --- plot 4: multi-seed vs raw -------------------------------------------------

def plot_multi_seed() -> dict:
    raw = load_evolve("")
    seed_a = load_evolve("_seed_a")            # box_blur_8
    seed_b = load_evolve("_seed_b")            # box_blur_8
    hard_seed1 = load_evolve("_hard_seed1")    # box_blur_8 (hard + seed1)
    seed_rc3 = load_evolve("_seed_rc3")        # roberts_cross_3

    benches = ["box_blur_8", "roberts_cross_3"]

    def pick(d, b, key):
        return d.get(b, {}).get(key)

    # multi-series time
    series_time = [
        ("Raw (seed=42)",       [pick(raw, b, "time_s")         for b in benches], "#d62728"),
        ("seed_a",              [pick(seed_a, b, "time_s")      for b in benches], "#1f77b4"),
        ("seed_b",              [pick(seed_b, b, "time_s")      for b in benches], "#17becf"),
        ("seed1 (hard config)", [pick(hard_seed1, b, "time_s")  for b in benches], "#9467bd"),
        ("seed_rc3",            [pick(seed_rc3, b, "time_s")    for b in benches], "#2ca02c"),
    ]
    series_noise = [
        ("Raw (seed=42)",       [pick(raw, b, "noise")         for b in benches], "#d62728"),
        ("seed_a",              [pick(seed_a, b, "noise")      for b in benches], "#1f77b4"),
        ("seed_b",              [pick(seed_b, b, "noise")      for b in benches], "#17becf"),
        ("seed1 (hard config)", [pick(hard_seed1, b, "noise")  for b in benches], "#9467bd"),
        ("seed_rc3",            [pick(seed_rc3, b, "noise")    for b in benches], "#2ca02c"),
    ]

    out = OUT / "multi_seed_vs_raw"
    _bar_plot(
        out / "multi_seed_vs_raw_time.png",
        benches, series_time,
        "execution_time (s)",
        "Multi-seed retries vs raw — execution time (lower is better)",
        figsize=(9, 5),
    )
    _bar_plot(
        out / "multi_seed_vs_raw_noise.png",
        benches, series_noise,
        "remaining_noise_budget",
        "Multi-seed retries vs raw — noise budget (higher is better)",
        figsize=(9, 5),
    )
    return {
        "benches": benches,
        "time_s": {
            "raw":        {b: pick(raw, b, "time_s")        for b in benches},
            "seed_a":     {b: pick(seed_a, b, "time_s")     for b in benches},
            "seed_b":     {b: pick(seed_b, b, "time_s")     for b in benches},
            "seed1_hard": {b: pick(hard_seed1, b, "time_s") for b in benches},
            "seed_rc3":   {b: pick(seed_rc3, b, "time_s")   for b in benches},
        },
        "noise": {
            "raw":        {b: pick(raw, b, "noise")        for b in benches},
            "seed_a":     {b: pick(seed_a, b, "noise")     for b in benches},
            "seed_b":     {b: pick(seed_b, b, "noise")     for b in benches},
            "seed1_hard": {b: pick(hard_seed1, b, "noise") for b in benches},
            "seed_rc3":   {b: pick(seed_rc3, b, "noise")   for b in benches},
        },
    }


# --- entry ---------------------------------------------------------------------

def main() -> None:
    for d in [
        "raw_vs_egraph_rl",
        "long_timeout_vs_raw_vs_egraph_rl",
        "hard_config_vs_raw",
        "multi_seed_vs_raw",
    ]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

    stats = {
        "raw_vs_baseline": plot_raw_vs_baseline(),
        "long_timeout": plot_long_timeout(),
        "hard_config": plot_hard_config(),
        "multi_seed": plot_multi_seed(),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print("done — plots + stats in", OUT)


if __name__ == "__main__":
    main()
