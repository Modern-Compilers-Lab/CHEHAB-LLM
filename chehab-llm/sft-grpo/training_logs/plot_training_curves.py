"""
Extract GRPO training metrics from slurm log files and produce thesis-quality figures.

Outputs (saved next to this script):
  grpo_training_curves.pdf / .png  — 3-panel figure for all 3 GRPO variants
"""

import ast
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent

LOGS = {
    "CoT-v1":   HERE / "grpo_cot_v1.log",
    "CoT-v2":   HERE / "grpo_cot_v2.log",
    "NoCoT-v1": HERE / "grpo_nocot_v1.log",
}

COLORS = {
    "CoT-v1":   "#2166ac",
    "CoT-v2":   "#d6604d",
    "NoCoT-v1": "#4dac26",
}

# Draw order: NoCoT first so CoT lines render on top
DRAW_ORDER = ["NoCoT-v1", "CoT-v2", "CoT-v1"]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_log(path: Path) -> dict[str, list[float]]:
    text = strip_ansi(path.read_text(encoding="utf-8", errors="replace"))
    rows = re.findall(r"\{[^{}]+rewards/reward_fn/mean[^{}]+\}", text)
    keys = [
        "rewards/reward_fn/mean",
        "reward_std",
        "completions/mean_length",
        "kl",
        "frac_reward_zero_std",
    ]
    data: dict[str, list[float]] = {k: [] for k in keys}
    for row in rows:
        try:
            d = ast.literal_eval(row)
            for k in keys:
                val = d.get(k, None)
                if val is not None:
                    data[k].append(float(val))
        except Exception:
            pass
    return data


def smooth(values: list[float], window: int = 30) -> np.ndarray:
    arr = np.array(values, dtype=float)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    if len(arr) < window:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - window // 2)
        hi = min(len(arr), i + window - window // 2)
        chunk = arr[lo:hi]
        out[i] = np.nanmean(chunk) if np.any(np.isfinite(chunk)) else np.nan
    return out


def main() -> None:
    all_data = {label: parse_log(path) for label, path in LOGS.items()}

    for label, d in all_data.items():
        n = len(d["rewards/reward_fn/mean"])
        print(f"{label}: {n} steps parsed")

    # CoT runs have 905 steps (1 epoch); NoCoT ran 1810 steps (unintended 2nd epoch).
    # For KL we show only epoch 1 of NoCoT (steps 1-905) to avoid divergence dominating.
    EPOCH1 = 905

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.subplots_adjust(wspace=0.38)

    panels = [
        ("completions/mean_length", "Mean completion length (tokens)",  "Completion length",        True),
        ("kl",                      "KL divergence from reference",      "KL divergence",            False),
        ("frac_reward_zero_std",    "Fraction of zero-variance batches", "Zero-variance batch frac.", True),
    ]

    # KL clip threshold: caps diverged NoCoT-v1 while preserving CoT-v2 transient spike
    KL_CAP = 5.0

    for ax, (metric, ylabel, title, show_raw) in zip(axes, panels):
        for label in DRAW_ORDER:
            d = all_data[label]
            vals = d.get(metric, [])
            if not vals:
                continue

            # For KL: clip extreme values before smoothing; show only epoch 1 for NoCoT-v1
            if metric == "kl":
                if label == "NoCoT-v1":
                    vals = vals[:EPOCH1]
                arr = np.array(vals, dtype=float)
                arr = np.where(np.isfinite(arr), arr, KL_CAP)
                arr = np.clip(arr, 0, KL_CAP)
                vals = arr.tolist()

            steps = np.arange(1, len(vals) + 1)
            raw = np.array(vals, dtype=float)
            raw = np.where(np.isfinite(raw), raw, np.nan)
            sm = smooth(vals, window=40)

            if show_raw and metric != "kl":
                bg_alpha = 0.07 if metric == "frac_reward_zero_std" else 0.12
                ax.plot(steps, raw, color=COLORS[label], alpha=bg_alpha, linewidth=0.5)
            ax.plot(steps, sm, color=COLORS[label], linewidth=1.8, label=label)

        ax.set_xlabel("Training step", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)

    # Completion length: zoom y-axis to the smoothed range (ignore raw outlier spikes)
    axes[0].set_ylim(0, 140)

    # KL panel: fix y-axis and annotate NoCoT-v1 divergence
    ax_kl = axes[1]
    ax_kl.set_ylim(0, KL_CAP * 1.06)
    ax_kl.axhline(KL_CAP, color="#aaaaaa", linewidth=0.8, linestyle=":", alpha=0.7)
    ax_kl.text(50, KL_CAP * 0.88, "cap: NoCoT-v1\ndiverges here", fontsize=7.5,
               color="#888888", va="bottom")

    # Consistent legend order
    handle_map = {}
    for ax in axes:
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            handle_map[lbl] = h
    ordered_labels = ["CoT-v1", "CoT-v2", "NoCoT-v1"]
    handles = [handle_map[l] for l in ordered_labels if l in handle_map]

    fig.legend(handles, [l for l in ordered_labels if l in handle_map],
               loc="lower center", ncol=3, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, -0.08))

    for fmt in ("pdf", "png"):
        out = HERE / f"grpo_training_curves.{fmt}"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        print(f"Saved {out}")

    plt.close(fig)


if __name__ == "__main__":
    main()
