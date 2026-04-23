"""
Build a unified per-program cost dataset for the op-weight calibration step.

Pools every available (program, execution_time) pair across:
  - FHE-Agentic (Claude real/no-exec, Codex v1..v3/beam/final, Haiku, OpenCode Kimi-K2 seed_a/seed_b)
  - FHE-Evolve (all config variants: raw, long_timeout, hard, seeds)
  - GRPO (v1-nocod, v1-cod-stable, v2-cod-structural, ckpt variants)
  - RL + EGraph (rows inside the comparison / GRPO CSVs)
  - Cross-method comparison CSVs

Outputs ONE flat CSV with the minimum columns needed to fit op weights via
linear regression: (benchmark, method, n_mul_ct, n_mul_const, n_rot, n_add,
n_sub, n_neg, mul_depth, exec_time_ms, noise_budget, source_file).

Drops rows with errors, timeouts, or missing execution time.
Dedupes on (benchmark, method) — keeps the first occurrence found.

No CV handling, no noise weighting. That is an optional refinement the fitting
script can add later if needed.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(message)s",
)
log = logging.getLogger("build_dataset")

RESULTS_ROOT = Path("d:/chehab/results")

# --------------------------------------------------------------------------
# Comparison CSVs (each `agentic_*` variant has a context-dependent meaning)
# --------------------------------------------------------------------------

COMPARISON_CSVS: List[Tuple[Path, Dict[str, str]]] = [
    (
        RESULTS_ROOT / "comparaisons" / "fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-rl-egraph" / "opencode_seed_b_vs_egraph_rl_benchmarks.csv",
        {"agentic_real_execution": "opencode_kimi_k2_seed_b"},
    ),
    (
        RESULTS_ROOT / "comparaisons" / "fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph" / "codex_v3_vs_egraph_rl_benchmarks.csv",
        {"agentic_real_execution": "codex_v3"},
    ),
    (
        RESULTS_ROOT / "comparaisons" / "fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph" / "all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv",
        {
            "agentic_real_execution": "claude_real",
            "agentic_without_execution": "claude_no_exec",
            "codex_real_execution": "codex_real",
            "opencode_kimi2_real_execution": "opencode_kimi_k2_seed_a",
        },
    ),
    (
        RESULTS_ROOT / "comparaisons" / "fhe_evolve-claude_sonnet_haiku_agentic-opencode_kimi_thinking_agentic_codex_agentic-rl-egraph" / "all_vs_egraph_rl_benchmarks_haiku.csv",
        {"agentic_without_execution": "haiku_no_exec"},
    ),
]

# --------------------------------------------------------------------------
# GRPO CSVs — each reports one GRPO variant plus (often) egraph/rl/agentic/fhe_evolve
# --------------------------------------------------------------------------

GRPO_VARIANT_RELABEL = {
    "v1-nocod": "grpo_v1_nocod",
    "v1-cod-stable": "grpo_v1_cod_stable",
    "v2-cod-structural": "grpo_v2_cod_structural",
    # Ckpt variants (v1-nocod-ckpt171, v1-cod-ckpt399) intentionally excluded.
}

# --------------------------------------------------------------------------
# Unified-schema column mapping from the CSV's raw column names
# --------------------------------------------------------------------------

CSV_COL_RENAME = {
    "multiply": "n_mul_ct",
    "multiply_plain": "n_mul_const",
    "rotate_rows": "n_rot",
    "add": "n_add",
    "sub": "n_sub",
    "negate": "n_neg",
    "Multplicative Depth": "mul_depth",
    "Depth": "expr_depth",
    "Remaining_noise_budget": "noise_budget",
}

UNIFIED_COLS = [
    "benchmark", "bench_name", "method",
    "n_mul_ct", "n_mul_const", "n_rot", "n_add", "n_sub", "n_neg",
    "mul_depth", "expr_depth", "exec_time_ms", "noise_budget",
]

NUMERIC_FEATURE_COLS = [
    "n_mul_ct", "n_mul_const", "n_rot", "n_add", "n_sub", "n_neg",
    "mul_depth", "expr_depth", "exec_time_ms", "noise_budget",
]


def _safe_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# --------------------------------------------------------------------------
# CSV readers
# --------------------------------------------------------------------------

def _load_csv_with_variant_map(
    path: Path, variant_map: Dict[str, str]
) -> Optional[pd.DataFrame]:
    """Load one comparison/GRPO CSV, relabel variants, normalise columns."""
    if not path.exists():
        log.warning("Missing CSV: %s", path)
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        log.warning("Failed to read %s: %s", path, exc)
        return None

    # Per-source variant renaming (each CSV's `agentic_*` means something different)
    if variant_map:
        df["variant"] = df["variant"].astype(str).replace(variant_map)

    df = df.rename(columns=CSV_COL_RENAME)
    df = _safe_numeric(df, NUMERIC_FEATURE_COLS)

    # exec_time is in seconds in CSVs
    if "execution_time (s)" in df.columns:
        df["exec_time_ms"] = pd.to_numeric(df["execution_time (s)"], errors="coerce") * 1000.0
    elif "execution_time" in df.columns:
        df["exec_time_ms"] = pd.to_numeric(df["execution_time"], errors="coerce") * 1000.0

    # A few CSVs carry a spurious first row with 'width: 1' or similar garbage — drop those
    df = df[df["variant"].notna() & (df["variant"] != "")]
    df = df[~df["variant"].astype(str).str.startswith(" width")]

    df["method"] = df["variant"]
    df["source_file"] = str(path)
    return df


def load_comparison_csvs() -> List[pd.DataFrame]:
    out = []
    for path, vmap in COMPARISON_CSVS:
        df = _load_csv_with_variant_map(path, vmap)
        if df is not None and len(df):
            log.info("Loaded %s (%d rows)", path.name, len(df))
            out.append(df)
    return out


def load_grpo_csvs() -> List[pd.DataFrame]:
    out = []
    grpo_root = RESULTS_ROOT / "grpo"
    if not grpo_root.exists():
        log.warning("No GRPO root at %s", grpo_root)
        return out
    for variant_dir in sorted(grpo_root.iterdir()):
        if not variant_dir.is_dir() or variant_dir.name.startswith("_"):
            continue
        canonical = GRPO_VARIANT_RELABEL.get(variant_dir.name, f"grpo_{variant_dir.name}")
        he_exec_dir = variant_dir / "he_exec"
        if not he_exec_dir.exists():
            continue
        for csv_path in sorted(he_exec_dir.glob("*.csv")):
            # These CSVs use generic names like 'grpo_nocod_constrained'; map
            # them to the canonical variant-directory label. Also remap
            # agentic_* variants that appear in some GRPO CSVs (they refer to
            # Claude) so they dedupe with the comparison-CSV rows.
            vmap = {
                "grpo_nocod_constrained": canonical,
                "grpo_cod_constrained": canonical,
                "agentic_real_execution": "claude_real",
                "agentic_without_execution": "claude_no_exec",
            }
            df = _load_csv_with_variant_map(csv_path, vmap)
            if df is not None and len(df):
                log.info(
                    "Loaded GRPO %s/%s (%d rows)",
                    variant_dir.name, csv_path.name, len(df),
                )
                out.append(df)
    return out


# --------------------------------------------------------------------------
# JSON readers (fhe-agentic + fhe-evolve) — supplemental rows
# --------------------------------------------------------------------------

_OP_KEY_ALIASES = {
    "multiply": "n_mul_ct",
    "VecMul": "n_mul_ct",
    "VecMulRot": "n_mul_ct",
    "multiply_plain": "n_mul_const",
    "MulByPlain": "n_mul_const",
    "rotate": "n_rot",
    "rotate_rows": "n_rot",
    "<<": "n_rot",
    "VecAddRot": "n_rot",
    "VecMinusRot": "n_rot",
    "add": "n_add",
    "+": "n_add",
    "VecAdd": "n_add",
    "sub": "n_sub",
    "-": "n_sub",
    "VecMinus": "n_sub",
    "negate": "n_neg",
    "VecNeg": "n_neg",
}


def _op_counts_to_unified(counts: Dict[str, Any]) -> Dict[str, int]:
    """Fold an op_counts dict into the unified n_* columns."""
    unified: Dict[str, int] = {
        "n_mul_ct": 0, "n_mul_const": 0, "n_rot": 0,
        "n_add": 0, "n_sub": 0, "n_neg": 0,
    }
    if not isinstance(counts, dict):
        return unified
    for op, cnt in counts.items():
        bucket = _OP_KEY_ALIASES.get(op)
        if bucket is None:
            continue
        try:
            unified[bucket] += int(cnt)
        except (TypeError, ValueError):
            continue
    return unified


def _row_from_agentic_entry(
    entry: Dict[str, Any],
    method: str,
    source_file: Path,
) -> Optional[Dict[str, Any]]:
    """Extract one row from an fhe-agentic JSON result entry (schema lite-1.0)."""
    if not isinstance(entry, dict):
        return None
    status = str(entry.get("status", ""))
    if status not in ("completed", "no_more_actions"):
        return None
    metrics = entry.get("metrics") or {}
    sym_after = (metrics.get("symbolic") or {}).get("after") or {}
    exec_after = (metrics.get("execution") or {}).get("after") or {}
    time_ms = exec_after.get("execution_time_ms")
    if time_ms is None:
        return None
    try:
        time_ms_f = float(time_ms)
    except (TypeError, ValueError):
        return None
    if time_ms_f <= 0:
        return None

    unified_ops = _op_counts_to_unified(sym_after.get("operation_counts") or {})
    row = {
        "benchmark": entry.get("benchmark_name"),
        "bench_name": re.sub(r"_\d+$", "", str(entry.get("benchmark_name") or "")),
        "method": method,
        "source_file": str(source_file),
        **unified_ops,
        "mul_depth": sym_after.get("multiplicative_depth"),
        "expr_depth": sym_after.get("expression_depth"),
        "exec_time_ms": time_ms_f,
        "noise_budget": exec_after.get("remaining_noise_budget"),
    }
    return row


def _load_agentic_aggregate_json(
    path: Path, method: str
) -> List[Dict[str, Any]]:
    """Load an fhe-agentic aggregate JSON (array of per-benchmark entries)."""
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        log.warning("Failed to read %s: %s", path, exc)
        return []
    rows: List[Dict[str, Any]] = []
    if isinstance(data, list):
        for entry in data:
            r = _row_from_agentic_entry(entry, method, path)
            if r:
                rows.append(r)
    elif isinstance(data, dict):
        r = _row_from_agentic_entry(data, method, path)
        if r:
            rows.append(r)
    log.info("Loaded agentic JSON %s (%d rows, method=%s)", path.name, len(rows), method)
    return rows


def _load_agentic_per_bench_dir(
    directory: Path, method: str
) -> List[Dict[str, Any]]:
    """Load an fhe-agentic directory where each benchmark is its own JSON file."""
    rows: List[Dict[str, Any]] = []
    if not directory.exists():
        return rows
    for jp in sorted(directory.glob("*.json")):
        try:
            with open(jp, "r", encoding="utf-8") as f:
                entry = json.load(f)
        except Exception as exc:
            log.warning("Failed to read %s: %s", jp, exc)
            continue
        r = _row_from_agentic_entry(entry, method, jp)
        if r:
            rows.append(r)
    log.info("Loaded per-bench dir %s (%d rows, method=%s)", directory.name, len(rows), method)
    return rows


def load_fhe_agentic_sources() -> List[pd.DataFrame]:
    """Pull fhe-agentic JSON sources for method variants not already in CSVs."""
    base = RESULTS_ROOT / "fhe-agentic"
    codex_base = RESULTS_ROOT / "fhe-agentic-codex" / "codex_fhe_optimizer_raw_final"

    rows: List[Dict[str, Any]] = []

    # Claude
    rows += _load_agentic_aggregate_json(
        base / "fhe-agentic-claude" / "fhe-agentic-claude-real-execution" / "agentic_fhe_optimizer_tools_only_results.json",
        method="claude_real",
    )
    rows += _load_agentic_aggregate_json(
        base / "fhe-agentic-claude" / "fhe-agentic-claude-without-execution" / "agentic_fhe_optimizer_results.json",
        method="claude_no_exec",
    )

    # Codex — FINAL ONLY (no v1, no v2, no v3, no beam)
    rows += _load_agentic_aggregate_json(
        codex_base / "codex_fhe_optimizer_results_v3.json",
        method="codex_final",
    )
    # Per-bench JSONs under the final dir (retries like sort_4_run02) — same method label.
    rows += _load_agentic_per_bench_dir(
        codex_base / "codex_fhe_optimizer_raw_v3",
        method="codex_final",
    )

    # Haiku — per-bench directory
    rows += _load_agentic_per_bench_dir(
        base / "fhe-agentic-haiku" / "agentic_fhe_optimizer_raw_haiku",
        method="haiku_no_exec_raw",
    )

    # OpenCode Kimi-K2 — SEED_B ONLY
    rows += _load_agentic_aggregate_json(
        base / "fhe-agentic-opencode" / "opencode_fhe_optimizer_tools_only_results__openrouter_moonshotai_kimi-k2-thinking_seed_b.json",
        method="opencode_kimi_k2_seed_b",
    )

    if not rows:
        return []
    df = pd.DataFrame(rows)
    return [df]


# --------------------------------------------------------------------------
# FHE-Evolve raw results (schema lite-1.0 with extra `fhe_evolve_metrics` block)
# --------------------------------------------------------------------------

def _load_fhe_evolve_json(path: Path, method: str) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        log.warning("Failed to read %s: %s", path, exc)
        return []
    rows: List[Dict[str, Any]] = []
    if not isinstance(data, list):
        return rows
    for entry in data:
        if not isinstance(entry, dict):
            continue
        fe = entry.get("fhe_evolve_metrics") or {}
        metrics = entry.get("metrics") or {}
        sym_after = (metrics.get("symbolic") or {}).get("after") or {}
        exec_after = (metrics.get("execution") or {}).get("after") or {}
        # Prefer fhe_evolve_metrics, fall back to the generic agentic-like paths
        time_ms = fe.get("execution_time_ms") or exec_after.get("execution_time_ms")
        if time_ms is None:
            continue
        try:
            time_ms_f = float(time_ms)
        except (TypeError, ValueError):
            continue
        if time_ms_f <= 0:
            continue

        op_counts = fe.get("operation_counts") or sym_after.get("operation_counts") or {}
        unified_ops = _op_counts_to_unified(op_counts)

        rows.append({
            "benchmark": entry.get("benchmark_name"),
            "bench_name": re.sub(r"_\d+$", "", str(entry.get("benchmark_name") or "")),
            "method": method,
            "source_file": str(path),
            **unified_ops,
            "mul_depth": fe.get("raw_mul_depth") or sym_after.get("multiplicative_depth"),
            "expr_depth": fe.get("raw_expression_depth") or sym_after.get("expression_depth"),
            "exec_time_ms": time_ms_f,
            "noise_budget": fe.get("remaining_noise_budget") or exec_after.get("remaining_noise_budget"),
        })
    log.info("Loaded fhe-evolve JSON %s (%d rows, method=%s)", path.name, len(rows), method)
    return rows


def load_fhe_evolve_sources() -> List[pd.DataFrame]:
    # RAW ONLY. No long_timeout, no hard_*, no seed_*.
    base = RESULTS_ROOT / "fhe-evolve"
    rows: List[Dict[str, Any]] = []
    rows += _load_fhe_evolve_json(
        base / "fhe_evolve_optimizer_results.json",
        method="fhe_evolve_raw",
    )
    if not rows:
        return []
    return [pd.DataFrame(rows)]


# --------------------------------------------------------------------------
# Merge + filter + write
# --------------------------------------------------------------------------

#: Variant labels to exclude globally (user narrowed the source set:
#: codex-only-final, kimi-only-seed_b, fhe-evolve-only-raw, no GRPO ckpts).
EXCLUDED_METHODS = {
    "fhe_evolve_raw_long_timeout",
    "fhe_evolve_seed_a",
    "fhe_evolve_seed_b",
    "fhe_evolve_seed_rc3",
    "fhe_evolve_hard_max",
    "fhe_evolve_hard_mm8",
    "fhe_evolve_hard_seed1",
    # Kimi-K2 seed_a excluded per user — keep only seed_b.
    "opencode_kimi_k2_seed_a",
    # Haiku per-bench files have no exec time; keep only CSV-derived haiku rows.
    "haiku_no_exec_raw",
}

#: Canonical method-name collapses. User asked for "codex only final" — the
#: comparison CSVs label their Codex rows `codex_v3` (from codex_v3 CSV) and
#: `codex_real` (from the all_*.csv) but both refer to the same final
#: real-execution Codex run whose aggregate JSON lives under
#: codex_fhe_optimizer_raw_final/. Collapse them all into `codex_final`.
CANONICAL_METHOD_MAP = {
    "codex_v3": "codex_final",
    "codex_real": "codex_final",
    # `codex_final` already maps to itself.
}


def unify_and_filter(frames: List[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True, sort=False)
    if "method" in df.columns:
        df["method"] = df["method"].astype(str).replace(CANONICAL_METHOD_MAP)
        df = df[~df["method"].isin(EXCLUDED_METHODS)].copy()

    # Ensure unified columns exist
    for col in UNIFIED_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    # Drop rows with missing time or op-count signature
    df = _safe_numeric(df, NUMERIC_FEATURE_COLS)
    mask = df["exec_time_ms"].notna() & (df["exec_time_ms"] > 0)
    mask &= df["n_mul_ct"].notna() | df["n_rot"].notna() | df["n_add"].notna()

    # Drop rows flagged with a non-empty `error` from CSV sources
    if "error" in df.columns:
        mask &= (df["error"].isna() | (df["error"].astype(str).str.strip() == ""))

    df = df[mask].copy()

    # Fill N/A op-counts with 0 (means "this op simply didn't appear")
    for col in ["n_mul_ct", "n_mul_const", "n_rot", "n_add", "n_sub", "n_neg"]:
        df[col] = df[col].fillna(0).astype(int)

    # Dedupe on (benchmark, method). Keep first occurrence.
    before = len(df)
    df = df.drop_duplicates(subset=["benchmark", "method"], keep="first")
    log.info("Deduped %d -> %d rows on (benchmark, method)", before, len(df))

    df = df[UNIFIED_COLS].reset_index(drop=True)
    return df


def main() -> int:
    frames: List[pd.DataFrame] = []
    frames += load_comparison_csvs()
    frames += load_grpo_csvs()
    frames += load_fhe_agentic_sources()
    frames += load_fhe_evolve_sources()

    if not frames:
        log.error("No sources loaded. Aborting.")
        return 1

    unified = unify_and_filter(frames)

    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "unified_op_cost_dataset.csv"
    unified.to_csv(out_path, index=False)
    log.info("Wrote %d rows to %s", len(unified), out_path)

    # Quick per-method summary
    summary = (
        unified.groupby("method")
        .agg(
            rows=("exec_time_ms", "size"),
            mean_time_ms=("exec_time_ms", "mean"),
            median_time_ms=("exec_time_ms", "median"),
        )
        .sort_values("rows", ascending=False)
    )
    log.info("Per-method summary:\n%s", summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
