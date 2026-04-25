"""Build a unified per-program cost dataset for the op-weight calibration step.

Purpose:
    Pool every available `(program, execution_time)` pair we have across
    the various FHE optimisation experiments into a single flat CSV that
    can be fed into a linear-regression op-weight fitter. The output is
    used by a downstream calibration step that learns per-op weights so
    the FHE-Evolve cost model can predict HE execution time more
    accurately (the cost model is a weighted sum over op counts plus a
    multiplicative-depth term).

Sources pooled (each is one or more files under `d:/chehab/results/`):
  - FHE-Agentic (Claude real / no-exec, Codex final only, Haiku per-bench
    JSONs, OpenCode Kimi-K2 seed_b only)
  - FHE-Evolve (raw only — long_timeout, hard, seeds variants are
    deliberately excluded by `EXCLUDED_METHODS`)
  - GRPO (v1-nocod, v1-cod-stable, v2-cod-structural; ckpt variants
    excluded — see comment on `GRPO_VARIANT_RELABEL`)
  - RL + EGraph (extracted from the rows inside comparison / GRPO CSVs)
  - Cross-method comparison CSVs (under
    `results/comparaisons/.../*.csv`)

Output:
    Writes one CSV to `<repo>/data/unified_op_cost_dataset.csv`. Columns,
    in order, are the union of identifiers and op-count features needed
    by linear regression:

        benchmark, bench_name, method,
        n_mul_ct, n_mul_const, n_rot, n_add, n_sub, n_neg,
        mul_depth, expr_depth, exec_time_ms, noise_budget

    Rows dropped:
      - Missing or non-positive `exec_time_ms`.
      - All op-count fields NaN (no signature -> not regressable).
      - Rows whose source CSV had a non-empty `error` column.
    Rows deduped:
      - On `(benchmark, method)` — first occurrence wins.

Limitations / non-goals:
    - No coefficient-of-variation (CV) handling.
    - No noise-budget-based weighting.
    Both are intentionally deferred to the fitting script if needed.

Intended usage:
    $ python scripts/build_unified_dataset.py
    Run from anywhere; output is anchored relative to this script's path.
    There are no CLI flags — everything is hard-coded for reproducibility.
"""

# `from __future__ import annotations` defers annotation evaluation so we
# can use modern syntax (e.g. `list[str]`) on older Python without a
# runtime cost; required by some of the type hints below.
from __future__ import annotations

# Standard library imports.
# - `json`: read fhe-agentic / fhe-evolve aggregate JSONs.
# - `logging`: structured progress logging.
# - `re`: stripping a trailing `_<seed>` index from benchmark names so
#   per-seed runs collapse to a single `bench_name`.
# - `pathlib.Path`: filesystem traversal.
# - typing: lightweight annotations (`Iterable`, `Tuple`, ...).
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# `pandas` is the in-memory representation of every source we load and
# of the final unified table.
import pandas as pd

# Module-level logger. Single-line `LEVEL message` format — terse on
# purpose; this script runs as a one-shot.
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(message)s",
)
log = logging.getLogger("build_dataset")

# Hard-coded results root. The user keeps all experiment outputs under
# this single tree; the relative layout below is part of the contract.
RESULTS_ROOT = Path("d:/chehab/results")

# --------------------------------------------------------------------------
# Comparison CSVs (each `agentic_*` variant has a context-dependent meaning)
# --------------------------------------------------------------------------
#
# Each comparison CSV reports many methods side-by-side using a generic
# `variant` column (e.g. `agentic_real_execution`, `agentic_without_execution`,
# `codex_real_execution`). The *meaning* of those generic labels depends
# on which model the CSV was generated against. So each entry below
# pairs a CSV path with a `variant_map` that *renames* the generic
# labels to the canonical, dataset-wide method names we use everywhere.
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
#
# Maps the GRPO variant directory name (under `results/grpo/<variant>/`)
# to the canonical method label used in the unified dataset.
# `load_grpo_csvs` looks up the variant directory's name in this map; if
# missing, it falls back to `grpo_<dirname>`.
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
#
# Renames raw CSV column names to the unified schema. Op-count columns
# get an `n_` prefix to mark them as count features; depth/noise columns
# get lowercase snake_case names. Note the typo `"Multplicative Depth"`
# is faithful to the upstream CSV header — do *not* fix it here or the
# rename becomes a no-op.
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

# Final unified-output column ordering. `to_csv` is called after
# reindexing onto this list, so columns appear in this exact order in
# the output file.
UNIFIED_COLS = [
    "benchmark", "bench_name", "method",
    "n_mul_ct", "n_mul_const", "n_rot", "n_add", "n_sub", "n_neg",
    "mul_depth", "expr_depth", "exec_time_ms", "noise_budget",
]

# Subset of `UNIFIED_COLS` that should be numeric (everything except the
# string identifiers). Used by `_safe_numeric` to coerce mixed-type CSV
# columns into floats with NaN for unparseable cells.
NUMERIC_FEATURE_COLS = [
    "n_mul_ct", "n_mul_const", "n_rot", "n_add", "n_sub", "n_neg",
    "mul_depth", "expr_depth", "exec_time_ms", "noise_budget",
]


def _safe_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    """Coerce listed columns to numeric in-place, replacing junk with NaN.

    `pd.to_numeric(..., errors="coerce")` turns unparseable strings into
    NaN rather than raising — exactly the behaviour we want when
    pooling sources whose column dtypes vary.

    Args:
        df: The frame to mutate.
        cols: Iterable of column names to coerce. Missing columns are
            silently skipped, so callers don't need to pre-check schemas.

    Returns:
        The same `df` (returned for fluent chaining).

    Called by:
        `_load_csv_with_variant_map`, `unify_and_filter`.

    Calls:
        `pd.to_numeric`.
    """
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
    """Load one comparison/GRPO CSV, relabel variants, normalise columns.

    Pipeline:
      1. Read the CSV (returning None on missing file or read error).
      2. Apply `variant_map` to the `variant` column to rename
         per-source generic labels to dataset-canonical method names.
      3. Rename op-count / depth / noise columns into the unified
         schema via `CSV_COL_RENAME`.
      4. Coerce numeric columns with `_safe_numeric`.
      5. Convert `execution_time` (seconds) to `exec_time_ms`.
      6. Drop spurious rows (blank variant, leading-space "width"
         placeholder rows that some CSVs contain).
      7. Set `method` from `variant` and stamp `source_file`.

    Args:
        path: Path to the CSV.
        variant_map: Renaming dict applied to the `variant` column. May
            be empty (no renaming) but should not be `None`.

    Returns:
        A DataFrame with the renamed columns plus the synthesized
        `exec_time_ms`, `method`, and `source_file` columns; or `None`
        if the file is missing or unreadable.

    Called by:
        `load_comparison_csvs`, `load_grpo_csvs`.

    Calls:
        `pd.read_csv`, `_safe_numeric`, `pd.to_numeric`.
    """
    if not path.exists():
        log.warning("Missing CSV: %s", path)
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        log.warning("Failed to read %s: %s", path, exc)
        return None

    # Per-source variant renaming (each CSV's `agentic_*` means something different)
    # `astype(str)` ensures `replace` matches even if pandas inferred the
    # column as object-of-mixed-types.
    if variant_map:
        df["variant"] = df["variant"].astype(str).replace(variant_map)

    df = df.rename(columns=CSV_COL_RENAME)
    df = _safe_numeric(df, NUMERIC_FEATURE_COLS)

    # exec_time is in seconds in CSVs
    # Two header conventions exist in the wild — `execution_time (s)`
    # and bare `execution_time`. Both are treated as seconds and
    # multiplied to milliseconds to match the JSON sources.
    if "execution_time (s)" in df.columns:
        df["exec_time_ms"] = pd.to_numeric(df["execution_time (s)"], errors="coerce") * 1000.0
    elif "execution_time" in df.columns:
        df["exec_time_ms"] = pd.to_numeric(df["execution_time"], errors="coerce") * 1000.0

    # A few CSVs carry a spurious first row with 'width: 1' or similar garbage — drop those
    # Filter 1: drop rows with empty / NaN variant.
    df = df[df["variant"].notna() & (df["variant"] != "")]
    # Filter 2: drop rows whose variant column starts with " width"
    # (these come from misaligned spreadsheet exports).
    df = df[~df["variant"].astype(str).str.startswith(" width")]

    # `method` is the canonical column we use everywhere downstream;
    # `variant` stays around for debugging but is not in `UNIFIED_COLS`.
    df["method"] = df["variant"]
    df["source_file"] = str(path)
    return df


def load_comparison_csvs() -> List[pd.DataFrame]:
    """Load every comparison CSV from `COMPARISON_CSVS`.

    Returns:
        List of DataFrames (one per CSV that loaded successfully and
        had at least one row). Empty list if nothing loaded.

    Called by:
        `main`.

    Calls:
        `_load_csv_with_variant_map`.
    """
    out = []
    for path, vmap in COMPARISON_CSVS:
        df = _load_csv_with_variant_map(path, vmap)
        if df is not None and len(df):
            log.info("Loaded %s (%d rows)", path.name, len(df))
            out.append(df)
    return out


def load_grpo_csvs() -> List[pd.DataFrame]:
    """Discover and load every GRPO `he_exec/*.csv` under `results/grpo/`.

    For each variant directory under `results/grpo/`:
      - Skip if it's a file or its name starts with `_` (private).
      - Look up the canonical method name in `GRPO_VARIANT_RELABEL` or
        synthesise `grpo_<dirname>`.
      - Iterate `<variant>/he_exec/*.csv`, building a per-CSV variant
        map that:
          * Maps the generic GRPO labels (`grpo_nocod_constrained`,
            `grpo_cod_constrained`) to the canonical variant label.
          * Re-maps `agentic_*` rows that some GRPO CSVs include for
            cross-reference back to `claude_real` / `claude_no_exec`,
            so they dedupe with the comparison-CSV rows on
            `(benchmark, method)`.

    Returns:
        List of DataFrames, one per loaded GRPO CSV.

    Called by:
        `main`.

    Calls:
        `_load_csv_with_variant_map`, `Path.iterdir`, `Path.glob`.
    """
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
#
# Mapping from raw op names (which differ across SEAL operation_counts
# dicts and VecLang-style symbolic ops) into our 6 canonical buckets.
# Multiple aliases may map to the same bucket — they are summed together
# in `_op_counts_to_unified`. Note `"<<"` -> rotation captures the
# VecLang rotation operator's textual form.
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
    """Fold an op_counts dict into the unified n_* columns.

    Walks every `(op_name, count)` pair, looks the op name up in
    `_OP_KEY_ALIASES`, and adds the count into the matching bucket.
    Unknown op names are silently skipped (so future SEAL/VecLang ops
    don't break the loader). Non-int counts are also skipped.

    Args:
        counts: A dict of op-name -> count, possibly empty/None.

    Returns:
        Dict with the six unified op-count fields, all integers, all
        present (zero when no source op contributed).

    Called by:
        `_row_from_agentic_entry`, `_load_fhe_evolve_json`.

    Calls:
        Built-in `int()`, dict ops only.
    """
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
    """Extract one row from an fhe-agentic JSON result entry (schema lite-1.0).

    Filtering rules:
      - The entry must be a dict.
      - Its `status` must be either `"completed"` or `"no_more_actions"`
        (anything else means the run errored, timed out, or aborted).
      - `metrics.execution.after.execution_time_ms` must be a positive
        float; otherwise the row is dropped (op-weight fitting needs a
        valid execution time).

    Field mapping:
      - `benchmark`:    entry.benchmark_name verbatim.
      - `bench_name`:   benchmark_name with a trailing `_<digits>`
                        suffix stripped (collapses per-seed runs to one
                        canonical benchmark family name).
      - `method`/`source_file`: from caller args.
      - `n_*`:          folded op_counts via `_op_counts_to_unified`.
      - `mul_depth`/`expr_depth`/`exec_time_ms`/`noise_budget`: from
        the symbolic-after / execution-after metric blocks.

    Args:
        entry: One JSON dict from an fhe-agentic results file.
        method: Canonical method label to stamp on the row.
        source_file: File path the entry came from (stamped for trace).

    Returns:
        A row dict suitable for `pd.DataFrame.from_records`, or `None`
        if the entry should be filtered out.

    Called by:
        `_load_agentic_aggregate_json`, `_load_agentic_per_bench_dir`.

    Calls:
        `_op_counts_to_unified`, `re.sub`.
    """
    if not isinstance(entry, dict):
        return None
    status = str(entry.get("status", ""))
    # Status whitelist; everything else (errors, timeouts, etc.) is
    # excluded from the regression dataset.
    if status not in ("completed", "no_more_actions"):
        return None
    metrics = entry.get("metrics") or {}
    # Defensive nested-`get`s: each level can be missing or None.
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
        # Strip the per-seed suffix `_<digits>` so seed variants share a
        # `bench_name`, allowing the fitter to weight by family if it
        # wants. The original full name stays in `benchmark`.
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
    """Load an fhe-agentic aggregate JSON (array of per-benchmark entries).

    The "aggregate" shape is an outer JSON array of per-benchmark
    entries, each conforming to schema lite-1.0. A single-dict shape is
    also tolerated (older format).

    Args:
        path: Path to the JSON file. Missing path -> empty list.
        method: Canonical method label to stamp on each row.

    Returns:
        List of row dicts. Entries that fail filtering in
        `_row_from_agentic_entry` are silently dropped.

    Called by:
        `load_fhe_agentic_sources`.

    Calls:
        `json.load`, `_row_from_agentic_entry`.
    """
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
        # Tolerate the older single-entry-per-file shape.
        r = _row_from_agentic_entry(data, method, path)
        if r:
            rows.append(r)
    log.info("Loaded agentic JSON %s (%d rows, method=%s)", path.name, len(rows), method)
    return rows


def _load_agentic_per_bench_dir(
    directory: Path, method: str
) -> List[Dict[str, Any]]:
    """Load an fhe-agentic directory where each benchmark is its own JSON file.

    Iterates `<directory>/*.json` (sorted, non-recursive), parses each
    file as a single agentic entry, and emits one row per file that
    survives `_row_from_agentic_entry`'s filters.

    Used for sources that store one JSON per benchmark (e.g. Codex
    `codex_fhe_optimizer_raw_v3/`, Haiku `agentic_fhe_optimizer_raw_haiku/`).

    Args:
        directory: Directory to scan. Missing dir -> empty list.
        method: Canonical method label.

    Returns:
        List of row dicts.

    Called by:
        `load_fhe_agentic_sources`.

    Calls:
        `json.load`, `_row_from_agentic_entry`, `Path.glob`.
    """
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
    """Pull fhe-agentic JSON sources for method variants not already in CSVs.

    Hits the following hard-coded sources (paths are relative to
    `RESULTS_ROOT`):

      - Claude:
          - `fhe-agentic/fhe-agentic-claude/.../tools_only_results.json`
            (method=`claude_real`)
          - `fhe-agentic/fhe-agentic-claude/.../optimizer_results.json`
            (method=`claude_no_exec`)
      - Codex (final only — v1/v2/v3/beam excluded):
          - `fhe-agentic-codex/codex_fhe_optimizer_raw_final/codex_fhe_optimizer_results_v3.json`
          - `fhe-agentic-codex/codex_fhe_optimizer_raw_final/codex_fhe_optimizer_raw_v3/`
            (per-bench retry JSONs like `sort_4_run02.json`)
            -> both stamped `method=codex_final`.
      - Haiku per-bench dir
          (`method=haiku_no_exec_raw` — note this gets filtered out
          in `EXCLUDED_METHODS` because it has no exec time; we keep
          the loader call for symmetry / future use).
      - OpenCode Kimi-K2 seed_b only (seed_a excluded per user
        narrowing): `method=opencode_kimi_k2_seed_b`.

    Returns:
        List with at most one DataFrame containing all rows pooled from
        the above sources, or empty list if no rows survived filtering.

    Called by:
        `main`.

    Calls:
        `_load_agentic_aggregate_json`, `_load_agentic_per_bench_dir`.
    """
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
    """Load an FHE-Evolve aggregate JSON results file into row dicts.

    The FHE-Evolve schema is schema lite-1.0 augmented with a top-level
    `fhe_evolve_metrics` block that holds the FHE-Evolve-specific raw
    metrics (un-rounded multiplicative depth, raw op counts, etc.). The
    loader prefers fields from `fhe_evolve_metrics` and falls back to
    the generic agentic-style paths under `metrics.symbolic.after` /
    `metrics.execution.after` whenever the FE-specific value is absent.

    Field-by-field preference (FHE-Evolve > generic):
      - `time_ms`:     fe.execution_time_ms     | exec_after.execution_time_ms
      - `op_counts`:   fe.operation_counts      | sym_after.operation_counts
      - `mul_depth`:   fe.raw_mul_depth         | sym_after.multiplicative_depth
      - `expr_depth`:  fe.raw_expression_depth  | sym_after.expression_depth
      - `noise_budget`: fe.remaining_noise_budget | exec_after.remaining_noise_budget

    Filtering:
      - Drops entries that are not dicts.
      - Drops entries with missing/non-positive execution time.

    Args:
        path: Path to the JSON file. Missing -> empty list.
        method: Canonical method label.

    Returns:
        List of row dicts.

    Called by:
        `load_fhe_evolve_sources`.

    Calls:
        `json.load`, `_op_counts_to_unified`, `re.sub`.
    """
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
        # `or` chain works because the FE keys are missing/None when
        # not populated. (If FE wrote 0, we'd still prefer the generic
        # path — but `0` exec time would fail the `> 0` filter anyway.)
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
    """Load only the canonical raw FHE-Evolve aggregate JSON.

    Per user narrowing, only the `raw` config variant is included; the
    `long_timeout`, `hard_*`, and `seed_*` variants are deliberately
    excluded (and `EXCLUDED_METHODS` enforces this even if a stray row
    sneaks in via another loader).

    Returns:
        List with at most one DataFrame, or empty if no rows survived.

    Called by:
        `main`.

    Calls:
        `_load_fhe_evolve_json`.
    """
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
#
# The two constants below shape `unify_and_filter`'s behaviour:
#   - EXCLUDED_METHODS: rows with these `method` labels are dropped
#     post-concat. This is the user's "narrow the source set" knob —
#     change here to include/exclude entire methods.
#   - CANONICAL_METHOD_MAP: rows whose `method` matches a key are
#     relabelled to the value before exclusion + dedup. This is how
#     we collapse multiple aliases of the same underlying experiment
#     (e.g. `codex_v3` and `codex_real` are both the final Codex run).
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
    """Concatenate, filter, dedupe, and project to the unified column list.

    Pipeline:
      1. `pd.concat` all input frames into one (sort=False keeps column
         order from the first frame; ignore_index resets the row index).
      2. Apply `CANONICAL_METHOD_MAP` (e.g. collapse `codex_v3` /
         `codex_real` into `codex_final`).
      3. Drop rows whose method is in `EXCLUDED_METHODS` (user-specified
         narrowing: codex-only-final, kimi-only-seed_b,
         fhe-evolve-only-raw, no GRPO ckpts, no haiku-no-exec-raw).
      4. Ensure every column in `UNIFIED_COLS` exists (fill missing
         with `pd.NA` so the output schema is stable).
      5. Re-coerce numeric columns (some came from JSON sources where
         pandas inferred `object` dtype).
      6. Build a row mask that requires:
           - exec_time_ms not NaN AND > 0
           - at least one of (n_mul_ct, n_rot, n_add) not NaN
             (a row with no op signature can't fit a regression).
           - error column (if present) is empty/NaN.
      7. Apply mask, then fill remaining NaN op-counts with 0 and cast
         to int. Zero is the correct fill — "op didn't appear".
      8. Dedupe on `(benchmark, method)` keeping the first occurrence.
         The first occurrence is whichever loader ran first (comparison
         CSVs first, then GRPO, then agentic JSONs, then fhe-evolve
         JSONs — see `main`).
      9. Reindex onto `UNIFIED_COLS` to project away helper columns
         (`source_file`, `variant`, raw `error`, etc.).

    Args:
        frames: List of source DataFrames in load order.

    Returns:
        A single, fully-cleaned, deduped DataFrame with exactly the
        columns in `UNIFIED_COLS`.

    Called by:
        `main`.

    Calls:
        `pd.concat`, `_safe_numeric`, `pd.DataFrame.drop_duplicates`,
        `pd.DataFrame.reindex` (via column-list projection).
    """
    df = pd.concat(frames, ignore_index=True, sort=False)
    if "method" in df.columns:
        df["method"] = df["method"].astype(str).replace(CANONICAL_METHOD_MAP)
        df = df[~df["method"].isin(EXCLUDED_METHODS)].copy()

    # Ensure unified columns exist
    # Some sources don't carry every unified column; we add empty
    # columns so the projection at the end never KeyErrors.
    for col in UNIFIED_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    # Drop rows with missing time or op-count signature
    df = _safe_numeric(df, NUMERIC_FEATURE_COLS)
    mask = df["exec_time_ms"].notna() & (df["exec_time_ms"] > 0)
    # The `|` chain means "keep the row if ANY of these op-counts has a
    # value" — protects against rows where all op fields are NaN
    # (those rows have no regression signature).
    mask &= df["n_mul_ct"].notna() | df["n_rot"].notna() | df["n_add"].notna()

    # Drop rows flagged with a non-empty `error` from CSV sources
    if "error" in df.columns:
        mask &= (df["error"].isna() | (df["error"].astype(str).str.strip() == ""))

    df = df[mask].copy()

    # Fill N/A op-counts with 0 (means "this op simply didn't appear")
    # `int` cast assumes all surviving values are finite — guaranteed
    # by the mask above (which required at least one op count).
    for col in ["n_mul_ct", "n_mul_const", "n_rot", "n_add", "n_sub", "n_neg"]:
        df[col] = df[col].fillna(0).astype(int)

    # Dedupe on (benchmark, method). Keep first occurrence.
    # Loader order (comparison CSVs first) means: when both a CSV and a
    # JSON source claim the same `(benchmark, method)`, the CSV row
    # wins. This is intentional — CSV rows carry the agreed-upon
    # cross-method comparison numbers.
    before = len(df)
    df = df.drop_duplicates(subset=["benchmark", "method"], keep="first")
    log.info("Deduped %d -> %d rows on (benchmark, method)", before, len(df))

    df = df[UNIFIED_COLS].reset_index(drop=True)
    return df


def main() -> int:
    """Entry point — load all sources, unify, write CSV, print summary.

    The loader order matters for `unify_and_filter`'s dedupe step:
    comparison CSVs go in first so their rows win on `(benchmark, method)`
    ties. GRPO CSVs come next, then fhe-agentic JSONs (which fill in
    methods like `codex_final` whose finest-grained data lives in JSON
    rather than CSV), and finally fhe-evolve JSONs.

    Output is written to `<repo>/data/unified_op_cost_dataset.csv`,
    where `<repo>` is computed from this script's location
    (`scripts/build_unified_dataset.py` -> parent.parent = repo root).

    Returns:
        Exit code: 0 on success, 1 if no sources could be loaded.

    Side effects:
        Writes `data/unified_op_cost_dataset.csv` and logs a per-method
        row count + mean/median execution time summary.
    """
    frames: List[pd.DataFrame] = []
    frames += load_comparison_csvs()
    frames += load_grpo_csvs()
    frames += load_fhe_agentic_sources()
    frames += load_fhe_evolve_sources()

    if not frames:
        log.error("No sources loaded. Aborting.")
        return 1

    unified = unify_and_filter(frames)

    # Output goes to `<repo>/data/unified_op_cost_dataset.csv`. The
    # `parent.parent` chain assumes this script lives at
    # `<repo>/scripts/build_unified_dataset.py`.
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "unified_op_cost_dataset.csv"
    unified.to_csv(out_path, index=False)
    log.info("Wrote %d rows to %s", len(unified), out_path)

    # Quick per-method summary
    # Logged for the operator's eyeball check — not consumed
    # programmatically. Sorted by row count so the most-populated
    # methods appear first.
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
    # `raise SystemExit(main())` is the idiomatic way to use a function's
    # return code as the process exit code; keeps `main` testable in
    # isolation without an `os._exit` side-effect.
    raise SystemExit(main())
