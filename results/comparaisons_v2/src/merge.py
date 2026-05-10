"""Build all_methods.csv from per-method JSONs and legacy comparison CSVs.

Inputs:
  - registry.yaml (variant slug -> source paths)
  - per-method JSON / CSV files referenced by registry

Output:
  - <date>/all_methods.csv
  - <date>/raw_inputs/MANIFEST.txt  (sha256 of every source file used)

Run:
  python3 -m src.merge                # writes today's dated folder
  python3 -m src.merge --date 2026-05-02
  python3 -m src.merge --out-dir /abs/path
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import datetime as dt
from pathlib import Path

from .schema import (
    COLUMNS,
    NA,
    AGENT_STATUS_ALIASES,
    CODEGEN_OK,
    empty_row,
)

ROOT = Path(__file__).resolve().parent.parent
LEGACY_COLS = {
    # legacy column name -> v2 column name (None means same)
    "benchmark": "benchmark",
    "variant": "variant",
    "bench_name": "bench_name",
    "slot_count": "slot_count",
    "add": "add",
    "sub": "sub",
    "multiply_plain": "multiply_plain",
    "rotate_rows": "rotate_rows",
    "negate": "negate",
    "multiply": "multiply",
    "Depth": "Depth",
    "Multplicative Depth": "Multplicative Depth",
    "compile_time (s)": "compile_time (s)",
    "execution_time (s)": "execution_time (s)",
    "Remaining_noise_budget": "Remaining_noise_budget",
    "compile_samples": "compile_samples",
    "execution_samples": "execution_samples",
    "noise_samples": "noise_samples",
    "timed_out": "timed_out",
    "error": "error",
}


# -- helpers ----------------------------------------------------------------


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Manifest:
    """Tracks every source file used by the merge, organized by variant.

    Each entry knows: variant slug, role (e.g. `agent`, `metric_source`,
    `legacy_source`), original path, sha256, and where it should land inside
    `raw_inputs/by_variant/<slug>[/<sub_path>]/<role>.<ext>`.
    """

    def __init__(self):
        self.entries: list[dict] = []

    def add(self, *, slug: str, role: str, src: Path, sub_path: str = "") -> dict:
        snap_dir = f"by_variant/{slug}"
        if sub_path:
            snap_dir += f"/{sub_path}"
        snap_relpath = f"{snap_dir}/{role}{src.suffix}"
        entry = {
            "slug": slug,
            "role": role,
            "sub_path": sub_path,
            "src": src,
            "snap_relpath": snap_relpath,
            "sha256": sha256(src),
        }
        self.entries.append(entry)
        return entry

    def snapshot_all(self, raw_inputs_dir: Path) -> int:
        """Copy every recorded source into raw_inputs/<snap_relpath>. Returns
        count of files written.
        """
        import shutil
        n = 0
        for e in self.entries:
            dest = raw_inputs_dir / e["snap_relpath"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(e["src"], dest)
                n += 1
        return n

    def write_manifest_txt(self, raw_inputs_dir: Path) -> None:
        path = raw_inputs_dir / "MANIFEST.txt"
        # Group by slug for readability.
        by_slug: dict[str, list[dict]] = {}
        for e in self.entries:
            by_slug.setdefault(e["slug"], []).append(e)
        with open(path, "w") as f:
            f.write("# variant + role -> snapshot_path | sha256 | original_path\n\n")
            for slug in sorted(by_slug):
                f.write(f"[{slug}]\n")
                for e in sorted(by_slug[slug], key=lambda x: (x["sub_path"], x["role"])):
                    label = e["role"]
                    if e["sub_path"]:
                        label = f"{e['sub_path']}/{e['role']}"
                    f.write(
                        f"  {label:30s}  {e['snap_relpath']:80s}  "
                        f"{e['sha256']}  {e['src']}\n"
                    )
                f.write("\n")

    def write_readme(self, raw_inputs_dir: Path) -> None:
        slugs = sorted({e["slug"] for e in self.entries})
        with open(raw_inputs_dir / "README.md", "w") as f:
            f.write("# raw_inputs/\n\n")
            f.write("Verbatim copies of every source JSON/CSV used to build "
                    "this date's `all_methods.csv`. Frozen at merge time.\n\n")
            f.write("## Layout\n\n```\n")
            f.write("by_variant/\n")
            for slug in slugs:
                f.write(f"  {slug}/\n")
                ents = [e for e in self.entries if e["slug"] == slug]
                # subpaths first (e.g. seed_a/), then top-level roles
                for e in sorted(ents, key=lambda x: (x["sub_path"], x["role"])):
                    if e["sub_path"]:
                        f.write(f"    {e['sub_path']}/{e['role']}{e['src'].suffix}\n")
                    else:
                        f.write(f"    {e['role']}{e['src'].suffix}\n")
            f.write("```\n\n")
            f.write("## File roles\n\n")
            f.write("- `agent.json` — per-method agent's run output (the optimizer JSON).\n")
            f.write("- `metric_source.csv` — legacy comparison CSV that supplies the codegen-derived metric columns (compile/exec/noise) for this variant.\n")
            f.write("- `legacy_source.csv` — for baseline variants (egraph/rl/fhe_evolve), the legacy CSV is the primary source, not just metrics.\n")
            f.write("- `<seed_label>/<role>` — for merged variants (e.g. `opencode_kimi`), each seed gets its own subfolder.\n\n")
            f.write("`MANIFEST.txt` lists every file with its sha256 and the original path it was copied from.\n")


def resolve(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_yaml(path: Path) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def normalize_agent_status(s) -> str:
    if s is None:
        return "unknown"
    s = str(s).strip()
    if not s:
        return "unknown"
    return AGENT_STATUS_ALIASES.get(s, s)


# Markers indicating the agent's optimized_expression is truncated/placeholder
# rather than a real S-expression. These rows are physically beyond the model's
# output token budget — the agent couldn't fit the full expression. Tag with
# `agent_status=output_size_limit` so they don't pollute the failure worklist.
_TRUNCATION_MARKERS = (
    "...",  # ellipsis (covers `...`, `... [N elements total]`, etc.)
    "SEE_FILE",
    "FULL EXPRESSION IN",
    "SNIP",
    "[stored in",
    "[identical to",
    "[remaining",
    "[truncated",
    "elements total]",
    "continues for",
    "with same pattern",
    "<INPUT_EXPRESSION_PRESERVED_VERBATIM>",
)


def is_truncated_expression(expr: str) -> bool:
    """Return True if the expression looks truncated / placeholder-only.

    Two flavors detected:
      1. Explicit truncation markers (`SNIP`, `[truncated]`, `... [N elements
         total]`, etc.).
      2. Unbalanced parentheses with at least one `(` more than `)` — the agent
         ran out of output budget mid-expression and lost the closing parens.
         A well-formed S-expression always has balanced parens.

    Empty expressions are NOT considered truncated (empty != truncated).
    """
    if not expr:
        return False
    for m in _TRUNCATION_MARKERS:
        if m in expr:
            return True
    open_parens = expr.count("(")
    close_parens = expr.count(")")
    if open_parens > close_parens:
        return True
    return False


def derive_codegen_status(error_str: str) -> str:
    """Inspect the error column from a legacy CSV row and classify."""
    if not error_str or error_str.strip() == "" or error_str.strip() == NA:
        return CODEGEN_OK
    e = error_str.lower()
    if "runtime_codegen_timeout" in e:
        return "runtime_codegen_timeout"
    if "no_expression_available" in e:
        return "no_expression_available"
    if "runtime_codegen_failed" in e:
        return "runtime_codegen_failed"
    if "missing_reference_vector_width" in e:
        return "missing_reference_vector_width"
    if "compile_failed" in e:
        return "compile_failed"
    return "error"


# -- adapters ---------------------------------------------------------------


def adapter_legacy_comparison_csv(slug: str, cfg: dict, manifest: Manifest, sub_path: str = "") -> list[dict]:
    """Read rows where row['variant'] == cfg['legacy_variant'] from a legacy CSV.

    When `intentionally_sparse: true` is set in the registry block, rows whose
    error indicates no real data (`no_expression_available`) are dropped — they
    were never meant to be part of this variant and would otherwise pollute the
    failure worklist. The padding step later fills them with
    `agent_status=intentionally_skipped`.
    """
    src = resolve(cfg["source"])
    legacy_variant = cfg["legacy_variant"]
    sparse = bool(cfg.get("intentionally_sparse", False))
    if not src.exists():
        print(f"  ! {slug}: missing source {src}", file=sys.stderr)
        return []
    entry = manifest.add(slug=slug, role="legacy_source", src=src, sub_path=sub_path)

    # Optional expression_source — a JSON that carries actual/optimized
    # expressions for this variant (e.g. fhe_evolve has its own per-method
    # JSON even though the codegen metrics live in the legacy CSV). Snapshot
    # it so the combined JSON output can pick up the expressions.
    if "expression_source" in cfg:
        expr_src = resolve(cfg["expression_source"])
        if expr_src.exists():
            manifest.add(slug=slug, role="expression_source",
                         src=expr_src, sub_path=sub_path)
        else:
            print(f"  ! {slug}: expression_source missing {expr_src}", file=sys.stderr)

    # Optional patches that override per-benchmark rows (same semantics as in
    # the agentic_json adapter).
    patch_index: dict[str, dict] = {}
    for patch_cfg in cfg.get("patches", []) or []:
        patch_src = resolve(patch_cfg["source"])
        target_variant = patch_cfg.get("variant", slug)
        if not patch_src.exists():
            print(f"  ! {slug}: patch missing {patch_src}", file=sys.stderr)
            continue
        manifest.add(slug=slug, role=f"patch__{patch_cfg.get('label','default')}",
                     src=patch_src, sub_path=sub_path)
        with open(patch_src) as f:
            for r in csv.DictReader(f):
                if r.get("variant") != target_variant:
                    continue
                patch_index[r["benchmark"]] = r

    rows: list[dict] = []
    with open(src) as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("variant") != legacy_variant:
                continue
            if sparse and "no_expression_available" in (r.get("error") or ""):
                continue
            row = empty_row()
            for legacy_col, v2_col in LEGACY_COLS.items():
                if legacy_col in r:
                    row[v2_col] = r[legacy_col] if r[legacy_col] != "" else NA
            row["variant"] = slug  # re-tag with v2 slug
            row["source_path"] = "raw_inputs/" + entry["snap_relpath"]
            row["source_sha256"] = entry["sha256"]
            row["agent_status"] = NA  # legacy CSV doesn't carry agent status

            # Apply patch override for this benchmark, if any. A patch row's
            # values replace whatever the legacy CSV provided.
            patched = patch_index.get(row["benchmark"])
            if patched:
                for legacy_col, v2_col in LEGACY_COLS.items():
                    if v2_col in (
                        "benchmark", "variant", "agent_status", "codegen_status",
                        "source_path", "source_sha256",
                    ):
                        continue
                    if legacy_col in patched:
                        v = patched[legacy_col]
                        row[v2_col] = v if v != "" else NA
                if "error" in patched:
                    row["error"] = patched["error"] if patched["error"] != "" else NA
            row["codegen_status"] = derive_codegen_status(row.get("error", ""))
            rows.append(row)
    return rows


def adapter_agentic_json(slug: str, cfg: dict, manifest: Manifest, sub_path: str = "") -> list[dict]:
    """Read agent-side data from the per-method JSON, optionally joined with a
    legacy CSV that supplies codegen-derived metrics for the same benchmarks.

    The merger-bug fix lives here: if the JSON has a non-empty optimized
    expression but the legacy CSV says `no_expression_available`, we override
    the codegen_status to `merger_bug__expression_present`.
    """
    src = resolve(cfg["source"])
    if not src.exists():
        print(f"  ! {slug}: missing source {src}", file=sys.stderr)
        return []
    agent_entry = manifest.add(slug=slug, role="agent", src=src, sub_path=sub_path)
    items = json.load(open(src))

    # Optional legacy CSV providing metric columns (compile_time, execution_time, etc.)
    metric_index: dict[str, dict] = {}
    if "metric_source" in cfg:
        metric_src = resolve(cfg["metric_source"])
        if metric_src.exists():
            manifest.add(slug=slug, role="metric_source", src=metric_src, sub_path=sub_path)
            with open(metric_src) as f:
                reader = csv.DictReader(f)
                target_v = cfg.get("metric_legacy_variant")
                for r in reader:
                    if target_v and r.get("variant") != target_v:
                        continue
                    metric_index[r["benchmark"]] = r
        else:
            print(f"  ! {slug}: metric_source missing {metric_src}", file=sys.stderr)

    # Optional patch CSVs that override metric_source per benchmark. Used to
    # repair specific rows (e.g. merger_bug recovery) without re-running the
    # whole upstream merger. A patch row wins if any of its metric columns is
    # non-empty for the matching (variant, benchmark).
    patch_index: dict[str, dict] = {}
    for patch_cfg in cfg.get("patches", []) or []:
        patch_src = resolve(patch_cfg["source"])
        target_variant = patch_cfg.get("variant", slug)
        if not patch_src.exists():
            print(f"  ! {slug}: patch missing {patch_src}", file=sys.stderr)
            continue
        manifest.add(slug=slug, role=f"patch__{patch_cfg.get('label','default')}",
                     src=patch_src, sub_path=sub_path)
        with open(patch_src) as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("variant") != target_variant:
                    continue
                patch_index[r["benchmark"]] = r

    seen: set[str] = set()
    rows: list[dict] = []
    for item in items:
        bench = item.get("benchmark_name", "?")
        # Some JSONs (codex v3) duplicate benchmarks; keep the first.
        if bench in seen:
            continue
        seen.add(bench)
        row = empty_row()
        row["benchmark"] = bench
        row["variant"] = slug
        row["source_path"] = "raw_inputs/" + agent_entry["snap_relpath"]
        row["source_sha256"] = agent_entry["sha256"]
        row["agent_status"] = normalize_agent_status(item.get("status"))

        metrics = (item.get("metrics") or {}).get("symbolic") or {}
        after = metrics.get("after") or {}
        exec_after = (
            ((item.get("metrics") or {}).get("execution") or {}).get("after") or {}
        )

        def _scalar(v):
            return v if v not in (None, "") else None

        # Symbolic depth columns: backfilled from agent JSON since they don't
        # require a codegen run. Legacy CSV usually leaves these N/A even for
        # successful agentic rows; the agent reported them, so we surface them.
        agent_depth = _scalar(after.get("expression_depth"))
        agent_mdepth = _scalar(after.get("multiplicative_depth"))
        # Execution metrics: same idea, but for variants whose JSON already
        # captured codegen-timing (e.g. fhe-evolve runs the FHE compiler in
        # the loop). We expose them when no metric_source CSV provides them.
        agent_exec_ms = _scalar(exec_after.get("execution_time_ms"))
        agent_noise = _scalar(exec_after.get("remaining_noise_budget"))

        # Pull metrics from the legacy CSV if a row exists.
        m = metric_index.get(bench)
        if m:
            for legacy_col, v2_col in LEGACY_COLS.items():
                if v2_col in (
                    "benchmark", "variant", "agent_status", "codegen_status",
                    "source_path", "source_sha256",
                ):
                    continue
                if legacy_col in m and m[legacy_col] != "":
                    row[v2_col] = m[legacy_col]
            row["codegen_status"] = derive_codegen_status(row.get("error", ""))
        else:
            row["codegen_status"] = CODEGEN_OK if row["agent_status"] == "completed" else NA

        # Apply patch override if present. A patch row is authoritative — every
        # column it carries replaces whatever metric_source provided, including
        # an empty `error` column (which means "the recovery saw no error and
        # the legacy CSV's old error string should be cleared"). We then
        # re-derive codegen_status from the new error column.
        patched = patch_index.get(bench)
        if patched:
            for legacy_col, v2_col in LEGACY_COLS.items():
                if v2_col in (
                    "benchmark", "variant", "agent_status", "codegen_status",
                    "source_path", "source_sha256",
                ):
                    continue
                if legacy_col in patched:  # column present in patch CSV header
                    v = patched[legacy_col]
                    row[v2_col] = v if v != "" else NA
            # Clear the error explicitly: a successful recovery has empty error.
            if "error" in patched:
                row["error"] = patched["error"] if patched["error"] != "" else NA
            row["codegen_status"] = derive_codegen_status(row.get("error", ""))

        # Backfill symbolic depth columns from agent JSON if the legacy CSV
        # left them N/A (or there was no metric_source).
        if row.get("Depth", NA) == NA and agent_depth is not None:
            row["Depth"] = agent_depth
        if row.get("Multplicative Depth", NA) == NA and agent_mdepth is not None:
            row["Multplicative Depth"] = agent_mdepth
        # Backfill execution metrics from agent JSON. Convert ms->s for
        # `execution_time (s)` to match the legacy CSV unit.
        if row.get("execution_time (s)", NA) == NA and agent_exec_ms is not None:
            row["execution_time (s)"] = agent_exec_ms / 1000.0
        if row.get("Remaining_noise_budget", NA) == NA and agent_noise is not None:
            row["Remaining_noise_budget"] = agent_noise

        expr = item.get("expressions") or {}
        opt = (expr.get("optimized_expression") or "").strip()
        actual = (expr.get("actual_expression") or "").strip()

        # Output-size-limit detection runs FIRST. If the agent's expression
        # is truncated/malformed AND the codegen failed, the row is unfixable
        # without a runner-side change — we shouldn't bother retagging it as
        # merger_bug (which implies "rerunable codegen" and would be wrong).
        if (
            row.get("codegen_status") in (
                "runtime_codegen_failed",
                "runtime_codegen_timeout",
                "no_expression_available",
            )
            and (is_truncated_expression(opt) or is_truncated_expression(actual))
        ):
            row["agent_status"] = "output_size_limit"

        # Empty-expression overrun: the agent emitted invalid JSON (or no
        # JSON at all) on a large benchmark, so both expressions are empty.
        # On slot ≥ 16 this is almost always an output-token-budget overrun
        # (the model couldn't fit the full response). For smaller benchmarks
        # we leave `invalid_json_response` alone so the row stays actionable
        # as `rerun_agent`.
        if (
            row.get("agent_status") == "invalid_json_response"
            and not opt
            and not actual
        ):
            try:
                slot = int(row.get("slot_count", "0") or "0")
            except (ValueError, TypeError):
                slot = 0
            if slot >= 16:
                row["agent_status"] = "output_size_limit"

        # Merger-bug detection runs AFTER. Tags rows where the legacy CSV
        # missed an expression that the agent did produce — codegen rerun
        # against the agent JSON's expression should succeed.
        if row["codegen_status"] == "no_expression_available" and opt:
            row["codegen_status"] = "merger_bug__expression_present"

        rows.append(row)
    return rows


def adapter_agentic_json_merged(slug: str, cfg: dict, manifest: Manifest, sub_path: str = "") -> list[dict]:
    """Produce one row per benchmark by picking the best across multiple seeds.

    Selection rule, per benchmark:
      1. If exactly one seed has agent_status in {completed, no_more_actions},
         take that seed.
      2. If multiple do, pick the one with the lowest `multiply` op count.
         Tie-break on lowest `Multplicative Depth`, then `execution_time (s)`.
      3. If none do, take the first seed and tag agent_status=`all_seeds_failed`.

    Each seed's data is fetched via the existing agentic_json adapter, so
    metric_source / metric_legacy_variant work the same way per seed.
    """
    seeds = cfg.get("seeds", [])
    if not seeds:
        print(f"  ! {slug}: no seeds configured", file=sys.stderr)
        return []

    # Run agentic_json for each seed; record manifest under
    # by_variant/<slug>/<seed_label>/{agent,metric_source}.{json,csv}.
    seed_rows: list[list[dict]] = []
    for seed in seeds:
        seed_cfg = dict(seed)
        label = seed.get("label", "")
        rs = adapter_agentic_json(slug, seed_cfg, manifest, sub_path=label)
        seed_rows.append(rs)

    # Index per (seed_idx, benchmark)
    by_bench: dict[str, list[dict | None]] = {}
    all_benches: set[str] = set()
    for i, rs in enumerate(seed_rows):
        for r in rs:
            all_benches.add(r["benchmark"])
            by_bench.setdefault(r["benchmark"], [None] * len(seed_rows))
            by_bench[r["benchmark"]][i] = r

    NON_FAIL = {"completed", "no_more_actions"}

    def sortkey(r: dict) -> tuple:
        def _f(x):
            try:
                return float(x)
            except (TypeError, ValueError):
                return float("inf")
        return (_f(r.get("multiply")), _f(r.get("Multplicative Depth")), _f(r.get("execution_time (s)")))

    # Optional patches at the merged-variant level (apply AFTER best-of pick).
    patch_index: dict[str, dict] = {}
    for patch_cfg in cfg.get("patches", []) or []:
        patch_src = resolve(patch_cfg["source"])
        target_variant = patch_cfg.get("variant", slug)
        if not patch_src.exists():
            print(f"  ! {slug}: patch missing {patch_src}", file=sys.stderr)
            continue
        manifest.add(slug=slug, role=f"patch__{patch_cfg.get('label','default')}",
                     src=patch_src, sub_path="")
        with open(patch_src) as f:
            for r in csv.DictReader(f):
                if r.get("variant") != target_variant:
                    continue
                patch_index[r["benchmark"]] = r

    rows: list[dict] = []
    for bench in sorted(all_benches):
        candidates = [r for r in by_bench[bench] if r is not None]
        if not candidates:
            continue
        non_fail = [r for r in candidates if r.get("agent_status") in NON_FAIL]
        if non_fail:
            winner = min(non_fail, key=sortkey)
        elif all(r.get("agent_status") == "output_size_limit" for r in candidates):
            # All seeds truncated — keep the size-limit tag rather than
            # demoting it to all_seeds_failed.
            winner = dict(candidates[0])
            winner["agent_status"] = "output_size_limit"
        else:
            winner = candidates[0]
            winner = dict(winner)
            winner["agent_status"] = "all_seeds_failed"
        winner = dict(winner)
        winner["variant"] = slug

        # Apply patch override on the winner (same semantics as elsewhere).
        patched = patch_index.get(bench)
        if patched:
            for legacy_col, v2_col in LEGACY_COLS.items():
                if v2_col in (
                    "benchmark", "variant", "agent_status", "codegen_status",
                    "source_path", "source_sha256",
                ):
                    continue
                if legacy_col in patched:
                    v = patched[legacy_col]
                    winner[v2_col] = v if v != "" else NA
            if "error" in patched:
                winner["error"] = patched["error"] if patched["error"] != "" else NA
            winner["codegen_status"] = derive_codegen_status(winner.get("error", ""))

        rows.append(winner)
    return rows


ADAPTERS = {
    "agentic_json": adapter_agentic_json,
    "legacy_comparison_csv": adapter_legacy_comparison_csv,
    "agentic_json_merged": adapter_agentic_json_merged,
}


# -- main -------------------------------------------------------------------


def build(out_dir: Path) -> None:
    registry = load_yaml(ROOT / "registry.yaml")
    variants = registry["variants"]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_inputs = out_dir / "raw_inputs"
    # Wipe previous raw_inputs so renames in registry don't leave orphans.
    if raw_inputs.exists():
        import shutil
        shutil.rmtree(raw_inputs)
    raw_inputs.mkdir(parents=True)
    manifest = Manifest()

    all_rows: list[dict] = []
    summary: list[tuple[str, int]] = []
    for slug, cfg in variants.items():
        kind = cfg.get("kind")
        if kind not in ADAPTERS:
            print(f"  ! {slug}: unknown kind {kind}, skipping", file=sys.stderr)
            continue
        rows = ADAPTERS[kind](slug, cfg, manifest)
        all_rows.extend(rows)
        summary.append((slug, len(rows)))
        print(f"  {slug:40s} {len(rows):4d} rows")

    # Pad missing benchmarks per variant. The canonical benchmark set is the
    # union across all variants; any variant missing some benchmarks gets
    # placeholder rows tagged `agent_status=did_not_run` (unless the variant
    # is `intentionally_sparse: true` in registry.yaml, in which case the
    # missing benchmarks are tagged `intentionally_skipped` and excluded from
    # failures.csv).
    canonical = sorted({r["benchmark"] for r in all_rows})
    by_variant: dict[str, set[str]] = {}
    for r in all_rows:
        by_variant.setdefault(r["variant"], set()).add(r["benchmark"])
    pad_count = 0
    skipped_count = 0
    for slug in by_variant:
        sparse = bool(variants.get(slug, {}).get("intentionally_sparse", False))
        pad_status = "intentionally_skipped" if sparse else "did_not_run"
        gap = sorted(set(canonical) - by_variant[slug])
        for bench in gap:
            row = empty_row()
            row["benchmark"] = bench
            row["variant"] = slug
            row["agent_status"] = pad_status
            row["codegen_status"] = NA
            all_rows.append(row)
            if sparse:
                skipped_count += 1
            else:
                pad_count += 1
    if pad_count:
        print(f"  padded {pad_count} did_not_run placeholder rows")
    if skipped_count:
        print(f"  padded {skipped_count} intentionally_skipped rows (sparse variants)")

    # Write all_methods.csv
    out_csv = out_dir / "all_methods.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in all_rows:
            w.writerow({c: r.get(c, NA) for c in COLUMNS})
    print(f"\nwrote {out_csv}  ({len(all_rows)} rows, {len(variants)} variants)")

    # Snapshot every source file under raw_inputs/by_variant/<slug>/...
    snapped = manifest.snapshot_all(raw_inputs)
    manifest.write_manifest_txt(raw_inputs)
    manifest.write_readme(raw_inputs)
    print(
        f"wrote {raw_inputs}/  "
        f"({len(manifest.entries)} files registered, {snapped} snapshotted)"
    )

    # all_methods_with_expressions.json — combined view: every CSV row + the
    # actual/optimized expression pulled from the agent JSON it was sourced
    # from. Variants whose source is a legacy CSV (egraph/rl/fhe_evolve) have
    # `expressions: null` since the legacy CSV doesn't carry expressions.
    write_all_methods_with_expressions(out_dir, all_rows)


def write_all_methods_with_expressions(out_dir: Path, all_rows: list[dict]) -> None:
    """Emit a combined JSON: per-row CSV columns + the matching agent/legacy
    JSON's `expressions` block (and a few extra agent metadata fields).

    Sources for expressions, in order of preference:
      1. The row's `source_path` if it ends in `agent.json` (agentic variants).
      2. `raw_inputs/by_variant/<slug>/expression_source.json` if the variant
         declared `expression_source` in registry.yaml (e.g. fhe_evolve).

    Variants without either (egraph, rl) end up with `expressions: null` —
    those compute their expressions at codegen runtime and don't persist them.
    """
    json_cache: dict[Path, dict[str, dict]] = {}

    def index_json(path: Path) -> dict[str, dict]:
        if path in json_cache:
            return json_cache[path]
        try:
            items = json.loads(path.read_text())
        except (json.JSONDecodeError, ValueError):
            json_cache[path] = {}
            return json_cache[path]
        idx: dict[str, dict] = {}
        for it in items if isinstance(items, list) else []:
            bench = it.get("benchmark_name")
            if bench and bench not in idx:
                idx[bench] = it
        json_cache[path] = idx
        return idx

    def lookup(row: dict) -> tuple[dict | None, str]:
        """Return (matched JSON entry, source-kind label) or (None, '')."""
        slug = row.get("variant", "")
        bench = row.get("benchmark", "")
        # Path 1: source_path is an agent.json
        sp = row.get("source_path", "") or ""
        if sp.endswith("agent.json"):
            full = out_dir / sp
            if full.exists():
                got = index_json(full).get(bench)
                if got:
                    return got, "agent_json"
        # Path 2: expression_source declared in registry — look for the
        # snapshot at raw_inputs/by_variant/<slug>/expression_source.json
        # (or under sub-folders for merged variants).
        for cand in [
            out_dir / "raw_inputs" / "by_variant" / slug / "expression_source.json",
            out_dir / "raw_inputs" / "by_variant" / slug / "seed_a" / "expression_source.json",
            out_dir / "raw_inputs" / "by_variant" / slug / "seed_b" / "expression_source.json",
        ]:
            if cand.exists():
                got = index_json(cand).get(bench)
                if got:
                    return got, "expression_source_json"
        return None, ""

    combined: list[dict] = []
    src_kind_counts: dict[str, int] = {}
    for r in all_rows:
        entry = dict(r)  # all CSV fields
        item, kind = lookup(r)
        src_kind_counts[kind or "none"] = src_kind_counts.get(kind or "none", 0) + 1
        if item is None:
            entry["expressions"] = None
            entry["agent_meta"] = None
        else:
            entry["expressions"] = item.get("expressions") or None
            entry["agent_meta"] = {
                "schema_version": item.get("schema_version"),
                "run_utc": item.get("run_utc"),
                "attempts": item.get("attempts"),
                "elapsed_seconds": item.get("elapsed_seconds"),
                "metrics": item.get("metrics"),
                "expression_source_kind": kind,
            }
        combined.append(entry)

    out_path = out_dir / "all_methods_with_expressions.json"
    out_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n")
    n_with_expr = sum(1 for e in combined if e["expressions"])
    print(
        f"wrote {out_path}  ({len(combined)} rows, "
        f"{n_with_expr} with expressions, {len(combined) - n_with_expr} without)\n"
        f"  expression source breakdown: {src_kind_counts}"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=dt.date.today().isoformat())
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / args.date)
    build(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
