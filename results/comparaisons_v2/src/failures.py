"""Derive failures.csv — the worklist of benchmarks that need attention.

A row enters failures.csv iff it represents real, actionable trouble. Per the
project rule, `no_more_actions` is NOT a failure (the agent legitimately
stopped), so it never lands here.

Run:
  python3 -m src.failures                # uses today's dated folder
  python3 -m src.failures --date 2026-05-02
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path

from .merge import load_yaml
from .schema import COLUMNS, NA

ROOT = Path(__file__).resolve().parent.parent

# Statuses that should NOT appear in failures.csv.
# - `intentionally_skipped`: variants run on a subset by design (registry: `intentionally_sparse: true`).
# - `output_size_limit`: agent's optimized expression exceeded the model's
#   output token budget; not actionable without a runner-side change.
AGENT_NON_FAILURE = {
    "completed", "no_more_actions",
    "intentionally_skipped", "output_size_limit",
    NA,
}
CODEGEN_NON_FAILURE = {"ok", NA}

ACTIONABLE_AGENT = {
    "invalid_json_response",
    "invalid_expression",
    "unknown",
    "error",
    "did_not_run",
    "all_seeds_failed",
}
ACTIONABLE_CODEGEN = {
    "runtime_codegen_failed",
    "runtime_codegen_timeout",
    "no_expression_available",
    "merger_bug__expression_present",
    "missing_reference_vector_width",
    "compile_failed",
    "error",
}


def suggest_action(agent_status: str, codegen_status: str) -> str:
    if codegen_status == "merger_bug__expression_present":
        return "merger_bug__no_rerun"
    if codegen_status == "runtime_codegen_timeout":
        return "rerun_with_higher_timeout"
    if codegen_status == "runtime_codegen_failed":
        return "needs_codegen_fix__then_rerun"
    if codegen_status == "missing_reference_vector_width":
        return "fix_benchmark_definition"
    if codegen_status == "compile_failed":
        return "vectorizer_setup_issue"
    if codegen_status == "no_expression_available":
        return "rerun_agent"
    if agent_status == "did_not_run":
        return "run_agent"
    if agent_status == "all_seeds_failed":
        return "rerun_agent__all_seeds_failed"
    if agent_status == "invalid_json_response":
        return "rerun_agent__check_prompt"
    if agent_status == "invalid_expression":
        return "rerun_agent"
    if agent_status == "unknown":
        return "rerun_agent"
    return "investigate"


def is_failure(row: dict, accepted_variants: set[str]) -> bool:
    a = row.get("agent_status", NA)
    c = row.get("codegen_status", NA)
    if a == "intentionally_skipped":
        return False  # sparse variant, deliberate skip — never a failure
    if a == "output_size_limit":
        return False  # agent ran out of output budget; codegen failure is
                      # downstream of that, not actionable without a runner change
    if row["variant"] in accepted_variants:
        return False  # variant flagged `accepted_failures: true` in registry
    return (a in ACTIONABLE_AGENT) or (c in ACTIONABLE_CODEGEN)


def build(out_dir: Path) -> int:
    src = out_dir / "all_methods.csv"
    if not src.exists():
        raise SystemExit(f"missing {src} — run merge first")
    rows = list(csv.DictReader(open(src)))

    registry = load_yaml(ROOT / "registry.yaml")
    accepted = {
        slug for slug, cfg in registry["variants"].items()
        if cfg.get("accepted_failures", False)
    }

    fail_rows = [r for r in rows if is_failure(r, accepted)]
    out_cols = [
        "benchmark",
        "variant",
        "agent_status",
        "codegen_status",
        "error",
        "suggested_action",
        "source_path",
    ]
    out = out_dir / "failures.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        for r in fail_rows:
            w.writerow({
                "benchmark": r["benchmark"],
                "variant": r["variant"],
                "agent_status": r["agent_status"],
                "codegen_status": r["codegen_status"],
                "error": r.get("error", NA),
                "suggested_action": suggest_action(r["agent_status"], r["codegen_status"]),
                "source_path": r["source_path"],
            })
    print(f"wrote {out}  ({len(fail_rows)} failures of {len(rows)} rows)")

    # Per-variant summary
    from collections import Counter
    by_variant = Counter(r["variant"] for r in fail_rows)
    if by_variant:
        print("\nfailures per variant:")
        for v, n in sorted(by_variant.items(), key=lambda x: -x[1]):
            print(f"  {v:40s} {n:4d}")
    return len(fail_rows)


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
