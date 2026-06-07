"""Aggregated per-benchmark comparison data sourced from
``results/comparaisons_v2/2026-05-04/all_methods.csv`` plus the GRPO cached
opt-loop results.

Drives the web Compare page. We expose the CSV as a JSON object keyed by
benchmark name with a per-variant nested record so the frontend can render
a per-benchmark winner row across all variants of every method.
"""
import csv
import json
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from ..config import RESULTS_DIR

# full_comparison_2026-05-11.csv carries some very long expression columns;
# the stdlib csv module defaults to a 128 KB field cap which trips on them.
csv.field_size_limit(sys.maxsize)

router = APIRouter(prefix="/api/compare", tags=["compare"])

# Compare-page primary source. The 2026-05-11 sweep folds every method
# (egraph, rl, agentic*, grpo*, fhe_evolve*) into a single CSV with the
# same column schema as the legacy all_methods.csv. We fall back to the
# legacy file if the newer one isn't on disk.
_COMPARE_CSV_CANDIDATES = [
    RESULTS_DIR / "full_comparison_2026-05-11.csv",
    RESULTS_DIR / "comparaisons_v2" / "2026-05-04" / "all_methods.csv",
]


def _compare_csv() -> Path | None:
    for p in _COMPARE_CSV_CANDIDATES:
        if p.exists():
            return p
    return None


# Pre-baked egraph + RL optimized expressions. Same array shape per
# benchmark: {original, egraph_optimized, rl_optimized, ...}. Surfaced to
# the frontend so the Compare cards show expressions for these baselines
# instead of "not cached".
_RL_EGRAPH_EXPRESSIONS = RESULTS_DIR / "optimized_expressions_RL_egraph.json"

# Per-variant GRPO opt-loop sources (used to pick best across cot/nocot/v1/v2
# for the GRPO column).
_GRPO_VARIANT_SOURCES: list[tuple[str, str, Path]] = [
    ("v1-cod-stable", "V1 CoT", RESULTS_DIR / "grpo" / "v1-cod-stable" / "opt_loop_multi.json"),
    ("v2-cod-structural", "V2 CoT", RESULTS_DIR / "grpo" / "v2-cod-structural" / "opt_loop_multi.json"),
    ("v1-nocod", "V1 No-CoT", RESULTS_DIR / "grpo" / "v1-nocod" / "opt_loop_multi.json"),
]

# Map raw variant id in the CSV to the method-category id the frontend
# uses. Covers both the legacy all_methods.csv naming
# (``claude_sonnet__real_execution`` etc.) and the new 2026-05-11
# naming (``agentic_real_execution``, ``grpo_v1_cod_stable``, etc.).
_VARIANT_TO_METHOD: dict[str, dict[str, str]] = {
    "egraph": {"method_id": "baseline-egraph", "method_label": "egraph"},
    "rl": {"method_id": "baseline-rl", "method_label": "RL"},
    # --- FHE-Agentic (legacy + new naming) -------------------------------
    "claude_sonnet__real_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Sonnet 4.6 (with HE exec)",
    },
    "claude_sonnet__without_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Sonnet 4.6 (no HE exec)",
    },
    "haiku__without_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Haiku 4.5 (no HE exec)",
    },
    "codex__v3": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Codex 5.3 (with HE exec)",
    },
    "opencode_kimi": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Kimi K2 (with HE exec)",
    },
    # new naming from full_comparison_2026-05-11.csv
    "agentic_real_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Sonnet 4.6 (with HE exec)",
    },
    "agentic_without_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Sonnet 4.6 (no HE exec)",
    },
    "agentic_codex_real_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Codex 5.3 (with HE exec)",
    },
    "agentic_codex_without_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Codex 5.3 (no HE exec)",
    },
    "agentic_haiku_without_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Haiku 4.5 (no HE exec)",
    },
    "agentic_opencode_real_execution": {
        "method_id": "3-agentic",
        "method_label": "FHE-Agentic",
        "variant_label": "Kimi K2 (with HE exec)",
    },
    # --- GRPO ----------------------------------------------------------
    "grpo_v1_cod_stable": {
        "method_id": "2-grpo",
        "method_label": "GRPO",
        "variant_label": "V1 CoT",
    },
    "grpo_v1_nocod": {
        "method_id": "2-grpo",
        "method_label": "GRPO",
        "variant_label": "V1 No-CoT",
    },
    "grpo_v2_cod_structural": {
        "method_id": "2-grpo",
        "method_label": "GRPO",
        "variant_label": "V2 CoT",
    },
    # --- FHE-Evolve ----------------------------------------------------
    "fhe_evolve_v1": {
        "method_id": "4-evolve",
        "method_label": "FHE-Evolve",
        "variant_label": "Scalar",
    },
    "fhe_evolve_v2_c3": {
        "method_id": "4-evolve",
        "method_label": "FHE-Evolve",
        "variant_label": "MOQD reflection",
    },
    "fhe_evolve_v2_c4": {
        "method_id": "4-evolve",
        "method_label": "FHE-Evolve",
        "variant_label": "MOQD reflection + stagnation",
    },
    "fhe_evolve_v2_c5": {
        "method_id": "4-evolve",
        "method_label": "FHE-Evolve",
        "variant_label": "MOQD reflection + breakthrough",
    },
    "fhe_evolve_v2_c45": {
        "method_id": "4-evolve",
        "method_label": "FHE-Evolve",
        "variant_label": "MOQD reflection + stagnation + breakthrough",
    },
    "fhe_evolve_v2_c6": {
        "method_id": "4-evolve",
        "method_label": "FHE-Evolve",
        "variant_label": "MOQD reflection + skill memory",
    },
    "fhe_evolve_v2_c7": {
        "method_id": "4-evolve",
        "method_label": "FHE-Evolve",
        "variant_label": "MOQD full",
    },
}


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    f = _safe_float(value)
    return int(f) if f is not None else None


def _row_payload(row: dict[str, str]) -> dict[str, Any]:
    """Project a CSV row into the shape the Compare page expects.

    Surfaces every numeric column the CSV has so the Compare table can
    render the full per-method breakdown (operation counts, depth, etc.)
    rather than just the four headline metrics."""
    add_n = _safe_int(row.get("add"))
    sub_n = _safe_int(row.get("sub"))
    mul_p_n = _safe_int(row.get("multiply_plain"))
    rot_n = _safe_int(row.get("rotate_rows"))
    neg_n = _safe_int(row.get("negate"))
    mul_n = _safe_int(row.get("multiply"))
    parts = [v for v in (add_n, sub_n, mul_p_n, rot_n, neg_n, mul_n) if isinstance(v, int)]
    total_ops = sum(parts) if parts else None
    return {
        "exec_ms": _safe_float(row.get("execution_time (s)")) is not None
        and _safe_float(row.get("execution_time (s)")) * 1000.0
        or None,
        "compile_s": _safe_float(row.get("compile_time (s)")),
        "mul_depth": _safe_int(row.get("Multplicative Depth")),
        "depth": _safe_int(row.get("Depth")),
        "noise_budget": _safe_int(row.get("Remaining_noise_budget")),
        # Per-operation breakdown
        "ops_add": add_n,
        "ops_sub": sub_n,
        "ops_multiply_plain": mul_p_n,
        "ops_rotate": rot_n,
        "ops_negate": neg_n,
        "ops_multiply": mul_n,
        "total_ops": total_ops,
        # Repetition counts (number of samples averaged for each metric)
        "compile_samples": _safe_int(row.get("compile_samples")),
        "execution_samples": _safe_int(row.get("execution_samples")),
        "noise_samples": _safe_int(row.get("noise_samples")),
        "status": row.get("agent_status") or row.get("codegen_status"),
        "error": row.get("error") if row.get("error") and row.get("error") != "N/A" else None,
        "timed_out": (row.get("timed_out") or "0") != "0",
    }


def _load_egraph_rl_expressions() -> dict[str, dict[str, str | None]]:
    """Load the egraph + RL optimized expressions JSON, keyed by benchmark.

    Each entry yields {"egraph": str | None, "rl": str | None}. Missing
    JSON returns empty dict; benchmarks without entries get None."""
    if not _RL_EGRAPH_EXPRESSIONS.exists():
        return {}
    try:
        with _RL_EGRAPH_EXPRESSIONS.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, list):
        return {}
    out: dict[str, dict[str, str | None]] = {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        name = entry.get("benchmark")
        if not isinstance(name, str):
            continue
        out[name] = {
            "egraph": entry.get("egraph_optimized") if isinstance(entry.get("egraph_optimized"), str) else None,
            "rl": entry.get("rl_optimized") if isinstance(entry.get("rl_optimized"), str) else None,
        }
    return out


@router.get("/all")
def all_results() -> dict[str, Any]:
    """Return per-benchmark per-variant rows sourced from the comparison CSV.

    Frontend uses this to build the "per-benchmark winner across method
    variants" comparison table. Variants outside the recognised set are
    dropped (e.g. error rows the CSV picked up from build logs). Also
    surfaces egraph + RL optimized expressions from
    ``results/optimized_expressions_RL_egraph.json`` so the cards aren't
    stuck on the "not cached" placeholder for those baselines."""
    csv_path = _compare_csv()
    if csv_path is None:
        return {"benchmarks": [], "csv_path": None, "error": "csv_missing"}

    expressions = _load_egraph_rl_expressions()

    by_bench: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            variant = (row.get("variant") or "").strip()
            mapping = _VARIANT_TO_METHOD.get(variant)
            if mapping is None:
                continue  # skip noise / unknown variants
            bench = (row.get("benchmark") or "").strip()
            if not bench:
                continue
            entry = by_bench.setdefault(
                bench,
                {
                    "name": bench,
                    "bench_name": row.get("bench_name"),
                    "slot_count": _safe_int(row.get("slot_count")),
                    "variants": [],
                    # Pre-baked expressions for egraph + RL columns.
                    "egraph_expression": expressions.get(bench, {}).get("egraph"),
                    "rl_expression": expressions.get(bench, {}).get("rl"),
                },
            )
            entry["variants"].append(
                {
                    "variant_id": variant,
                    "method_id": mapping["method_id"],
                    "method_label": mapping["method_label"],
                    "variant_label": mapping.get("variant_label"),
                    **_row_payload(row),
                }
            )

    # Sort benchmarks alphabetically for stable output.
    benchmarks = [by_bench[k] for k in sorted(by_bench)]
    return {
        "benchmarks": benchmarks,
        "csv_path": str(csv_path),
    }


@router.get("/grpo")
def grpo_compare_results() -> dict[str, Any]:
    """Per-benchmark GRPO summary used by the Compare page.

    Reads v1-cod-stable, v2-cod-structural, and v1-nocod opt_loop_multi.json
    files. For each benchmark, picks the variant with the most negative
    ``cost_delta`` (largest absolute reduction). The Compare page surfaces
    which variant won via ``best_variant_id`` / ``best_variant_label``.

    GRPO does not run HE execution, so its score is the symbolic
    weighted-proxy cost rather than ms."""
    # Index every (variant, benchmark) by name.
    by_bench: dict[str, list[dict[str, Any]]] = {}
    sources_loaded: list[str] = []
    for variant_id, variant_label, source_path in _GRPO_VARIANT_SOURCES:
        if not source_path.exists():
            continue
        try:
            with source_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        sources_loaded.append(variant_id)
        for entry in data.get("benchmarks", []):
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not name:
                continue
            by_bench.setdefault(name, []).append(
                {
                    "variant_id": variant_id,
                    "variant_label": variant_label,
                    "initial_cost": entry.get("initial_cost"),
                    "final_cost": entry.get("final_cost"),
                    "cost_delta": entry.get("cost_delta"),
                    "steps_taken": entry.get("steps_taken"),
                    "stopped_reason": entry.get("stopped_reason"),
                    "initial_expr": entry.get("initial_expr"),
                    "final_expr": entry.get("final_expr"),
                }
            )

    # Pick best-per-benchmark by smallest (most negative) cost_delta. None /
    # missing deltas sort last.
    def _delta_key(c: dict[str, Any]) -> float:
        d = c.get("cost_delta")
        return float(d) if isinstance(d, (int, float)) else float("inf")

    rows: list[dict[str, Any]] = []
    for name in sorted(by_bench):
        candidates = by_bench[name]
        best = min(candidates, key=_delta_key)
        rows.append(
            {
                "name": name,
                "best_variant_id": best["variant_id"],
                "best_variant_label": best["variant_label"],
                "initial_cost": best["initial_cost"],
                "final_cost": best["final_cost"],
                "cost_delta": best["cost_delta"],
                "steps_taken": best["steps_taken"],
                "stopped_reason": best["stopped_reason"],
                "initial_expr": best["initial_expr"],
                "final_expr": best["final_expr"],
                "alternatives": [
                    {
                        "variant_id": c["variant_id"],
                        "variant_label": c["variant_label"],
                        "cost_delta": c["cost_delta"],
                    }
                    for c in candidates
                    if c["variant_id"] != best["variant_id"]
                ],
            }
        )
    return {"benchmarks": rows, "sources_loaded": sources_loaded}
