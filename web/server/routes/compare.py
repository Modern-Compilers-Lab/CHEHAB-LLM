"""Aggregated per-benchmark comparison data sourced from
``results/comparaisons_v2/2026-05-04/all_methods.csv`` plus the GRPO cached
opt-loop results.

Drives the web Compare page. We expose the CSV as a JSON object keyed by
benchmark name with a per-variant nested record so the frontend can render
a per-benchmark winner row across all variants of every method.
"""
import csv
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from ..config import RESULTS_DIR

router = APIRouter(prefix="/api/compare", tags=["compare"])

_COMPARE_CSV = RESULTS_DIR / "comparaisons_v2" / "2026-05-04" / "all_methods.csv"
# v1-cod-stable is the canonical GRPO run we surface on the Compare page.
# v2-cod-structural and v1-nocod also exist; the comparison-page Compare
# column always reads from the strongest cached run rather than asking the
# user to pick a GRPO variant inline. The benchmark count matches the other
# columns so rows line up.
_GRPO_COMPARE_JSON = RESULTS_DIR / "grpo" / "v1-cod-stable" / "opt_loop_multi.json"

# Map raw variant id in the CSV to the method-category id the frontend
# uses (matches the SolutionId / baseline keys in lib/types).
_VARIANT_TO_METHOD: dict[str, dict[str, str]] = {
    "egraph": {"method_id": "baseline-egraph", "method_label": "egraph"},
    "rl": {"method_id": "baseline-rl", "method_label": "RL"},
    # All five FHE-Agentic variants roll up to method_id="3-agentic". The
    # ``variant_label`` field lets the frontend name which variant won a
    # given benchmark.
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
    """Project a CSV row into the shape the Compare page expects."""
    return {
        "exec_ms": _safe_float(row.get("execution_time (s)")) is not None
        and _safe_float(row.get("execution_time (s)")) * 1000.0
        or None,
        "compile_s": _safe_float(row.get("compile_time (s)")),
        "mul_depth": _safe_int(row.get("Multplicative Depth")),
        "depth": _safe_int(row.get("Depth")),
        "noise_budget": _safe_int(row.get("Remaining_noise_budget")),
        "status": row.get("agent_status") or row.get("codegen_status"),
        "error": row.get("error") if row.get("error") and row.get("error") != "N/A" else None,
        "timed_out": (row.get("timed_out") or "0") != "0",
    }


@router.get("/all")
def all_results() -> dict[str, Any]:
    """Return per-benchmark per-variant rows sourced from all_methods.csv.

    Frontend uses this to build the "per-benchmark winner across method
    variants" comparison table. Variants outside the recognised set are
    dropped (e.g. error rows the CSV picked up from build logs)."""
    if not _COMPARE_CSV.exists():
        return {"benchmarks": [], "csv_path": str(_COMPARE_CSV), "error": "csv_missing"}

    by_bench: dict[str, dict[str, Any]] = {}
    with _COMPARE_CSV.open("r", encoding="utf-8", newline="") as f:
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
        "csv_path": str(_COMPARE_CSV),
    }


@router.get("/grpo")
def grpo_compare_results() -> dict[str, Any]:
    """Per-benchmark GRPO summary used by the Compare page.

    We surface ``initial_cost`` / ``final_cost`` / ``cost_delta`` /
    ``steps_taken`` / ``stopped_reason`` so the column has something to
    show alongside the other methods. GRPO does not run HE execution, so
    its score is the symbolic weighted-proxy cost rather than ms."""
    if not _GRPO_COMPARE_JSON.exists():
        return {"benchmarks": [], "source": str(_GRPO_COMPARE_JSON), "error": "missing"}
    try:
        with _GRPO_COMPARE_JSON.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return {"benchmarks": [], "source": str(_GRPO_COMPARE_JSON), "error": str(exc)}
    rows: list[dict[str, Any]] = []
    for entry in data.get("benchmarks", []):
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not name:
            continue
        rows.append(
            {
                "name": name,
                "initial_cost": entry.get("initial_cost"),
                "final_cost": entry.get("final_cost"),
                "cost_delta": entry.get("cost_delta"),
                "steps_taken": entry.get("steps_taken"),
                "stopped_reason": entry.get("stopped_reason"),
                "initial_expr": entry.get("initial_expr"),
                "final_expr": entry.get("final_expr"),
            }
        )
    return {"benchmarks": rows, "source": str(_GRPO_COMPARE_JSON)}
