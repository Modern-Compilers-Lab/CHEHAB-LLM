import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from ..config import SOLUTION_SOURCES

router = APIRouter(prefix="/api", tags=["benchmarks"])


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def _benchmark_summary(entry: dict[str, Any]) -> dict[str, Any]:
    metrics = entry.get("metrics", {})
    sym_after = metrics.get("symbolic", {}).get("after", {}) or {}
    exec_after = metrics.get("execution", {}).get("after", {}) or {}
    sym_before = metrics.get("symbolic", {}).get("before", {}) or {}
    exec_before = metrics.get("execution", {}).get("before", {}) or {}
    fhe = entry.get("fhe_evolve_metrics", {}) or {}
    return {
        "name": entry.get("benchmark_name"),
        "status": entry.get("status"),
        "elapsed_seconds": entry.get("elapsed_seconds"),
        "expression": (entry.get("expressions") or {}).get("actual_expression") or None,
        "combined_score": fhe.get("combined_score"),
        "mul_depth_after": sym_after.get("multiplicative_depth"),
        "mul_depth_before": sym_before.get("multiplicative_depth"),
        "total_ops_after": sym_after.get("total_operations"),
        "total_ops_before": sym_before.get("total_operations"),
        "exec_ms_after": exec_after.get("execution_time_ms"),
        "exec_ms_before": exec_before.get("execution_time_ms"),
        "noise_after": exec_after.get("remaining_noise_budget"),
        "noise_before": exec_before.get("remaining_noise_budget"),
    }


@router.get("/benchmarks")
def list_benchmarks() -> dict[str, Any]:
    """Return benchmarks grouped by solution."""
    result: dict[str, Any] = {}
    for solution_id, cfg in SOLUTION_SOURCES.items():
        if "aggregated" not in cfg:
            continue
        path = cfg["aggregated"]
        if not path.exists() or path.suffix != ".json":
            continue
        entries = _load_json(path)
        result[solution_id] = [_benchmark_summary(e) for e in entries if e.get("benchmark_name")]
    return result


@router.get("/results/{solution}/{benchmark}")
def get_result(solution: str, benchmark: str) -> dict[str, Any]:
    cfg = SOLUTION_SOURCES.get(solution)
    if not cfg or "aggregated" not in cfg:
        raise HTTPException(status_code=404, detail=f"Unknown solution {solution}")
    entries = _load_json(cfg["aggregated"])
    for e in entries:
        if e.get("benchmark_name") == benchmark:
            return e
    raise HTTPException(status_code=404, detail=f"Benchmark {benchmark} not found for {solution}")


@router.get("/results/{solution}")
def get_all_results(solution: str) -> list[dict[str, Any]]:
    cfg = SOLUTION_SOURCES.get(solution)
    if not cfg or "aggregated" not in cfg:
        raise HTTPException(status_code=404, detail=f"Unknown solution {solution}")
    return _load_json(cfg["aggregated"])
