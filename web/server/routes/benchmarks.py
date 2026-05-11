import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from ..config import SOLUTION_SOURCES

router = APIRouter(prefix="/api", tags=["benchmarks"])


_AGENTIC_VARIANT_RE = "^(claude_with_exec|claude_no_exec|haiku_no_exec|codex_v3|codex_no_exec|kimi)$"


def _aggregated_path(
    solution: str,
    version: str | None,
    config: str | None = None,
) -> Path | None:
    """Resolve the aggregated results path for a solution, optionally
    version- and config-scoped (currently only meaningful for ``4-evolve``).

    Resolution order, most-specific first:
        aggregated_<version>_<config>   (e.g. aggregated_v2_c4)
        aggregated_<version>            (e.g. aggregated_v1)
        aggregated                      (default)
    """
    cfg = SOLUTION_SOURCES.get(solution)
    if not cfg:
        return None
    if version and config:
        key = f"aggregated_{version}_{config}"
        if key in cfg:
            return cfg[key]
    if version:
        key = f"aggregated_{version}"
        if key in cfg:
            return cfg[key]
    return cfg.get("aggregated")


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def _agentic_variant_results(variant_id: str) -> list[dict[str, Any]]:
    """Load per-benchmark agentic results for *variant_id*.

    Two shapes are supported:
      * ``aggregated`` (claude variants): a single JSON list at
        ``<aggregated>``, one entry per benchmark.
      * ``logs_dir`` (codex / haiku / kimi): a directory with one subdir
        per benchmark, each containing ``agent.json``.

    Returns an empty list when neither source is available."""
    cfg = SOLUTION_SOURCES.get("3-agentic", {})
    variants = cfg.get("variants", {})
    var = variants.get(variant_id)
    if var is None:
        return []
    aggregated = var.get("aggregated")
    if aggregated is not None and Path(aggregated).exists():
        return _load_json(Path(aggregated))
    logs_dir = var.get("logs_dir")
    if logs_dir is None or not Path(logs_dir).exists():
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for bench_dir in sorted(Path(logs_dir).iterdir()):
        if not bench_dir.is_dir():
            continue
        agent_path = bench_dir / "agent.json"
        if not agent_path.exists():
            continue
        try:
            with agent_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            # LFS pointer files fail JSON parse — skip them.
            continue
        if not isinstance(data, dict):
            continue
        name = data.get("benchmark_name") or bench_dir.name
        if not name or name in seen:
            continue
        seen.add(name)
        data.setdefault("benchmark_name", name)
        out.append(data)
    return out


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
def list_benchmarks(
    agentic_variant: str | None = Query(None, regex=_AGENTIC_VARIANT_RE),
) -> dict[str, Any]:
    """Return benchmarks grouped by solution.

    For ``3-agentic`` the user can pass ``agentic_variant`` to scope the
    benchmark list to a specific variant (claude_with_exec, claude_no_exec,
    codex_v3, kimi). Other solutions ignore the parameter."""
    result: dict[str, Any] = {}
    for solution_id, cfg in SOLUTION_SOURCES.items():
        if solution_id == "3-agentic":
            variant_id = agentic_variant or cfg.get("default_variant", "claude_with_exec")
            entries = _agentic_variant_results(variant_id)
            result[solution_id] = [
                _benchmark_summary(e) for e in entries if e.get("benchmark_name")
            ]
            continue
        if "aggregated" not in cfg:
            continue
        path = cfg["aggregated"]
        if not path.exists() or path.suffix != ".json":
            continue
        entries = _load_json(path)
        result[solution_id] = [_benchmark_summary(e) for e in entries if e.get("benchmark_name")]
    return result


@router.get("/agentic/variants")
def list_agentic_variants() -> dict[str, Any]:
    """Catalogue of FHE-Agentic theater variants, filtered to those that
    actually have data on disk in this deployment."""
    cfg = SOLUTION_SOURCES.get("3-agentic", {})
    variants = cfg.get("variants", {})
    out: list[dict[str, Any]] = []
    for var_id, v in variants.items():
        # Two source shapes — see _agentic_variant_results docstring. Skip
        # variants where neither source is present so the picker never
        # offers a dead option.
        aggregated = v.get("aggregated")
        logs_dir = v.get("logs_dir")
        has_aggregated = aggregated is not None and Path(aggregated).exists()
        has_logs = logs_dir is not None and Path(logs_dir).exists()
        if not (has_aggregated or has_logs):
            continue

        # has_trace: claude variants always emit traces under raw_dir;
        # logs-dir variants only emit them when ``trace_filename`` is set
        # AND at least one benchmark dir on disk contains it. Codex / kimi
        # don't emit JSONL but their ``stderr.log`` is parsed into synthetic
        # entries via ``synth_trace_source``.
        has_trace = False
        if has_aggregated and v.get("trace_glob") is not None:
            raw_dir = v.get("raw_dir")
            has_trace = raw_dir is not None and Path(raw_dir).exists()
        elif has_logs and v.get("trace_filename"):
            trace_filename = v["trace_filename"]
            for bench_dir in Path(logs_dir).iterdir():
                if not bench_dir.is_dir():
                    continue
                if (bench_dir / trace_filename).exists():
                    has_trace = True
                    break
        if not has_trace and has_logs and v.get("synth_trace_source"):
            synth_source = v["synth_trace_source"]
            for bench_dir in Path(logs_dir).iterdir():
                if not bench_dir.is_dir():
                    continue
                if (bench_dir / synth_source).exists():
                    has_trace = True
                    break

        count = len(_agentic_variant_results(var_id))
        out.append(
            {
                "id": var_id,
                "label": v.get("label", var_id),
                "model_id": v.get("model_id"),
                "model_label": v.get("model_label"),
                "exec_mode": v.get("exec_mode"),
                "has_trace": has_trace,
                "benchmark_count": count,
            }
        )
    return {
        "variants": out,
        "default": cfg.get("default_variant", "claude_with_exec"),
    }


@router.get("/results/{solution}/{benchmark}")
def get_result(
    solution: str,
    benchmark: str,
    version: str | None = Query(None, regex="^(v1|v2)$"),
    config: str | None = Query(None, regex="^(c3|c4|c5|c6|c45|c7)$"),
    agentic_variant: str | None = Query(None, regex=_AGENTIC_VARIANT_RE),
) -> dict[str, Any]:
    """Single-benchmark cached result. ``version`` selects v1 vs v2; for v2,
    ``config`` selects the ablation set (defaults to c3 when omitted).

    For ``3-agentic`` ``agentic_variant`` selects the model/exec variant."""
    if solution == "3-agentic":
        cfg = SOLUTION_SOURCES.get(solution, {})
        variant_id = agentic_variant or cfg.get("default_variant", "claude_with_exec")
        entries = _agentic_variant_results(variant_id)
        for e in entries:
            if e.get("benchmark_name") == benchmark:
                return e
        raise HTTPException(
            status_code=404,
            detail=f"Benchmark {benchmark} not found for {solution}/{variant_id}",
        )
    path = _aggregated_path(solution, version, config)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Unknown solution {solution}")
    entries = _load_json(path)
    for e in entries:
        if e.get("benchmark_name") == benchmark:
            return e
    raise HTTPException(status_code=404, detail=f"Benchmark {benchmark} not found for {solution}")


@router.get("/results/{solution}")
def get_all_results(
    solution: str,
    version: str | None = Query(None, regex="^(v1|v2)$"),
    config: str | None = Query(None, regex="^(c3|c4|c5|c6|c45|c7)$"),
    agentic_variant: str | None = Query(None, regex=_AGENTIC_VARIANT_RE),
) -> list[dict[str, Any]]:
    """Bulk cached results, optionally version-, config-, or variant-scoped."""
    if solution == "3-agentic":
        cfg = SOLUTION_SOURCES.get(solution, {})
        variant_id = agentic_variant or cfg.get("default_variant", "claude_with_exec")
        return _agentic_variant_results(variant_id)
    path = _aggregated_path(solution, version, config)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Unknown solution {solution}")
    return _load_json(path)
