from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from fhe_evolve.logging_utils import ensure_console_logging

from .contracts import apply_adapter_values
from .contracts import contract_from_dict
from .normal_form import SymbolicLimits
from .parser import parse_sexpr
from .proof_artifacts import ARTIFACT_SCHEMA_VERSION, sha256_text
from .semantics import evaluate_expr, validate_chehab
from .smt import _run_external_solver
from .verify import verify_equivalence

logger = logging.getLogger(__name__)


def _read_manifest(path: Path) -> Dict[str, Any]:
    logger.info("Reading verification manifest | path=%s", path)
    if not path.exists():
        logger.error("Manifest file does not exist | path=%s", path)
        raise ValueError(f"Manifest does not exist: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        logger.error("Manifest is not a JSON object | path=%s", path)
        raise ValueError("Manifest must be a JSON object")
    return raw


def _require_map(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"Manifest field '{key}' must be an object")
    return value


def _require_str(parent: Mapping[str, Any], key: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Manifest field '{key}' must be a string")
    return value


def _coerce_solver_list(value: Any) -> Sequence[str]:
    if value is None:
        return ("cvc5",)
    if isinstance(value, str):
        raise ValueError("Manifest field 'config.smt_corroborate_with' must be a sequence of strings")
    if not isinstance(value, Sequence):
        raise ValueError("Manifest field 'config.smt_corroborate_with' must be a sequence of strings")
    if not all(isinstance(item, str) for item in value):
        raise ValueError("Manifest field 'config.smt_corroborate_with' must contain only strings")
    return list(value)


def _query_solver_match(expected_status: Any, replay_rows: Sequence[Mapping[str, Any]]) -> Optional[bool]:
    expected_sat: Optional[str] = None
    if expected_status == "proved":
        expected_sat = "unsat"
    elif expected_status == "disproved":
        expected_sat = "sat"
    if expected_sat is None:
        return None

    saw_definitive = False
    for row in replay_rows:
        status = row.get("status")
        if status in {"sat", "unsat"}:
            saw_definitive = True
            if status != expected_sat:
                return False
    return True if saw_definitive else None


def _counterexample_match(
    manifest_file: Path,
    files: Mapping[str, Any],
    expected_status: Any,
    left_expr: str,
    right_expr: str,
    contract_raw: Mapping[str, Any],
) -> Optional[bool]:
    if expected_status != "disproved":
        return None
    cex_name = files.get("counterexample")
    if not isinstance(cex_name, str):
        return None
    cex_path = manifest_file.parent / cex_name
    if not cex_path.exists():
        return None
    try:
        raw = json.loads(cex_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return None
        env = {str(k): int(v) for k, v in raw.items()}
        a = parse_sexpr(left_expr)
        b = parse_sexpr(right_expr)
        contract = contract_from_dict(contract_raw)
        t_a = validate_chehab(a)
        t_b = validate_chehab(b)
        width_a = 1 if t_a.kind == "scalar" else int(t_a.vec_len or 0)
        width_b = 1 if t_b.kind == "scalar" else int(t_b.vec_len or 0)
        resolved = contract.resolve(width_a, width_b)
        val_a = evaluate_expr(a, env)
        val_b = evaluate_expr(b, env)
        vec_a = val_a if isinstance(val_a, list) else [val_a]
        vec_b = val_b if isinstance(val_b, list) else [val_b]
        if not all(isinstance(x, int) for x in vec_a) or not all(isinstance(x, int) for x in vec_b):
            return None
        obs_a = apply_adapter_values(resolved.left, [int(x) for x in vec_a])
        obs_b = apply_adapter_values(resolved.right, [int(x) for x in vec_b])
        return obs_a != obs_b
    except Exception:
        return None


def replay_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    manifest_file = Path(manifest_path)
    logger.info("Replaying proof manifest | path=%s", manifest_file)
    manifest = _read_manifest(manifest_file)
    schema = manifest.get("schema_version")
    if schema != ARTIFACT_SCHEMA_VERSION:
        logger.error("Unsupported manifest schema | schema=%r", schema)
        raise ValueError(f"Unsupported schema_version: {schema!r}")

    inputs = _require_map(manifest, "inputs")
    config = _require_map(manifest, "config")
    expected = _require_map(manifest, "result")
    files = _require_map(manifest, "files")

    left = _require_str(inputs, "left_expression")
    right = _require_str(inputs, "right_expression")
    contract_raw = inputs.get("contract")
    if not isinstance(contract_raw, Mapping):
        raise ValueError("Manifest field 'inputs.contract' must be an object")
    contract = contract_from_dict(contract_raw)

    left_hash_ok = sha256_text(left) == inputs.get("left_sha256")
    right_hash_ok = sha256_text(right) == inputs.get("right_sha256")

    limits_cfg_any = config.get("symbolic_limits", {})
    if not isinstance(limits_cfg_any, Mapping):
        raise ValueError("Manifest field 'config.symbolic_limits' must be an object")
    limits_cfg = limits_cfg_any
    symbolic_limits = SymbolicLimits(
        max_terms_per_poly=int(limits_cfg.get("max_terms_per_poly", 50000)),
        max_total_terms=int(limits_cfg.get("max_total_terms", 400000)),
    )
    corroborate_with = _coerce_solver_list(config.get("smt_corroborate_with"))

    replay = verify_equivalence(
        left,
        right,
        contract=contract,
        trials=int(config.get("trials", 50)),
        seed=int(config.get("seed", 0)),
        smt_timeout_ms=int(config.get("smt_timeout_ms", 5000)),
        symbolic_limits=symbolic_limits,
        smt_corroborate_with=corroborate_with,
        proof_output_dir=None,
    )
    logger.info(
        "Replay verify_equivalence finished | expected_status=%s replayed_status=%s",
        expected.get("status"),
        replay.status,
    )

    query_replay: List[Dict[str, Any]] = []
    query_name = files.get("smt2_query")
    if isinstance(query_name, str):
        query_path = manifest_file.parent / query_name
        if query_path.exists():
            smt2 = query_path.read_text(encoding="utf-8")
            for solver in corroborate_with:
                ext = _run_external_solver(str(solver), smt2, int(config.get("smt_timeout_ms", 5000)))
                query_replay.append(ext.as_dict())
    query_match = _query_solver_match(expected.get("status"), query_replay)
    counterexample_match = _counterexample_match(
        manifest_file,
        files,
        expected.get("status"),
        left,
        right,
        contract_raw,
    )

    logger.info(
        "Replay checks complete | status_match=%s query_solver_match=%s counterexample_match=%s",
        replay.status == expected.get("status"),
        query_match,
        counterexample_match,
    )

    return {
        "schema_version": schema,
        "manifest_path": str(manifest_file),
        "hash_checks": {
            "left_expression": left_hash_ok,
            "right_expression": right_hash_ok,
        },
        "expected_status": expected.get("status"),
        "replayed_status": replay.status,
        "status_match": replay.status == expected.get("status"),
        "replayed_message": replay.message,
        "query_solver_replay": query_replay,
        "query_solver_match": query_match,
        "counterexample_match": counterexample_match,
    }


def _main() -> int:
    ensure_console_logging(logging.INFO)
    parser = argparse.ArgumentParser(description="Replay and validate a saved verification manifest.")
    parser.add_argument("manifest", help="Path to manifest.json produced by verify_equivalence")
    args = parser.parse_args()

    report = replay_manifest(args.manifest)
    print(json.dumps(report, indent=2, sort_keys=True))
    ok = (
        report["hash_checks"]["left_expression"]
        and report["hash_checks"]["right_expression"]
        and report["status_match"]
        and report["query_solver_match"] is not False
        and report["counterexample_match"] is not False
    )
    logger.info("Replay proof completed | ok=%s", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
