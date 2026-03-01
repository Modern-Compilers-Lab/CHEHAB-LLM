from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import platform
import uuid
from typing import Any, Dict, Mapping, Optional

from .contracts import EquivalenceContract, contract_to_dict

logger = logging.getLogger(__name__)


ARTIFACT_SCHEMA_VERSION = "fhe-proof-v1"


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def tool_versions() -> Dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import z3  # type: ignore

        versions["z3"] = z3.get_version_string()
    except Exception:
        versions["z3"] = "unavailable"
    return versions


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_artifact_dir(base_dir: str | Path) -> Path:
    root = Path(base_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dirname = f"verify_{stamp}_{uuid.uuid4().hex[:8]}"
    out = root / dirname
    out.mkdir(parents=True, exist_ok=False)
    logger.info("Created proof artifact directory | path=%s", out)
    return out


def write_artifacts(
    base_dir: str | Path,
    *,
    expr_a_text: str,
    expr_b_text: str,
    contract: EquivalenceContract,
    verify_status: str,
    verify_message: str,
    config: Mapping[str, Any],
    random_stage: Mapping[str, Any],
    symbolic_stage: Mapping[str, Any],
    smt_stage: Mapping[str, Any],
    smt2_query: Optional[str],
    symbolic_certificate: Optional[Mapping[str, Any]],
    counterexample: Optional[Mapping[str, Any]],
) -> Dict[str, str]:
    logger.info(
        "Writing proof artifacts | base_dir=%s status=%s has_smt2=%s has_symbolic_certificate=%s has_counterexample=%s",
        base_dir,
        verify_status,
        smt2_query is not None,
        symbolic_certificate is not None,
        counterexample is not None,
    )
    out_dir = create_artifact_dir(base_dir)
    files: Dict[str, str] = {}

    if smt2_query is not None:
        smt_path = out_dir / "query.smt2"
        smt_path.write_text(smt2_query, encoding="utf-8")
        files["smt2_query"] = smt_path.name

    if symbolic_certificate is not None:
        symbolic_path = out_dir / "symbolic_certificate.json"
        _write_json(symbolic_path, symbolic_certificate)
        files["symbolic_certificate"] = symbolic_path.name

    if counterexample is not None:
        cex_path = out_dir / "counterexample.json"
        _write_json(cex_path, dict(counterexample))
        files["counterexample"] = cex_path.name

    manifest_path = out_dir / "manifest.json"
    files["manifest"] = manifest_path.name
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at_utc": utc_timestamp(),
        "tool_versions": tool_versions(),
        "inputs": {
            "left_expression": expr_a_text,
            "right_expression": expr_b_text,
            "left_sha256": sha256_text(expr_a_text),
            "right_sha256": sha256_text(expr_b_text),
            "contract": contract_to_dict(contract),
        },
        "config": dict(config),
        "stages": {
            "random": dict(random_stage),
            "symbolic": dict(symbolic_stage),
            "smt": dict(smt_stage),
        },
        "result": {
            "status": verify_status,
            "message": verify_message,
        },
        "files": files,
        "replay": {
            "module": "tools.replay_proof",
            "command": "python -m tools.replay_proof <path/to/manifest.json>",
        },
    }
    _write_json(manifest_path, manifest)

    logger.info("Proof artifacts written | artifact_dir=%s manifest=%s", out_dir, manifest_path)

    return {
        "artifact_dir": str(out_dir),
        "manifest_path": str(manifest_path),
    }
