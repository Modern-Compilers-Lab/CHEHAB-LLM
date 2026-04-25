"""Proof artifact serialization for the VecLang verifier.

Whenever :func:`verify_equivalence` is called with ``proof_output_dir`` set,
this module writes a self-describing bundle to disk so that:

  * Auditors / reviewers can inspect *why* a verdict was reached
    (the SMT-LIB query, the symbolic certificate, the counterexample).
  * The :mod:`replay_proof` tool can deterministically replay the
    verification later, including running external solvers on the
    saved query and re-evaluating any counterexample.

Bundle layout (all under one timestamped directory):

  ``<base>/verify_<UTC>_<rand8>/``
    ``manifest.json``               -- top-level descriptor (always present).
    ``query.smt2``                  -- SMT-LIB2 source (when the SMT stage ran).
    ``symbolic_certificate.json``   -- per-lane polynomial digests (when the
                                       symbolic stage ran).
    ``counterexample.json``         -- variable assignment falsifying
                                       equivalence (when one was found).

Manifest schema is versioned via :data:`ARTIFACT_SCHEMA_VERSION` so that
older replayers can refuse newer bundles cleanly.
"""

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


#: Schema tag embedded in every manifest. Bump on incompatible field
#: changes; the replayer rejects unknown values.
ARTIFACT_SCHEMA_VERSION = "fhe-proof-v1"


def sha256_text(text: str) -> str:
    """SHA-256 hex digest of UTF-8 encoded ``text``.

    Used both as a stable expression identifier in manifests (so two
    runs producing the same canonical s-expression text agree on the
    hash) and as the building block for :func:`verify._poly_digest`.

    Args:
        text: Any string, typically a canonical s-expression or a
            JSON-serialized polynomial.

    Returns:
        Lowercase hex digest, 64 chars.

    Called by:
        :func:`verify._poly_digest`, :func:`write_artifacts` (for left
        and right expression IDs), :func:`replay_proof.replay_manifest`
        (to verify input integrity).
    """
    return sha256(text.encode("utf-8")).hexdigest()


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp with second resolution (no microseconds).

    Microseconds are dropped to keep manifests visually stable across
    reruns when the test harness pins the clock.

    Returns:
        e.g. ``"2026-04-25T14:23:07+00:00"``.

    Called by:
        :func:`write_artifacts` for the ``created_at_utc`` field.
    """
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def tool_versions() -> Dict[str, str]:
    """Snapshot of toolchain versions for reproducibility metadata.

    Captured: Python interpreter version, platform string, and Z3
    version (or ``"unavailable"`` when the binding isn't installed).

    Returns:
        Plain dict suitable for inlining into the manifest.

    Called by:
        :func:`write_artifacts`.
    """
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import z3  # type: ignore

        versions["z3"] = z3.get_version_string()
    except Exception:
        # Z3 absence is normal on minimal CI; record it explicitly so
        # consumers can distinguish "no Z3" from "version unrecorded".
        versions["z3"] = "unavailable"
    return versions


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    """Persist a mapping as pretty-printed, sorted-keys JSON + trailing newline.

    Sorted keys + 2-space indent + trailing ``\\n`` make manifests diff
    cleanly under git and scripts that expect POSIX-style files.

    Args:
        path: Destination file path.
        obj: Any JSON-serialisable mapping.

    Called by:
        :func:`write_artifacts` (for manifest, certificate, counterexample).
    """
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_artifact_dir(base_dir: str | Path) -> Path:
    """Create a fresh timestamped subdirectory under ``base_dir``.

    Naming scheme: ``verify_YYYYMMDDTHHMMSSZ_<8 hex chars>`` — the UUID
    suffix avoids collisions when multiple verifications race within
    the same second (common under parallel evolutionary runs).

    Args:
        base_dir: Parent directory; created (with parents) if missing.

    Returns:
        :class:`pathlib.Path` to the freshly-created directory. Caller
        owns the directory; we use ``exist_ok=False`` so a (vanishingly
        rare) UUID collision raises rather than overwrites.

    Called by:
        :func:`write_artifacts`.
    """
    root = Path(base_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Compact ISO format suitable for filesystem paths (no colons).
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # 8 hex chars from a UUID4 are sufficient to avoid intra-second collisions.
    dirname = f"verify_{stamp}_{uuid.uuid4().hex[:8]}"
    out = root / dirname
    # exist_ok=False — better to crash than silently overwrite.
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
    """Write the proof bundle for one verification call.

    Files emitted (under a fresh timestamped subdirectory of ``base_dir``):

      * ``query.smt2``               — written iff ``smt2_query`` is non-None.
      * ``symbolic_certificate.json``— written iff certificate present.
      * ``counterexample.json``      — written iff a counterexample exists.
      * ``manifest.json``            — always written; references the above.

    The manifest's ``replay`` block embeds the canonical command for
    re-running with :mod:`replay_proof`, making a bundle directly
    actionable.

    Args:
        base_dir: Parent under which the timestamped directory is made.
        expr_a_text: Canonical s-expression of the left side.
        expr_b_text: Canonical s-expression of the right side.
        contract: Original (un-resolved) equivalence contract; serialized
            via :func:`contract_to_dict`.
        verify_status: Final cascade verdict ("proved" / "disproved" /
            "inconclusive" / "invalid").
        verify_message: Human-readable explanation embedded in the
            manifest's ``result`` field.
        config: Full configuration snapshot (trials, seed, timeouts,
            symbolic limits, corroborator list).
        random_stage: Telemetry from the random-trial stage.
        symbolic_stage: Telemetry from the polynomial-normalization stage.
        smt_stage: Telemetry from the SMT stage (status, backend, reason
            unknown, corroboration rows).
        smt2_query: SMT-LIB2 query text or ``None`` (when SMT didn't run).
        symbolic_certificate: Per-lane polynomial digests dict or
            ``None``.
        counterexample: ``var -> int`` mapping or ``None``.

    Returns:
        Dict with ``"artifact_dir"`` and ``"manifest_path"`` (string paths)
        — used by the caller to attach to :class:`VerifyResult`.

    Called by:
        :func:`verify._attach_artifacts`.

    Calls:
        :func:`create_artifact_dir`, :func:`_write_json`,
        :func:`utc_timestamp`, :func:`tool_versions`,
        :func:`sha256_text`, :func:`contract_to_dict`.
    """
    logger.info(
        "Writing proof artifacts | base_dir=%s status=%s has_smt2=%s has_symbolic_certificate=%s has_counterexample=%s",
        base_dir,
        verify_status,
        smt2_query is not None,
        symbolic_certificate is not None,
        counterexample is not None,
    )
    out_dir = create_artifact_dir(base_dir)
    # ``files`` accumulates the basenames of every artifact written so
    # the manifest can reference them without absolute paths (the
    # bundle stays portable when copied/moved).
    files: Dict[str, str] = {}

    # Side-files: written only when their content exists, so a bundle
    # never carries empty/null payloads.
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
        # ``dict(counterexample)`` materialises a Mapping that may be a
        # custom proxy, so json can serialise it.
        _write_json(cex_path, dict(counterexample))
        files["counterexample"] = cex_path.name

    # Manifest: the *index* of the bundle. Always last so that side-
    # files are guaranteed to exist by the time the manifest references
    # them (atomicity matters less but readability does).
    manifest_path = out_dir / "manifest.json"
    files["manifest"] = manifest_path.name
    manifest = {
        # Schema version drives forward/backward compatibility checks
        # in the replayer.
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at_utc": utc_timestamp(),
        "tool_versions": tool_versions(),
        "inputs": {
            "left_expression": expr_a_text,
            "right_expression": expr_b_text,
            # Hashes let the replayer detect tampered/corrupted text.
            "left_sha256": sha256_text(expr_a_text),
            "right_sha256": sha256_text(expr_b_text),
            "contract": contract_to_dict(contract),
        },
        "config": dict(config),
        # Per-stage telemetry — the replayer (and humans) can see exactly
        # which stages ran and what they observed.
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
        # Self-documenting replay hint — copy/paste the command and
        # you re-run the verification on this exact bundle.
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
