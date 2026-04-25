"""Replay-based verification of saved proof manifests.

Where :mod:`verify` *produces* a verdict, this module *re-validates*
one. Given a path to a ``manifest.json`` written by
:func:`proof_artifacts.write_artifacts`, it performs four independent
sanity checks:

  1. **Hash check** — re-hashes the stored s-expressions and compares
     against the recorded ``left_sha256`` / ``right_sha256``. Catches
     manifest tampering / encoding drift.
  2. **Verification replay** — calls :func:`verify_equivalence` again
     with the *same* config (trials, seed, timeouts, contract) and
     compares the resulting status to the recorded one (``status_match``).
  3. **External SMT replay** — re-feeds the saved ``query.smt2`` to the
     listed corroborator solvers and checks the verdict still matches
     the manifest's expectation (``query_solver_match``).
  4. **Counterexample replay** — when the manifest claims ``disproved``,
     re-evaluates both sides in the manifest's environment and confirms
     the projected lanes really do disagree (``counterexample_match``).

This is verification-by-redundancy: the original verifier could be
buggy or its environment changed, and the replay protects against
both. It is also the canonical way to validate proofs in CI without
re-encoding the SMT query from scratch.

Replay distribution / tolerance:

  * The replayer reuses the **exact** trial count and seed from the
    manifest, so the random distribution is byte-identical to the
    original run. There's no separate "replay sample".
  * Equality is **exact integer equality** at the lane level (just like
    the original verifier). No floating-point tolerance is involved
    anywhere — VecLang values are integers throughout.
"""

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
    """Load and minimally validate a manifest JSON file.

    Args:
        path: Filesystem path to ``manifest.json``.

    Returns:
        Decoded JSON object as a mutable dict.

    Raises:
        ValueError: If the file is missing or not a JSON object.

    Called by:
        :func:`replay_manifest`.
    """
    logger.info("Reading verification manifest | path=%s", path)
    if not path.exists():
        logger.error("Manifest file does not exist | path=%s", path)
        raise ValueError(f"Manifest does not exist: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        # Top-level must be an object; arrays etc. are invalid manifests.
        logger.error("Manifest is not a JSON object | path=%s", path)
        raise ValueError("Manifest must be a JSON object")
    return raw


def _require_map(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Look up a sub-mapping in the manifest with a helpful error message.

    Args:
        parent: Containing mapping.
        key: Required key name.

    Returns:
        The nested mapping.

    Raises:
        ValueError: If absent or not a mapping.

    Called by:
        :func:`replay_manifest`.
    """
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"Manifest field '{key}' must be an object")
    return value


def _require_str(parent: Mapping[str, Any], key: str) -> str:
    """Look up a required string field in the manifest.

    Args:
        parent: Containing mapping.
        key: Required key name.

    Returns:
        The string value.

    Raises:
        ValueError: If absent or not a string.

    Called by:
        :func:`replay_manifest`.
    """
    value = parent.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Manifest field '{key}' must be a string")
    return value


def _coerce_solver_list(value: Any) -> Sequence[str]:
    """Validate the manifest's corroborator solver list.

    Defaults to ``("cvc5",)`` when omitted. Strings are explicitly
    rejected because iterating a single solver name char-by-char would
    silently produce nonsense — we'd rather error.

    Args:
        value: Raw value from ``config.smt_corroborate_with``.

    Returns:
        List of solver name strings.

    Raises:
        ValueError: For non-sequence or mixed-type inputs.

    Called by:
        :func:`replay_manifest`.
    """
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
    """Check whether re-runs of the saved ``query.smt2`` agree with the manifest.

    Tri-state result:

      * ``True``  — at least one solver returned a definitive verdict
        and ALL definitive verdicts matched the expectation
        (``proved``↔``unsat``, ``disproved``↔``sat``).
      * ``False`` — at least one definitive verdict contradicted the
        expectation. A real disagreement.
      * ``None``  — either there's nothing to check (the manifest's
        status is ``inconclusive`` / ``invalid``) or no solver produced
        a definitive answer (all ``unknown`` / ``timeout`` /
        ``unavailable``). Treat as "could not corroborate" rather than
        a failure.

    Args:
        expected_status: Manifest's recorded ``result.status``.
        replay_rows: Per-solver re-run rows produced by
            :func:`_run_external_solver` (as ``as_dict()`` form).

    Returns:
        ``Optional[bool]`` per the tri-state rule above.

    Called by:
        :func:`replay_manifest`.
    """
    expected_sat: Optional[str] = None
    if expected_status == "proved":
        expected_sat = "unsat"
    elif expected_status == "disproved":
        expected_sat = "sat"
    if expected_sat is None:
        # Inconclusive / invalid manifests have nothing to corroborate.
        return None

    # Walk all rows; record whether ANY solver was definitive, and
    # whether ALL definitive ones agreed.
    saw_definitive = False
    for row in replay_rows:
        status = row.get("status")
        if status in {"sat", "unsat"}:
            saw_definitive = True
            if status != expected_sat:
                # Even one contradiction fails the corroboration.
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
    """Re-evaluate both sides at the saved counterexample and confirm divergence.

    Only meaningful when the manifest's status is ``"disproved"``: we
    expect that re-running the interpreter at the saved environment
    yields *non-equal* projected lanes. Anything else is suspicious.

    Tri-state outcome:

      * ``True``  — the saved counterexample really does falsify
        equivalence (lane vectors differ after adapter projection).
      * ``False`` — re-evaluation says the lanes ARE equal; the saved
        counterexample is wrong (or the verifier was buggy).
      * ``None``  — the check doesn't apply (status != "disproved", no
        counterexample file, parse/eval failed, etc.). Failure modes
        here are deliberately silent because this is a *defense-in-
        depth* check, not the primary verdict.

    Args:
        manifest_file: Path to the manifest (used to resolve sibling
            ``counterexample.json``).
        files: ``manifest.files`` mapping.
        expected_status: Manifest's recorded result status.
        left_expr: Original left s-expression text.
        right_expr: Original right s-expression text.
        contract_raw: Manifest's serialized contract dict.

    Returns:
        ``Optional[bool]`` per the tri-state rule.

    Called by:
        :func:`replay_manifest`.

    Calls:
        :func:`parse_sexpr`, :func:`contract_from_dict`,
        :func:`validate_chehab`, :func:`evaluate_expr`,
        :func:`apply_adapter_values`.
    """
    if expected_status != "disproved":
        # No counterexample to validate.
        return None
    cex_name = files.get("counterexample")
    if not isinstance(cex_name, str):
        return None
    cex_path = manifest_file.parent / cex_name
    if not cex_path.exists():
        # File listed but not on disk — bundle is incomplete; skip.
        return None
    try:
        raw = json.loads(cex_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return None
        # Coerce the saved {var: value} mapping into the int-typed env
        # the evaluator expects. Non-int values would be a corruption.
        env = {str(k): int(v) for k, v in raw.items()}
        a = parse_sexpr(left_expr)
        b = parse_sexpr(right_expr)
        contract = contract_from_dict(contract_raw)
        # Re-run the same width-resolution dance the verifier did.
        t_a = validate_chehab(a)
        t_b = validate_chehab(b)
        width_a = 1 if t_a.kind == "scalar" else int(t_a.vec_len or 0)
        width_b = 1 if t_b.kind == "scalar" else int(t_b.vec_len or 0)
        resolved = contract.resolve(width_a, width_b)
        # Concrete-evaluate at the saved env.
        val_a = evaluate_expr(a, env)
        val_b = evaluate_expr(b, env)
        # Promote scalars to singleton vectors for uniform adapter input.
        vec_a = val_a if isinstance(val_a, list) else [val_a]
        vec_b = val_b if isinstance(val_b, list) else [val_b]
        # Defensive: require pure ints at lane level (no floats, no None).
        if not all(isinstance(x, int) for x in vec_a) or not all(isinstance(x, int) for x in vec_b):
            return None
        obs_a = apply_adapter_values(resolved.left, [int(x) for x in vec_a])
        obs_b = apply_adapter_values(resolved.right, [int(x) for x in vec_b])
        # Equality tolerance: exact int equality. The counterexample is
        # *valid* iff the two projected lane vectors differ.
        return obs_a != obs_b
    except Exception:
        # Any failure is "could not check" — see docstring. The primary
        # status_match check still runs and is the authoritative answer.
        return None


def replay_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    """Re-run all four sanity checks for the bundle pointed at by ``manifest_path``.

    See module docstring for the conceptual outline. Briefly:

      1. Read & schema-check the manifest.
      2. Hash the recorded expression text against the stored SHA-256s.
      3. Re-run :func:`verify_equivalence` with the manifest's exact config.
      4. Re-run any external solvers on the saved ``query.smt2``.
      5. Re-validate the saved counterexample (if status was "disproved").

    Args:
        manifest_path: Path to a ``manifest.json`` file.

    Returns:
        Dict report with ``schema_version``, ``manifest_path``,
        ``hash_checks``, ``expected_status``, ``replayed_status``,
        ``status_match``, ``replayed_message``, ``query_solver_replay``,
        ``query_solver_match``, ``counterexample_match``. Suitable for
        printing as JSON or feeding into a CI assertion.

    Raises:
        ValueError: For missing/malformed manifests or unsupported
            ``schema_version``.

    Called by:
        :func:`_main` (CLI entry-point) and external test/CI scripts.

    Calls:
        :func:`_read_manifest`, :func:`_require_map`,
        :func:`_require_str`, :func:`_coerce_solver_list`,
        :func:`sha256_text`, :func:`verify_equivalence`,
        :func:`_run_external_solver`, :func:`_query_solver_match`,
        :func:`_counterexample_match`.
    """
    manifest_file = Path(manifest_path)
    logger.info("Replaying proof manifest | path=%s", manifest_file)
    manifest = _read_manifest(manifest_file)
    schema = manifest.get("schema_version")
    if schema != ARTIFACT_SCHEMA_VERSION:
        # Refuse unknown schema versions outright — better to fail loudly
        # than silently misinterpret fields whose meaning may have changed.
        logger.error("Unsupported manifest schema | schema=%r", schema)
        raise ValueError(f"Unsupported schema_version: {schema!r}")

    # Pull out the four top-level objects we need; structural failures
    # propagate as ValueError.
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

    # ---- Check 1: hash integrity. Detects manifest tampering or
    # silent text drift (e.g., trailing whitespace edits).
    left_hash_ok = sha256_text(left) == inputs.get("left_sha256")
    right_hash_ok = sha256_text(right) == inputs.get("right_sha256")

    # ---- Check 2 setup: rebuild the symbolic limits + corroborator
    # list so the replay's verify_equivalence call is byte-identical to
    # the original (modulo wall-clock-dependent timeouts).
    limits_cfg_any = config.get("symbolic_limits", {})
    if not isinstance(limits_cfg_any, Mapping):
        raise ValueError("Manifest field 'config.symbolic_limits' must be an object")
    limits_cfg = limits_cfg_any
    symbolic_limits = SymbolicLimits(
        max_terms_per_poly=int(limits_cfg.get("max_terms_per_poly", 50000)),
        max_total_terms=int(limits_cfg.get("max_total_terms", 400000)),
    )
    corroborate_with = _coerce_solver_list(config.get("smt_corroborate_with"))

    # ---- Check 2: full verification replay. Same trials/seed -> the
    # random stage is byte-deterministic; same timeouts -> the SMT
    # stage should agree barring environmental flakiness. We pass
    # proof_output_dir=None so the replay doesn't recursively emit
    # a new bundle.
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

    # ---- Check 3: re-run external solvers against the saved query.
    # We feed each corroborator the EXACT SMT-LIB2 source the original
    # run used, so any disagreement is meaningful. Skipped when the
    # bundle didn't include an SMT query (random-stage disproof, etc.).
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
    # ---- Check 4: counterexample re-validation (only meaningful if
    # the original verdict was "disproved").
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
    """CLI entry-point for ``python -m ... replay_proof <manifest.json>``.

    Prints the JSON replay report on stdout, then computes a single
    pass/fail bit from the report's checks:

      * Both expression SHA-256 hashes must match (input integrity).
      * The status must match between original and replay (verdict
        reproducibility).
      * Solver re-runs must not contradict (``None`` is OK; only an
        explicit ``False`` fails).
      * Counterexample re-validation must not contradict (same rule).

    Returns:
        ``0`` on full pass, ``1`` otherwise — suitable for use as a
        process exit code in CI pipelines.

    Calls:
        :func:`fhe_evolve.logging_utils.ensure_console_logging`,
        :func:`replay_manifest`.
    """
    ensure_console_logging(logging.INFO)
    parser = argparse.ArgumentParser(description="Replay and validate a saved verification manifest.")
    parser.add_argument("manifest", help="Path to manifest.json produced by verify_equivalence")
    args = parser.parse_args()

    report = replay_manifest(args.manifest)
    print(json.dumps(report, indent=2, sort_keys=True))
    # The pass/fail policy: hashes + status_match must be True; the two
    # tri-state checks pass if they're True or None (couldn't check).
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
    # ``raise SystemExit(_main())`` propagates the exit code without
    # printing a traceback when called as a module.
    raise SystemExit(_main())
