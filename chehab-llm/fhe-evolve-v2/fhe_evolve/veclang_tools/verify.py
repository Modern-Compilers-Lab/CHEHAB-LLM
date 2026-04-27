"""Top-level VecLang equivalence verification driver (cascade strategy).

This module orchestrates a *three-stage* cascade for proving (or disproving)
that two VecLang expressions are observationally equivalent under a given
``EquivalenceContract``. The contract specifies how each side's lanes are
projected/compared: e.g., the default ``input_projection_contract`` checks
only those lanes that the contract considers "observable", while ``strict``
requires lane-by-lane equality.

The cascade — implemented in :func:`verify_equivalence` — proceeds in this
order, short-circuiting on the first decisive answer:

    1. **Random testing** (cheap, fuzz-style):
       Concrete integer environments are sampled (deterministic edge cases
       first, then PRNG over a wide range) and both sides are evaluated and
       contract-projected. A mismatch immediately ``disproves`` equivalence
       and returns a counterexample. Catches gross bugs quickly without
       loading the SMT solver. See :func:`verify_equivalence` body.

    2. **Symbolic polynomial normalization** (sound, partial):
       Both sides are encoded as multivariate polynomials in
       :mod:`.normal_form` (lane-wise after adapter application) and a
       digest-based equality check is performed (:func:`_symbolic_check`).
       If equality holds across all lanes the proof is *complete and sound*
       — no SMT call is needed. If the polynomials are too large
       (``SymbolicComplexityError``) or unsupported (``SymbolicError``), the
       stage is *skipped* (not failed) and we fall through to SMT.

    3. **SMT decision procedure** (complete for the supported theory):
       :func:`.smt.check_equivalence` builds a Z3 query for
       ``Or(left_lane[i] != right_lane[i])`` and asks the solver to check
       satisfiability. ``unsat`` ⇒ proved; ``sat`` ⇒ disproved (with model
       extracted as a counterexample); ``unknown``/timeout ⇒ inconclusive.
       Optionally cross-checked with ``cvc5`` for corroboration.

If the user passed ``proof_output_dir`` the verifier additionally writes a
self-describing artifact bundle (manifest + SMT-LIB query + symbolic
certificate + counterexample) suitable for offline replay via
:mod:`.replay_proof`.

Key design choices:

* The cascade is *fail-fast on disproof* and *fail-soft on inconclusive*:
  random failures and symbolic disproofs short-circuit immediately, while
  symbolic complexity failures degrade gracefully into the SMT stage.
* ``random`` runs *before* symbolic precisely because random testing is
  much cheaper than polynomial encoding when expressions are obviously
  inequivalent. A counterexample saves all subsequent stages.
* All stages funnel through :func:`_attach_artifacts` so artifact emission
  is uniform regardless of which stage decided the outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import random

from .ast import Expr, to_sexpr
from .contracts import (
    ContractError,
    EquivalenceContract,
    ResolvedContract,
    apply_adapter_generic,
    apply_adapter_values,
    input_projection_contract,
)
from .normal_form import (
    SymbolicComplexityError,
    SymbolicError,
    SymbolicLimits,
    encode_polynomial_expr,
    poly_add,
    poly_is_equal,
    poly_scale,
    poly_to_string,
)
from .parser import ParseError, parse_sexpr
from .proof_artifacts import sha256_text, write_artifacts
from .semantics import ValidationError, collect_variables, evaluate_expr, validate_chehab
from .smt import SmtResult, check_equivalence

logger = logging.getLogger(__name__)


#: Coarse-grained outcome of a verification call.
#:
#: * ``"proved"``      — both sides are demonstrably equivalent under the
#:   contract (random + (symbolic OR SMT-unsat)).
#: * ``"disproved"``   — concrete counterexample found by random or SMT.
#: * ``"inconclusive"``— SMT timed out / returned unknown / corroboration
#:   conflicted; *no* claim is made.
#: * ``"invalid"``     — a structural problem (parse error, type/contract
#:   mismatch, evaluation failure) made the question itself ill-formed.
VerifyStatus = Literal["proved", "disproved", "inconclusive", "invalid"]


@dataclass(frozen=True)
class VerifyResult:
    """Frozen record describing the outcome of :func:`verify_equivalence`.

    Returned to callers (notably the evaluator and the CLI) so that they
    can act on a uniform decision rather than threading status flags.

    Attributes:
        status: One of the four :data:`VerifyStatus` literals.
        message: Human-readable explanation suitable for logging or for
            inclusion in evolutionary trace diagnostics.
        counterexample: Variable->integer assignment that falsifies
            equivalence, when one is available (random stage failure or
            SMT ``sat`` model). ``None`` for ``proved`` / ``inconclusive``
            results.
        smt_result: The raw :class:`SmtResult` from the SMT stage if it
            ran. Carries the SMT-LIB query, corroboration entries, and
            the unknown reason. Only set when the cascade reached SMT.
        proof_artifact_dir: Filesystem path to the directory holding the
            manifest+query+certificate when ``proof_output_dir`` was
            supplied AND the write succeeded; ``None`` otherwise.
        proof_manifest_path: Filesystem path to ``manifest.json`` inside
            ``proof_artifact_dir`` (kept separately for convenience).
        proof_artifact_error: When ``proof_output_dir`` was supplied
            but the artifact write failed, holds the error message so
            downstream tooling can distinguish "artifacts disabled"
            (both fields ``None``) from "artifacts attempted but
            failed" (``proof_artifact_dir is None`` AND this field
            populated). ``None`` on success or when artifacts were
            never requested.
    """

    status: VerifyStatus
    message: str
    counterexample: Optional[Dict[str, Any]] = None
    smt_result: Optional[SmtResult] = None
    proof_artifact_dir: Optional[str] = None
    proof_manifest_path: Optional[str] = None
    proof_artifact_error: Optional[str] = None

    @property
    def ok(self) -> bool:
        """Return ``True`` iff equivalence was actually proved.

        Distinguishes a clean win (``proved``) from inconclusive/invalid
        outcomes that callers should NOT treat as success.

        Returns:
            ``True`` only when ``self.status == "proved"``.

        Called by:
            Used wherever callers want a boolean ``ok`` rather than a
            tri-state: typical evaluator pre-flight checks.
        """
        return self.status == "proved"


def _as_value_vector(value) -> List[int]:
    """Normalize an interpreter result into a list-of-ints lane vector.

    The semantics evaluator returns either a Python ``int`` (for scalar
    expressions) or a ``list[int]`` (for vector expressions). The
    contract/adapter machinery downstream expects a uniform list, so a
    bare scalar is wrapped as a singleton lane.

    Args:
        value: A Python ``int`` or a ``list`` of ``int`` produced by
            :func:`.semantics.evaluate_expr`.

    Returns:
        A list of integers ready for ``apply_adapter_values``. Singleton
        list when the input was scalar.

    Raises:
        ValueError: If ``value`` is not an int and not a list of ints
            (e.g., a stray float, str, or ragged structure). Surfaces as
            an "invalid" verification outcome upstream.

    Called by:
        :func:`verify_equivalence` (random stage) — wraps the values
        coming out of :func:`evaluate_expr` before contract projection.

    Calls:
        Built-in ``isinstance`` checks only; no external helpers.
    """
    if isinstance(value, list):
        # Vector lane vector: each entry must be a plain Python int — no
        # numpy/floats are allowed because downstream comparisons rely on
        # exact integer equality.
        out: List[int] = []
        for item in value:
            if not isinstance(item, int):
                raise ValueError(f"Expected integer lane value, got {item!r}")
            out.append(item)
        return out
    if not isinstance(value, int):
        # Anything other than int/list[int] is a structural error: bail
        # so the caller can mark the verification as "invalid".
        raise ValueError(f"Expected integer scalar value, got {value!r}")
    # Scalar promoted to a single-lane vector for uniform handling.
    return [value]


def _resolve_contract(a: Expr, b: Expr, contract: EquivalenceContract) -> ResolvedContract:
    """Type-check both expressions and instantiate the contract for their widths.

    The contract is parameterized by ``(left_width, right_width)`` because
    e.g. an ``input_projection`` adapter's matrix shape depends on how many
    lanes each side actually has. This helper consolidates type-checking
    (which would otherwise be duplicated across stages) and produces the
    concrete, lane-aware adapter pair held by ``ResolvedContract``.

    Args:
        a: Parsed left-hand VecLang expression.
        b: Parsed right-hand VecLang expression.
        contract: Abstract :class:`EquivalenceContract` describing the
            comparison rule (strict, input projection, etc.).

    Returns:
        A :class:`ResolvedContract` with ``left`` / ``right`` adapters
        bound to the inferred widths of ``a`` and ``b``.

    Raises:
        ValidationError: From :func:`validate_chehab` when either side is
            ill-typed or violates a Chehab-DSL invariant.
        ContractError: When the inferred widths are non-positive (e.g., a
            zero-length vector type) or when ``contract.resolve`` rejects
            the width pair.

    Called by:
        :func:`verify_equivalence` (after parsing, before any stage runs).

    Calls:
        :func:`.semantics.validate_chehab` (twice, once per side) and
        ``contract.resolve(width_a, width_b)``.
    """
    # Run the dialect type-checker on each side; raises ValidationError
    # for malformed expressions (mismatched vector lengths, unknown ops…).
    type_a = validate_chehab(a)
    type_b = validate_chehab(b)
    # Collapse "scalar" to width 1; unwrap vector length otherwise.
    # ``int(... or 0)`` defensively handles ``vec_len is None`` though the
    # validator should have set it.
    width_a = 1 if type_a.kind == "scalar" else int(type_a.vec_len or 0)
    width_b = 1 if type_b.kind == "scalar" else int(type_b.vec_len or 0)
    if width_a <= 0 or width_b <= 0:
        # Defensive: a zero or negative width would crash the adapter.
        raise ContractError(f"Invalid inferred widths: left={width_a}, right={width_b}")
    return contract.resolve(width_a, width_b)


def _poly_digest(poly: Dict[Tuple[Tuple[str, int], ...], int]) -> str:
    """SHA-256 of a multivariate polynomial in canonical, sorted JSON form.

    The polynomial dict keys are tuples of ``(var, exponent)`` pairs
    (monomials) and values are integer coefficients. To make the digest a
    stable equality witness across runs/processes, the monomials are
    sorted lexicographically and serialized with deterministic JSON
    (sorted keys, no extra whitespace).

    Args:
        poly: Polynomial as produced by :func:`encode_polynomial_expr`.

    Returns:
        Hex SHA-256 digest of the canonical encoding. Used in the
        ``symbolic_polynomial_certificate`` so that artifact consumers
        can verify both polynomials match without storing the (possibly
        large) full expansion.

    Called by:
        :func:`_symbolic_certificate` (one call per lane and per side).

    Calls:
        Built-in ``json.dumps`` (sorted keys / compact separators) and
        :func:`.proof_artifacts.sha256_text`.
    """
    rows: List[List[Any]] = []
    # Sort by monomial key for determinism; nested list-of-lists is used
    # so JSON output is deterministic and readable as a witness.
    for mon, coeff in sorted(poly.items(), key=lambda item: item[0]):
        rows.append([[[var, exp] for var, exp in mon], coeff])
    # Compact separators avoid implementation-dependent whitespace which
    # would change the hash. ``sort_keys=True`` is belt-and-braces here.
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return sha256_text(blob)


def _symbolic_certificate(
    left_obs: Sequence[Dict[Tuple[Tuple[str, int], ...], int]],
    right_obs: Sequence[Dict[Tuple[Tuple[str, int], ...], int]],
) -> Dict[str, Any]:
    """Build a JSON-serializable certificate of the lane-wise polynomial check.

    The certificate is the *evidence* a third party can use to confirm
    the symbolic stage's verdict without re-running the encoder. For
    each contract-projected lane it records (a) whether the two
    polynomials are identical, (b) cryptographic digests of both, and
    (c) short human previews. Both sides are kept even on equality so
    that the artifact bundle is self-explanatory.

    Args:
        left_obs: Per-lane polynomials of the left expression *after*
            adapter application (so number of entries equals the
            contract's observable lane count).
        right_obs: Same for the right expression. Must be the same
            length as ``left_obs``; the caller asserts this beforehand.

    Returns:
        A dict with keys ``kind``, ``lane_count``, ``all_lanes_equal``,
        ``lanes``. Embedded into the manifest as
        ``symbolic_certificate.json``.

    Called by:
        :func:`_symbolic_check`.

    Calls:
        :func:`.normal_form.poly_is_equal`, :func:`_poly_digest`,
        :func:`.normal_form.poly_to_string`.
    """
    lanes: List[Dict[str, Any]] = []
    all_equal = True
    # Walk lane-by-lane so the certificate pinpoints exactly which lane
    # diverged on a disproof.
    for idx, (lp, rp) in enumerate(zip(left_obs, right_obs)):
        lane_equal = poly_is_equal(lp, rp)
        if not lane_equal:
            all_equal = False
        lanes.append(
            {
                "lane": idx,
                "equal": lane_equal,
                # Digests are the canonical witness — equality of digests
                # implies equality of polynomials (modulo SHA collisions).
                "left_sha256": _poly_digest(lp),
                "right_sha256": _poly_digest(rp),
                # Previews are diagnostic only; not used for the proof.
                "left_preview": poly_to_string(lp),
                "right_preview": poly_to_string(rp),
            }
        )
    return {
        "kind": "symbolic_polynomial_certificate",
        "lane_count": len(lanes),
        "all_lanes_equal": all_equal,
        "lanes": lanes,
    }


def _symbolic_check(
    a: Expr,
    b: Expr,
    resolved: ResolvedContract,
    limits: SymbolicLimits,
) -> Tuple[VerifyResult, Dict[str, Any]]:
    """Stage 2: prove/disprove equivalence by polynomial normalization.

    Encodes each side as a multivariate polynomial in the program's free
    variables (see :func:`encode_polynomial_expr`), applies the same
    contract adapter that the SMT/random stages will, and compares the
    resulting per-lane polynomials structurally. Because polynomial
    equality of canonicalised representations is a *complete* decision
    procedure for the supported VecLang fragment (sum/product/rotate
    over integer rings), a positive answer here is a hard proof and we
    can skip the SMT call.

    Args:
        a: Parsed left expression.
        b: Parsed right expression.
        resolved: Width-resolved contract whose adapters are applied
            generically over polynomial values.
        limits: Hard caps on monomial count to prevent the encoder from
            blowing up on pathological inputs (raises
            ``SymbolicComplexityError`` when exceeded — the caller
            catches it and falls through to SMT).

    Returns:
        A pair ``(VerifyResult, certificate)``. The result is one of
        ``"proved"`` (all lanes equal), ``"disproved"`` (first lane
        mismatch — early-exit), or ``"invalid"`` (adapter widths do not
        agree, which would be an internal bug).

    Raises:
        SymbolicComplexityError: From the encoder when the polynomial
            grows beyond ``limits``. Propagates to the caller, which
            treats it as a *skip* not a failure.
        SymbolicError: For unsupported subexpressions (e.g., ops the
            normaliser doesn't know how to expand). Also a skip signal.

    Called by:
        :func:`verify_equivalence` after the random stage passes.

    Calls:
        :func:`.normal_form.encode_polynomial_expr`,
        :func:`.contracts.apply_adapter_generic` (with poly add/scale/zero),
        :func:`.normal_form.poly_is_equal`, :func:`_symbolic_certificate`.
    """
    # Encode both sides into polynomial normal form. Either call may
    # raise SymbolicComplexityError / SymbolicError; those propagate.
    left_poly = encode_polynomial_expr(a, limits)
    right_poly = encode_polynomial_expr(b, limits)

    # The contract's adapter is parametric over a small algebra
    # (add / scalar-multiply / zero). Plugging in polynomial operations
    # lets us project the symbolic outputs the same way concrete
    # outputs would be projected — keeping all stages consistent.
    left_obs = apply_adapter_generic(
        resolved.left,
        left_poly,
        add_fn=lambda x, y: poly_add(x, y, limits),
        mul_const_fn=lambda c, v: poly_scale(c, v),
        zero_fn=lambda: {},
    )
    right_obs = apply_adapter_generic(
        resolved.right,
        right_poly,
        add_fn=lambda x, y: poly_add(x, y, limits),
        mul_const_fn=lambda c, v: poly_scale(c, v),
        zero_fn=lambda: {},
    )

    if len(left_obs) != len(right_obs):
        # An internal invariant — the contract's adapters must produce
        # the same number of observable lanes. If not, treat as invalid
        # rather than risk a spurious "proved"/"disproved" verdict.
        return (
            VerifyResult(
                "invalid",
                f"Internal symbolic mismatch after adapter application: {len(left_obs)} vs {len(right_obs)}",
            ),
            {
                "kind": "symbolic_polynomial_certificate",
                "lane_count": min(len(left_obs), len(right_obs)),
                "all_lanes_equal": False,
                "lanes": [],
            },
        )

    # Always build the full certificate — needed for the artifact bundle
    # whether or not we ultimately disprove.
    certificate = _symbolic_certificate(left_obs, right_obs)

    # Lane-by-lane equality: short-circuit on first mismatch with a
    # human-readable diagnostic. ``poly_is_equal`` is the canonical
    # equality (insensitive to monomial ordering since polys are dicts).
    for i, (lp, rp) in enumerate(zip(left_obs, right_obs)):
        if not poly_is_equal(lp, rp):
            return (
                VerifyResult(
                    "disproved",
                    (
                        f"Symbolic proof found mismatch at lane {i}: "
                        f"left={poly_to_string(lp)} vs right={poly_to_string(rp)}"
                    ),
                ),
                certificate,
            )

    # All lanes equal — symbolic proof is *complete*: no need to invoke SMT.
    return VerifyResult("proved", "Symbolic normalization proved contract equivalence"), certificate


def _attach_artifacts(
    result: VerifyResult,
    *,
    proof_output_dir: Optional[str],
    expr_a_text: str,
    expr_b_text: str,
    contract: EquivalenceContract,
    config: Dict[str, Any],
    random_stage: Dict[str, Any],
    symbolic_stage: Dict[str, Any],
    smt_stage: Dict[str, Any],
    smt2_query: Optional[str],
    symbolic_certificate: Optional[Dict[str, Any]],
) -> VerifyResult:
    """Optionally write the proof bundle to disk and return an enriched result.

    Centralises artifact emission so every exit path (random failure,
    contract error, symbolic disproof, SMT outcome…) attaches a
    consistent manifest. When ``proof_output_dir`` is ``None`` the call
    is a no-op pass-through.

    Failures here are *non-fatal*: if the disk write blows up we still
    return the verification verdict but append the error to the
    ``message`` so the caller can see it. We never want a flaky
    filesystem to make a sound verification look broken.

    Args:
        result: The verification outcome to which paths will be attached.
        proof_output_dir: Directory under which a timestamped subfolder
            will be created. ``None`` skips emission.
        expr_a_text: Canonical s-expression text of the left side.
        expr_b_text: Canonical s-expression text of the right side.
        contract: The original (un-resolved) :class:`EquivalenceContract`,
            serialized to dict for the manifest.
        config: Snapshot of solver/limits configuration.
        random_stage: Telemetry from the random stage (status, executed
            trials, optional failed trial / observed values).
        symbolic_stage: Telemetry from the symbolic stage (status, skip
            reason, etc.).
        smt_stage: Telemetry from the SMT stage including corroboration
            entries.
        smt2_query: SMT-LIB2 source string of the query the primary
            solver was given (so external solvers can be re-run later).
        symbolic_certificate: Per-lane polynomial digest record.

    Returns:
        The original ``result`` augmented with ``proof_artifact_dir`` /
        ``proof_manifest_path`` (or with an appended error message on
        write failure). Original ``status`` is preserved.

    Called by:
        :func:`verify_equivalence` at every return point.

    Calls:
        :func:`.proof_artifacts.write_artifacts` and
        :func:`dataclasses.replace` to clone the frozen result.
    """
    if proof_output_dir is None:
        # Caller didn't ask for artifacts; nothing to do.
        return result
    try:
        paths = write_artifacts(
            proof_output_dir,
            expr_a_text=expr_a_text,
            expr_b_text=expr_b_text,
            contract=contract,
            verify_status=result.status,
            verify_message=result.message,
            config=config,
            random_stage=random_stage,
            symbolic_stage=symbolic_stage,
            smt_stage=smt_stage,
            smt2_query=smt2_query,
            symbolic_certificate=symbolic_certificate,
            counterexample=result.counterexample,
        )
        # ``replace`` keeps the dataclass frozen-immutable contract.
        return replace(
            result,
            proof_artifact_dir=paths["artifact_dir"],
            proof_manifest_path=paths["manifest_path"],
        )
    except Exception as exc:
        # Never let artifact failure invalidate a real verification
        # verdict — but DO surface the failure clearly. Previously we
        # only appended to ``message`` and logged at WARNING, so a
        # downstream tool inspecting ``proof_artifact_dir`` saw
        # ``None`` indistinguishable from "artifacts disabled" and a
        # broken filesystem could go unnoticed across many
        # iterations. Now:
        #   * ``logger.error`` fires (so the log scan flags it),
        #   * ``proof_artifact_error`` carries the structured error
        #     message so downstream tooling can branch on it, and
        #   * ``message`` keeps the human-readable suffix for
        #     interactive logs.
        logger.error(
            "Proof artifact emission failed | output_dir=%s error=%r",
            proof_output_dir, exc,
        )
        return replace(
            result,
            message=f"{result.message}; proof artifact emission failed: {exc}",
            proof_artifact_error=str(exc),
        )


def verify_equivalence(
    expr_a: str | Expr,
    expr_b: str | Expr,
    contract: Optional[EquivalenceContract] = None,
    trials: int = 50,
    seed: int = 0,
    smt_timeout_ms: int = 5000,
    symbolic_limits: SymbolicLimits = SymbolicLimits(),
    smt_corroborate_with: Optional[Sequence[str]] = ("cvc5",),
    proof_output_dir: Optional[str] = None,
) -> VerifyResult:
    """Verify whether two VecLang expressions are equivalent under a contract.

    This is the public entry-point and orchestrator of the
    random-then-symbolic-then-SMT cascade described in the module
    docstring. The function is designed to be *fast on the easy
    cases* (random catches obvious mistakes immediately) and *complete
    where it matters* (SMT supplies a decision procedure when the
    symbolic stage skips out).

    Args:
        expr_a: Left side; either an already-parsed :class:`Expr` or a
            raw s-expression string (parsed internally with
            ``parse_sexpr``).
        expr_b: Right side; same accepted forms as ``expr_a``.
        contract: The :class:`EquivalenceContract` describing what
            "equivalent" means here. Defaults to
            :func:`input_projection_contract` (input-only projection).
        trials: Number of random concrete-value trials. The first
            ``len(edge_values)`` (= 5) are deterministic edge-mix
            assignments; the remaining are PRNG draws over ``[-10000,
            10000]``. ``0`` skips the random stage entirely (just
            type-validates and proceeds to symbolic/SMT).
        seed: PRNG seed for reproducibility of the random stage.
        smt_timeout_ms: Per-solver wall-clock budget (Z3 + each
            corroborator). ``0`` disables the timeout.
        symbolic_limits: Caps for polynomial encoding to bound memory.
            See :class:`SymbolicLimits`.
        smt_corroborate_with: Names of external SMT solvers to cross-
            check against (e.g., ``("cvc5",)``). ``None`` or ``()``
            disables corroboration. Mismatched corroborators downgrade
            ``proved``/``disproved`` to ``inconclusive``.
        proof_output_dir: If supplied, an artifact bundle (manifest +
            SMT2 + symbolic certificate + optional counterexample) is
            written to a timestamped subdirectory.

    Returns:
        :class:`VerifyResult` with the cascade's verdict. ``status``
        is one of ``"proved"``, ``"disproved"``, ``"inconclusive"``,
        ``"invalid"``. Carries a counterexample on disproof, the raw
        :class:`SmtResult` whenever SMT ran, and artifact paths when
        applicable.

    Raises:
        Does not raise: all internal errors are converted to
        ``status="invalid"`` and surfaced in ``message``.

    Called by:
        :mod:`replay_proof.replay_manifest` (for offline replay) and
        the evaluator/CLI in the broader ``fhe_evolve`` pipeline.

    Calls:
        :func:`parse_sexpr`, :func:`to_sexpr`, :func:`_resolve_contract`,
        :func:`evaluate_expr`, :func:`apply_adapter_values`,
        :func:`_symbolic_check`, :func:`check_equivalence`, and
        :func:`_attach_artifacts` for output bundling.
    """
    logger.info(
        "verify_equivalence start | trials=%d seed=%d smt_timeout_ms=%d proof_output_dir=%s",
        trials,
        seed,
        smt_timeout_ms,
        proof_output_dir,
    )
    # ------------------------------------------------------------------
    # Phase 0: Argument validation. Each branch maps a structural problem
    # to status="invalid" rather than raising — keeps the API
    # exception-free for callers running in evolutionary loops.
    # ------------------------------------------------------------------
    if contract is None:
        contract = input_projection_contract()
    if not isinstance(contract, EquivalenceContract):
        logger.warning("verify_equivalence invalid contract type=%s", type(contract).__name__)
        return VerifyResult("invalid", "contract must be an EquivalenceContract")
    if not isinstance(trials, int) or trials < 0:
        logger.warning("verify_equivalence invalid trials=%r", trials)
        return VerifyResult("invalid", f"trials must be a non-negative int, got {trials!r}")
    if not isinstance(seed, int):
        logger.warning("verify_equivalence invalid seed=%r", seed)
        return VerifyResult("invalid", f"seed must be an int, got {seed!r}")
    if not isinstance(smt_timeout_ms, int) or smt_timeout_ms < 0:
        logger.warning("verify_equivalence invalid smt_timeout_ms=%r", smt_timeout_ms)
        return VerifyResult("invalid", f"smt_timeout_ms must be a non-negative int, got {smt_timeout_ms!r}")
    if smt_corroborate_with is not None:
        # Reject str/bytes explicitly: those satisfy ``Sequence`` but a
        # string of solver names is almost certainly a typo on the user's
        # part — much better to error than silently iterate per-character.
        if isinstance(smt_corroborate_with, (str, bytes)) or not isinstance(
            smt_corroborate_with, Sequence
        ):
            logger.warning(
                "verify_equivalence invalid smt_corroborate_with type=%s",
                type(smt_corroborate_with).__name__,
            )
            return VerifyResult("invalid", "smt_corroborate_with must be a sequence of solver names")
        if not all(isinstance(name, str) for name in smt_corroborate_with):
            logger.warning("verify_equivalence invalid smt_corroborate_with entries")
            return VerifyResult("invalid", "smt_corroborate_with entries must be strings")

    # ------------------------------------------------------------------
    # Phase 1: Parse if needed. Accept both string and pre-parsed Expr
    # to let callers re-use ASTs they've already constructed.
    # ------------------------------------------------------------------
    try:
        a = parse_sexpr(expr_a) if isinstance(expr_a, str) else expr_a
        b = parse_sexpr(expr_b) if isinstance(expr_b, str) else expr_b
    except ParseError as exc:
        logger.warning("verify_equivalence parse error: %s", exc)
        return VerifyResult("invalid", f"Parse error: {exc}")

    # Canonical text — used for the artifact bundle and SHA-256 ids so
    # that a manifest's expressions match byte-for-byte across runs.
    expr_a_text = to_sexpr(a)
    expr_b_text = to_sexpr(b)
    # Snapshot of effective configuration; embedded into the manifest so
    # the replayer knows the exact knob settings of the original run.
    config = {
        "trials": trials,
        "seed": seed,
        "smt_timeout_ms": smt_timeout_ms,
        "symbolic_limits": {
            "max_terms_per_poly": symbolic_limits.max_terms_per_poly,
            "max_total_terms": symbolic_limits.max_total_terms,
        },
        "smt_corroborate_with": list(smt_corroborate_with) if smt_corroborate_with is not None else [],
    }
    random_stage: Dict[str, Any] = {
        "status": "not_run",
        "executed_trials": 0,
    }
    symbolic_stage: Dict[str, Any] = {
        "status": "not_run",
    }
    smt_stage: Dict[str, Any] = {
        "status": "not_run",
    }
    symbolic_certificate: Optional[Dict[str, Any]] = None
    smt2_query: Optional[str] = None

    # ------------------------------------------------------------------
    # Phase 2: Type-check + resolve the contract for the inferred widths.
    # A failure here means the *question* is ill-formed, not that the
    # answer is "no" — return invalid (still emit artifacts for replay).
    # ------------------------------------------------------------------
    try:
        resolved = _resolve_contract(a, b, contract)
    except (ValidationError, ContractError) as exc:
        logger.warning("verify_equivalence contract/type validation failed: %s", exc)
        result = VerifyResult("invalid", f"Contract/type validation failed: {exc}")
        return _attach_artifacts(
            result,
            proof_output_dir=proof_output_dir,
            expr_a_text=expr_a_text,
            expr_b_text=expr_b_text,
            contract=contract,
            config=config,
            random_stage=random_stage,
            symbolic_stage=symbolic_stage,
            smt_stage=smt_stage,
            smt2_query=smt2_query,
            symbolic_certificate=symbolic_certificate,
        )

    # ------------------------------------------------------------------
    # Phase 3: Random concrete-value testing.
    # Distribution rationale:
    #   * The first len(edge_values) trials use deterministic *mixed* edge
    #     assignments. A common bug class is "right answer when all vars
    #     are equal but wrong otherwise"; rotating the edge cell across
    #     variables exposes such bugs immediately.
    #   * Remaining trials are PRNG draws over [-10000, 10000] — wide
    #     enough to surface coefficient mistakes, narrow enough to keep
    #     intermediate products well below 64-bit overflow (~2e16).
    # ------------------------------------------------------------------
    vars_all: List[str] = sorted(collect_variables(a) | collect_variables(b))
    rng = random.Random(seed)
    # Edge values: zero, both signs of one and two — these hit the most
    # common boundary conditions in arithmetic identities (e.g., x*0,
    # x+(-x), and small-coefficient cancellations).
    edge_values = [0, 1, -1, 2, -2]
    random_stage["status"] = "running"
    for i in range(trials):
        if i < len(edge_values):
            # Deterministic mixed edge assignments improve bug-finding compared to all-vars-equal.
            # Rotating ``i + idx`` across variables ensures every var sees
            # every edge value across the first 5 trials.
            env = {
                v: edge_values[(i + idx) % len(edge_values)]
                for idx, v in enumerate(vars_all)
            }
        else:
            # Wide-range PRNG draws — capped at 1e4 to avoid 64-bit
            # overflow in mul-heavy expressions.
            env = {v: rng.randint(-10000, 10000) for v in vars_all}
        try:
            # Evaluate concretely under ``env`` and project through the
            # contract adapter so the comparison matches what the SMT
            # stage will check (apples-to-apples between stages).
            va = _as_value_vector(evaluate_expr(a, env))
            vb = _as_value_vector(evaluate_expr(b, env))
            left_obs = apply_adapter_values(resolved.left, va)
            right_obs = apply_adapter_values(resolved.right, vb)
        except Exception as exc:
            logger.warning("verify_equivalence random stage failed | trial=%d error=%s", i + 1, exc)
            random_stage.update({"status": "invalid", "executed_trials": i + 1})
            result = VerifyResult("invalid", f"Evaluation failed on trial {i + 1}: {exc}")
            return _attach_artifacts(
                result,
                proof_output_dir=proof_output_dir,
                expr_a_text=expr_a_text,
                expr_b_text=expr_b_text,
                contract=contract,
                config=config,
                random_stage=random_stage,
                symbolic_stage=symbolic_stage,
                smt_stage=smt_stage,
                smt2_query=smt2_query,
                symbolic_certificate=symbolic_certificate,
            )
        # Equality tolerance: EXACT integer equality. Random testing
        # operates over Python ints (not floats), so there is no
        # numerical fuzziness — any divergence is a true counterexample.
        if left_obs != right_obs:
            logger.info("verify_equivalence disproved in random stage | trial=%d", i + 1)
            random_stage.update(
                {
                    "status": "disproved",
                    "executed_trials": i + 1,
                    "failed_trial": i + 1,
                    "observed_left": left_obs,
                    "observed_right": right_obs,
                }
            )
            result = VerifyResult(
                "disproved",
                (
                    f"Random contract check failed at trial {i + 1} with assignments {env}: "
                    f"observed {left_obs} vs {right_obs}"
                ),
                counterexample=env,
            )
            return _attach_artifacts(
                result,
                proof_output_dir=proof_output_dir,
                expr_a_text=expr_a_text,
                expr_b_text=expr_b_text,
                contract=contract,
                config=config,
                random_stage=random_stage,
                symbolic_stage=symbolic_stage,
                smt_stage=smt_stage,
                smt2_query=smt2_query,
                symbolic_certificate=symbolic_certificate,
            )

    random_stage.update({"status": "passed", "executed_trials": trials})

    # ------------------------------------------------------------------
    # Phase 4: Symbolic polynomial check.
    # Skipped (not failed) on complexity / unsupported-op errors so the
    # cascade falls cleanly through to SMT in the harder cases.
    # ------------------------------------------------------------------
    symbolic_skip_reason: Optional[str] = None
    try:
        symbolic_stage["status"] = "running"
        symbolic_res, symbolic_certificate = _symbolic_check(a, b, resolved, symbolic_limits)
        symbolic_stage.update({"status": symbolic_res.status, "message": symbolic_res.message})
        logger.info("verify_equivalence symbolic stage result | status=%s", symbolic_res.status)
        # Symbolic stage was decisive — return its verdict directly.
        # ("invalid" also short-circuits because it indicates a structural
        # problem the SMT call wouldn't fix.)
        if symbolic_res.status in {"proved", "disproved", "invalid"}:
            return _attach_artifacts(
                symbolic_res,
                proof_output_dir=proof_output_dir,
                expr_a_text=expr_a_text,
                expr_b_text=expr_b_text,
                contract=contract,
                config=config,
                random_stage=random_stage,
                symbolic_stage=symbolic_stage,
                smt_stage=smt_stage,
                smt2_query=smt2_query,
                symbolic_certificate=symbolic_certificate,
            )
    except SymbolicComplexityError as exc:
        # Polynomial blew past the configured term cap — fall through.
        symbolic_skip_reason = f"symbolic path skipped due to complexity: {exc}"
        symbolic_stage.update({"status": "skipped", "reason": symbolic_skip_reason})
        logger.info("verify_equivalence symbolic stage skipped due to complexity: %s", exc)
    except SymbolicError as exc:
        # Op the polynomial encoder doesn't handle — also a soft skip.
        symbolic_skip_reason = f"symbolic path skipped: {exc}"
        symbolic_stage.update({"status": "skipped", "reason": symbolic_skip_reason})
        logger.info("verify_equivalence symbolic stage skipped: %s", exc)

    # ------------------------------------------------------------------
    # Phase 5: SMT decision procedure (Z3 + optional cvc5 corroboration).
    # This is the cascade's last resort and the only stage that can
    # return "inconclusive" (timeout / unknown).
    # ------------------------------------------------------------------
    smt_res = check_equivalence(
        a,
        b,
        contract=contract,
        timeout_ms=smt_timeout_ms,
        corroborate_with=smt_corroborate_with,
    )
    logger.info(
        "verify_equivalence SMT stage result | status=%s backend=%s reason_unknown=%s",
        smt_res.status,
        smt_res.backend,
        smt_res.reason_unknown,
    )
    smt2_query = smt_res.smt2_query
    smt_stage = {
        "status": smt_res.status,
        "message": smt_res.message,
        "backend": smt_res.backend,
        "reason_unknown": smt_res.reason_unknown,
        "corroboration": (
            [entry.as_dict() for entry in smt_res.corroboration]
            if smt_res.corroboration is not None
            else []
        ),
    }
    # Compose the final message; if symbolic was skipped, prepend its
    # reason so users see why we needed SMT in the first place.
    base_msg = smt_res.message
    if symbolic_skip_reason is not None:
        base_msg = f"{symbolic_skip_reason}; {base_msg}"

    # Translate SMT outcome to VerifyResult. The mapping is direct
    # except for "inconclusive": we annotate it with the random-stage
    # confidence so users know N concrete trials at least agreed.
    if smt_res.status == "proved":
        result = VerifyResult("proved", base_msg, smt_result=smt_res)
    elif smt_res.status == "disproved":
        result = VerifyResult(
            "disproved",
            base_msg,
            counterexample=smt_res.counterexample,
            smt_result=smt_res,
        )
    elif smt_res.status == "invalid":
        result = VerifyResult("invalid", base_msg, smt_result=smt_res)
    else:
        # SMT returned "unknown" or hit the timeout — annotate with the
        # number of random trials that passed so consumers understand
        # the partial confidence we do have.
        result = VerifyResult(
            "inconclusive",
            f"{base_msg} (note: {trials} random contract checks passed)",
            smt_result=smt_res,
        )

    logger.info("verify_equivalence completed | final_status=%s", result.status)
    return _attach_artifacts(
        result,
        proof_output_dir=proof_output_dir,
        expr_a_text=expr_a_text,
        expr_b_text=expr_b_text,
        contract=contract,
        config=config,
        random_stage=random_stage,
        symbolic_stage=symbolic_stage,
        smt_stage=smt_stage,
        smt2_query=smt2_query,
        symbolic_certificate=symbolic_certificate,
    )
