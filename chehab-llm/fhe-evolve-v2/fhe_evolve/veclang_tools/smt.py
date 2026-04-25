"""SMT (Satisfiability Modulo Theories) encoding & solving for VecLang equivalence.

This module turns the **equivalence question** ("are these two VecLang
expressions identical lane-wise after the contract's adapter?") into an
**SMT-LIB satisfiability question** ("is there an assignment that makes
them differ on at least one lane?"). A primary :mod:`z3` invocation is
used in-process, with optional CLI corroboration against a second
solver (``cvc5`` by default).

Theory & encoding:

* **Theory choice — unbounded integer arithmetic (``QF_LIA`` style).**
  All VecLang values are encoded as Z3 ``Int`` (mathematical integers,
  not bit-vectors). This is intentional:
    1. The DSL semantics is over Z (not modular Z/2^n), so using bit-
       vectors would *under-approximate* and could miss bugs at large
       constants.
    2. Multiplication of Ints is non-linear; Z3 handles it well within
       short timeouts for the sizes we see, and ``cvc5`` likewise.
* **Vector handling — meta-level, not SMT-level.** Vectors of length
  ``n`` are represented as Python ``list[ExprRef]`` (length ``n``) at
  encoding time; lane-wise ops are unrolled at encoding time so the
  solver sees a flat conjunction over scalar expressions. This avoids
  the array theory and keeps queries in QF_NIA / QF_LIA.
* **Rotation as deterministic indexing.** ``<<``, ``VecAddRot``,
  ``VecMinusRot``, ``VecMulRot`` all reduce to ``v[k:] + v[:k]``
  computed at encoding time using the *known* vector length — no SMT-
  level rotation axiom is needed.
* **Equivalence query.** After contract-adapter projection,
  ``Or(left[i] != right[i] for i in lanes)`` is asserted; a successful
  ``unsat`` proves equivalence (``Forall vars . left == right``), a
  ``sat`` returns a falsifying model.

Solver configuration:

* **Backend:** Z3 (in-process Python binding).
* **Corroboration:** secondary CLI invocation of solvers named in
  ``corroborate_with`` (default ``("cvc5",)``). Conflicts (Z3 says
  ``unsat`` but cvc5 says ``sat``, or vice versa) downgrade the result
  to ``"inconclusive"`` rather than trusting one side.
* **Timeout:** wall-clock millisecond budget set on the Z3 solver via
  ``solver.set("timeout", ms)`` and on each external solver via
  ``subprocess.run(timeout=...)``. ``timeout_ms <= 0`` disables it.
* **Incremental:** No, queries are one-shot — a fresh ``Solver`` is
  built per call so no learned-clause state leaks between checks.

The module is intentionally side-effect free aside from logging and
the optional ``subprocess`` invocations of external solvers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import shutil
import subprocess
from typing import Any, Dict, List, Literal, Optional, Sequence

from .ast import Const, Expr, Op, Var
from .contracts import (
    ContractError,
    EquivalenceContract,
    apply_adapter_generic,
    input_projection_contract,
    strict_contract,
)
from .semantics import TypeInfo, ValidationError, validate_chehab

logger = logging.getLogger(__name__)


class SmtError(RuntimeError):
    """Raised for any SMT-stage internal error (encoding, solver missing).

    Distinct from :class:`SmtResult` (which is the *return type* for
    decided/undecided outcomes). ``SmtError`` is reserved for
    **structural** failures during SMT setup (e.g., the ``z3-solver``
    package isn't installed, or an unsupported VecLang op was reached).
    Caught by :func:`check_equivalence` and converted into either
    ``status="inconclusive"`` (solver unavailable) or
    ``status="invalid"`` (encoding error).
    """
    pass


def _require_z3():
    """Lazy-import the ``z3`` Python module; raise ``SmtError`` if missing.

    Done lazily so simply importing this module does not pull Z3 into
    every Python process — only the verification subsystem needs it.

    Returns:
        The imported ``z3`` module object.

    Raises:
        SmtError: When ``import z3`` fails (binding not installed or
            shared lib not loadable).

    Called by:
        :func:`check_equivalence`.

    Calls:
        Built-in ``import``.
    """
    try:
        import z3  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise SmtError("z3-solver is required for SMT verification") from exc
    return z3


def _format_type(t: TypeInfo) -> str:
    """Pretty-print a :class:`TypeInfo` for use in error messages.

    Args:
        t: Result of :func:`validate_chehab`.

    Returns:
        ``"scalar"`` or ``"vector[N]"``.

    Called by:
        :func:`check_equivalence` (error path only).
    """
    if t.kind == "scalar":
        return "scalar"
    return f"vector[{t.vec_len}]"


def _type_width(t: TypeInfo) -> int:
    """Return the number of lanes implied by a TypeInfo (scalar = 1).

    Args:
        t: Validated type.

    Returns:
        ``1`` for scalars, ``vec_len`` for vectors.

    Called by:
        :func:`check_equivalence` for adapter resolution.
    """
    if t.kind == "scalar":
        return 1
    # The validator should always populate ``vec_len`` for vectors;
    # assertion guards against a torn/partial validator output.
    assert t.vec_len is not None
    return t.vec_len


def _as_vector(value: Any) -> List[Any]:
    """Wrap a scalar SMT term in a singleton list (no-op for vectors).

    Mirrors :func:`verify._as_value_vector` but for SMT terms instead
    of concrete ints — keeps adapter application uniform.

    Args:
        value: An ``ExprRef`` (scalar) or ``list[ExprRef]`` (vector).

    Returns:
        A list, length 1 if ``value`` was scalar.

    Called by:
        :func:`check_equivalence` immediately after :func:`encode_expr`.
    """
    if isinstance(value, list):
        return value
    return [value]


def encode_expr(expr: Expr, env: Dict[str, Any], z3: Any) -> Any:
    """Recursively translate a VecLang expression to a Z3 term tree.

    The encoding is **direct & axiom-free**:
      * ``Const(n)``                 -> ``z3.IntVal(n)``  (mathematical Z)
      * ``Var(x)``                   -> shared ``z3.Int(x)`` (one symbol per
                                        variable name, cached in ``env``)
      * ``+`` / ``-`` / ``*`` (scalar)-> Z3's ``+`` / ``-`` / ``*`` (lifted
                                        ``__add__`` etc on ``ExprRef``)
      * ``Vec(...)``                 -> Python list of encoded children
      * ``VecAdd``/``VecMul``/...    -> Python list-comprehension over
                                        equal-length vectors, lane-wise
      * ``<<`` / ``Vec*Rot``         -> Python slice rotation; the shift
                                        MUST be a ``Const`` so we can
                                        normalize ``k mod len(v)`` and
                                        unroll at encoding time
    No SMT-level vector / array theory is used — vectors are unrolled
    here, leaving QF_NIA terms for the solver.

    Args:
        expr: Any :class:`Expr` from the parser/AST.
        env: Mutable map ``var name -> z3.Int(name)`` shared across the
            walk so multiple uses of the same variable resolve to the
            same Z3 symbol (otherwise the solver wouldn't know they're
            equal). Also reused later by :func:`_extract_counterexample`
            to project the model onto user-visible variables.
        z3: The imported Z3 module (passed in to avoid re-importing
            and to allow testing with mocks).

    Returns:
        Either a single Z3 ``ExprRef`` (scalar result) or a Python
        ``list[ExprRef]`` (vector result, length matches the source
        expression's static width).

    Raises:
        SmtError: For unknown AST node types, wrong operand counts,
            scalar-vs-vector operand mismatches, non-``Const`` rotation
            shifts, empty rotation operand, or unsupported operator
            names.

    Called by:
        :func:`check_equivalence` (twice — once per side).

    Calls:
        Itself recursively; constructs Z3 terms via the operator
        overloads on ``ExprRef`` (``+``, ``-``, ``*``, unary ``-``).
    """
    if isinstance(expr, Const):
        # Pure integer constant — wraps Python int into a Z3 IntVal.
        return z3.IntVal(expr.value)
    if isinstance(expr, Var):
        # First occurrence allocates a fresh Z3 Int; later occurrences
        # reuse the same symbol so the solver sees a shared identity.
        if expr.name not in env:
            env[expr.name] = z3.Int(expr.name)
        return env[expr.name]
    if not isinstance(expr, Op):
        # Defensive: AST has only Const/Var/Op so anything else is a bug.
        raise SmtError(f"Unknown Expr node {expr}")

    op = expr.op
    args = expr.args

    # ---- Scalar binary "+" -------------------------------------------------
    # Strict scalar dispatch: a vector operand here would be a *type*
    # error (the parser & validator should never emit it), but checking
    # gives a clearer message than a Z3 type error.
    if op == "+":
        if len(args) != 2:
            raise SmtError("operator '+' needs exactly 2 operands")
        a = encode_expr(args[0], env, z3)
        b = encode_expr(args[1], env, z3)
        if isinstance(a, list) or isinstance(b, list):
            raise SmtError("scalar operator '+' received vector operand; use VecAdd instead")
        # ``+`` on Z3 ExprRefs constructs an ``Add`` node (Int sort).
        return a + b

    # ---- Scalar binary "*" -------------------------------------------------
    # Note: this introduces non-linearity into the query. Z3 still
    # decides QF_NIA fragments well in practice for our inputs.
    if op == "*":
        if len(args) != 2:
            raise SmtError("operator '*' needs exactly 2 operands")
        a = encode_expr(args[0], env, z3)
        b = encode_expr(args[1], env, z3)
        if isinstance(a, list) or isinstance(b, list):
            raise SmtError("scalar operator '*' received vector operand; use VecMul instead")
        return a * b

    # ---- Scalar "-" (unary OR binary) -------------------------------------
    # The parser produces a single ``-`` op for both forms; arity decides.
    if op == "-":
        if len(args) == 1:
            a = encode_expr(args[0], env, z3)
            if isinstance(a, list):
                raise SmtError("scalar operator '-' (unary) received vector operand; use VecNeg instead")
            return -a
        if len(args) == 2:
            a = encode_expr(args[0], env, z3)
            b = encode_expr(args[1], env, z3)
            if isinstance(a, list) or isinstance(b, list):
                raise SmtError("scalar operator '-' received vector operand; use VecMinus instead")
            return a - b
        raise SmtError("operator '-' needs 1 or 2 operands")

    # ---- Vector literal ----------------------------------------------------
    # Encoded as a Python list of Z3 terms — the meta-level "vector".
    if op == "Vec":
        return [encode_expr(a, env, z3) for a in args]

    # ---- Pointwise vector ops ---------------------------------------------
    # Lane-wise unrolling at encoding time keeps the SMT query in
    # QF_LIA / QF_NIA without invoking the array theory.
    if op in {"VecAdd", "VecMinus", "VecMul"}:
        if len(args) != 2:
            raise SmtError(f"{op} expects 2 operands")
        a = encode_expr(args[0], env, z3)
        b = encode_expr(args[1], env, z3)
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise SmtError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            return [x + y for x, y in zip(a, b)]
        if op == "VecMinus":
            return [x - y for x, y in zip(a, b)]
        return [x * y for x, y in zip(a, b)]

    # ---- Vector negation ---------------------------------------------------
    if op == "VecNeg":
        if len(args) != 1:
            raise SmtError("VecNeg expects 1 operand")
        v = encode_expr(args[0], env, z3)
        if not isinstance(v, list):
            raise SmtError("VecNeg operand must be vector")
        return [-x for x in v]

    # ---- Rotation family ---------------------------------------------------
    # ``<<``        : pure rotate-left by k.
    # ``VecAddRot`` : v + rot(v, k)  (lane-wise add of v with its rotated copy)
    # ``VecMinusRot``: v - rot(v, k)
    # ``VecMulRot`` : v * rot(v, k)
    # The shift MUST be a Const so we can compute ``k mod n`` and unroll
    # the rotation at encoding time. A symbolic shift would need an
    # SMT-level rotation axiom which we deliberately avoid.
    if op in {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}:
        if len(args) != 2:
            raise SmtError(f"{op} expects 2 operands (vector, shift)")
        v = encode_expr(args[0], env, z3)
        k = args[1]
        if not isinstance(v, list):
            raise SmtError(f"{op} first operand must be vector")
        if not isinstance(k, Const):
            raise SmtError(f"{op} shift must be Const int")
        if len(v) == 0:
            raise SmtError(f"{op} vector operand cannot be empty")
        # Normalize shift mod length so rotate-by-(-1) and rotate-by-(n-1)
        # produce the same Z3 query.
        k_norm = k.value % len(v)
        rot = v[k_norm:] + v[:k_norm]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            return [x + y for x, y in zip(v, rot)]
        if op == "VecMinusRot":
            return [x - y for x, y in zip(v, rot)]
        if op == "VecMulRot":
            return [x * y for x, y in zip(v, rot)]

    # Unknown / unsupported operator — caller treats as encoding error.
    raise SmtError(f"Unsupported operator '{op}'")


def _extract_counterexample(solver: Any, env: Dict[str, Any]) -> Dict[str, Any]:
    """Project a Z3 ``sat`` model onto user-visible variable names.

    On a ``sat`` result the solver holds a model assigning a value to
    every Z3 symbol it has seen. This helper restricts that model to
    the *original VecLang variable names* (the keys of ``env``) and
    converts each value to a plain Python ``int`` when possible, falling
    back to a string repr (e.g., for arrays / unresolved symbols).

    ``model_completion=True`` ensures variables that aren't strictly
    needed by the model still get a default value rather than ``None``.

    Args:
        solver: Z3 ``Solver`` instance whose ``check()`` returned ``sat``.
        env: ``var name -> z3.Int(name)`` map populated during encoding.

    Returns:
        ``{var_name: int_or_str}``. Empty dict if any step raises (the
        verdict is still valid, we just can't pretty-print the model).

    Called by:
        :func:`check_equivalence` after a ``sat`` outcome.

    Calls:
        Z3's ``solver.model()`` and ``Model.evaluate``.
    """
    try:
        model = solver.model()
        cex: Dict[str, Any] = {}
        for name, sym in env.items():
            # ``model_completion=True`` returns a default for don't-care vars.
            val = model.evaluate(sym, model_completion=True)
            try:
                cex[name] = val.as_long()
            except Exception:
                # Non-int (rational, string, array...) — preserve as text.
                cex[name] = str(val)
        return cex
    except Exception:
        # If anything goes wrong (model gone, value unprintable...) we
        # still return *something* (an empty dict) — never lose the verdict.
        return {}


#: Final SMT verdict returned to the cascade in :class:`SmtResult.status`.
SmtStatus = Literal["proved", "disproved", "inconclusive", "invalid"]


#: Status reported by an *external* CLI solver subprocess. ``sat``/``unsat``/
#: ``unknown`` come from the solver itself; ``unavailable``/``timeout``/
#: ``error`` are wrapper-level outcomes (no binary, killed, parse error).
ExternalSolverStatus = Literal["sat", "unsat", "unknown", "unavailable", "timeout", "error"]


@dataclass(frozen=True)
class ExternalSolverResult:
    """One row in the corroboration table for an SMT query.

    Created per external solver invocation by :func:`_run_external_solver`.
    Surfaces both *what the solver said* (``status``) and *whether we
    could even reach it* (``unavailable``/``timeout``/``error``).

    Attributes:
        solver: Logical name of the solver (e.g., ``"cvc5"``).
        status: One of :data:`ExternalSolverStatus`.
        raw_output: Up to 4000 chars of combined stdout/stderr (truncated
            to keep manifests small). ``None`` when nothing was captured.
        error: Free-text diagnostic ("timeout", "unsupported solver",
            ``str(exception)``…). ``None`` on success.
        version: First line of ``solver --version`` output (truncated to
            200 chars). Used to make manifests reproducible across
            solver upgrades.
    """

    solver: str
    status: ExternalSolverStatus
    raw_output: Optional[str] = None
    error: Optional[str] = None
    version: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """Serialize this row for the artifact manifest.

        Returns:
            Plain dict with the five fields, JSON-safe.

        Called by:
            :func:`verify._attach_artifacts` (via ``smt_stage``) and
            :func:`replay_proof.replay_manifest`.
        """
        return {
            "solver": self.solver,
            "status": self.status,
            "raw_output": self.raw_output,
            "error": self.error,
            "version": self.version,
        }


@dataclass(frozen=True)
class SmtResult:
    """Frozen SMT outcome consumed by :func:`verify_equivalence`.

    Attributes:
        status: Final SMT verdict (see :data:`SmtStatus`). Carries the
            cascade's authoritative answer for the SMT stage.
        message: Human-readable explanation including the contract name
            and any corroboration summary.
        counterexample: ``var -> int`` model on ``"disproved"`` (and on
            corroboration-conflict cases preserving the model). ``None``
            otherwise.
        reason_unknown: Z3's ``reason_unknown()`` text when status is
            ``"inconclusive"`` (e.g., ``"timeout"``, ``"max. resource
            limit exceeded"``).
        smt2_query: SMT-LIB2 source the primary solver was given. Saved
            for the artifact bundle so external solvers can re-run the
            *exact* query.
        corroboration: List of :class:`ExternalSolverResult` rows from
            the secondary solvers. ``None`` (vs empty list) signals
            "corroboration was not attempted at all".
        backend: Identifier of the primary solver, hard-coded to
            ``"z3"`` because in-process binding is the only one we use.
    """

    status: SmtStatus
    message: str
    counterexample: Optional[Dict[str, Any]] = field(default=None)
    reason_unknown: Optional[str] = field(default=None)
    smt2_query: Optional[str] = field(default=None)
    corroboration: Optional[List[ExternalSolverResult]] = field(default=None)
    backend: str = "z3"

    @property
    def equivalent(self) -> bool:
        """``True`` iff the SMT stage independently proved equivalence.

        Distinct from :attr:`VerifyResult.ok` because it does not consider
        the random or symbolic stages.
        """
        return self.status == "proved"


def _solver_command(solver: str) -> Optional[List[str]]:
    """Look up the CLI invocation for a named external SMT solver.

    Each command is configured to read SMT-LIB2 from stdin and produce
    machine-parseable output (``sat`` / ``unsat`` / ``unknown`` on its
    own line) plus models when the query is satisfiable.

    Args:
        solver: Logical solver name (``"z3"`` or ``"cvc5"``).

    Returns:
        ``argv`` list ready for :func:`subprocess.run`, or ``None`` for
        an unsupported name (caller treats as ``"error"``).

    Called by:
        :func:`_solver_version`, :func:`_run_external_solver`.
    """
    if solver == "cvc5":
        # ``--produce-models`` is needed if we ever want to inspect a
        # cvc5 sat model, although today we only read its yes/no verdict.
        return ["cvc5", "--lang=smt2", "--produce-models"]
    if solver == "z3":
        # ``-in`` makes z3 read SMT-LIB from stdin instead of a file.
        return ["z3", "-smt2", "-in"]
    return None


def _parse_solver_output(text: str) -> Optional[str]:
    """Scan combined stdout+stderr for the verdict token.

    SMT-LIB outputs the verdict as a bare line containing exactly
    ``sat``, ``unsat``, or ``unknown``. Other lines (info, warnings)
    are ignored. The first matching line wins.

    Args:
        text: Raw combined output of the solver subprocess.

    Returns:
        The lowercase verdict token, or ``None`` if no recognizable
        line was present.

    Called by:
        :func:`_run_external_solver`.
    """
    for line in text.splitlines():
        token = line.strip().lower()
        if token in {"sat", "unsat", "unknown"}:
            return token
    return None


def _solver_version(solver: str) -> Optional[str]:
    """Probe ``solver --version`` so we can record it in the manifest.

    A short hard-coded 2-second timeout is used because some solvers
    print the version then idle waiting for input. Errors are silenced
    — version recording is best-effort.

    Args:
        solver: Logical solver name.

    Returns:
        First line of version output (truncated to 200 chars), or
        ``None`` if unavailable.

    Called by:
        :func:`_run_external_solver`.
    """
    cmd = _solver_command(solver)
    if cmd is None:
        return None
    binary = cmd[0]
    # ``shutil.which`` avoids a shell-spawn just to confirm the binary
    # is on PATH; fast and side-effect free.
    if shutil.which(binary) is None:
        return None
    try:
        proc = subprocess.run(
            [binary, "--version"],
            text=True,
            capture_output=True,
            timeout=2.0,
            check=False,
        )
    except Exception:
        return None
    # Some tools print to stderr instead of stdout; merge both.
    combined = "\n".join(part for part in [proc.stdout, proc.stderr] if part).strip()
    if len(combined) == 0:
        return None
    first_line = combined.splitlines()[0].strip()
    # Truncate to 200 chars to keep manifests small.
    return first_line[:200] if len(first_line) > 200 else first_line


def _run_external_solver(solver: str, smt2_query: str, timeout_ms: int) -> ExternalSolverResult:
    """Invoke an external SMT-LIB2 solver and capture its verdict.

    The function is robust to *every* failure mode (missing binary,
    timeout, non-zero exit, garbled output) — corroboration must never
    crash the verifier; it is purely advisory.

    Args:
        solver: Logical solver name; must be supported by
            :func:`_solver_command`.
        smt2_query: Full SMT-LIB2 source as a single string. Typically
            obtained from ``z3.Solver.to_smt2()``.
        timeout_ms: Wall-clock budget for the subprocess call. ``<= 0``
            disables the timeout (for offline replay / debugging).

    Returns:
        :class:`ExternalSolverResult` summarising the outcome. Output is
        truncated to 4000 chars to keep manifests small.

    Called by:
        :func:`_run_corroboration` (cascade) and
        :mod:`replay_proof.replay_manifest` (offline replay).

    Calls:
        :func:`_solver_command`, :func:`_solver_version`,
        :func:`shutil.which`, :func:`subprocess.run`,
        :func:`_parse_solver_output`.
    """
    logger.debug(
        "Running external solver corroboration | solver=%s timeout_ms=%d query_chars=%d",
        solver,
        timeout_ms,
        len(smt2_query),
    )
    cmd = _solver_command(solver)
    # Probe version up front so even error returns include it for
    # reproducibility.
    version = _solver_version(solver)
    if cmd is None:
        logger.warning("Unsupported external solver requested | solver=%s", solver)
        return ExternalSolverResult(
            solver=solver,
            status="error",
            error="unsupported solver",
            version=version,
        )
    if shutil.which(cmd[0]) is None:
        # Binary not installed — this is a *normal* outcome on minimal
        # CI / production images, not an error condition for the run.
        logger.info("External solver unavailable | solver=%s binary=%s", solver, cmd[0])
        return ExternalSolverResult(
            solver=solver,
            status="unavailable",
            error=f"solver binary '{cmd[0]}' not found",
            version=version,
        )

    # Convert to seconds; floor at 1ms so a tiny ms budget still passes
    # the subprocess.run validation. ``None`` disables the timeout.
    timeout_s: Optional[float] = None if timeout_ms <= 0 else max(timeout_ms / 1000.0, 0.001)
    try:
        proc = subprocess.run(
            cmd,
            input=smt2_query,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        logger.warning("External solver timed out | solver=%s timeout_ms=%d", solver, timeout_ms)
        return ExternalSolverResult(solver=solver, status="timeout", error="timeout", version=version)
    except Exception as exc:
        # OSError, permission errors, etc. Don't propagate — it would
        # make the whole verification look broken.
        logger.warning("External solver invocation failed | solver=%s error=%s", solver, exc)
        return ExternalSolverResult(solver=solver, status="error", error=str(exc), version=version)

    # Merge stdout+stderr because solvers vary on which stream they use
    # for the verdict line.
    combined = "\n".join(part for part in [proc.stdout, proc.stderr] if part).strip()
    parsed = _parse_solver_output(combined)
    if parsed in {"sat", "unsat", "unknown"}:
        logger.debug("External solver completed | solver=%s status=%s", solver, parsed)
        return ExternalSolverResult(
            solver=solver,
            status=parsed,
            # Truncate to 4 kB — enough for diagnostics, small enough
            # that thousands of manifests stay manageable.
            raw_output=combined[:4000] if combined else None,
            version=version,
        )

    # No recognizable verdict line. If the process exited cleanly we
    # call it "unknown" (solver may have refused), otherwise "error".
    status: ExternalSolverStatus = "error" if proc.returncode != 0 else "unknown"
    logger.warning(
        "External solver returned unrecognized output | solver=%s exit=%d status=%s",
        solver,
        proc.returncode,
        status,
    )
    return ExternalSolverResult(
        solver=solver,
        status=status,
        raw_output=combined[:4000] if combined else None,
        error=f"unrecognized solver output (exit={proc.returncode})",
        version=version,
    )


def _run_corroboration(
    solvers: Sequence[str],
    smt2_query: Optional[str],
    timeout_ms: int,
) -> List[ExternalSolverResult]:
    """Sequentially invoke each named external solver and collect rows.

    Sequential (not parallel) by design: corroboration is opportunistic
    and the per-solver subprocess timeout already bounds total time.
    Parallelism would only hide bugs on machines with few cores.

    Args:
        solvers: Logical names of corroborator solvers.
        smt2_query: SMT-LIB2 source, or ``None`` if the primary solver
            failed to serialize.
        timeout_ms: Wall-clock budget passed to each subprocess.

    Returns:
        List of rows in the order solvers were requested. Empty when
        ``smt2_query`` is None or no solvers requested.

    Called by:
        :func:`check_equivalence`.

    Calls:
        :func:`_run_external_solver` once per name.
    """
    if smt2_query is None or len(solvers) == 0:
        # Nothing to corroborate against — return an empty list (NOT None
        # so the manifest field is always a list).
        return []
    return [_run_external_solver(solver, smt2_query, timeout_ms) for solver in solvers]


def _has_corroboration_conflict(primary_status: SmtStatus, corroboration: Sequence[ExternalSolverResult]) -> bool:
    """Detect whether any corroborator definitively contradicts Z3.

    Mapping: ``proved`` <-> ``unsat`` (no falsifying assignment),
    ``disproved`` <-> ``sat``. Only ``sat``/``unsat`` rows are decisive;
    ``unknown``/``timeout``/``unavailable`` etc. are ignored (they don't
    constitute disagreement, just absence of confirmation).

    Args:
        primary_status: Z3's verdict.
        corroboration: External solver rows.

    Returns:
        ``True`` iff at least one solver returned the *opposite* verdict.

    Called by:
        :func:`check_equivalence` (post-Z3 outcome path).
    """
    expected: Optional[str] = None
    if primary_status == "proved":
        expected = "unsat"
    elif primary_status == "disproved":
        expected = "sat"
    if expected is None:
        # ``inconclusive`` and ``invalid`` have nothing to corroborate.
        return False

    for result in corroboration:
        if result.status in {"sat", "unsat"} and result.status != expected:
            return True
    return False


def _format_corroboration(corroboration: Sequence[ExternalSolverResult]) -> str:
    """Concise inline summary of corroborators for the result message.

    Example: ``"cvc5=unsat, yices=unknown"``.

    Args:
        corroboration: External solver rows.

    Returns:
        Comma-separated ``solver=status`` pairs, or empty string.

    Called by:
        :func:`check_equivalence`.
    """
    if len(corroboration) == 0:
        return ""
    pieces = [f"{r.solver}={r.status}" for r in corroboration]
    return ", ".join(pieces)


def check_equivalence(
    expr_a: Expr,
    expr_b: Expr,
    contract: Optional[EquivalenceContract] = None,
    timeout_ms: int = 5000,
    corroborate_with: Optional[Sequence[str]] = ("cvc5",),
) -> SmtResult:
    """Decide VecLang equivalence under a contract using Z3 (+ corroborators).

    Pipeline:
        1. Validate inputs and resolve the contract for the inferred
           widths (``invalid`` on type/contract failure).
        2. Lazy-import Z3; if missing, return ``inconclusive`` so
           callers can still rely on random/symbolic stages.
        3. Encode both expressions to Z3 terms (:func:`encode_expr`).
        4. Apply the contract adapters with Z3's algebra (Int add /
           Int mul-by-const / Int zero) to get the *observable* lanes.
        5. Build the inequivalence query
           ``Or(left_obs[i] != right_obs[i])`` (per-lane disjunction).
        6. ``solver.set("timeout", timeout_ms)`` and ``solver.check()``.
           Save the SMT-LIB2 query for the artifact bundle.
        7. Run corroborators on the same query (best-effort).
        8. Map (Z3 verdict, corroboration) -> :class:`SmtResult`. A
           definitive corroboration conflict downgrades a Z3
           ``proved``/``disproved`` to ``inconclusive``.

    Args:
        expr_a: Parsed left expression.
        expr_b: Parsed right expression.
        contract: Equivalence contract (default
            :func:`input_projection_contract`).
        timeout_ms: Wall-clock budget for Z3 *and* each external
            corroborator (each gets the full budget; not shared).
        corroborate_with: Solver names to cross-check against.
            ``None``/empty disables corroboration.

    Returns:
        :class:`SmtResult` with the verdict, optional model, raw
        SMT-LIB2 source, and corroboration rows.

    Raises:
        Does not raise: every error path becomes a ``status="invalid"``
        or ``status="inconclusive"`` result.

    Called by:
        :func:`verify_equivalence` (Phase 5 of the cascade) and
        :mod:`evaluate_veclang` style external test harnesses.

    Calls:
        :func:`validate_chehab`, :func:`_require_z3`,
        :func:`encode_expr`, :func:`apply_adapter_generic`,
        :func:`_run_corroboration`, :func:`_extract_counterexample`.
    """
    logger.info(
        "SMT check start | timeout_ms=%d corroborate_with=%s",
        timeout_ms,
        list(corroborate_with) if corroborate_with is not None else [],
    )
    # ------------------------------------------------------------------
    # Phase 0: Argument validation. Mirrors verify_equivalence but
    # localised because check_equivalence can also be called directly
    # by tests.
    # ------------------------------------------------------------------
    if contract is None:
        contract = input_projection_contract()
    if not isinstance(contract, EquivalenceContract):
        logger.warning("SMT check invalid contract type=%s", type(contract).__name__)
        return SmtResult("invalid", "contract must be an EquivalenceContract")
    if not isinstance(timeout_ms, int) or timeout_ms < 0:
        logger.warning("SMT check invalid timeout_ms=%r", timeout_ms)
        return SmtResult("invalid", f"timeout_ms must be a non-negative int, got {timeout_ms!r}")
    if corroborate_with is None:
        corroborate_with = ()
    if isinstance(corroborate_with, (str, bytes)) or not isinstance(corroborate_with, Sequence):
        logger.warning("SMT check invalid corroborate_with type=%s", type(corroborate_with).__name__)
        return SmtResult("invalid", "corroborate_with must be a sequence of solver names")
    if not all(isinstance(name, str) for name in corroborate_with):
        logger.warning("SMT check invalid corroborate_with entries")
        return SmtResult("invalid", "corroborate_with entries must be strings")

    # Phase 1: Type-check + contract resolution. Same shape as in
    # verify_equivalence; duplicated here because check_equivalence is
    # also a public entry-point.
    try:
        type_a = validate_chehab(expr_a)
        type_b = validate_chehab(expr_b)
    except ValidationError as exc:
        logger.warning("SMT check type validation failed: %s", exc)
        return SmtResult("invalid", f"Validation failed: {exc}")

    width_a = _type_width(type_a)
    width_b = _type_width(type_b)
    try:
        resolved = contract.resolve(width_a, width_b)
    except ContractError as exc:
        logger.warning("SMT check contract resolution failed: %s", exc)
        return SmtResult(
            "invalid",
            (
                "Contract resolution failed: "
                f"{exc} (left={_format_type(type_a)}, right={_format_type(type_b)})"
            ),
        )

    # Phase 2: Lazy-import Z3. If absent, that's an environment issue,
    # not a structural one — return *inconclusive* (NOT invalid) so the
    # caller's random/symbolic stages still carry weight.
    try:
        z3 = _require_z3()
    except SmtError as exc:
        logger.warning("SMT check unavailable: %s", exc)
        return SmtResult("inconclusive", f"SMT unavailable: {exc}")

    # ``env`` is shared by both sides so identical variable names map to
    # the same Z3 symbol — essential for the equivalence semantics
    # (the same x must mean the same x on both sides).
    env: Dict[str, Any] = {}
    try:
        a_enc = encode_expr(expr_a, env, z3)
        b_enc = encode_expr(expr_b, env, z3)
    except SmtError as exc:
        logger.warning("SMT encoding error: %s", exc)
        return SmtResult("invalid", f"Encoding error: {exc}")

    # Phase 3: Apply the contract adapter using Z3's algebra.
    #   * add_fn: native Int + Int (overloaded ExprRef.__add__).
    #   * mul_const_fn: lift Python int constants via IntVal so the
    #     query stays in QF_LIA when the adapter is purely linear.
    #   * zero_fn: IntVal(0) as additive identity.
    # The same adapter is used for both sides so projection semantics
    # are byte-for-byte consistent with the random/symbolic stages.
    try:
        a_obs = apply_adapter_generic(
            resolved.left,
            _as_vector(a_enc),
            add_fn=lambda x, y: x + y,
            mul_const_fn=lambda c, v: z3.IntVal(c) * v,
            zero_fn=lambda: z3.IntVal(0),
        )
        b_obs = apply_adapter_generic(
            resolved.right,
            _as_vector(b_enc),
            add_fn=lambda x, y: x + y,
            mul_const_fn=lambda c, v: z3.IntVal(c) * v,
            zero_fn=lambda: z3.IntVal(0),
        )
    except ContractError as exc:
        logger.warning("SMT adapter application error: %s", exc)
        return SmtResult("invalid", f"Adapter application error: {exc}")

    # Sanity: both sides must produce the same number of observable lanes.
    if len(a_obs) != len(b_obs):
        logger.warning("SMT internal adapter output mismatch | left=%d right=%d", len(a_obs), len(b_obs))
        return SmtResult(
            "invalid",
            f"Internal error: adapter output width mismatch ({len(a_obs)} vs {len(b_obs)})",
        )

    # Phase 4: Build the inequivalence query.
    # We assert that AT LEAST ONE lane differs (Or). UNSAT ⇒ no such
    # assignment exists ⇒ all lanes always equal ⇒ proved.
    # Empty lane list (degenerate adapter) becomes BoolVal(False), which
    # is trivially unsat — i.e., vacuously equivalent. This matches the
    # contract's intent: nothing to compare ⇒ no disagreement possible.
    neq_lanes = [x != y for x, y in zip(a_obs, b_obs)]
    neq_constraint = z3.BoolVal(False) if len(neq_lanes) == 0 else z3.Or(neq_lanes)

    # Fresh solver per call — no incremental state leaks across
    # verifications. Timeout is the in-process Z3 wall-clock budget
    # (milliseconds); ``check()`` will return ``unknown`` on hit.
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(neq_constraint)
    try:
        # Serialize the exact query for the artifact bundle. Z3's
        # to_smt2() can rarely fail on internal types; treat as best-effort.
        smt2_query = solver.to_smt2()
    except Exception:
        smt2_query = None

    res = solver.check()
    # Phase 5: Best-effort cross-check with external solvers. We pass
    # them the same SMT-LIB2 source so they're answering the *exact*
    # question Z3 saw, not a re-encoding.
    corroboration = _run_corroboration(corroborate_with, smt2_query, timeout_ms)
    logger.info(
        "SMT solver finished | z3_result=%s corroboration_count=%d",
        res,
        len(corroboration),
    )
    corroboration_msg = _format_corroboration(corroboration)
    corroboration_suffix = f"; corroboration: {corroboration_msg}" if corroboration_msg else ""

    # Phase 6: Map Z3's verdict + corroboration to the final result.
    if res == z3.unsat:
        # Z3 says "no falsifying lane assignment" ⇒ proved equivalent.
        # But if any external solver said "sat", a definitive conflict
        # demands inconclusive — we never resolve disagreements unilaterally.
        if _has_corroboration_conflict("proved", corroboration):
            logger.warning("SMT corroboration conflict for proved result")
            return SmtResult(
                "inconclusive",
                (
                    f"SMT backend disagreement under contract '{contract.name}'"
                    f"{corroboration_suffix}"
                ),
                smt2_query=smt2_query,
                corroboration=corroboration,
            )
        return SmtResult(
            "proved",
            (
                f"SMT proved equivalence under contract '{contract.name}'"
                f"{corroboration_suffix}"
            ),
            smt2_query=smt2_query,
            corroboration=corroboration,
        )
    if res == z3.sat:
        # A falsifying assignment exists — extract it as a counterexample
        # for the user. We still hand back ``cex`` even on a corroboration
        # conflict; offline replay can sanity-check it against the AST.
        cex = _extract_counterexample(solver, env)
        if _has_corroboration_conflict("disproved", corroboration):
            logger.warning("SMT corroboration conflict for disproved result")
            return SmtResult(
                "inconclusive",
                (
                    f"SMT backend disagreement under contract '{contract.name}'"
                    f"{corroboration_suffix}"
                ),
                counterexample=cex,
                smt2_query=smt2_query,
                corroboration=corroboration,
            )
        return SmtResult(
            "disproved",
            (
                f"SMT found a counterexample under contract '{contract.name}'"
                f"{corroboration_suffix}"
            ),
            counterexample=cex,
            smt2_query=smt2_query,
            corroboration=corroboration,
        )

    # Phase 6b: Z3 returned ``unknown`` (timeout, resource cap, or
    # incompleteness for the theory). Capture its self-reported reason
    # for the manifest so users can decide whether to bump the timeout.
    reason: Optional[str] = None
    try:
        reason = solver.reason_unknown()
    except Exception:
        reason = None
    if reason:
        logger.info("SMT returned unknown with reason | reason=%s", reason)
        return SmtResult(
            "inconclusive",
            (
                f"SMT returned unknown under contract '{contract.name}' (reason: {reason})"
                f"{corroboration_suffix}"
            ),
            reason_unknown=reason,
            smt2_query=smt2_query,
            corroboration=corroboration,
        )
    logger.info("SMT returned unknown without reason")
    return SmtResult(
        "inconclusive",
        f"SMT returned unknown under contract '{contract.name}'{corroboration_suffix}",
        smt2_query=smt2_query,
        corroboration=corroboration,
    )
