"""VecLang semantics: type validator + concrete-value interpreter.

This module is the *executable* description of what a VecLang program
means. It exposes three related facilities:

  1. **Static typing / shape checking** via :func:`validate_chehab`,
     which walks the AST and ensures every operator is applied with
     the right arity and operand kind (scalar vs vector), with all
     vectors agreeing on a single ambient length.

  2. **Concrete evaluation** via :func:`evaluate_expr`, a small
     reference interpreter that runs the program on integer test
     inputs. This is used by the equivalence-checking pipeline to
     compare a candidate against the reference under random
     assignments — a cheap probabilistic equivalence check that
     complements the symbolic polynomial check in :mod:`.normal_form`.

  3. **Free-variable extraction** via :func:`collect_variables` and
     :func:`generate_random_assignments`, which together produce
     deterministic random environments for the interpreter.

Pipeline position:
    AST -> :func:`validate_chehab` (typing) -> :func:`evaluate_expr`
    over many envs (random testing) -> compared against reference. If
    everything matches, the candidate proceeds to the symbolic check
    in :mod:`.normal_form`.

Operator categories (sets exported as module constants):
    SCALAR_OPS         scalar arithmetic: +, -, *
    VECTOR_OPS         every operator that produces a vector result
    VECTOR_BINARY_OPS  pointwise binary on two equal-length vectors
    VECTOR_UNARY_OPS   pointwise unary on one vector
    VECTOR_ROT_OPS     rotation-based ops (<<, VecAddRot, ...)
    ALLOWED_OPS        the union; anything outside is rejected.

Type system: very small. Types are either ``"scalar"`` or
``"vector"`` with a single length parameter. *All* vectors in a single
program must share the same length (the ambient SIMD width); the
:class:`TypeContext` enforces this invariant globally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Set
import random

from .ast import Const, Expr, Op, Var, walk


# Scalar arithmetic — these compile to plain integer arithmetic in the
# test interpreter and to ct/ct or ct/pt SEAL ops in the FHE backend.
SCALAR_OPS = {"+", "-", "*"}
VECTOR_OPS = {
    "Vec",
    "VecAdd",
    "VecMinus",
    "VecMul",
    "VecNeg",
    "<<",
    "VecAddRot",
    "VecMinusRot",
    "VecMulRot",
}

# Sub-categorisation drives the per-op typing rules below.
VECTOR_BINARY_OPS = {"VecAdd", "VecMinus", "VecMul"}
VECTOR_UNARY_OPS = {"VecNeg"}
VECTOR_ROT_OPS = {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}

# Every operator the type-checker / interpreter accepts.  Anything not
# in this set raises ValidationError at typing time.
ALLOWED_OPS = SCALAR_OPS | VECTOR_OPS


class ValidationError(ValueError):
    """Raised by :func:`validate_chehab` on any typing violation.

    Subclasses :class:`ValueError` so callers can broadly catch it.
    Typical messages name the offending operator and explain the
    expected arity or operand kind.

    Called by:
        Caught in ``evaluate_veclang.py``,
        ``fhe_evolve/llm/mutation_tools.py``, and
        ``fhe_evolve/veclang_tools/verify.py`` to mark a candidate as
        "type-incorrect" rather than crash.
    """

    pass


@dataclass(frozen=True)
class TypeInfo:
    """The inferred type of one VecLang sub-expression.

    The full type system has exactly two kinds: ``"scalar"`` and
    ``"vector"`` (with a single length). This is small but sufficient
    because VecLang has no nested vectors, no booleans, and no
    user-defined types.

    Attributes:
        kind: Either ``"scalar"`` or ``"vector"``.
        vec_len: The lane count when ``kind == "vector"``; otherwise
            ``None``. Must agree with the program-wide expected length
            tracked by :class:`TypeContext`.
    """

    kind: str  # "scalar" or "vector"
    vec_len: Optional[int] = None


@dataclass
class TypeContext:
    """Mutable state threaded through a single typing pass.

    VecLang programs implicitly assume a single ambient SIMD width: the
    width of the first vector encountered fixes the width of every
    other vector. This context enforces that invariant by remembering
    the first vector length seen and rejecting any disagreement later.

    Attributes:
        expected_vec_len: The vector length committed to so far in
            this typing pass. ``None`` until the first vector is
            seen; locked once any vector op has been visited.
    """

    expected_vec_len: Optional[int] = None

    def register_vec_len(self, length: int) -> None:
        """Lock in or check the ambient SIMD width.

        Args:
            length: The lane count of the just-typed vector node.

        Returns:
            ``None``. The operation either records the first-seen
            length or, on conflict, raises.

        Raises:
            ValidationError: If a previous vector had a different
                length than ``length``.

        Called by:
            :func:`_infer_type` for every Vec / vector op.
        Calls:
            (Nothing — pure attribute mutation.)
        """
        # First vector ever — record it as the program's width.
        if self.expected_vec_len is None:
            self.expected_vec_len = length
            return
        # Any subsequent vector must match exactly; mismatched widths
        # cannot be reconciled by SEAL slot semantics.
        if self.expected_vec_len != length:
            raise ValidationError(
                f"Vector length mismatch: expected {self.expected_vec_len}, got {length}"
            )


def validate_chehab(expr: Expr) -> TypeInfo:
    """Type-check a complete VecLang program.

    Public entry point. Constructs a fresh :class:`TypeContext` (so
    each call is independent) and recursively types the AST using
    :func:`_infer_type`.

    Args:
        expr: The root :class:`Expr` to validate.

    Returns:
        The :class:`TypeInfo` of the root node — typically
        ``TypeInfo("vector", N)`` for a CHEHAB-style program whose
        outermost form is ``(Vec ...)``.

    Raises:
        ValidationError: For unknown operators, wrong arities, mixed
            scalar/vector operands, vector-length mismatches, or
            non-Const rotation amounts.

    Called by:
        ``evaluate_veclang.py`` (gates every parsed program before
        scoring), ``fhe_evolve/llm/mutation_tools.py``,
        ``fhe_evolve/veclang_tools/verify.py``.
    Calls:
        :func:`_infer_type`.
    """
    ctx = TypeContext()
    t = _infer_type(expr, ctx)
    return t


def _infer_type(expr: Expr, ctx: TypeContext) -> TypeInfo:
    """Recursive worker for :func:`validate_chehab`.

    Implements the typing rules per operator category (see the module
    constants ``SCALAR_OPS`` etc.). Each branch enforces arity,
    operand kinds, and — for vector results — registers the produced
    lane count with the shared :class:`TypeContext`.

    Args:
        expr: The current AST node.
        ctx: Shared :class:`TypeContext` that accumulates the
            program-wide vector length.

    Returns:
        :class:`TypeInfo` describing the node's type.

    Raises:
        ValidationError: On any rule violation listed in the
            per-branch comments below.

    Called by:
        :func:`validate_chehab` and itself recursively for every
        operand.
    Calls:
        ``isinstance``, :meth:`TypeContext.register_vec_len`, itself.
    """
    # ----- leaf nodes: every Const and Var is scalar-typed -----------
    # Vectors are always *constructed* via the Vec op; bare identifiers
    # cannot themselves be vector-valued in the source language.
    if isinstance(expr, (Const, Var)):
        return TypeInfo("scalar")
    # Defensive: if someone subclasses Expr outside ast.py.
    if not isinstance(expr, Op):
        raise ValidationError(f"Unknown node type: {type(expr)}")

    op = expr.op
    args = expr.args

    # Reject any operator outside the allowed set (typo'd names from
    # the LLM, or operators that exist in CHEHAB but were never wired
    # through the Python tooling).
    if op not in ALLOWED_OPS:
        raise ValidationError(f"Unknown operator '{op}'")

    # ----- Vec: scalar* -> vector ------------------------------------
    # `(Vec s1 s2 ... sN)` builds an N-lane vector from N scalar
    # expressions.  Length must be >= 1; zero-lane vectors aren't
    # representable by SEAL.
    if op == "Vec":
        if len(args) < 1:
            raise ValidationError("Vec requires at least 1 element")
        for child in args:
            t = _infer_type(child, ctx)
            if t.kind != "scalar":
                raise ValidationError("Vec elements must be scalar expressions")
        # Commit the program-wide SIMD width to the lane count.
        ctx.register_vec_len(len(args))
        return TypeInfo("vector", len(args))

    # ----- VecNeg (unary vector op) ----------------------------------
    if op in VECTOR_UNARY_OPS:
        if len(args) != 1:
            raise ValidationError(f"{op} expects 1 operand")
        t = _infer_type(args[0], ctx)
        if t.kind != "vector":
            raise ValidationError(f"{op} operand must be vector")
        # `or 0` defends against the degenerate None case (cannot
        # arise in well-typed input but keeps register_vec_len happy).
        ctx.register_vec_len(t.vec_len or 0)
        return TypeInfo("vector", t.vec_len)

    # ----- pointwise vector binary ops -------------------------------
    # VecAdd / VecMinus / VecMul require two vectors of *equal* length;
    # there is no broadcasting in VecLang.
    if op in VECTOR_BINARY_OPS:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands")
        t1 = _infer_type(args[0], ctx)
        t2 = _infer_type(args[1], ctx)
        if t1.kind != "vector" or t2.kind != "vector":
            raise ValidationError(f"{op} operands must be vectors")
        if t1.vec_len != t2.vec_len:
            raise ValidationError(f"{op} operands must have same vector length")
        ctx.register_vec_len(t1.vec_len or 0)
        return TypeInfo("vector", t1.vec_len)

    # ----- rotation-based ops ----------------------------------------
    # `<<` is pure rotation; VecAddRot / VecMinusRot / VecMulRot fuse a
    # rotation with a pointwise op.  Second arg is the rotation amount
    # and *must* be a literal Const — otherwise the SEAL backend cannot
    # pick the right Galois key at compile time.
    if op in VECTOR_ROT_OPS:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands (vector, shift)")
        tvec = _infer_type(args[0], ctx)
        tshift = _infer_type(args[1], ctx)
        if tvec.kind != "vector":
            raise ValidationError(f"{op} first operand must be vector")
        if tshift.kind != "scalar":
            raise ValidationError(f"{op} second operand must be scalar")
        if not isinstance(args[1], Const):
            raise ValidationError(f"{op} shift must be an integer Const")
        ctx.register_vec_len(tvec.vec_len or 0)
        return TypeInfo("vector", tvec.vec_len)

    # ----- scalar binary + and * -------------------------------------
    if op in {"+", "*"}:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands")
        for child in args:
            t = _infer_type(child, ctx)
            if t.kind != "scalar":
                raise ValidationError(f"{op} operands must be scalars")
        return TypeInfo("scalar")

    # ----- scalar minus: unary OR binary -----------------------------
    # Unique among scalar ops because `(- x)` and `(- x y)` are both
    # legal and parsed identically (only arity disambiguates).
    if op == "-":
        if len(args) not in (1, 2):
            raise ValidationError("'-' expects 1 or 2 operands")
        for child in args:
            t = _infer_type(child, ctx)
            if t.kind != "scalar":
                raise ValidationError("'-' operands must be scalars")
        return TypeInfo("scalar")

    # Should be unreachable thanks to the ALLOWED_OPS gate above; kept
    # as a defensive backstop if a new op is added to ALLOWED_OPS but
    # not given a typing rule.
    raise ValidationError(f"Unhandled operator '{op}'")


def collect_variables(expr: Expr) -> Set[str]:
    """Return the set of free-variable names referenced in ``expr``.

    A "variable" is anything the parser classified as a :class:`Var`
    (i.e. an atom that wasn't an integer literal). Useful for building
    the input environment for :func:`evaluate_expr` and for sanity
    checks like "the candidate references the same inputs as the
    reference".

    Args:
        expr: Any AST node.

    Returns:
        A set of variable name strings — never duplicates, no
        defined order.

    Called by:
        :func:`generate_random_assignments`,
        ``evaluate_veclang.py`` (cross-checks ref vs candidate
        variable sets), ``fhe_evolve/llm/mutation_tools.py``,
        ``fhe_evolve/veclang_tools/verify.py``.
    Calls:
        :func:`ast.walk`.
    """
    vars_found: Set[str] = set()
    # Pre-order traversal: deduplicates via the set.
    for node in walk(expr):
        if isinstance(node, Var):
            vars_found.add(node.name)
    return vars_found


def generate_random_assignments(
    expr: Expr, min_val: int = -100, max_val: int = 100, seed: Optional[int] = None
) -> Dict[str, int]:
    """Build a deterministic random integer environment for ``expr``.

    For each free variable in ``expr``, draw an integer in
    ``[min_val, max_val]`` from a seeded :class:`random.Random`. Variable
    names are *sorted* before drawing so that, given the same seed, the
    same variable always receives the same value regardless of insertion
    order — critical for reproducible probabilistic equivalence checks.

    Args:
        expr: AST whose free variables are to be assigned.
        min_val: Inclusive lower bound for each draw. Default -100.
        max_val: Inclusive upper bound for each draw. Default 100.
        seed: Optional integer seed; ``None`` uses the system entropy.

    Returns:
        Mapping ``{var_name: int_value}``.

    Called by:
        ``evaluate_veclang.py`` (random-input testing pipeline).
    Calls:
        :func:`collect_variables`, :class:`random.Random`,
        ``Random.randint``.
    """
    rng = random.Random(seed)
    # sorted() ensures deterministic call order on the RNG -> stable
    # values per (seed, varname) regardless of set iteration order.
    return {v: rng.randint(min_val, max_val) for v in sorted(collect_variables(expr))}


def evaluate_expr(expr: Expr, env: Dict[str, Any]) -> Any:
    """Reference interpreter: evaluate an AST under a variable
    environment.

    Implements the operational semantics of every VecLang operator on
    plain Python integers and lists. The result type matches the
    static type:
      * scalar nodes -> :class:`int`
      * vector nodes -> ``list[int]``

    This is the *trusted oracle* for equivalence testing; a candidate
    program is considered behaviourally equivalent to the reference
    when, for many random ``env`` draws, both interpreters return the
    same value (lane-by-lane for vectors).

    Args:
        expr: Root node of the sub-expression to evaluate.
        env: Variable environment mapping each free :class:`Var` name
            to an integer value. All variables in ``expr`` must be
            present.

    Returns:
        Either an :class:`int` (scalar result) or a ``list[int]``
        (vector result).

    Raises:
        ValueError: For wrong arity, missing variable in ``env``,
            non-list operand to a vector op, mismatched vector
            lengths, non-int rotation amount, or unsupported
            operator.
        TypeError: If a non-:class:`Expr` is passed.

    Called by:
        ``evaluate_veclang.py`` (random-input correctness check),
        ``fhe_evolve/llm/mutation_tools.py``,
        ``fhe_evolve/veclang_tools/verify.py``.
    Calls:
        Itself recursively for every operand.
    """
    # ----- leaves ----------------------------------------------------
    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Var):
        # Strict environment: missing var is an error rather than 0.
        # The caller is expected to populate env via
        # generate_random_assignments() so this normally cannot happen.
        if expr.name not in env:
            raise ValueError(f"Variable '{expr.name}' not in environment")
        return env[expr.name]
    if not isinstance(expr, Op):
        raise TypeError(f"Unknown Expr node {expr}")

    op = expr.op
    args = expr.args

    # ----- scalar arithmetic (Python int semantics) ------------------
    # No saturation, no modulus: matches CHEHAB plaintext behaviour
    # for sufficiently small intermediate values.
    if op == "+":
        if len(args) != 2:
            raise ValueError("operator '+' needs exactly 2 operands")
        return evaluate_expr(args[0], env) + evaluate_expr(args[1], env)

    if op == "*":
        if len(args) != 2:
            raise ValueError("operator '*' needs exactly 2 operands")
        return evaluate_expr(args[0], env) * evaluate_expr(args[1], env)

    if op == "-":
        # Unary case: arithmetic negation.
        if len(args) == 1:
            return -evaluate_expr(args[0], env)
        # Binary case: subtraction.
        if len(args) == 2:
            return evaluate_expr(args[0], env) - evaluate_expr(args[1], env)
        raise ValueError("operator '-' needs 1 or 2 operands")

    # ----- Vec construction ------------------------------------------
    # Each child must already evaluate to a scalar (an int); we collect
    # them lane-by-lane into a Python list which represents the vector.
    if op == "Vec":
        return [evaluate_expr(a, env) for a in args]

    # ----- pointwise unary vector ops --------------------------------
    if op in VECTOR_UNARY_OPS:
        if len(args) != 1:
            raise ValueError(f"{op} expects 1 operand")
        v = evaluate_expr(args[0], env)
        if not isinstance(v, list):
            raise ValueError(f"{op} expects vector operand")
        if op == "VecNeg":
            return [-x for x in v]
        # Future-proofing: any new VECTOR_UNARY_OP must add a branch
        # above before this raise becomes unreachable.
        raise ValueError(f"Unhandled vector unary operator '{op}'")

    # ----- pointwise binary vector ops -------------------------------
    if op in VECTOR_BINARY_OPS:
        if len(args) != 2:
            raise ValueError(f"{op} expects 2 operands")
        a = evaluate_expr(args[0], env)
        b = evaluate_expr(args[1], env)
        # Operands must both be Python lists of equal length — same
        # invariant the type-checker enforces statically.
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise ValueError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            return [x + y for x, y in zip(a, b)]
        if op == "VecMinus":
            return [x - y for x, y in zip(a, b)]
        # Fallthrough: VecMul (the only remaining VECTOR_BINARY_OP).
        return [x * y for x, y in zip(a, b)]

    # ----- rotation ops ----------------------------------------------
    # Rotation is *cyclic* (left-rotate by k positions, where k is
    # taken modulo the vector length).  Empty vectors are returned
    # unchanged.  The fused variants (VecAddRot etc.) compute v op rot
    # in a single semantic step.
    if op in VECTOR_ROT_OPS:
        if len(args) != 2:
            raise ValueError(f"{op} expects 2 operands (vector, shift)")
        v = evaluate_expr(args[0], env)
        # Mirrors the static rule: shift must be a literal Const.
        if not isinstance(args[1], Const):
            raise ValueError(f"{op} shift must be an integer literal")
        k = args[1].value
        if not isinstance(v, list):
            raise ValueError(f"{op} first operand must be vector")
        if not isinstance(k, int):
            raise ValueError(f"{op} shift must be int")
        # Empty-vector short-circuit: any rotation of [] is [].
        if len(v) == 0:
            return v
        # Normalise k into [0, len(v)) so that negative or large k
        # values roll around correctly.  Then rotate by Python slicing.
        k_norm = k % len(v)
        rot = v[k_norm:] + v[:k_norm]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            return [x + y for x, y in zip(v, rot)]
        if op == "VecMinusRot":
            return [x - y for x, y in zip(v, rot)]
        if op == "VecMulRot":
            return [x * y for x, y in zip(v, rot)]

    # Unknown operator that somehow slipped past validation.
    raise ValueError(f"Unsupported operator '{op}'")
