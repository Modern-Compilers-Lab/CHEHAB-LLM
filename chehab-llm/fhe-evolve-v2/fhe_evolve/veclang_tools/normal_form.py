"""Symbolic polynomial normal form for VecLang.

Two VecLang programs are *behaviourally equivalent* iff they compute
the same multivariate polynomial (lane-by-lane, for vectors). This
module canonicalises an AST into such a polynomial so that two
programs can be compared by polynomial equality rather than by
random-input testing alone.

A vector program of width N becomes a length-N list of polynomials,
one per lane. A scalar program becomes a length-1 list.

Pipeline position:
    AST -> :func:`encode_polynomial_expr` -> ``List[Poly]`` -> compared
    lane-by-lane against the reference encoding via :func:`poly_is_equal`.
    Used after random-input testing as the *deterministic* equivalence
    oracle when the program is small enough to encode (limited by
    :class:`SymbolicLimits`).

Polynomial representation:
    A monomial is a tuple of ``(varname, exponent)`` pairs sorted by
    varname (so :func:`_mul_monomials` produces a canonical key). The
    empty tuple ``()`` represents the constant monomial. A
    polynomial maps each monomial to its non-zero integer coefficient
    — the dictionary never stores zero coefficients (they are popped
    eagerly), so two polynomials are equal iff their dicts compare
    equal.

Normalisation rules applied implicitly during encoding:
    * Like-term collection (``a + a -> 2*a``).
    * Zero suppression (any monomial with coefficient 0 is removed).
    * Distributivity / FOIL: ``(a + b) * (c + d)`` expands to
      ``a*c + a*d + b*c + b*d`` and similar terms collapse.
    * Sign canonicalisation: ``a - b`` is ``a + (-1)*b``; ``-a`` is
      ``(-1)*a``.
    * Exponent merging: ``x*x*x`` -> ``x^3`` (via :func:`_mul_monomials`).
    * Rotation handling: ``(<< v k)`` materialises a *new* lane order
      ``[v[k], v[k+1], ..., v[0], ..., v[k-1]]`` symbolically — the
      polynomials in each lane do not change, only their lane index.

The complexity guards (:class:`SymbolicLimits`) bound the size of
each polynomial and the total number of terms across all lanes;
without them an unfortunate input could blow up exponentially during
multiplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .ast import Const, Expr, Op, Var


class SymbolicError(RuntimeError):
    """Base class for any failure during polynomial encoding.

    Distinct from :class:`semantics.ValidationError` because typing is
    purely structural while symbolic encoding can fail for valid
    programs that are simply too complex (see
    :class:`SymbolicComplexityError`).
    """

    pass


class SymbolicComplexityError(SymbolicError):
    """Raised when a polynomial would exceed the size limits.

    Encodes the "we give up" signal: the candidate is well-typed but
    its expanded polynomial is too large to compute, so the verifier
    should fall back to random testing or SMT. Limits are configured
    via :class:`SymbolicLimits`.
    """

    pass


# Type alias: a Monomial is a sorted tuple of (var, exponent) pairs.
# Sorting is the *invariant*: every place that constructs a Monomial
# either receives a sorted input or sorts before storing.
Monomial = Tuple[Tuple[str, int], ...]
# A Poly maps each Monomial to its non-zero integer coefficient.
# Zero-valued entries are removed eagerly; this keeps equality cheap.
Poly = Dict[Monomial, int]


@dataclass(frozen=True)
class SymbolicLimits:
    """Upper bounds on polynomial size to keep encoding tractable.

    Polynomial multiplication on dense polynomials can blow up
    quadratically (or worse for chains). These caps cause the encoder
    to fail fast with :class:`SymbolicComplexityError` rather than
    consume all RAM.

    Attributes:
        max_terms_per_poly: Maximum monomials in any single lane's
            polynomial.
        max_total_terms: Maximum sum of monomials across all lanes
            (so a 64-lane vector with 50k each is allowed only if
            their *total* stays under this bound).
    """

    max_terms_per_poly: int = 50000
    max_total_terms: int = 400000


def poly_const(value: int) -> Poly:
    """Return the polynomial representation of a single integer constant.

    Args:
        value: The integer literal.

    Returns:
        ``{}`` if ``value == 0`` (the canonical representation of the
        zero polynomial — empty dict so equality with other zeros is
        immediate); otherwise ``{(): value}`` mapping the empty
        monomial (constant term) to ``value``.

    Called by:
        :func:`_encode` for every :class:`Const` AST node.
    """
    # Zero is canonically represented as an empty dict so that
    # poly_is_equal({}, poly_const(0)) is trivially True.
    if value == 0:
        return {}
    return {tuple(): value}


def poly_var(name: str) -> Poly:
    """Return the polynomial representation of a single variable.

    Args:
        name: The variable name as it appears in the source.

    Returns:
        The polynomial ``1 * name^1``, encoded as
        ``{((name, 1),): 1}``.

    Called by:
        :func:`_encode` for every :class:`Var` AST node.
    """
    return {((name, 1),): 1}


def poly_is_equal(a: Poly, b: Poly) -> bool:
    """Polynomial equality test.

    Two polynomials are equal iff they map the same monomials to the
    same non-zero coefficients. Because zero-coefficient monomials are
    never stored (see :func:`poly_add`), Python's built-in dict
    comparison suffices.

    Args:
        a: First polynomial.
        b: Second polynomial.

    Returns:
        ``True`` iff the polynomials are equal as multivariate
        polynomials over the integers.

    Called by:
        ``evaluate_veclang.py``,
        ``fhe_evolve/veclang_tools/verify.py``.
    """
    return a == b


def poly_to_string(poly: Poly, max_terms: int = 6) -> str:
    """Pretty-print a polynomial as a human-readable string.

    Mainly for proof artefacts and debug output — *not* round-trip
    parseable. Terms are sorted in monomial order so the rendering is
    deterministic.

    Args:
        poly: The polynomial to render.
        max_terms: Truncate after this many leading terms (each later
            term is replaced by a single ``"..."``).

    Returns:
        ``"0"`` for the zero polynomial; otherwise a ``" + "``-joined
        sequence of terms like ``"3*x*y^2"``, ``"-x"``, ``"5"``.

    Called by:
        ``fhe_evolve/veclang_tools/verify.py`` (proof previews).
    """
    # Zero polynomial — special-cased to avoid an empty-string output.
    if len(poly) == 0:
        return "0"
    parts: List[str] = []
    # Deterministic ordering: sort by monomial tuple for a canonical
    # rendering (so two equal polys print identically).
    for i, (mono, coeff) in enumerate(sorted(poly.items(), key=lambda x: x[0])):
        # Truncate once we exceed max_terms — keeps log lines short.
        if i >= max_terms:
            parts.append("...")
            break
        # Constant term: empty monomial -> just the coefficient.
        if len(mono) == 0:
            parts.append(str(coeff))
            continue
        # Build "var^exp" factor strings; drop the "^1" for readability.
        factors = []
        for var, exp in mono:
            if exp == 1:
                factors.append(var)
            else:
                factors.append(f"{var}^{exp}")
        monostr = "*".join(factors)
        # Coefficient prefix: 1 -> "x*y", -1 -> "-x*y", else "k*x*y".
        if coeff == 1:
            parts.append(monostr)
        elif coeff == -1:
            parts.append(f"-{monostr}")
        else:
            parts.append(f"{coeff}*{monostr}")
    return " + ".join(parts)


def poly_add(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    """Return ``a + b``, with like terms collected and zeros removed.

    Args:
        a: Left polynomial.
        b: Right polynomial.
        limits: Size cap; raises if the result would exceed it.

    Returns:
        A fresh :data:`Poly` representing the sum. Inputs are not
        modified.

    Raises:
        SymbolicComplexityError: If the running sum exceeds
            ``limits.max_terms_per_poly``.

    Called by:
        :func:`_encode` for every additive op,
        :func:`poly_sub` (after negation), and
        ``fhe_evolve/veclang_tools/verify.py`` (when applying input-
        projection adapters as additive sums).
    Calls:
        :func:`_check_poly_size`.
    """
    # Start by copying `a`.  Iterate over `b`'s terms and merge in.
    out: Poly = dict(a)
    for mon, coeff in b.items():
        new_coeff = out.get(mon, 0) + coeff
        # Eager zero suppression keeps the canonical form invariant.
        if new_coeff == 0:
            out.pop(mon, None)
        else:
            out[mon] = new_coeff
        _check_poly_size(out, limits)
    return out


def poly_neg(a: Poly) -> Poly:
    """Return ``-a`` by negating every coefficient.

    Args:
        a: Input polynomial.

    Returns:
        A fresh :data:`Poly` with each coefficient negated. Zero
        coefficients cannot arise (caller guarantees ``a`` has only
        non-zero coefficients).

    Called by:
        :func:`poly_sub`, :func:`_encode` (for unary minus and
        ``VecNeg``).
    """
    return {mon: -coeff for mon, coeff in a.items()}


def poly_sub(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    """Return ``a - b`` as :func:`poly_add` ``(a, -b)``.

    Args:
        a: Minuend.
        b: Subtrahend.
        limits: Size cap forwarded to :func:`poly_add`.

    Returns:
        The polynomial difference.

    Called by:
        :func:`_encode` for binary minus / ``VecMinus`` /
        ``VecMinusRot``.
    Calls:
        :func:`poly_neg`, :func:`poly_add`.
    """
    return poly_add(a, poly_neg(b), limits)


def poly_scale(k: int, a: Poly) -> Poly:
    """Multiply every coefficient of ``a`` by integer ``k``.

    Distinct from :func:`poly_mul` because the constant ``k`` does not
    introduce new monomials — only scales existing ones — making this
    O(|a|) rather than O(|a|*|b|).

    Args:
        k: Integer scalar.
        a: Polynomial to scale.

    Returns:
        ``{}`` if ``k == 0`` or ``a`` is empty; ``dict(a)`` if
        ``k == 1``; otherwise a freshly-built dict.

    Called by:
        ``fhe_evolve/veclang_tools/verify.py`` (adapter materialisation
        with constant multipliers).
    """
    # Multiplying by 0 (or scaling the zero poly) annihilates -> {}.
    if k == 0 or len(a) == 0:
        return {}
    # k == 1 fast path: a no-op copy.
    if k == 1:
        return dict(a)
    # General case: scale, dropping any term that becomes zero (this
    # only matters under unusual integer overflow scenarios).
    return {mon: k * coeff for mon, coeff in a.items() if k * coeff != 0}


def poly_mul(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    """Multiply two polynomials, expanding via distributivity.

    Computes the standard double-loop polynomial product: every term
    of ``a`` is multiplied by every term of ``b``, and like terms are
    collected on the fly. Monomials are merged via
    :func:`_mul_monomials` which adds matching variable exponents.

    Args:
        a: Left polynomial.
        b: Right polynomial.
        limits: Size cap; the partial-result check fires after every
            single term insertion so quadratic blow-ups are caught
            early.

    Returns:
        The polynomial product ``a * b``.

    Raises:
        SymbolicComplexityError: If at any point the result exceeds
            ``limits.max_terms_per_poly``.

    Called by:
        :func:`_encode` for ``*``, ``VecMul``, ``VecMulRot``.
    Calls:
        :func:`_mul_monomials`, :func:`_check_poly_size`.
    """
    # Either operand zero -> product is zero (canonical empty dict).
    if len(a) == 0 or len(b) == 0:
        return {}
    out: Poly = {}
    # Outer loop: every monomial of a; inner: every monomial of b.
    # FOIL-style expansion with on-the-fly like-term collection.
    for mon_a, coeff_a in a.items():
        for mon_b, coeff_b in b.items():
            mon = _mul_monomials(mon_a, mon_b)
            new_coeff = out.get(mon, 0) + coeff_a * coeff_b
            if new_coeff == 0:
                out.pop(mon, None)
            else:
                out[mon] = new_coeff
            _check_poly_size(out, limits)
    return out


def encode_polynomial_expr(expr: Expr, limits: SymbolicLimits = SymbolicLimits()) -> List[Poly]:
    """Encode an entire VecLang AST as a list of per-lane polynomials.

    Public entry point of this module. Calls the recursive
    :func:`_encode` and applies a final size check on the resulting
    vector.

    Args:
        expr: Root AST node. Scalar programs return a length-1 list;
            vector programs return a list of length equal to the
            ambient SIMD width.
        limits: Bounds on total work. Default values bound a single
            poly to 50k terms and the whole vector to 400k.

    Returns:
        ``List[Poly]`` — one polynomial per output lane.

    Raises:
        SymbolicError: For unsupported operators or arity mismatches.
        SymbolicComplexityError: If size limits are exceeded.

    Called by:
        ``evaluate_veclang.py``, ``fhe_evolve/veclang_tools/verify.py``.
    Calls:
        :func:`_encode`, :func:`_check_vector_size`.
    """
    vec = _encode(expr, limits)
    _check_vector_size(vec, limits)
    return vec


def _encode(expr: Expr, limits: SymbolicLimits) -> List[Poly]:
    """Recursive worker for :func:`encode_polynomial_expr`.

    Mirrors the operator dispatch table in :func:`semantics.evaluate_expr`,
    but produces *symbolic polynomials* instead of concrete integers.

    Args:
        expr: Current AST node.
        limits: Forwarded to every poly_* helper.

    Returns:
        A list of polynomials representing the value of ``expr``: one
        entry for scalars, one per lane for vectors.

    Raises:
        SymbolicError: For unknown nodes, wrong arities, non-Const
            rotation amounts, or empty rotation operands.
        SymbolicComplexityError: Via the poly_* helpers.

    Called by:
        :func:`encode_polynomial_expr` and itself recursively.
    Calls:
        :func:`poly_const`, :func:`poly_var`, :func:`poly_add`,
        :func:`poly_sub`, :func:`poly_neg`, :func:`poly_mul`,
        :func:`_as_scalar`, :func:`_check_vector_size`.
    """
    # ----- leaves ----------------------------------------------------
    # Each leaf is wrapped in a single-element list so the return type
    # (List[Poly]) is uniform: scalars are width-1 vectors here.
    if isinstance(expr, Const):
        return [poly_const(expr.value)]
    if isinstance(expr, Var):
        return [poly_var(expr.name)]
    if not isinstance(expr, Op):
        raise SymbolicError(f"Unknown Expr node {expr}")

    op = expr.op
    args = expr.args

    # ----- scalar arithmetic operators -------------------------------
    # `_as_scalar` enforces that an op marked scalar returns a width-1
    # list; otherwise something earlier produced a vector when we
    # needed a scalar (a programming error in callers, since typing
    # already screened this out).
    if op == "+":
        if len(args) != 2:
            raise SymbolicError("operator '+' needs exactly 2 operands")
        a = _as_scalar(_encode(args[0], limits), "+")
        b = _as_scalar(_encode(args[1], limits), "+")
        return [poly_add(a, b, limits)]

    if op == "*":
        if len(args) != 2:
            raise SymbolicError("operator '*' needs exactly 2 operands")
        a = _as_scalar(_encode(args[0], limits), "*")
        b = _as_scalar(_encode(args[1], limits), "*")
        return [poly_mul(a, b, limits)]

    if op == "-":
        # Unary case = negation; binary case = subtraction.
        if len(args) == 1:
            a = _as_scalar(_encode(args[0], limits), "-")
            return [poly_neg(a)]
        if len(args) == 2:
            a = _as_scalar(_encode(args[0], limits), "-")
            b = _as_scalar(_encode(args[1], limits), "-")
            return [poly_sub(a, b, limits)]
        raise SymbolicError("operator '-' needs 1 or 2 operands")

    # ----- Vec construction ------------------------------------------
    # Build a list with one polynomial per child.  Each child must
    # itself be a scalar polynomial (no nested vectors in VecLang).
    if op == "Vec":
        out: List[Poly] = []
        for child in args:
            lane = _as_scalar(_encode(child, limits), "Vec")
            out.append(lane)
        _check_vector_size(out, limits)
        return out

    # ----- pointwise vector ops --------------------------------------
    # Lane-by-lane application of the corresponding poly_* helper.
    # The two operand lists must have equal width — same invariant the
    # type-checker enforces.
    if op in {"VecAdd", "VecMinus", "VecMul"}:
        if len(args) != 2:
            raise SymbolicError(f"{op} expects 2 operands")
        a = _encode(args[0], limits)
        b = _encode(args[1], limits)
        if len(a) != len(b):
            raise SymbolicError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            out = [poly_add(x, y, limits) for x, y in zip(a, b)]
        elif op == "VecMinus":
            out = [poly_sub(x, y, limits) for x, y in zip(a, b)]
        else:
            out = [poly_mul(x, y, limits) for x, y in zip(a, b)]
        _check_vector_size(out, limits)
        return out

    if op == "VecNeg":
        if len(args) != 1:
            raise SymbolicError("VecNeg expects 1 operand")
        v = _encode(args[0], limits)
        out = [poly_neg(x) for x in v]
        _check_vector_size(out, limits)
        return out

    # ----- rotation ops ----------------------------------------------
    # Rotation does *not* change the polynomials themselves; it
    # rearranges which polynomial lives at which lane index.  The new
    # lane order is a cyclic shift by k positions (k taken mod width).
    # `<<` simply returns the rotated lanes; the fused variants then
    # apply a pointwise op between v and rot.
    if op in {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}:
        if len(args) != 2:
            raise SymbolicError(f"{op} expects 2 operands (vector, shift)")
        v = _encode(args[0], limits)
        shift = args[1]
        if not isinstance(shift, Const):
            raise SymbolicError(f"{op} shift must be Const int")
        # An empty vector is a degenerate case that should never arise
        # for a well-typed program but is rejected explicitly here.
        if len(v) == 0:
            raise SymbolicError(f"{op} vector operand cannot be empty")

        # k canonicalised into [0, len(v)) so rotations agree with the
        # interpreter's cyclic-shift semantics (see semantics.py).
        k = shift.value % len(v)
        rot = v[k:] + v[:k]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            out = [poly_add(x, y, limits) for x, y in zip(v, rot)]
        elif op == "VecMinusRot":
            out = [poly_sub(x, y, limits) for x, y in zip(v, rot)]
        else:
            out = [poly_mul(x, y, limits) for x, y in zip(v, rot)]
        _check_vector_size(out, limits)
        return out

    raise SymbolicError(f"Unsupported operator '{op}'")


def _as_scalar(vec: Sequence[Poly], ctx: str) -> Poly:
    """Unwrap a length-1 list-of-poly into a single :data:`Poly`.

    Used at the boundary between scalar and vector contexts inside
    :func:`_encode`: when a scalar operator receives an operand, the
    operand's encoded result must be a width-1 list.

    Args:
        vec: The encoded operand result.
        ctx: Operator name for the error message.

    Returns:
        ``vec[0]``.

    Raises:
        SymbolicError: If ``vec`` does not have exactly one element.

    Called by:
        :func:`_encode` for every scalar arithmetic op and ``Vec``
        children.
    """
    if len(vec) != 1:
        raise SymbolicError(f"{ctx} expects scalar expression but got vector width {len(vec)}")
    return vec[0]


def _mul_monomials(a: Monomial, b: Monomial) -> Monomial:
    """Multiply two monomials by adding matching-variable exponents.

    The result must be a *sorted* tuple to remain a valid Monomial
    (canonical key); this implementation aggregates into a dict and
    then sorts by variable name.

    Args:
        a: First monomial.
        b: Second monomial.

    Returns:
        A new sorted Monomial whose exponents are the sum of ``a``'s
        and ``b``'s exponents per variable. Variables whose summed
        exponent is zero are dropped (cannot arise from positive
        exponents but is kept defensive).

    Called by:
        :func:`poly_mul`.
    """
    exps: Dict[str, int] = {}
    # Aggregate exponents for each variable across both monomials.
    for var, exp in a:
        exps[var] = exps.get(var, 0) + exp
    for var, exp in b:
        exps[var] = exps.get(var, 0) + exp
    # Re-canonicalise: sort by var name, drop zero exponents, return
    # as a hashable tuple so it can serve as a dict key.
    return tuple(sorted((var, exp) for var, exp in exps.items() if exp != 0))


def _check_poly_size(poly: Poly, limits: SymbolicLimits) -> None:
    """Raise if ``poly`` exceeds the per-poly term limit.

    Called after every mutation in :func:`poly_add` / :func:`poly_mul`
    so that pathological growth is caught before it can compound.

    Args:
        poly: The polynomial to inspect.
        limits: Configured caps.

    Raises:
        SymbolicComplexityError: When ``len(poly) > limits.max_terms_per_poly``.

    Called by:
        :func:`poly_add`, :func:`poly_mul`, :func:`_check_vector_size`.
    """
    if len(poly) > limits.max_terms_per_poly:
        raise SymbolicComplexityError(
            f"Polynomial term limit exceeded: {len(poly)} > {limits.max_terms_per_poly}"
        )


def _check_vector_size(vec: Sequence[Poly], limits: SymbolicLimits) -> None:
    """Raise if a vector's per-poly or total term count exceeds limits.

    Walks the lane list, applies :func:`_check_poly_size` to each lane
    polynomial, and accumulates a running total so the cumulative cap
    is enforced even when no individual lane is over the limit.

    Args:
        vec: List of polynomials, one per lane.
        limits: Configured caps.

    Raises:
        SymbolicComplexityError: For per-lane or total overflow.

    Called by:
        :func:`encode_polynomial_expr`, :func:`_encode` after every
        vector-producing op.
    Calls:
        :func:`_check_poly_size`.
    """
    total_terms = 0
    for poly in vec:
        _check_poly_size(poly, limits)
        total_terms += len(poly)
        if total_terms > limits.max_total_terms:
            raise SymbolicComplexityError(
                f"Total polynomial term limit exceeded: {total_terms} > {limits.max_total_terms}"
            )

