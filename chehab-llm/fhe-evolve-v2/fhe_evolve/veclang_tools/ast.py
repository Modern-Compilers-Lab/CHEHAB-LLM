"""Abstract Syntax Tree (AST) node definitions for the VecLang DSL.

VecLang is a small, vectorized S-expression language that the CHEHAB
compiler lowers to BFV/SEAL homomorphic-encryption primitives. This
module defines the *shape* of a parsed VecLang program: three immutable
node classes (:class:`Const`, :class:`Var`, :class:`Op`) plus two pure
helpers (:func:`to_sexpr` for pretty-printing back to text and
:func:`walk` for tree traversal).

Pipeline position:
    Raw LLM text -> ``parser.parse_sexpr`` -> **AST (this module)** ->
    ``contracts`` (output-width contracts) -> ``semantics.validate_chehab``
    (type-check) -> ``semantics.evaluate_expr`` (interpret on test inputs)
    -> ``normal_form.encode_polynomial_expr`` (canonicalize as
    polynomial) -> ``metrics.compute_metrics`` (depth/op counts) ->
    ``metrics.weighted_proxy_cost`` (FHE-calibrated cost proxy).

Design choices:
    * All AST nodes are :func:`dataclass.dataclass` ``frozen=True``: an
      AST is *immutable*, so it can be freely shared across threads,
      hashed (note the :class:`Op` ``args`` field is a ``Tuple`` not a
      ``list`` for hashability), and used as dict keys.
    * No type annotations on field declarations beyond Python class
      bodies, by project convention.
    * No back-pointers from child to parent — traversals are top-down
      and return values rather than mutating.

Grammar accepted (BNF-flavoured):
    expr   ::= INT                                  ; Const
             | IDENT                                ; Var
             | "(" OP arg* ")"                      ; Op
    OP     ::= "+" | "-" | "*"                      ; scalar arithmetic
             | "Vec" | "VecAdd" | "VecMinus"        ; vector lanes / pointwise
             | "VecMul" | "VecNeg"
             | "<<" | "VecAddRot" | "VecMinusRot"   ; rotations
             | "VecMulRot"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple


class Expr:
    """Base class for Chehab S-expression AST nodes.

    Acts as a *sealed* abstract type — only :class:`Const`, :class:`Var`,
    and :class:`Op` are intended subclasses. Code that traverses the AST
    uses ``isinstance`` checks against these three concrete types as a
    structural pattern match.

    The empty body is intentional: this class carries no data and no
    behaviour; it exists only so the three concrete node types share a
    common nominal type for type hints (``Expr``) and runtime
    ``isinstance`` checks.

    Called by:
        Used as a type annotation throughout :mod:`parser`,
        :mod:`semantics`, :mod:`normal_form`, :mod:`metrics`,
        :mod:`contracts`, :mod:`verify`, ``mutation_tools``, and
        ``evaluate_veclang``.
    """


@dataclass(frozen=True)
class Const(Expr):
    """Integer-literal leaf node.

    Represents a numeric constant such as ``0``, ``42``, or ``-3`` in
    the source. Constants are *plaintext* under the FHE backend, which
    matters for cost: a multiplication where one side is a Const becomes
    a cheaper ``multiply_plain`` rather than a ciphertext-ciphertext
    ``multiply`` (see :mod:`metrics`).

    Attributes:
        value: The integer value of the literal. Stored as a Python
            ``int`` (arbitrary precision); the SEAL backend later
            constrains the effective range via the plaintext modulus.
    """

    value: int


@dataclass(frozen=True)
class Var(Expr):
    """Variable / identifier leaf node.

    Represents a free variable such as ``in_0_0``, ``x9604``, or any
    other token the parser did not classify as an integer. Variables
    bind to ciphertext inputs at runtime; under the test interpreter
    (:func:`semantics.evaluate_expr`) they bind to integers from the
    random-assignment environment.

    Attributes:
        name: The identifier as written in source (case-sensitive,
            never empty, never starts with ``(`` or ``)``).
    """

    name: str


@dataclass(frozen=True)
class Op(Expr):
    """Internal node: an n-ary operator applied to argument expressions.

    Models all VecLang operators uniformly as ``(op-name arg1 arg2 ...)``
    S-expressions. The arity that each ``op`` actually accepts is
    enforced *not* by the AST but by :mod:`semantics` (validation and
    evaluation) and by :mod:`normal_form` (polynomial encoding). For
    example ``(+ a b)`` requires exactly two args while ``(- a)`` is
    legal as unary negation.

    Attributes:
        op: The operator symbol (one of the literals in
            ``SCALAR_OPS | VECTOR_OPS`` defined in :mod:`semantics`).
        args: Child sub-expressions, stored as a *tuple* (not a list) so
            the dataclass can be hashed and frozen. Order matters: for
            non-commutative ops such as ``-`` and the rotations the
            first argument is the minuend / vector-being-rotated.
    """

    op: str
    args: Tuple[Expr, ...]


def to_sexpr(expr: Expr) -> str:
    """Render an AST back to its canonical S-expression string form.

    The output is round-trip compatible with :func:`parser.parse_sexpr`
    (parsing then printing yields a structurally equivalent string,
    modulo whitespace). Useful for logging, hashing, persisting
    candidate programs to disk, and shipping them to the CHEHAB
    compiler.

    Args:
        expr: Any AST node.

    Returns:
        The textual S-expression. Atoms (``Const``/``Var``) print
        without parentheses; ``Op`` nodes print as ``(op a1 a2 ...)``.
        A nullary ``Op`` (no args) prints as ``(op)``.

    Raises:
        TypeError: If ``expr`` is not one of the three known node
            types — defensive guard against subclassing :class:`Expr`
            outside this module.

    Called by:
        ``evaluate_veclang.py`` (logging the reference program),
        ``fhe_evolve/veclang_tools/verify.py`` (proof artefact text),
        and any caller that needs to feed the AST back to the LLM as
        canonical text.
    Calls:
        Itself recursively for each child of an :class:`Op`.
    """
    # Atoms: print value/name verbatim; no parens around leaves.
    if isinstance(expr, Const):
        return str(expr.value)
    if isinstance(expr, Var):
        return expr.name
    # Internal node: emit "(op arg1 arg2 ...)" with single-space joins.
    if isinstance(expr, Op):
        # Edge case — an Op with no children prints as "(op)".  This
        # path is technically reachable for operators that accept zero
        # arguments; current VecLang has none, but we preserve the
        # invariant for robustness.
        if not expr.args:
            return f"({expr.op})"
        inner = " ".join(to_sexpr(a) for a in expr.args)
        return f"({expr.op} {inner})"
    # Defensive: someone subclassed Expr outside the module, or passed
    # a non-Expr.  Raise rather than return a broken string.
    raise TypeError(f"Unknown Expr node: {type(expr)}")


def walk(expr: Expr) -> Iterable[Expr]:
    """Yield every AST node in pre-order (root-first) depth-first order.

    Pre-order is the natural traversal for collecting features: the
    parent appears before any of its descendants, so an enumeration
    such as "first multiplicative op encountered" is well-defined.

    Args:
        expr: Root of the sub-tree to traverse.

    Yields:
        Every :class:`Expr` in the sub-tree, including ``expr`` itself
        and recursively all descendants. Leaves (``Const``/``Var``) are
        yielded with no further recursion. Order: root, then left-to-
        right children (each fully expanded before the next sibling).

    Called by:
        ``semantics.collect_variables`` (to gather free-variable
        names), other tools that need to count or filter nodes by
        type.
    Calls:
        Itself recursively via ``yield from`` for each child of an
        :class:`Op`.
    """
    # Pre-order: emit the current node first ...
    yield expr
    # ... then recurse into children only when the current node is an
    # internal Op.  Const/Var leaves have no children.
    if isinstance(expr, Op):
        for a in expr.args:
            yield from walk(a)
