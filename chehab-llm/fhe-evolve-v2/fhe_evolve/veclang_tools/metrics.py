"""Static structural metrics on VecLang AST nodes.

Distinct from runtime cost: these numbers are computed *purely from
the syntax tree*, with no interpreter or HE backend involved. They
serve two roles:

  1. **Lexicographic fitness proxies** — :func:`score_expr` and
     :func:`score_expr_weighted` produce tuples that order candidates
     so the optimiser can compare programs without paying CHEHAB
     compile time on every candidate.

  2. **MAP-Elites behavioural descriptors** —
     :func:`vectorization_ratio` and :func:`rotation_share` feed the
     2-D archive cell selection (see ``docs/MOQD_ARCHITECTURE.md``).

Pipeline position:
    AST -> :func:`compute_metrics` -> ``Metrics`` dataclass ->
    consumed by the evaluator (cheap proxy) and the database
    (descriptors).

Cost model:
    The weights below are calibrated against SEAL BFV at N=8192 and
    reflect the relative wall-clock of each ciphertext operation.
    They are NOT exact predictions of HE runtime — see
    ``project_grpo_constrained_nocod_results.md`` for empirical
    deviations — but they are stable, monotone, and very cheap to
    evaluate, which is what the inner-loop of an evolutionary search
    needs.

Operator categorisation sets:
    MUL_OPS       — operators that increase multiplicative depth
    ROTATION_OPS  — operators that introduce a key-switch / rotation
    VEC_OPS       — every truly vector pointwise op (excludes Vec
                    construction)
    ADD_OPS       — additive operators (depth-preserving)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Set

from .ast import Const, Expr, Op

logger = logging.getLogger(__name__)

# Process-lifetime dedup set for the unknown-operator warning emitted by
# :func:`_weighted_cost`. Without dedup a malformed candidate with a
# typoed op (e.g. ``VecMulRott``) at every node of a 10k-node tree would
# emit 10k identical warnings and bury the surrounding signal. We accept
# that the dedup is per-process — long-running workers will still emit
# the warning once per distinct typo, which is exactly the diagnostic
# signal we want during code review.
_warned_ops: Set[str] = set()


# Operators that contribute to *multiplicative depth*.  Includes the
# rotated multiplication because the actual ct-ct multiply still
# happens after rotation.
MUL_OPS = {"*", "VecMul", "VecMulRot"}
# Any operator whose lowering involves a key-switching rotation.
ROTATION_OPS = {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}
# Pointwise vector ops used by the vectorization_ratio descriptor.
# Note: `Vec` (construction) is intentionally excluded because the
# bare construction does not exercise SIMD compute paths.
VEC_OPS = {"VecAdd", "VecMinus", "VecNeg", "VecMul", "VecAddRot", "VecMinusRot", "VecMulRot"}
# Additive operators (used by historical fitness signals); not all are
# referenced today but kept for API stability.
ADD_OPS = {"+", "-", "VecAdd", "VecMinus", "VecNeg"}

# ---------------------------------------------------------------------------
# FHE-calibrated operation weights (BFV via SEAL, N=8192 baseline)
#
# These weights approximate per-ciphertext-operation cost ratios derived from
# SEAL BFV benchmarks and FHE theory.  The key insight is that CHEHAB compiles
# both scalar and vector VecLang ops to the *same* SEAL calls (e.g. `+` and
# `VecAdd` both become `evaluator.add()`), so they must have identical weight.
#
# Cost hierarchy (add = 1 baseline):
#   add/sub/negate              ~7 μs   → weight 1
#   multiply_plain (pt × ct)    ~100 μs → weight 15
#   multiply (ct × ct) + relin  ~3.5 ms → weight 200
#   rotate_rows (key switching)  ~3 ms  → weight 150
#
# Two multiplication tiers reflect the CHEHAB compiler's own distinction
# (constants.hpp lines 81-82): `evaluator.multiply()` requires relinearization
# while `evaluator.multiply_plain()` does not.
# ---------------------------------------------------------------------------

# Ciphertext × ciphertext multiplication (tensor product + relinearization)
_WEIGHT_MUL_CT_CT: int = 200

# Plaintext × ciphertext multiplication (no relinearization needed)
_WEIGHT_MUL_PT_CT: int = 15

# Rotation / key switching (comparable to relinearization)
_WEIGHT_ROTATION: int = 150

# Addition / subtraction / negation (polynomial add, cheapest real operation)
_WEIGHT_ADD: int = 1

OP_WEIGHTS_CT_CT: Dict[str, int] = {
    "+": _WEIGHT_ADD,
    "-": _WEIGHT_ADD,
    "*": _WEIGHT_MUL_CT_CT,
    "<<": _WEIGHT_ROTATION,
    "Vec": 0,
    "VecAdd": _WEIGHT_ADD,
    "VecMinus": _WEIGHT_ADD,
    "VecNeg": _WEIGHT_ADD,
    "VecMul": _WEIGHT_MUL_CT_CT,
    "VecAddRot": _WEIGHT_ROTATION + _WEIGHT_ADD,       # rotation dominates
    "VecMinusRot": _WEIGHT_ROTATION + _WEIGHT_ADD,
    "VecMulRot": _WEIGHT_ROTATION + _WEIGHT_MUL_CT_CT,  # rotation + multiplication
}

OP_WEIGHTS_PT_CT: Dict[str, int] = {
    "*": _WEIGHT_MUL_PT_CT,
    "VecMul": _WEIGHT_MUL_PT_CT,
    # NOTE: ``VecMulRot`` is intentionally NOT included here. Its
    # second argument is a rotation amount (a constant), not a
    # plaintext multiplier — the actual multiplication is always
    # ct × ct, so the dispatch in :func:`_weighted_cost` only checks
    # ``("*", "VecMul")`` for the PT-CT discount and ``VecMulRot``
    # falls through to the CT-CT table.  We keep the absence
    # explicit here so a future contributor doesn't add a
    # ``VecMulRot`` row "for symmetry" and accidentally activate a
    # row that the dispatch never queries.
}

# Legacy alias — old code that references OP_WEIGHTS gets ct-ct weights.
OP_WEIGHTS = OP_WEIGHTS_CT_CT


@dataclass(frozen=True)
class Metrics:
    """Structural summary of a VecLang AST.

    Returned by :func:`compute_metrics`; all fields are non-negative.

    Attributes:
        multiplicative_depth: Longest path from the root to any leaf
            counting only multiplication operators (``*``,
            ``VecMul``, ``VecMulRot``). Drives FHE noise growth: each
            multiplicative level consumes roughly half the noise
            budget under BFV.
        rotation_count: Total number of rotation-class operator nodes
            (``<<``, ``VecAddRot``, ``VecMinusRot``, ``VecMulRot``).
            Each rotation costs one key-switch in SEAL.
        expression_depth: Longest path from the root to any leaf
            counting *every* internal node (not just mults). A
            generic structural-complexity proxy.
        total_operations: Total number of internal :class:`Op` nodes
            (so ``Vec`` lane-construction and every arithmetic op
            count). Excludes leaves.
        operation_counts: Per-operator histogram, e.g.
            ``{"+": 12, "VecAdd": 8, "<<": 3}``. Source of truth for
            the descriptors :func:`vectorization_ratio` and
            :func:`rotation_share`.
    """

    multiplicative_depth: int
    rotation_count: int
    expression_depth: int
    total_operations: int
    operation_counts: Dict[str, int]


def compute_metrics(expr: Expr) -> Metrics:
    """Compute every structural metric in a single pass-style helper.

    Strictly speaking this performs four traversals (one per metric)
    but each is O(n); the wrapper just bundles the results.

    Args:
        expr: Root AST node.

    Returns:
        Populated :class:`Metrics` dataclass.

    Called by:
        :func:`score_expr`, :func:`score_expr_weighted`,
        :func:`vectorization_ratio`, :func:`rotation_share`,
        ``evaluate_veclang.py``, ``fhe_evolve/utils/metrics_utils.py``,
        and many tests.
    Calls:
        :func:`_expression_depth`, :func:`_multiplicative_depth`,
        :func:`_count_ops`, :func:`count_rotations`.
    """
    # The op_counts dict is mutated in place by _count_ops; we pass an
    # empty dict so each call gets a fresh histogram.
    op_counts: Dict[str, int] = {}
    depth = _expression_depth(expr)
    mdepth = _multiplicative_depth(expr)
    total_ops = _count_ops(expr, op_counts)
    rotations = count_rotations(expr)
    return Metrics(
        multiplicative_depth=mdepth,
        rotation_count=rotations,
        expression_depth=depth,
        total_operations=total_ops,
        operation_counts=op_counts,
    )


def score_expr(expr: Expr) -> tuple[int, int, int]:
    """Return the legacy lexicographic fitness tuple.

    The tuple ordering is the actual fitness comparator: lower is
    better, and earlier elements dominate. The order is fixed by
    ``references/metrics.md``.

    Args:
        expr: Root AST.

    Returns:
        ``(multiplicative_depth, total_operations, expression_depth)``.

    Called by:
        Historical fitness paths and a few tests.
    Calls:
        :func:`compute_metrics`.
    """
    m = compute_metrics(expr)
    # Lexicographic priority used in references/metrics.md.
    return (m.multiplicative_depth, m.total_operations, m.expression_depth)


def weighted_proxy_cost(expr: Expr) -> int:
    """Return the FHE-calibrated weighted cost of *expr*.

    Uses type-aware weights: multiplications where one operand is a plaintext
    constant (Const node or Vec of Consts) use the cheaper pt-ct weight;
    all other multiplications use the full ct-ct weight.  Rotation cost is
    independent of the rotation amount (all rotations are one key-switching
    operation in SEAL).

    Args:
        expr: Root AST.

    Returns:
        Sum of per-node weights (see ``OP_WEIGHTS_CT_CT`` /
        ``OP_WEIGHTS_PT_CT`` above), recursed across the tree.

    Called by:
        ``evaluate_veclang.py`` (cost field in evaluator output),
        :func:`score_expr_weighted`.
    Calls:
        :func:`_weighted_cost`.
    """
    return _weighted_cost(expr)


def count_rotations(expr: Expr) -> int:
    """Count rotation-like operators in an expression tree.

    A node counts iff its operator is in :data:`ROTATION_OPS`. Result
    is the structural rotation count, identical to
    ``Metrics.rotation_count``.

    Args:
        expr: Root AST.

    Returns:
        Total number of rotation-class :class:`Op` nodes in the tree.

    Called by:
        :func:`compute_metrics`, ``evaluate_veclang.py``.
    Calls:
        Itself recursively for each child.
    """
    # Leaves contribute 0; only Op nodes can possibly count.
    if not isinstance(expr, Op):
        return 0
    node_count = 1 if expr.op in ROTATION_OPS else 0
    return node_count + sum(count_rotations(a) for a in expr.args)


def score_expr_weighted(expr: Expr) -> tuple[int, int, int, int]:
    """Return a 4-tuple lexicographic fitness using the FHE-weighted cost.

    Adds :func:`weighted_proxy_cost` between the depth and the
    operation count so candidates with the same multiplicative depth
    but radically different rotation counts are still distinguishable.

    Args:
        expr: Root AST.

    Returns:
        ``(multiplicative_depth, weighted_proxy_cost, total_operations,
        expression_depth)``.

    Called by:
        Newer fitness pipelines that prefer the FHE-aware ordering.
    Calls:
        :func:`compute_metrics`, :func:`weighted_proxy_cost`.
    """
    m = compute_metrics(expr)
    return (
        m.multiplicative_depth,
        weighted_proxy_cost(expr),
        m.total_operations,
        m.expression_depth,
    )


# ---------------------------------------------------------------------------
# Descriptor computations for MOQD archive
# ---------------------------------------------------------------------------

def vectorization_ratio(expr: Expr) -> float:
    """Fraction of operations that are vectorized (VecAdd, VecMul, etc.).

    Returns a value in [0.0, 1.0].  A purely scalar expression returns 0.0;
    a fully vectorized expression returns 1.0.

    Args:
        expr: Root AST.

    Returns:
        ``vec_op_count / total_op_count`` as a float, or ``0.0`` for
        an empty (no-op) expression.

    Called by:
        ``evaluate_veclang.py``,
        ``fhe_evolve/utils/metrics_utils.py`` (MAP-Elites descriptor).
    Calls:
        :func:`compute_metrics`.
    """
    m = compute_metrics(expr)
    if m.total_operations == 0:
        return 0.0
    # Sum the histogram entries for every truly-vector op (Vec
    # construction is excluded — see VEC_OPS comment above).
    vec_count = sum(m.operation_counts.get(op, 0) for op in VEC_OPS)
    return vec_count / m.total_operations


def rotation_share(expr: Expr) -> float:
    """Fraction of operations that involve rotation / data movement.

    Returns a value in [0.0, 1.0].

    Args:
        expr: Root AST.

    Returns:
        ``rotation_op_count / total_op_count`` as a float, or ``0.0``
        for an empty expression.

    Called by:
        ``evaluate_veclang.py``,
        ``fhe_evolve/utils/metrics_utils.py`` (MAP-Elites descriptor).
    Calls:
        :func:`compute_metrics`.
    """
    m = compute_metrics(expr)
    if m.total_operations == 0:
        return 0.0
    rot_count = sum(m.operation_counts.get(op, 0) for op in ROTATION_OPS)
    return rot_count / m.total_operations


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _expression_depth(expr: Expr) -> int:
    """Return the longest root-to-leaf path length, counting *every* node.

    Leaves count as depth 1 so the empty tree case never arises.
    Equivalent to "tree height + 1". Used for ``Metrics.expression_depth``.

    Args:
        expr: Root AST node.

    Returns:
        Positive integer depth.

    Called by:
        :func:`compute_metrics`.
    Calls:
        Itself recursively.
    """
    # Leaves: contribute a depth of 1 (themselves).
    if not isinstance(expr, Op):
        return 1
    # Defensive: an Op with no children also counts as depth 1.  Cannot
    # arise from current grammar but kept for symmetry.
    if not expr.args:
        return 1
    # Internal Op: 1 (this node) + max child depth.
    return 1 + max(_expression_depth(a) for a in expr.args)


def _multiplicative_depth(expr: Expr) -> int:
    """Return the longest path counting only multiplicative operators.

    Critical for FHE: under BFV / SEAL the noise budget shrinks by a
    constant factor per multiplicative level, and exhausting it makes
    decryption fail. So this is the *primary* fitness signal — lower
    is dramatically better.

    Args:
        expr: Root AST node.

    Returns:
        Non-negative integer multiplicative depth (0 for trees with
        no multiplications).

    Called by:
        :func:`compute_metrics`.
    Calls:
        Itself recursively.
    """
    if not isinstance(expr, Op):
        return 0
    # Recurse, taking the *deepest* child.
    child_depth = 0
    if expr.args:
        child_depth = max(_multiplicative_depth(a) for a in expr.args)
    # Add one for this level only if this node is a multiplication.
    if expr.op in MUL_OPS:
        return 1 + child_depth
    return child_depth


def _count_ops(expr: Expr, op_counts: Dict[str, int]) -> int:
    """Count internal Op nodes; populate the per-op histogram in place.

    Args:
        expr: Current AST node.
        op_counts: Histogram dict, updated in place with one
            increment per Op node visited (keyed by ``expr.op``).

    Returns:
        Total number of Op nodes in the sub-tree (which equals the
        sum of all histogram increments contributed by this call).

    Called by:
        :func:`compute_metrics` (initial call) and itself recursively.
    """
    # Leaves are not counted (only true Ops contribute).
    if not isinstance(expr, Op):
        return 0
    # Histogram update + structural count of this node ...
    op_counts[expr.op] = op_counts.get(expr.op, 0) + 1
    # ... plus recursive contribution from children.
    return 1 + sum(_count_ops(a, op_counts) for a in expr.args)


def _has_plaintext_operand(expr: Op) -> bool:
    """True if at least one operand is a plaintext (Const or Vec of Consts).

    Used to decide whether a multiplication should be costed as
    ct-ct (expensive, requires relinearization) or ct-pt (cheap,
    no relinearization). The CHEHAB compiler makes this distinction
    based on whether one operand is statically constant.

    Args:
        expr: An Op node (caller has already type-checked).

    Returns:
        True iff at least one direct argument is a :class:`Const` or a
        ``Vec`` whose every child is a :class:`Const` (i.e. a vector
        literal). Nested expressions that only *evaluate* to a constant
        do not count — the check is purely syntactic.

    Called by:
        :func:`_weighted_cost`.
    """
    for arg in expr.args:
        # Bare integer literal — definitely plaintext.
        if isinstance(arg, Const):
            return True
        # Vector literal: a Vec node whose every child is itself a Const.
        # This matches the "plaintext vector" usage in CHEHAB output.
        if (isinstance(arg, Op) and arg.op == "Vec"
                and arg.args
                and all(isinstance(a, Const) for a in arg.args)):
            return True
    return False


def _weighted_cost(expr: Expr) -> int:
    """Recursive worker for :func:`weighted_proxy_cost`.

    Selects ct-pt vs ct-ct multiplication weight based on
    :func:`_has_plaintext_operand`, then sums the chosen weight over
    every node in the tree.

    Args:
        expr: Current AST node.

    Returns:
        Cumulative weighted cost of this node plus all descendants.
        Leaves contribute 0.

    Called by:
        :func:`weighted_proxy_cost` and itself recursively.
    Calls:
        :func:`_has_plaintext_operand`.
    """
    if not isinstance(expr, Op):
        return 0

    # Type-aware multiplication weight selection.
    # VecMulRot is excluded: its Const arg is a rotation amount, not a multiplier.
    # The actual multiplication in VecMulRot is always ct x ct (v * rotated_v).
    if expr.op in ("*", "VecMul") and _has_plaintext_operand(expr):
        # Cheaper plaintext-times-ciphertext multiply (no relinearization).
        node_cost = OP_WEIGHTS_PT_CT[expr.op]  # guaranteed present by op-name guard
    elif expr.op in OP_WEIGHTS_CT_CT:
        node_cost = OP_WEIGHTS_CT_CT[expr.op]
    else:
        # Unknown operator. Previously this fell through silently to
        # ``_WEIGHT_ADD = 1`` — catastrophic when a typo (e.g.
        # ``VecMulRott``) snuck through the parser, because the
        # mistyped op would cost essentially nothing and the LLM
        # would learn to keep producing it. Treat the unknown op as
        # CT-CT multiplication cost (the most expensive non-rotation
        # primitive) so the cost-model errs on the side of strongly
        # discouraging it, and emit a one-time warning so the typo
        # is visible during review.
        node_cost = _WEIGHT_MUL_CT_CT
        # Dedup: emit one warning per distinct unknown operator per
        # process. A 10k-node tree with a typoed op would otherwise log
        # 10k identical lines. ``_warned_ops`` is a module-level set; see
        # its declaration at the top of this file.
        if expr.op not in _warned_ops:
            _warned_ops.add(expr.op)
            logger.warning(
                "_weighted_cost: unknown operator %r — charging CT-CT mul "
                "weight (%d) as a defensive fallback (further occurrences "
                "of this op will be silent for the rest of the process)",
                expr.op, node_cost,
            )

    # No rotation-amount surcharge: all rotations cost the same in SEAL
    # regardless of the rotation amount (one key-switching operation).

    return node_cost + sum(_weighted_cost(a) for a in expr.args)
