from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .ast import Const, Expr, Op


MUL_OPS = {"*", "VecMul", "VecMulRot"}
ROTATION_OPS = {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}
VEC_OPS = {"VecAdd", "VecMinus", "VecNeg", "VecMul", "VecAddRot", "VecMinusRot", "VecMulRot"}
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
    "VecMulRot": _WEIGHT_ROTATION + _WEIGHT_MUL_PT_CT,
}

# Legacy alias — old code that references OP_WEIGHTS gets ct-ct weights.
OP_WEIGHTS = OP_WEIGHTS_CT_CT


@dataclass(frozen=True)
class Metrics:
    multiplicative_depth: int
    rotation_count: int
    expression_depth: int
    total_operations: int
    operation_counts: Dict[str, int]


def compute_metrics(expr: Expr) -> Metrics:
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
    """
    return _weighted_cost(expr)


def count_rotations(expr: Expr) -> int:
    """Count rotation-like operators in an expression tree."""
    if not isinstance(expr, Op):
        return 0
    node_count = 1 if expr.op in ROTATION_OPS else 0
    return node_count + sum(count_rotations(a) for a in expr.args)


def score_expr_weighted(expr: Expr) -> tuple[int, int, int, int]:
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
    """
    m = compute_metrics(expr)
    if m.total_operations == 0:
        return 0.0
    vec_count = sum(m.operation_counts.get(op, 0) for op in VEC_OPS)
    return vec_count / m.total_operations


def rotation_share(expr: Expr) -> float:
    """Fraction of operations that involve rotation / data movement.

    Returns a value in [0.0, 1.0].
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
    if not isinstance(expr, Op):
        return 1
    if not expr.args:
        return 1
    return 1 + max(_expression_depth(a) for a in expr.args)


def _multiplicative_depth(expr: Expr) -> int:
    if not isinstance(expr, Op):
        return 0
    child_depth = 0
    if expr.args:
        child_depth = max(_multiplicative_depth(a) for a in expr.args)
    if expr.op in MUL_OPS:
        return 1 + child_depth
    return child_depth


def _count_ops(expr: Expr, op_counts: Dict[str, int]) -> int:
    if not isinstance(expr, Op):
        return 0
    op_counts[expr.op] = op_counts.get(expr.op, 0) + 1
    return 1 + sum(_count_ops(a, op_counts) for a in expr.args)


def _has_plaintext_operand(expr: Op) -> bool:
    """True if at least one operand is a plaintext (Const or Vec of Consts)."""
    for arg in expr.args:
        if isinstance(arg, Const):
            return True
        if (isinstance(arg, Op) and arg.op == "Vec"
                and arg.args
                and all(isinstance(a, Const) for a in arg.args)):
            return True
    return False


def _weighted_cost(expr: Expr) -> int:
    if not isinstance(expr, Op):
        return 0

    # Type-aware multiplication weight selection.
    # VecMulRot is excluded: its Const arg is a rotation amount, not a multiplier.
    # The actual multiplication in VecMulRot is always ct x ct (v * rotated_v).
    if expr.op in ("*", "VecMul") and _has_plaintext_operand(expr):
        node_cost = OP_WEIGHTS_PT_CT.get(expr.op, OP_WEIGHTS_CT_CT.get(expr.op, _WEIGHT_ADD))
    else:
        node_cost = OP_WEIGHTS_CT_CT.get(expr.op, _WEIGHT_ADD)

    # No rotation-amount surcharge: all rotations cost the same in SEAL
    # regardless of the rotation amount (one key-switching operation).

    return node_cost + sum(_weighted_cost(a) for a in expr.args)
