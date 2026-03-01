from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .ast import Const, Expr, Op


MUL_OPS = {"*", "VecMul", "VecMulRot"}
ROTATION_OPS = {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}

# Weighted proxy inspired by practical HE cost differences:
# scalar ops are expensive, vector add/sub are cheap, rotations are movement-heavy.
OP_WEIGHTS: Dict[str, int] = {
    "+": 250,
    "-": 250,
    "*": 250,
    "<<": 50,
    "Vec": 0,
    "VecAdd": 1,
    "VecMinus": 1,
    "VecNeg": 1,
    "VecMul": 100,
    "VecAddRot": 2,
    "VecMinusRot": 2,
    "VecMulRot": 120,
}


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


def _weighted_cost(expr: Expr) -> int:
    if not isinstance(expr, Op):
        return 0

    node_cost = OP_WEIGHTS.get(expr.op, 1)
    if expr.op in ROTATION_OPS and len(expr.args) >= 2 and isinstance(expr.args[1], Const):
        node_cost += abs(expr.args[1].value)

    return node_cost + sum(_weighted_cost(a) for a in expr.args)
