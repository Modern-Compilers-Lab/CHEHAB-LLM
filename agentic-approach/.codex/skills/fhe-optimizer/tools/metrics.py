from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .ast import Expr, Op


MUL_OPS = {"*", "VecMul", "VecMulRot"}


@dataclass(frozen=True)
class Metrics:
    multiplicative_depth: int
    expression_depth: int
    total_operations: int
    operation_counts: Dict[str, int]


def compute_metrics(expr: Expr) -> Metrics:
    op_counts: Dict[str, int] = {}
    depth = _expression_depth(expr)
    mdepth = _multiplicative_depth(expr)
    total_ops = _count_ops(expr, op_counts)
    return Metrics(
        multiplicative_depth=mdepth,
        expression_depth=depth,
        total_operations=total_ops,
        operation_counts=op_counts,
    )


def score_expr(expr: Expr) -> tuple[int, int, int]:
    m = compute_metrics(expr)
    return (m.multiplicative_depth, m.expression_depth, m.total_operations)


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
