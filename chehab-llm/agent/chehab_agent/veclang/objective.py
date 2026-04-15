"""Objective (static-analysis) metrics for VecLang expressions.

Computed without executing anything — purely from the parsed AST. These
metrics are what the LLM selector reasons over when no execution metric is
available (e.g. a candidate failed to compile but its static cost is known).
"""

from __future__ import annotations

from chehab_agent.models import ObjectiveMetrics
from chehab_agent.veclang.parser import VecLangNode, collect_symbols, parse_veclang

_MUL_HEADS = {"*", "VecMul", "VecMulRot"}
_ADD_HEADS = {"+", "-", "VecAdd", "VecMinus", "VecNeg", "VecAddRot", "VecMinusRot"}
_ROT_HEADS = {"<<"}  # VecAddRot/VecMulRot/VecMinusRot count one implicit rotate each


def _mul_depth(node: VecLangNode) -> int:
    if node.is_literal:
        return 0
    children_depths = [_mul_depth(c) for c in node.children] or [0]
    base = max(children_depths)
    if node.head in _MUL_HEADS:
        return base + 1
    if node.head in {"VecAddRot", "VecMinusRot"}:
        # Fused rotation then add/sub — no new multiplication.
        return base
    if node.head == "VecMulRot":
        return base + 1
    return base


def _tree_depth(node: VecLangNode) -> int:
    if node.is_literal:
        return 1
    return 1 + max((_tree_depth(c) for c in node.children), default=0)


def _count_ops(node: VecLangNode) -> tuple[int, int, int, int]:
    """Return (num_muls, num_adds, num_rotates, total_ops)."""
    if node.is_literal:
        return 0, 0, 0, 0
    muls = adds = rots = total = 0
    head = node.head
    assert head is not None
    if head in _MUL_HEADS:
        muls += 1
        total += 1
    if head in _ADD_HEADS:
        adds += 1
        total += 1
    if head in _ROT_HEADS:
        rots += 1
        total += 1
    if head in {"VecAddRot", "VecMinusRot"}:
        rots += 1  # fused rotation counts once
        total += 1
    if head == "VecMulRot":
        rots += 1
        total += 1
    for child in node.children:
        cm, ca, cr, ct = _count_ops(child)
        muls += cm
        adds += ca
        rots += cr
        total += ct
    return muls, adds, rots, total


def compute_objective_metrics(expression: str) -> ObjectiveMetrics:
    """Parse ``expression`` and compute all objective metrics in one pass."""
    node = parse_veclang(expression)
    num_muls, num_adds, num_rotates, total_ops = _count_ops(node)
    return ObjectiveMetrics(
        multiplicative_depth=_mul_depth(node),
        total_ops=total_ops,
        num_muls=num_muls,
        num_adds=num_adds,
        num_rotates=num_rotates,
        tree_depth=_tree_depth(node),
        num_symbols=len(collect_symbols(node)),
    )
