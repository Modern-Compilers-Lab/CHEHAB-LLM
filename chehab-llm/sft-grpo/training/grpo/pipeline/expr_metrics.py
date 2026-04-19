"""Structural metrics over CHEHAB expression trees.

Public wrappers around the private analyzer functions in ``expr_utils``
plus a new ``vectorization_ratio`` metric that fhe-evolve uses as part
of its fitness function.

All functions here are pure: they take an ``ExprNode`` (or an expression
string) and return a scalar. No mutation of the tree, no side effects.

Used by ``constrained_advantage_v2`` to build a richer reward signal
that combines cost, multiplicative depth, rotation count, and
vectorization ratio — a Option-5a-style structural reward inspired by
fhe-evolve's combined_score, minus the runtime-measurement component
that's infeasible at GRPO-training speeds.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import Optional, Union

try:
    from .. import expr_utils as _expr
except ImportError:  # pragma: no cover — pythonpath fallback for script runs
    try:
        _expr = import_module("training.grpo.expr_utils")
    except ImportError:
        repo_root = Path(__file__).resolve().parents[3]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        _expr = import_module("training.grpo.expr_utils")


ExprNode = _expr.ExprNode
CostWeights = _expr.CostWeights
NodeOrExpr = Union[ExprNode, str, None]


def _as_node(obj: NodeOrExpr) -> Optional[ExprNode]:
    """Coerce input to an ExprNode.

    Accepts:
      - ExprNode directly (no-op)
      - expression string (parsed via expr_utils.parse_state)
      - None (returns None — callers handle this)
    """
    if obj is None:
        return None
    if isinstance(obj, ExprNode):
        return obj
    if isinstance(obj, str):
        state = _expr.parse_state(obj)
        return state.root if state is not None else None
    raise TypeError(f"Expected ExprNode, str, or None; got {type(obj).__name__}")


def mul_depth(obj: NodeOrExpr) -> int:
    """Multiplicative depth — longest chain of multiply ops from leaf to root.

    Counts ``*``, ``VecMul``, ``VecMulRot`` as multiplicative operators
    (same as ``expr_utils.MUL_OPS``). Returns 0 for leaves or trivial
    expressions. Used as the primary correlate of HE evaluation time
    because each multiplicative level requires ciphertext
    rescaling/relinearization.
    """
    node = _as_node(obj)
    return 0 if node is None else int(_expr._mul_depth(node))


def rotation_count(obj: NodeOrExpr) -> float:
    """Total rotation amount across all ``Rot``-carrying nodes.

    Sums absolute shift values from ``VecAddRot``, ``VecMinusRot``,
    ``VecMulRot`` children. Same metric ``expr_utils._compute_cost``
    multiplies by ``weights.rotation`` — Galois key application is
    expensive in BFV/CKKS, so rotation count is a strong second-order
    driver of HE execution time after multiplicative depth.
    """
    node = _as_node(obj)
    return 0.0 if node is None else float(_expr._rotation_count(node))


def expression_depth(obj: NodeOrExpr) -> int:
    """Total tree depth (including non-multiplicative operators)."""
    node = _as_node(obj)
    return 0 if node is None else int(_expr._tree_depth(node))


def weighted_cost(
    obj: NodeOrExpr,
    weights: Optional[CostWeights] = None,
) -> float:
    """Weighted sum of per-operation costs.

    Uses ``CostWeights`` (default instance if not provided). Per-node
    cost distinguishes ``Vec`` containers (weight 0), scalar ops,
    vector ops, and unknown ops. This is the same function
    ``_operation_cost`` in ``expr_utils`` exposes privately; we wrap it
    for stability of the public surface.
    """
    node = _as_node(obj)
    if node is None:
        return 0.0
    w = weights if weights is not None else CostWeights()
    return float(_expr._operation_cost(node, w))


def vectorization_ratio(obj: NodeOrExpr) -> float:
    """Fraction of operator nodes that are vectorized.

    Defined as ``(|Vec ops|) / (|Vec ops| + |scalar ops|)`` where:
      - Vec ops = ``Vec``, ``VecAdd``, ``VecMul``, ``VecMinus``,
        ``VecNeg``, ``VecAddRot``, ``VecMinusRot``, ``VecMulRot``
        (``expr_utils.VECTOR_OPS`` ∪ ``{"Vec"}``)
      - Scalar ops = ``+``, ``-``, ``*`` (``expr_utils.SCALAR_OPS``)
      - Leaf atoms do not count toward either side.

    Returns a float in ``[0, 1]``. Higher = more SIMD-friendly circuit.
    fhe-evolve uses a similar ratio as part of its ``combined_score``
    because SEAL's batched encoding makes vectorized operations
    dramatically cheaper per lane than scalar equivalents.
    """
    node = _as_node(obj)
    if node is None:
        return 0.0

    vec_count = 0
    scalar_count = 0
    vec_ops = _expr.VECTOR_OPS | {"Vec"}
    scalar_ops = _expr.SCALAR_OPS

    def walk(n: ExprNode) -> None:
        nonlocal vec_count, scalar_count
        if n.children:  # operator node (leaves have no children)
            if n.op in vec_ops:
                vec_count += 1
            elif n.op in scalar_ops:
                scalar_count += 1
            # Other op names (identity rules, consts, etc.) are ignored.
        for child in n.children:
            walk(child)

    walk(node)

    total = vec_count + scalar_count
    return 0.0 if total == 0 else vec_count / total


def structural_metrics(
    obj: NodeOrExpr,
    weights: Optional[CostWeights] = None,
) -> dict[str, float]:
    """Compute all structural metrics in one pass.

    Convenience wrapper so callers don't re-traverse the tree four
    times for the same expression. Returns a dict with keys:

        mul_depth         : int  (multiplicative depth)
        rotation_count    : float
        expression_depth  : int  (total tree depth)
        weighted_cost     : float
        vectorization_ratio : float in [0, 1]

    Missing / unparseable input → every metric returns 0.0 and the
    dict still contains all keys (safe to subtract without KeyError
    in the reward function).
    """
    node = _as_node(obj)
    if node is None:
        return {
            "mul_depth": 0,
            "rotation_count": 0.0,
            "expression_depth": 0,
            "weighted_cost": 0.0,
            "vectorization_ratio": 0.0,
        }
    # Single pass for cost + rotations (expr_utils keeps them separate);
    # tree_depth / mul_depth / vec_ratio each also traverse, so we end
    # up doing ~5 passes. For reward-time speed this is still O(N)
    # per expression and negligible vs generation cost.
    return {
        "mul_depth": int(_expr._mul_depth(node)),
        "rotation_count": float(_expr._rotation_count(node)),
        "expression_depth": int(_expr._tree_depth(node)),
        "weighted_cost": weighted_cost(node, weights),
        "vectorization_ratio": vectorization_ratio(node),
    }


__all__ = [
    "ExprNode",
    "CostWeights",
    "mul_depth",
    "rotation_count",
    "expression_depth",
    "weighted_cost",
    "vectorization_ratio",
    "structural_metrics",
]
