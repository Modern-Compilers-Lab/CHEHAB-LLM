"""VecLang operator grammar.

The canonical definition lives in Rust at ``egraphs/src/veclang.rs``. Mirror
any changes here. Arity ``None`` means variadic (currently only ``Vec``).
"""

from __future__ import annotations

# (head -> (min_arity, max_arity)); None = unbounded.
VECLANG_HEADS: dict[str, tuple[int, int | None]] = {
    "+": (2, 2),
    "*": (2, 2),
    "-": (1, 2),  # binary Minus OR unary Neg
    "<<": (2, 2),
    "Vec": (1, None),
    "VecAdd": (2, 2),
    "VecMinus": (2, 2),
    "VecMul": (2, 2),
    "VecNeg": (1, 1),
    "VecAddRot": (2, 2),
    "VecMinusRot": (2, 2),
    "VecMulRot": (2, 2),
}


def is_operator_head(token: str) -> bool:
    return token in VECLANG_HEADS
