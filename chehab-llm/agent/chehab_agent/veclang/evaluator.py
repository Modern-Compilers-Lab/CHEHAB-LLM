"""Pure-Python evaluator for VecLang expressions.

Treats scalar ciphertexts as length-``slot_count`` integer vectors (matching
SEAL's batching semantics). ``<<`` is cyclic rotation. ``Vec`` constructs a
fresh vector; ``VecAdd``/``VecMul``/``VecMinus``/``VecNeg`` operate
element-wise. ``VecAddRot``/``VecMulRot``/``VecMinusRot`` fuse a rotation of
the right operand before the elementwise op.

All arithmetic is done in plain Python ints — no modulus — because we only
use this to establish *equivalence* between rewrites, not absolute values.
Equivalent expressions must agree on ``int`` inputs iff they agree modulo
any prime.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from chehab_agent.veclang.parser import VecLangNode, parse_veclang

Scalar = int
Vector = tuple[int, ...]
Value = Vector  # all values are treated as length-N vectors during eval


class EvalError(ValueError):
    """Raised when an expression cannot be evaluated (bad shape, arity, symbol)."""


def _broadcast(value: int | Sequence[int], slot_count: int) -> Vector:
    if isinstance(value, int):
        return (value,) * slot_count
    vec = tuple(int(x) for x in value)
    if len(vec) != slot_count:
        raise EvalError(f"Input vector length {len(vec)} does not match slot_count {slot_count}")
    return vec


def _rotate(v: Vector, k: int) -> Vector:
    if not v:
        return v
    k %= len(v)
    return v[k:] + v[:k]


def _add(a: Vector, b: Vector) -> Vector:
    if len(a) != len(b):
        raise EvalError(f"Vector length mismatch in add: {len(a)} vs {len(b)}")
    return tuple(x + y for x, y in zip(a, b))


def _sub(a: Vector, b: Vector) -> Vector:
    if len(a) != len(b):
        raise EvalError(f"Vector length mismatch in sub: {len(a)} vs {len(b)}")
    return tuple(x - y for x, y in zip(a, b))


def _mul(a: Vector, b: Vector) -> Vector:
    if len(a) != len(b):
        raise EvalError(f"Vector length mismatch in mul: {len(a)} vs {len(b)}")
    return tuple(x * y for x, y in zip(a, b))


def _neg(a: Vector) -> Vector:
    return tuple(-x for x in a)


def _integer_literal_value(tok: str, slot_count: int) -> Vector:
    value = int(tok)
    return (value,) * slot_count


def _eval(
    node: VecLangNode,
    inputs: Mapping[str, Vector],
    slot_count: int,
) -> Vector:
    if node.is_literal:
        assert node.value is not None
        token = node.value
        # Integer literal?
        first = token[0]
        if first.isdigit() or (first in "+-" and len(token) > 1 and token[1:].isdigit()):
            return _integer_literal_value(token, slot_count)
        # Symbol lookup.
        if token not in inputs:
            raise EvalError(f"Unbound symbol: {token!r}")
        return inputs[token]

    head = node.head
    assert head is not None
    children = node.children

    if head == "+":
        a, b = _eval(children[0], inputs, slot_count), _eval(children[1], inputs, slot_count)
        return _add(a, b)
    if head == "*":
        a, b = _eval(children[0], inputs, slot_count), _eval(children[1], inputs, slot_count)
        return _mul(a, b)
    if head == "-":
        if len(children) == 1:
            return _neg(_eval(children[0], inputs, slot_count))
        a, b = _eval(children[0], inputs, slot_count), _eval(children[1], inputs, slot_count)
        return _sub(a, b)
    if head == "<<":
        a = _eval(children[0], inputs, slot_count)
        shift_node = children[1]
        if not shift_node.is_literal or shift_node.value is None:
            raise EvalError("Rotation amount must be an integer literal")
        k = int(shift_node.value)
        return _rotate(a, k)
    if head == "Vec":
        # Each child must evaluate to a length-N vector; the Vec literal
        # picks slot 0 of each child (consistent with the Rust semantics
        # where Vec(a, b, c, ...) packs scalars into one ciphertext).
        slots: list[int] = []
        for child in children:
            v = _eval(child, inputs, slot_count)
            slots.append(v[0])
        # Pad with zeros if fewer children than slot_count.
        if len(slots) < slot_count:
            slots.extend([0] * (slot_count - len(slots)))
        elif len(slots) > slot_count:
            slots = slots[:slot_count]
        return tuple(slots)
    if head == "VecAdd":
        return _add(_eval(children[0], inputs, slot_count), _eval(children[1], inputs, slot_count))
    if head == "VecMinus":
        return _sub(_eval(children[0], inputs, slot_count), _eval(children[1], inputs, slot_count))
    if head == "VecMul":
        return _mul(_eval(children[0], inputs, slot_count), _eval(children[1], inputs, slot_count))
    if head == "VecNeg":
        return _neg(_eval(children[0], inputs, slot_count))
    if head == "VecAddRot":
        a = _eval(children[0], inputs, slot_count)
        b = _eval(children[1], inputs, slot_count)
        return _add(a, _rotate(b, 1))
    if head == "VecMinusRot":
        a = _eval(children[0], inputs, slot_count)
        b = _eval(children[1], inputs, slot_count)
        return _sub(a, _rotate(b, 1))
    if head == "VecMulRot":
        a = _eval(children[0], inputs, slot_count)
        b = _eval(children[1], inputs, slot_count)
        return _mul(a, _rotate(b, 1))
    raise EvalError(f"Unhandled VecLang head: {head!r}")


def evaluate(
    expression: str,
    inputs: Mapping[str, int | Sequence[int]],
    *,
    slot_count: int = 4,
) -> Vector:
    """Evaluate ``expression`` with the given inputs; return the output vector."""
    if slot_count < 1:
        raise EvalError("slot_count must be >= 1")
    node = parse_veclang(expression)
    bound = {name: _broadcast(value, slot_count) for name, value in inputs.items()}
    return _eval(node, bound, slot_count)
