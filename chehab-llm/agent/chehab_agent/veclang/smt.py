"""Z3-based equivalence checking for VecLang expressions.

Encodes each input symbol as a Z3 ``IntVector`` of length ``slot_count`` and
builds the integer-arithmetic model of each expression. Returns ``equivalent``
iff Z3 proves that for all inputs the two output vectors are equal per slot.

``z3-solver`` is a soft dependency — if the package is not installed, the
equivalence call returns ``SMTResult(status="unavailable", ...)`` so the
caller can fall back to random testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from chehab_agent.veclang.parser import VecLangNode, collect_symbols, parse_veclang

try:  # pragma: no cover — import guard
    import z3  # type: ignore[import-not-found]

    _Z3_AVAILABLE = True
except Exception:  # noqa: BLE001 — import may fail on systems without z3
    z3 = None  # type: ignore[assignment]
    _Z3_AVAILABLE = False


SMTStatus = Literal["equivalent", "not_equivalent", "unknown", "unavailable", "error"]


@dataclass(frozen=True)
class SMTResult:
    status: SMTStatus
    counterexample: dict[str, Any] | None = None
    error: str | None = None

    @property
    def equivalent(self) -> bool:
        return self.status == "equivalent"


def _rotate(slots: list, k: int) -> list:
    if not slots:
        return slots
    k %= len(slots)
    return slots[k:] + slots[:k]


def _encode(node: VecLangNode, env: dict[str, list], slot_count: int) -> list:
    """Return a list of ``slot_count`` Z3 Int expressions for this node."""
    assert _Z3_AVAILABLE and z3 is not None
    if node.is_literal:
        assert node.value is not None
        token = node.value
        first = token[0]
        if first.isdigit() or (first in "+-" and len(token) > 1 and token[1:].isdigit()):
            value = int(token)
            return [z3.IntVal(value) for _ in range(slot_count)]
        if token not in env:
            raise ValueError(f"Unbound symbol: {token!r}")
        return list(env[token])
    head = node.head
    assert head is not None
    children = node.children

    if head == "+":
        a = _encode(children[0], env, slot_count)
        b = _encode(children[1], env, slot_count)
        return [x + y for x, y in zip(a, b)]
    if head == "*":
        a = _encode(children[0], env, slot_count)
        b = _encode(children[1], env, slot_count)
        return [x * y for x, y in zip(a, b)]
    if head == "-":
        if len(children) == 1:
            a = _encode(children[0], env, slot_count)
            return [-x for x in a]
        a = _encode(children[0], env, slot_count)
        b = _encode(children[1], env, slot_count)
        return [x - y for x, y in zip(a, b)]
    if head == "<<":
        a = _encode(children[0], env, slot_count)
        shift_node = children[1]
        if not shift_node.is_literal or shift_node.value is None:
            raise ValueError("Rotation amount must be an integer literal")
        return _rotate(a, int(shift_node.value))
    if head == "Vec":
        slots = [_encode(child, env, slot_count)[0] for child in children]
        if len(slots) < slot_count:
            slots.extend([z3.IntVal(0)] * (slot_count - len(slots)))
        elif len(slots) > slot_count:
            slots = slots[:slot_count]
        return slots
    if head == "VecAdd":
        a = _encode(children[0], env, slot_count)
        b = _encode(children[1], env, slot_count)
        return [x + y for x, y in zip(a, b)]
    if head == "VecMinus":
        a = _encode(children[0], env, slot_count)
        b = _encode(children[1], env, slot_count)
        return [x - y for x, y in zip(a, b)]
    if head == "VecMul":
        a = _encode(children[0], env, slot_count)
        b = _encode(children[1], env, slot_count)
        return [x * y for x, y in zip(a, b)]
    if head == "VecNeg":
        a = _encode(children[0], env, slot_count)
        return [-x for x in a]
    if head == "VecAddRot":
        a = _encode(children[0], env, slot_count)
        b = _rotate(_encode(children[1], env, slot_count), 1)
        return [x + y for x, y in zip(a, b)]
    if head == "VecMinusRot":
        a = _encode(children[0], env, slot_count)
        b = _rotate(_encode(children[1], env, slot_count), 1)
        return [x - y for x, y in zip(a, b)]
    if head == "VecMulRot":
        a = _encode(children[0], env, slot_count)
        b = _rotate(_encode(children[1], env, slot_count), 1)
        return [x * y for x, y in zip(a, b)]
    raise ValueError(f"Unhandled VecLang head: {head!r}")


def smt_equivalence(
    expr_a: str,
    expr_b: str,
    *,
    slot_count: int = 4,
    timeout_ms: int = 5000,
) -> SMTResult:
    """Check equivalence of two VecLang expressions using Z3."""
    if not _Z3_AVAILABLE:
        return SMTResult(status="unavailable", error="z3-solver is not installed")
    try:
        node_a = parse_veclang(expr_a)
        node_b = parse_veclang(expr_b)
    except Exception as exc:  # noqa: BLE001 — parser error surfaces as "error"
        return SMTResult(status="error", error=f"parse error: {exc}")

    try:
        symbols = collect_symbols(node_a) | collect_symbols(node_b)
        env: dict[str, list] = {
            name: [z3.Int(f"{name}__s{idx}") for idx in range(slot_count)] for name in symbols
        }
        out_a = _encode(node_a, env, slot_count)
        out_b = _encode(node_b, env, slot_count)
    except Exception as exc:  # noqa: BLE001
        return SMTResult(status="error", error=f"encoding error: {exc}")

    if len(out_a) != len(out_b):
        return SMTResult(status="not_equivalent", error="output lengths differ")

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    # Ask for a slot where they differ. unsat => equivalent.
    differ = z3.Or([a != b for a, b in zip(out_a, out_b)])
    solver.add(differ)
    outcome = solver.check()
    if outcome == z3.unsat:
        return SMTResult(status="equivalent")
    if outcome == z3.sat:
        model = solver.model()
        counter: dict[str, Any] = {}
        for name, slots in env.items():
            counter[name] = [int(model.eval(s, model_completion=True).as_long()) for s in slots]
        return SMTResult(status="not_equivalent", counterexample=counter)
    return SMTResult(status="unknown", error=f"z3 returned {outcome}")
