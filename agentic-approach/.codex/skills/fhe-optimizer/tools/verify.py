from __future__ import annotations

from dataclasses import dataclass
from typing import Set
import random

from .ast import Expr
from .parser import parse_sexpr, ParseError
from .semantics import (
    TypeInfo,
    ValidationError,
    collect_variables,
    evaluate_expr,
    validate_chehab,
)
from .smt import EquivalenceMode, SmtError, check_equivalence


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    message: str


_ALLOWED_EQUIVALENCE_MODES = {"strict", "lane0_projection"}


def _lane0(value):
    if isinstance(value, list):
        if len(value) == 0:
            raise ValueError("Cannot project lane 0 from an empty vector")
        return value[0]
    return value


def _format_type(t: TypeInfo) -> str:
    if t.kind == "scalar":
        return "scalar"
    return f"vector[{t.vec_len}]"


def _shape_mismatch(type_a: TypeInfo, type_b: TypeInfo) -> bool:
    if type_a.kind != type_b.kind:
        return True
    if type_a.kind != "vector":
        return False
    return type_a.vec_len != type_b.vec_len


def _values_equivalent(a, b, mode: EquivalenceMode) -> bool:
    if mode == "strict":
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and a == b
        if isinstance(a, list) or isinstance(b, list):
            return False
        return a == b

    # lane0_projection
    if isinstance(a, list) and isinstance(b, list):
        if len(a) == len(b):
            return a == b
        return _lane0(a) == _lane0(b)
    if isinstance(a, list) or isinstance(b, list):
        return _lane0(a) == _lane0(b)
    return a == b


def verify_equivalence(
    expr_a: str | Expr,
    expr_b: str | Expr,
    trials: int = 50,
    seed: int = 0,
    smt_timeout_ms: int = 5000,
    equivalence_mode: EquivalenceMode = "strict",
) -> VerifyResult:
    if equivalence_mode not in _ALLOWED_EQUIVALENCE_MODES:
        allowed = ", ".join(sorted(_ALLOWED_EQUIVALENCE_MODES))
        return VerifyResult(
            False,
            f"Invalid equivalence_mode '{equivalence_mode}'. Expected one of: {allowed}",
        )

    try:
        a = parse_sexpr(expr_a) if isinstance(expr_a, str) else expr_a
        b = parse_sexpr(expr_b) if isinstance(expr_b, str) else expr_b
    except ParseError as exc:
        return VerifyResult(False, f"Parse error: {exc}")

    try:
        type_a = validate_chehab(a)
        type_b = validate_chehab(b)
    except ValidationError as exc:
        return VerifyResult(False, f"Validation error: {exc}")

    if equivalence_mode == "strict" and _shape_mismatch(type_a, type_b):
        return VerifyResult(
            False,
            (
                "Shape mismatch under strict equivalence: "
                f"{_format_type(type_a)} vs {_format_type(type_b)}"
            ),
        )

    # Random testing
    vars_all: Set[str] = collect_variables(a) | collect_variables(b)
    rng = random.Random(seed)
    # Use a wider range with explicit edge-case values to improve coverage
    edge_values = [0, 1, -1, 2, -2]
    for i in range(trials):
        if i < len(edge_values):
            env = {v: edge_values[i % len(edge_values)] for v in vars_all}
        else:
            env = {v: rng.randint(-10000, 10000) for v in vars_all}
        try:
            va = evaluate_expr(a, env)
            vb = evaluate_expr(b, env)
        except Exception as exc:
            return VerifyResult(False, f"Evaluation failed on trial {i + 1}: {exc}")
        if not _values_equivalent(va, vb, equivalence_mode):
            return VerifyResult(
                False,
                f"Random test failed at trial {i + 1} with assignments {env}: "
                f"got {va} vs {vb}",
            )

    # SMT equivalence
    try:
        smt_res = check_equivalence(
            a,
            b,
            timeout_ms=smt_timeout_ms,
            equivalence_mode=equivalence_mode,
        )
    except SmtError as exc:
        return VerifyResult(False, f"SMT error: {exc}")

    if smt_res.equivalent:
        return VerifyResult(True, smt_res.message)

    # Distinguish SMT inconclusive (timeout/unknown) from actual counterexample
    if smt_res.status == "inconclusive":
        return VerifyResult(
            False,
            f"{smt_res.message} (note: {trials} random tests passed)",
        )

    # SMT found a definitive counterexample
    cex_info = ""
    if smt_res.counterexample:
        cex_info = f" — counterexample: {smt_res.counterexample}"
    return VerifyResult(False, f"{smt_res.message}{cex_info}")
