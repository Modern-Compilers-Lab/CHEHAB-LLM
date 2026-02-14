from __future__ import annotations

from dataclasses import dataclass
from typing import Set
import random

from .ast import Expr
from .parser import parse_sexpr, ParseError
from .semantics import (
    ValidationError,
    collect_variables,
    evaluate_expr,
    validate_chehab,
)
from .smt import SmtError, check_equivalence


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    message: str


def _lane0(value):
    if isinstance(value, list):
        if len(value) == 0:
            raise ValueError("Cannot project lane 0 from an empty vector")
        return value[0]
    return value


def _values_equivalent(a, b) -> bool:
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
) -> VerifyResult:
    try:
        a = parse_sexpr(expr_a) if isinstance(expr_a, str) else expr_a
        b = parse_sexpr(expr_b) if isinstance(expr_b, str) else expr_b
    except ParseError as exc:
        return VerifyResult(False, f"Parse error: {exc}")

    try:
        validate_chehab(a)
        validate_chehab(b)
    except ValidationError as exc:
        return VerifyResult(False, f"Validation error: {exc}")

    # Random testing
    vars_all: Set[str] = collect_variables(a) | collect_variables(b)
    rng = random.Random(seed)
    for i in range(trials):
        env = {v: rng.randint(-100, 100) for v in vars_all}
        try:
            va = evaluate_expr(a, env)
            vb = evaluate_expr(b, env)
        except Exception as exc:
            return VerifyResult(False, f"Evaluation failed: {exc}")
        if not _values_equivalent(va, vb):
            return VerifyResult(False, f"Random test failed at trial {i + 1}")

    # SMT equivalence
    try:
        smt_res = check_equivalence(a, b, timeout_ms=smt_timeout_ms)
    except SmtError as exc:
        return VerifyResult(False, f"SMT error: {exc}")

    if smt_res.equivalent:
        return VerifyResult(True, smt_res.message)
    return VerifyResult(False, smt_res.message)
