from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .ast import Const, Expr, Op, Var
from .semantics import ValidationError, validate_chehab


class SmtError(RuntimeError):
    pass


def _require_z3():
    try:
        import z3  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise SmtError("z3-solver is required for SMT verification") from exc
    return z3


def _lane0(value):
    if isinstance(value, list):
        if len(value) == 0:
            raise SmtError("Cannot project lane 0 from an empty vector")
        return value[0]
    return value


def _neq_constraint(z3, a_enc, b_enc):
    # Auto policy:
    # - scalar<->scalar: exact
    # - vector<->vector same width: lane-wise exact
    # - mismatched shapes: compare only lane 0 projection
    if isinstance(a_enc, list) and isinstance(b_enc, list):
        if len(a_enc) == len(b_enc):
            if len(a_enc) == 0:
                return z3.BoolVal(False), "empty_vectors"
            diffs = [a_enc[i] != b_enc[i] for i in range(len(a_enc))]
            return z3.Or(diffs), "full_vector"
        return _lane0(a_enc) != _lane0(b_enc), "lane0_projection"

    if isinstance(a_enc, list) or isinstance(b_enc, list):
        return _lane0(a_enc) != _lane0(b_enc), "lane0_projection"

    return a_enc != b_enc, "scalar"


def encode_expr(expr: Expr, env: Dict[str, "z3.ExprRef"]) -> "z3.ExprRef | List[z3.ExprRef]":
    z3 = _require_z3()
    if isinstance(expr, Const):
        return z3.IntVal(expr.value)
    if isinstance(expr, Var):
        if expr.name not in env:
            env[expr.name] = z3.Int(expr.name)
        return env[expr.name]
    if not isinstance(expr, Op):
        raise SmtError(f"Unknown Expr node {expr}")

    op = expr.op
    args = expr.args

    if op == "+":
        if len(args) != 2:
            raise SmtError("operator '+' needs exactly 2 operands")
        return encode_expr(args[0], env) + encode_expr(args[1], env)

    if op == "*":
        if len(args) != 2:
            raise SmtError("operator '*' needs exactly 2 operands")
        return encode_expr(args[0], env) * encode_expr(args[1], env)

    if op == "-":
        if len(args) == 1:
            return -encode_expr(args[0], env)
        if len(args) == 2:
            return encode_expr(args[0], env) - encode_expr(args[1], env)
        raise SmtError("operator '-' needs 1 or 2 operands")

    if op == "Vec":
        return [encode_expr(a, env) for a in args]

    if op in {"VecAdd", "VecMinus", "VecMul"}:
        if len(args) != 2:
            raise SmtError(f"{op} expects 2 operands")
        a = encode_expr(args[0], env)
        b = encode_expr(args[1], env)
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise SmtError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            return [x + y for x, y in zip(a, b)]
        if op == "VecMinus":
            return [x - y for x, y in zip(a, b)]
        return [x * y for x, y in zip(a, b)]

    if op == "VecNeg":
        if len(args) != 1:
            raise SmtError("VecNeg expects 1 operand")
        v = encode_expr(args[0], env)
        if not isinstance(v, list):
            raise SmtError("VecNeg operand must be vector")
        return [-x for x in v]

    if op in {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}:
        if len(args) != 2:
            raise SmtError(f"{op} expects 2 operands (vector, shift)")
        v = encode_expr(args[0], env)
        k = args[1]
        if not isinstance(v, list):
            raise SmtError(f"{op} first operand must be vector")
        if not isinstance(k, Const):
            raise SmtError(f"{op} shift must be Const int")
        if len(v) == 0:
            return v
        k_norm = k.value % len(v)
        rot = v[k_norm:] + v[:k_norm]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            return [x + y for x, y in zip(v, rot)]
        if op == "VecMinusRot":
            return [x - y for x, y in zip(v, rot)]
        return [x * y for x, y in zip(v, rot)]

    raise SmtError(f"Unsupported operator '{op}'")


@dataclass(frozen=True)
class SmtResult:
    equivalent: bool
    message: str


def check_equivalence(
    expr_a: Expr,
    expr_b: Expr,
    timeout_ms: int = 5000,
) -> SmtResult:
    try:
        validate_chehab(expr_a)
        validate_chehab(expr_b)
    except ValidationError as exc:
        return SmtResult(False, f"Validation failed: {exc}")

    z3 = _require_z3()
    env: Dict[str, "z3.ExprRef"] = {}
    a_enc = encode_expr(expr_a, env)
    b_enc = encode_expr(expr_b, env)

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    neq_constraint, policy = _neq_constraint(z3, a_enc, b_enc)
    solver.add(neq_constraint)

    res = solver.check()
    if res == z3.unsat:
        if policy == "lane0_projection":
            return SmtResult(True, "SMT proved equivalence (lane0 projection)")
        return SmtResult(True, "SMT proved equivalence")
    if res == z3.sat:
        if policy == "lane0_projection":
            return SmtResult(False, "SMT found a counterexample under lane0 projection")
        return SmtResult(False, "SMT found a counterexample")
    return SmtResult(False, "SMT returned unknown")
