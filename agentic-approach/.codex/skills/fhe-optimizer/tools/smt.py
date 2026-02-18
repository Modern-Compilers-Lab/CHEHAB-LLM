from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from .ast import Const, Expr, Op, Var
from .semantics import TypeInfo, ValidationError, validate_chehab


class SmtError(RuntimeError):
    pass


EquivalenceMode = Literal["strict", "lane0_projection"]
_ALLOWED_EQUIVALENCE_MODES = {"strict", "lane0_projection"}


def _require_z3():
    try:
        import z3  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise SmtError("z3-solver is required for SMT verification") from exc
    return z3


def _normalize_mode(equivalence_mode: str) -> EquivalenceMode:
    if equivalence_mode not in _ALLOWED_EQUIVALENCE_MODES:
        allowed = ", ".join(sorted(_ALLOWED_EQUIVALENCE_MODES))
        raise SmtError(f"Invalid equivalence_mode '{equivalence_mode}'. Expected one of: {allowed}")
    return equivalence_mode  # type: ignore[return-value]


def _format_type(t: TypeInfo) -> str:
    if t.kind == "scalar":
        return "scalar"
    return f"vector[{t.vec_len}]"


def _lane0(value):
    if isinstance(value, list):
        if len(value) == 0:
            raise SmtError("Cannot project lane 0 from an empty vector")
        return value[0]
    return value


def _neq_constraint_strict(z3, a_enc, b_enc):
    if isinstance(a_enc, list) and isinstance(b_enc, list):
        if len(a_enc) != len(b_enc):
            raise SmtError("Internal error: strict mode received vector width mismatch")
        if len(a_enc) == 0:
            return z3.BoolVal(False)
        diffs = [a_enc[i] != b_enc[i] for i in range(len(a_enc))]
        return z3.Or(diffs)

    if isinstance(a_enc, list) or isinstance(b_enc, list):
        raise SmtError("Internal error: strict mode received scalar/vector mismatch")

    return a_enc != b_enc


def _neq_constraint_lane0(z3, a_enc, b_enc):
    if isinstance(a_enc, list) and isinstance(b_enc, list):
        if len(a_enc) == len(b_enc):
            if len(a_enc) == 0:
                return z3.BoolVal(False)
            diffs = [a_enc[i] != b_enc[i] for i in range(len(a_enc))]
            return z3.Or(diffs)
        return _lane0(a_enc) != _lane0(b_enc)

    if isinstance(a_enc, list) or isinstance(b_enc, list):
        return _lane0(a_enc) != _lane0(b_enc)

    return a_enc != b_enc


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
        a = encode_expr(args[0], env)
        b = encode_expr(args[1], env)
        if isinstance(a, list) or isinstance(b, list):
            raise SmtError("scalar operator '+' received vector operand; use VecAdd instead")
        return a + b

    if op == "*":
        if len(args) != 2:
            raise SmtError("operator '*' needs exactly 2 operands")
        a = encode_expr(args[0], env)
        b = encode_expr(args[1], env)
        if isinstance(a, list) or isinstance(b, list):
            raise SmtError("scalar operator '*' received vector operand; use VecMul instead")
        return a * b

    if op == "-":
        if len(args) == 1:
            a = encode_expr(args[0], env)
            if isinstance(a, list):
                raise SmtError("scalar operator '-' (unary) received vector operand; use VecNeg instead")
            return -a
        if len(args) == 2:
            a = encode_expr(args[0], env)
            b = encode_expr(args[1], env)
            if isinstance(a, list) or isinstance(b, list):
                raise SmtError("scalar operator '-' received vector operand; use VecMinus instead")
            return a - b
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
        if op == "VecMulRot":
            return [x * y for x, y in zip(v, rot)]

    raise SmtError(f"Unsupported operator '{op}'")


def _extract_counterexample(solver, env: Dict[str, Any]) -> Dict[str, Any]:
    """Extract variable assignments from a sat solver model."""
    try:
        model = solver.model()
        cex: Dict[str, Any] = {}
        for name, sym in env.items():
            val = model.evaluate(sym, model_completion=True)
            try:
                cex[name] = val.as_long()
            except (AttributeError, Exception):
                cex[name] = str(val)
        return cex
    except Exception:
        return {}


@dataclass(frozen=True)
class SmtResult:
    equivalent: bool
    message: str
    counterexample: Optional[Dict[str, Any]] = field(default=None)
    status: str = "definitive"  # "definitive" | "inconclusive"


def check_equivalence(
    expr_a: Expr,
    expr_b: Expr,
    timeout_ms: int = 5000,
    equivalence_mode: EquivalenceMode = "strict",
) -> SmtResult:
    try:
        mode = _normalize_mode(equivalence_mode)
    except SmtError as exc:
        return SmtResult(False, str(exc))

    try:
        type_a = validate_chehab(expr_a)
        type_b = validate_chehab(expr_b)
    except ValidationError as exc:
        return SmtResult(False, f"Validation failed: {exc}")

    same_shape = (
        type_a.kind == type_b.kind and
        (type_a.kind != "vector" or type_a.vec_len == type_b.vec_len)
    )
    if mode == "strict" and not same_shape:
        return SmtResult(
            False,
            (
                "Shape mismatch under strict equivalence: "
                f"{_format_type(type_a)} vs {_format_type(type_b)}"
            ),
        )

    z3 = _require_z3()
    env: Dict[str, "z3.ExprRef"] = {}

    try:
        a_enc = encode_expr(expr_a, env)
        b_enc = encode_expr(expr_b, env)
    except SmtError as exc:
        return SmtResult(False, f"Encoding error: {exc}")

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)

    try:
        if mode == "strict":
            neq_constraint = _neq_constraint_strict(z3, a_enc, b_enc)
        else:
            neq_constraint = _neq_constraint_lane0(z3, a_enc, b_enc)
    except SmtError as exc:
        return SmtResult(False, f"Constraint construction error: {exc}")

    solver.add(neq_constraint)

    res = solver.check()
    if res == z3.unsat:
        if mode == "lane0_projection" and not same_shape:
            return SmtResult(True, "SMT proved equivalence (lane0 projection)")
        return SmtResult(True, "SMT proved equivalence")
    if res == z3.sat:
        cex = _extract_counterexample(solver, env)
        if mode == "lane0_projection" and not same_shape:
            return SmtResult(
                False,
                "SMT found a counterexample under lane0 projection",
                counterexample=cex,
            )
        return SmtResult(False, "SMT found a counterexample", counterexample=cex)
    return SmtResult(
        False,
        "SMT returned unknown (likely timeout); equivalence is inconclusive",
        status="inconclusive",
    )
