from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Set
import random

from .ast import Const, Expr, Op, Var, walk
from .tracing import trace_tool


SCALAR_OPS = {"+", "-", "*"}
VECTOR_OPS = {
    "Vec",
    "VecAdd",
    "VecMinus",
    "VecMul",
    "VecNeg",
    "<<",
    "VecAddRot",
    "VecMinusRot",
    "VecMulRot",
}

VECTOR_BINARY_OPS = {"VecAdd", "VecMinus", "VecMul"}
VECTOR_UNARY_OPS = {"VecNeg"}
VECTOR_ROT_OPS = {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}

ALLOWED_OPS = SCALAR_OPS | VECTOR_OPS


class ValidationError(ValueError):
    pass


@dataclass(frozen=True)
class TypeInfo:
    kind: str  # "scalar" or "vector"
    vec_len: Optional[int] = None


@dataclass
class TypeContext:
    expected_vec_len: Optional[int] = None

    def register_vec_len(self, length: int) -> None:
        if self.expected_vec_len is None:
            self.expected_vec_len = length
            return
        if self.expected_vec_len != length:
            raise ValidationError(
                f"Vector length mismatch: expected {self.expected_vec_len}, got {length}"
            )


@trace_tool
def validate_chehab(expr: Expr) -> TypeInfo:
    ctx = TypeContext()
    t = _infer_type(expr, ctx)
    return t


def _infer_type(expr: Expr, ctx: TypeContext) -> TypeInfo:
    if isinstance(expr, (Const, Var)):
        return TypeInfo("scalar")
    if not isinstance(expr, Op):
        raise ValidationError(f"Unknown node type: {type(expr)}")

    op = expr.op
    args = expr.args

    if op not in ALLOWED_OPS:
        raise ValidationError(f"Unknown operator '{op}'")

    if op == "Vec":
        if len(args) < 1:
            raise ValidationError("Vec requires at least 1 element")
        for child in args:
            t = _infer_type(child, ctx)
            if t.kind != "scalar":
                raise ValidationError("Vec elements must be scalar expressions")
        ctx.register_vec_len(len(args))
        return TypeInfo("vector", len(args))

    if op in VECTOR_UNARY_OPS:
        if len(args) != 1:
            raise ValidationError(f"{op} expects 1 operand")
        t = _infer_type(args[0], ctx)
        if t.kind != "vector":
            raise ValidationError(f"{op} operand must be vector")
        ctx.register_vec_len(t.vec_len or 0)
        return TypeInfo("vector", t.vec_len)

    if op in VECTOR_BINARY_OPS:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands")
        t1 = _infer_type(args[0], ctx)
        t2 = _infer_type(args[1], ctx)
        if t1.kind != "vector" or t2.kind != "vector":
            raise ValidationError(f"{op} operands must be vectors")
        if t1.vec_len != t2.vec_len:
            raise ValidationError(f"{op} operands must have same vector length")
        ctx.register_vec_len(t1.vec_len or 0)
        return TypeInfo("vector", t1.vec_len)

    if op in VECTOR_ROT_OPS:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands (vector, shift)")
        tvec = _infer_type(args[0], ctx)
        tshift = _infer_type(args[1], ctx)
        if tvec.kind != "vector":
            raise ValidationError(f"{op} first operand must be vector")
        if tshift.kind != "scalar":
            raise ValidationError(f"{op} second operand must be scalar")
        if not isinstance(args[1], Const):
            raise ValidationError(f"{op} shift must be an integer Const")
        ctx.register_vec_len(tvec.vec_len or 0)
        return TypeInfo("vector", tvec.vec_len)

    if op in {"+", "*"}:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands")
        for child in args:
            t = _infer_type(child, ctx)
            if t.kind != "scalar":
                raise ValidationError(f"{op} operands must be scalars")
        return TypeInfo("scalar")

    if op == "-":
        if len(args) not in (1, 2):
            raise ValidationError("'-' expects 1 or 2 operands")
        for child in args:
            t = _infer_type(child, ctx)
            if t.kind != "scalar":
                raise ValidationError("'-' operands must be scalars")
        return TypeInfo("scalar")

    raise ValidationError(f"Unhandled operator '{op}'")


def collect_variables(expr: Expr) -> Set[str]:
    vars_found: Set[str] = set()
    for node in walk(expr):
        if isinstance(node, Var):
            vars_found.add(node.name)
    return vars_found


def generate_random_assignments(
    expr: Expr, min_val: int = -100, max_val: int = 100, seed: Optional[int] = None
) -> Dict[str, int]:
    rng = random.Random(seed)
    return {v: rng.randint(min_val, max_val) for v in sorted(collect_variables(expr))}


def evaluate_expr(expr: Expr, env: Dict[str, Any]) -> Any:
    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Var):
        if expr.name not in env:
            raise ValueError(f"Variable '{expr.name}' not in environment")
        return env[expr.name]
    if not isinstance(expr, Op):
        raise TypeError(f"Unknown Expr node {expr}")

    op = expr.op
    args = expr.args

    if op == "+":
        if len(args) != 2:
            raise ValueError("operator '+' needs exactly 2 operands")
        return evaluate_expr(args[0], env) + evaluate_expr(args[1], env)

    if op == "*":
        if len(args) != 2:
            raise ValueError("operator '*' needs exactly 2 operands")
        return evaluate_expr(args[0], env) * evaluate_expr(args[1], env)

    if op == "-":
        if len(args) == 1:
            return -evaluate_expr(args[0], env)
        if len(args) == 2:
            return evaluate_expr(args[0], env) - evaluate_expr(args[1], env)
        raise ValueError("operator '-' needs 1 or 2 operands")

    if op == "Vec":
        return [evaluate_expr(a, env) for a in args]

    if op in VECTOR_UNARY_OPS:
        if len(args) != 1:
            raise ValueError(f"{op} expects 1 operand")
        v = evaluate_expr(args[0], env)
        if not isinstance(v, list):
            raise ValueError(f"{op} expects vector operand")
        if op == "VecNeg":
            return [-x for x in v]
        raise ValueError(f"Unhandled vector unary operator '{op}'")

    if op in VECTOR_BINARY_OPS:
        if len(args) != 2:
            raise ValueError(f"{op} expects 2 operands")
        a = evaluate_expr(args[0], env)
        b = evaluate_expr(args[1], env)
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise ValueError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            return [x + y for x, y in zip(a, b)]
        if op == "VecMinus":
            return [x - y for x, y in zip(a, b)]
        return [x * y for x, y in zip(a, b)]

    if op in VECTOR_ROT_OPS:
        if len(args) != 2:
            raise ValueError(f"{op} expects 2 operands (vector, shift)")
        v = evaluate_expr(args[0], env)
        if not isinstance(args[1], Const):
            raise ValueError(f"{op} shift must be an integer literal")
        k = args[1].value
        if not isinstance(v, list):
            raise ValueError(f"{op} first operand must be vector")
        if not isinstance(k, int):
            raise ValueError(f"{op} shift must be int")
        if len(v) == 0:
            return v
        k_norm = k % len(v)
        rot = v[k_norm:] + v[:k_norm]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            return [x + y for x, y in zip(v, rot)]
        if op == "VecMinusRot":
            return [x - y for x, y in zip(v, rot)]
        if op == "VecMulRot":
            return [x * y for x, y in zip(v, rot)]

    raise ValueError(f"Unsupported operator '{op}'")
