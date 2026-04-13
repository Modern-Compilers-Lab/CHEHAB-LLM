from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .ast import Const, Expr, Op, Var


class SymbolicError(RuntimeError):
    pass


class SymbolicComplexityError(SymbolicError):
    pass


Monomial = Tuple[Tuple[str, int], ...]
Poly = Dict[Monomial, int]


@dataclass(frozen=True)
class SymbolicLimits:
    max_terms_per_poly: int = 50000
    max_total_terms: int = 400000


def poly_const(value: int) -> Poly:
    if value == 0:
        return {}
    return {tuple(): value}


def poly_var(name: str) -> Poly:
    return {((name, 1),): 1}


def poly_is_equal(a: Poly, b: Poly) -> bool:
    return a == b


def poly_to_string(poly: Poly, max_terms: int = 6) -> str:
    if len(poly) == 0:
        return "0"
    parts: List[str] = []
    for i, (mono, coeff) in enumerate(sorted(poly.items(), key=lambda x: x[0])):
        if i >= max_terms:
            parts.append("...")
            break
        if len(mono) == 0:
            parts.append(str(coeff))
            continue
        factors = []
        for var, exp in mono:
            if exp == 1:
                factors.append(var)
            else:
                factors.append(f"{var}^{exp}")
        monostr = "*".join(factors)
        if coeff == 1:
            parts.append(monostr)
        elif coeff == -1:
            parts.append(f"-{monostr}")
        else:
            parts.append(f"{coeff}*{monostr}")
    return " + ".join(parts)


def poly_add(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    out: Poly = dict(a)
    for mon, coeff in b.items():
        new_coeff = out.get(mon, 0) + coeff
        if new_coeff == 0:
            out.pop(mon, None)
        else:
            out[mon] = new_coeff
        _check_poly_size(out, limits)
    return out


def poly_neg(a: Poly) -> Poly:
    return {mon: -coeff for mon, coeff in a.items()}


def poly_sub(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    return poly_add(a, poly_neg(b), limits)


def poly_scale(k: int, a: Poly) -> Poly:
    if k == 0 or len(a) == 0:
        return {}
    if k == 1:
        return dict(a)
    return {mon: k * coeff for mon, coeff in a.items() if k * coeff != 0}


def poly_mul(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    if len(a) == 0 or len(b) == 0:
        return {}
    out: Poly = {}
    for mon_a, coeff_a in a.items():
        for mon_b, coeff_b in b.items():
            mon = _mul_monomials(mon_a, mon_b)
            new_coeff = out.get(mon, 0) + coeff_a * coeff_b
            if new_coeff == 0:
                out.pop(mon, None)
            else:
                out[mon] = new_coeff
            _check_poly_size(out, limits)
    return out


def encode_polynomial_expr(expr: Expr, limits: SymbolicLimits = SymbolicLimits()) -> List[Poly]:
    vec = _encode(expr, limits)
    _check_vector_size(vec, limits)
    return vec


def _encode(expr: Expr, limits: SymbolicLimits) -> List[Poly]:
    if isinstance(expr, Const):
        return [poly_const(expr.value)]
    if isinstance(expr, Var):
        return [poly_var(expr.name)]
    if not isinstance(expr, Op):
        raise SymbolicError(f"Unknown Expr node {expr}")

    op = expr.op
    args = expr.args

    if op == "+":
        if len(args) != 2:
            raise SymbolicError("operator '+' needs exactly 2 operands")
        a = _as_scalar(_encode(args[0], limits), "+")
        b = _as_scalar(_encode(args[1], limits), "+")
        return [poly_add(a, b, limits)]

    if op == "*":
        if len(args) != 2:
            raise SymbolicError("operator '*' needs exactly 2 operands")
        a = _as_scalar(_encode(args[0], limits), "*")
        b = _as_scalar(_encode(args[1], limits), "*")
        return [poly_mul(a, b, limits)]

    if op == "-":
        if len(args) == 1:
            a = _as_scalar(_encode(args[0], limits), "-")
            return [poly_neg(a)]
        if len(args) == 2:
            a = _as_scalar(_encode(args[0], limits), "-")
            b = _as_scalar(_encode(args[1], limits), "-")
            return [poly_sub(a, b, limits)]
        raise SymbolicError("operator '-' needs 1 or 2 operands")

    if op == "Vec":
        out: List[Poly] = []
        for child in args:
            lane = _as_scalar(_encode(child, limits), "Vec")
            out.append(lane)
        _check_vector_size(out, limits)
        return out

    if op in {"VecAdd", "VecMinus", "VecMul"}:
        if len(args) != 2:
            raise SymbolicError(f"{op} expects 2 operands")
        a = _encode(args[0], limits)
        b = _encode(args[1], limits)
        if len(a) != len(b):
            raise SymbolicError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            out = [poly_add(x, y, limits) for x, y in zip(a, b)]
        elif op == "VecMinus":
            out = [poly_sub(x, y, limits) for x, y in zip(a, b)]
        else:
            out = [poly_mul(x, y, limits) for x, y in zip(a, b)]
        _check_vector_size(out, limits)
        return out

    if op == "VecNeg":
        if len(args) != 1:
            raise SymbolicError("VecNeg expects 1 operand")
        v = _encode(args[0], limits)
        out = [poly_neg(x) for x in v]
        _check_vector_size(out, limits)
        return out

    if op in {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}:
        if len(args) != 2:
            raise SymbolicError(f"{op} expects 2 operands (vector, shift)")
        v = _encode(args[0], limits)
        shift = args[1]
        if not isinstance(shift, Const):
            raise SymbolicError(f"{op} shift must be Const int")
        if len(v) == 0:
            raise SymbolicError(f"{op} vector operand cannot be empty")

        k = shift.value % len(v)
        rot = v[k:] + v[:k]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            out = [poly_add(x, y, limits) for x, y in zip(v, rot)]
        elif op == "VecMinusRot":
            out = [poly_sub(x, y, limits) for x, y in zip(v, rot)]
        else:
            out = [poly_mul(x, y, limits) for x, y in zip(v, rot)]
        _check_vector_size(out, limits)
        return out

    raise SymbolicError(f"Unsupported operator '{op}'")


def _as_scalar(vec: Sequence[Poly], ctx: str) -> Poly:
    if len(vec) != 1:
        raise SymbolicError(f"{ctx} expects scalar expression but got vector width {len(vec)}")
    return vec[0]


def _mul_monomials(a: Monomial, b: Monomial) -> Monomial:
    exps: Dict[str, int] = {}
    for var, exp in a:
        exps[var] = exps.get(var, 0) + exp
    for var, exp in b:
        exps[var] = exps.get(var, 0) + exp
    return tuple(sorted((var, exp) for var, exp in exps.items() if exp != 0))


def _check_poly_size(poly: Poly, limits: SymbolicLimits) -> None:
    if len(poly) > limits.max_terms_per_poly:
        raise SymbolicComplexityError(
            f"Polynomial term limit exceeded: {len(poly)} > {limits.max_terms_per_poly}"
        )


def _check_vector_size(vec: Sequence[Poly], limits: SymbolicLimits) -> None:
    total_terms = 0
    for poly in vec:
        _check_poly_size(poly, limits)
        total_terms += len(poly)
        if total_terms > limits.max_total_terms:
            raise SymbolicComplexityError(
                f"Total polynomial term limit exceeded: {total_terms} > {limits.max_total_terms}"
            )

