from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple


class Expr:
    """Base class for Chehab S-expression AST nodes."""


@dataclass(frozen=True)
class Const(Expr):
    value: int


@dataclass(frozen=True)
class Var(Expr):
    name: str


@dataclass(frozen=True)
class Op(Expr):
    op: str
    args: Tuple[Expr, ...]


def to_sexpr(expr: Expr) -> str:
    if isinstance(expr, Const):
        return str(expr.value)
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Op):
        if not expr.args:
            return f"({expr.op})"
        inner = " ".join(to_sexpr(a) for a in expr.args)
        return f"({expr.op} {inner})"
    raise TypeError(f"Unknown Expr node: {type(expr)}")


def walk(expr: Expr) -> Iterable[Expr]:
    yield expr
    if isinstance(expr, Op):
        for a in expr.args:
            yield from walk(a)
