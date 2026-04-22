from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import List, Tuple

from .ast import Const, Expr, Op, Var

logger = logging.getLogger(__name__)


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class Token:
    value: str
    pos: int


def tokenize(s: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("(", ")"):
            tokens.append(Token(ch, i))
            i += 1
            continue
        start = i
        while i < len(s) and (not s[i].isspace()) and s[i] not in ("(", ")"):
            i += 1
        tokens.append(Token(s[start:i], start))
    return tokens


def parse_sexpr(s: str) -> Expr:
    logger.debug("Parsing s-expression | chars=%d", len(s))
    tokens = tokenize(s)
    if not tokens:
        logger.warning("Parse failed: empty input")
        raise ParseError("Empty input")
    expr, idx = _parse_tokens(tokens, 0)
    if idx != len(tokens):
        trailing = tokens[idx:]
        pos = trailing[0].pos
        logger.warning(
            "Parse failed: trailing tokens | position=%d trailing=%s",
            pos,
            [t.value for t in trailing],
        )
        raise ParseError(f"Unexpected trailing tokens at position {pos}: {[t.value for t in trailing]}")
    logger.debug("S-expression parsed successfully")
    return expr


def _parse_tokens(tokens: List[Token], idx: int) -> Tuple[Expr, int]:
    if idx >= len(tokens):
        raise ParseError("Unexpected end of input")
    tok = tokens[idx]
    if tok.value == "(":
        if idx + 1 >= len(tokens):
            raise ParseError(f"Unexpected end of input after '(' at position {tok.pos}")
        op_tok = tokens[idx + 1]
        if op_tok.value in ("(", ")"):
            raise ParseError(f"Expected operator after '(' at position {op_tok.pos}")
        args: List[Expr] = []
        idx = idx + 2
        while idx < len(tokens) and tokens[idx].value != ")":
            arg, idx = _parse_tokens(tokens, idx)
            args.append(arg)
        if idx >= len(tokens) or tokens[idx].value != ")":
            raise ParseError(f"Unclosed '(' at position {tok.pos}")
        return Op(op_tok.value, tuple(args)), idx + 1
    if tok.value == ")":
        raise ParseError(f"Unexpected ')' at position {tok.pos}")
    return _parse_atom(tok.value), idx + 1


def _parse_atom(token: str) -> Expr:
    if _is_int_token(token):
        return Const(int(token))
    return Var(token)


def _is_int_token(token: str) -> bool:
    if token.startswith(("+", "-")):
        return token[1:].isdigit()
    return token.isdigit()
