"""Pure-Python S-expression parser for VecLang syntax pre-checks.

Mirrors the canonical grammar from ``egraphs/src/veclang.rs``. This parser
only validates shape and arity — it does not rewrite or evaluate the
expression. Intended for the ``chehab.veclang_parse_check`` MCP tool as a
cheap alternative to spinning up the Rust egraph binary just to syntax-check.

If this parser accepts an expression but the Rust parser rejects it, trust
the Rust parser and file a bug: the two grammars must stay in sync.
"""

from __future__ import annotations

from dataclasses import dataclass

# (head -> (min_arity, max_arity)); ``None`` max = unbounded (only ``Vec``).
VECLANG_HEADS: dict[str, tuple[int, int | None]] = {
    "+": (2, 2),
    "*": (2, 2),
    "-": (1, 2),  # binary Minus OR unary Neg
    "<<": (2, 2),
    "Vec": (1, None),
    "VecAdd": (2, 2),
    "VecMinus": (2, 2),
    "VecMul": (2, 2),
    "VecNeg": (1, 1),
    "VecAddRot": (2, 2),
    "VecMinusRot": (2, 2),
    "VecMulRot": (2, 2),
}


class VecLangParseError(ValueError):
    """Syntax error in a VecLang expression."""


def _tokenize(source: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        c = source[i]
        if c.isspace():
            i += 1
            continue
        if c in "()":
            tokens.append(c)
            i += 1
            continue
        start = i
        while i < n and not source[i].isspace() and source[i] not in "()":
            i += 1
        tokens.append(source[start:i])
    return tokens


def _is_integer_literal(tok: str) -> bool:
    if not tok:
        return False
    if tok[0] in "+-":
        return tok[1:].isdigit() and len(tok) > 1
    return tok.isdigit()


def _is_symbol(tok: str) -> bool:
    if not tok:
        return False
    first = tok[0]
    if not (first.isalpha() or first == "_"):
        return False
    return all(ch.isalnum() or ch == "_" for ch in tok)


@dataclass(frozen=True)
class _ParseOutcome:
    head: str | None  # head of the top-level node, ``None`` for a bare literal
    top_arity: int  # number of children at the top level (0 for literals)


def _parse(tokens: list[str], pos: int) -> tuple[str | None, int, int]:
    """Return (head_or_None, child_count, new_pos). Raises on malformed input."""
    if pos >= len(tokens):
        raise VecLangParseError("Unexpected end of input")
    tok = tokens[pos]
    if tok == ")":
        raise VecLangParseError(f"Unexpected ')' at token {pos}")
    if tok != "(":
        if _is_integer_literal(tok) or _is_symbol(tok):
            return None, 0, pos + 1
        raise VecLangParseError(f"Unrecognized atom: {tok!r}")
    pos += 1
    if pos >= len(tokens):
        raise VecLangParseError("Unterminated '(' at end of input")
    head = tokens[pos]
    if head == "(":
        raise VecLangParseError("Operator head must be an identifier, not a list")
    if head == ")":
        raise VecLangParseError("Empty '()' is not a valid VecLang form")
    if head not in VECLANG_HEADS:
        raise VecLangParseError(f"Unknown VecLang head: {head!r}")
    pos += 1
    child_count = 0
    while pos < len(tokens) and tokens[pos] != ")":
        _, _, pos = _parse(tokens, pos)
        child_count += 1
    if pos >= len(tokens):
        raise VecLangParseError(f"Missing ')' for '({head} ...' form")
    pos += 1  # consume ')'
    min_arity, max_arity = VECLANG_HEADS[head]
    if child_count < min_arity or (max_arity is not None and child_count > max_arity):
        expected = (
            str(min_arity)
            if max_arity == min_arity
            else f"{min_arity}..{max_arity if max_arity is not None else 'inf'}"
        )
        raise VecLangParseError(
            f"Arity mismatch for {head!r}: got {child_count}, expected {expected}"
        )
    return head, child_count, pos


def parse_check(source: str) -> _ParseOutcome:
    """Parse a VecLang expression and raise ``VecLangParseError`` on failure.

    On success, returns the top-level head and arity for the caller to include
    in a structured response.
    """
    tokens = _tokenize(source)
    if not tokens:
        raise VecLangParseError("Empty expression")
    head, top_arity, pos = _parse(tokens, 0)
    if pos != len(tokens):
        extra = tokens[pos]
        raise VecLangParseError(f"Unexpected token after top-level expression: {extra!r}")
    return _ParseOutcome(head=head, top_arity=top_arity)


__all__ = [
    "VECLANG_HEADS",
    "VecLangParseError",
    "parse_check",
]
