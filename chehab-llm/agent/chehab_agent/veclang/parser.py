"""Small, dependency-free S-expression parser for VecLang.

This is a **local pre-check** only. The authoritative linter is
``chehab.egraph_optimize`` (Rust parser). If this parser accepts an
expression but the Rust parser rejects it, trust the Rust parser.
"""

from __future__ import annotations

from dataclasses import dataclass

from chehab_agent.veclang.grammar import VECLANG_HEADS


class ParseError(ValueError):
    """Raised for VecLang syntax errors detected locally."""


@dataclass(frozen=True)
class VecLangNode:
    """Parsed VecLang AST node.

    - ``head`` is ``None`` for literals (Num, Symbol).
    - ``value`` is the raw token for literals (e.g. ``"42"`` or ``"in_0_0"``).
    - ``children`` is the operand list for operator nodes.
    """

    head: str | None
    value: str | None
    children: tuple["VecLangNode", ...]

    @property
    def is_literal(self) -> bool:
        return self.head is None


def _tokenize(source: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        c = source[i]
        if c.isspace():
            i += 1
            continue
        if c == "(" or c == ")":
            tokens.append(c)
            i += 1
            continue
        # Accumulate an atom until whitespace or paren.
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
    # VecLang symbols accept letters, digits, underscores. Conservative.
    if not tok:
        return False
    first = tok[0]
    if not (first.isalpha() or first == "_"):
        return False
    return all(ch.isalnum() or ch == "_" for ch in tok)


def _parse(tokens: list[str], pos: int) -> tuple[VecLangNode, int]:
    if pos >= len(tokens):
        raise ParseError("Unexpected end of input")
    tok = tokens[pos]
    if tok == ")":
        raise ParseError(f"Unexpected ')' at token {pos}")
    if tok != "(":
        # Atom.
        if _is_integer_literal(tok):
            return VecLangNode(head=None, value=tok, children=()), pos + 1
        if _is_symbol(tok):
            return VecLangNode(head=None, value=tok, children=()), pos + 1
        raise ParseError(f"Unrecognized atom: {tok!r}")
    # Compound form: ( head arg* )
    pos += 1
    if pos >= len(tokens):
        raise ParseError("Unterminated '(' at end of input")
    head = tokens[pos]
    if head == "(":
        raise ParseError("Operator head must be an identifier, not a list")
    if head == ")":
        raise ParseError("Empty '()' is not a valid VecLang form")
    if head not in VECLANG_HEADS:
        # Allow identifiers with hyphens/digits in rule output even though
        # the spec head set is closed — fail fast so the LLM can self-correct.
        raise ParseError(f"Unknown VecLang head: {head!r}")
    pos += 1
    children: list[VecLangNode] = []
    while pos < len(tokens) and tokens[pos] != ")":
        child, pos = _parse(tokens, pos)
        children.append(child)
    if pos >= len(tokens):
        raise ParseError(f"Missing ')' for '({head} ...' form")
    pos += 1  # consume ')'
    # Arity check.
    min_arity, max_arity = VECLANG_HEADS[head]
    arity = len(children)
    if arity < min_arity or (max_arity is not None and arity > max_arity):
        expected = f"{min_arity}" if max_arity == min_arity else f"{min_arity}..{max_arity if max_arity is not None else '∞'}"
        raise ParseError(f"Arity mismatch for {head!r}: got {arity}, expected {expected}")
    return VecLangNode(head=head, value=None, children=tuple(children)), pos


def parse_veclang(source: str) -> VecLangNode:
    """Parse a VecLang expression or raise ``ParseError``.

    On success, returns the root AST node. Extra trailing tokens are an error.
    """
    tokens = _tokenize(source)
    if not tokens:
        raise ParseError("Empty expression")
    node, pos = _parse(tokens, 0)
    if pos != len(tokens):
        extra = tokens[pos]
        raise ParseError(f"Unexpected token after top-level expression: {extra!r}")
    return node


def collect_symbols(node: VecLangNode) -> set[str]:
    """Return the set of non-literal identifiers used in the expression."""
    out: set[str] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n.is_literal:
            assert n.value is not None
            if not _is_integer_literal(n.value):
                out.add(n.value)
        else:
            stack.extend(n.children)
    return out
