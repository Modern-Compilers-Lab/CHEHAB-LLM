"""Hand-rolled S-expression tokenizer and recursive-descent parser.

Turns a flat string of VecLang source (whatever the LLM emitted, or
whatever was loaded from a ``.vec`` file) into the immutable AST
defined in :mod:`.ast`. There is no separate lexer/parser generator —
the language is small enough that ~90 lines of Python suffice.

Pipeline position:
    Raw text -> :func:`parse_sexpr` -> :class:`Expr` AST -> downstream
    contracts/semantics/normal_form/metrics.

Grammar (informal, identical to the one documented in :mod:`.ast`):
    sexpr  ::= ATOM | "(" OPNAME sexpr* ")"
    ATOM   ::= integer-literal | identifier
    OPNAME ::= one of the operator strings listed in :mod:`.semantics`
              (the parser does *not* validate operator names — that is
              the job of :func:`semantics.validate_chehab`).

Whitespace is insignificant beyond separating tokens. Comments are
*not* supported. Negative-integer atoms like ``-3`` are recognised, as
are explicit positives like ``+7`` (see :func:`_is_int_token`); a bare
``-`` token is parsed as an identifier (Var) — which is then handled
downstream as the unary/binary minus operator inside an ``Op``.

Error reporting attaches absolute character positions so that LLM
post-processing can highlight the offending column.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import List, Tuple

from .ast import Const, Expr, Op, Var

# Module-level logger; emits at DEBUG on success, WARNING on parse
# failures so that batch evaluators can audit malformed LLM outputs.
logger = logging.getLogger(__name__)


class ParseError(ValueError):
    """Raised on any malformed VecLang source.

    Subclasses :class:`ValueError` so callers that ``except ValueError``
    will still catch parse problems. Messages always include the
    1-indexed-friendly absolute character position when known.

    Called by:
        Caught in ``evaluate_veclang.py``,
        ``fhe_evolve/veclang_tools/verify.py``, and
        ``fhe_evolve/llm/mutation_tools.py`` to convert syntactic
        rejection into a "failed candidate" outcome rather than a
        crash.
    """

    pass


@dataclass(frozen=True)
class Token:
    """A single lexeme produced by :func:`tokenize`.

    Tokens are intentionally stupid: just a verbatim string and its
    position in the source. The parser is the one that decides whether
    a token is an opener, closer, atom, or operator name.

    Attributes:
        value: The raw lexeme text. Either ``"("``, ``")"``, or any
            non-whitespace, non-paren run of characters.
        pos: 0-based absolute character offset where this token starts
            in the original input string. Surfaced verbatim in error
            messages.
    """

    value: str
    pos: int


def tokenize(s: str) -> List[Token]:
    """Split a VecLang source string into a flat list of tokens.

    Single-pass scanner with three rules:
      * Skip ASCII whitespace (``str.isspace``).
      * Emit ``(`` and ``)`` as their own tokens.
      * Otherwise accumulate characters until the next whitespace or
        paren — the resulting run becomes one atom token.

    Args:
        s: The raw VecLang source text. May be empty (legal but the
            higher-level parser will then raise ``ParseError`` for
            empty input).

    Returns:
        A list of :class:`Token` instances in source order. The list
        is empty iff the input contained only whitespace.

    Called by:
        :func:`parse_sexpr` (sole production caller).
    Calls:
        Only Python builtins (``str.isspace``, list ``append``).
    """
    tokens: List[Token] = []
    i = 0
    # Single-pass over characters.  We never push back, never look
    # ahead more than one character; the language is regular enough.
    while i < len(s):
        ch = s[i]
        # Rule 1: drop whitespace runs entirely.
        if ch.isspace():
            i += 1
            continue
        # Rule 2: parens are single-character tokens, even when not
        # surrounded by whitespace (so "(+ a b)" tokenises correctly).
        if ch in ("(", ")"):
            tokens.append(Token(ch, i))
            i += 1
            continue
        # Rule 3: an atom — accumulate up to the next whitespace or
        # paren.  Atom boundaries are *not* defined by content; they
        # are purely positional.
        start = i
        while i < len(s) and (not s[i].isspace()) and s[i] not in ("(", ")"):
            i += 1
        tokens.append(Token(s[start:i], start))
    return tokens


def parse_sexpr(s: str) -> Expr:
    """Parse a VecLang S-expression source string into an AST.

    The top-level entry point of this module. Tokenises, runs the
    recursive-descent parser, and verifies that *all* tokens were
    consumed (no junk after the closing paren of the root expression).

    Args:
        s: VecLang source. Whitespace-tolerant; must contain exactly
            one top-level expression.

    Returns:
        The root :class:`Expr` node. May be a leaf (``Const`` / ``Var``)
        if the input was a bare atom, or an :class:`Op` for any
        parenthesised form.

    Raises:
        ParseError: If the input is empty, has unbalanced parens,
            starts with a non-operator after ``(``, contains stray
            ``)``, or contains trailing tokens after the root form.

    Called by:
        ``evaluate_veclang.parse_sexpr`` (top-level evaluator entry),
        ``fhe_evolve/llm/mutation_tools.py`` (re-parses the LLM
        candidate), ``fhe_evolve/veclang_tools/veclang_runner.py``
        (validates strings before subprocessing CHEHAB),
        ``fhe_evolve/veclang_tools/verify.py``, and many tests.
    Calls:
        :func:`tokenize`, :func:`_parse_tokens`.
    """
    logger.debug("Parsing s-expression | chars=%d", len(s))
    tokens = tokenize(s)
    # Empty input is a hard error: the rest of the pipeline assumes a
    # non-None root.
    if not tokens:
        logger.warning("Parse failed: empty input")
        raise ParseError("Empty input")
    # _parse_tokens consumes one complete sub-tree starting at index 0.
    expr, idx = _parse_tokens(tokens, 0)
    # Strict mode: the entire token stream must be exactly one s-expr.
    # Junk like "(+ a b) extra" is rejected so LLMs cannot hide a
    # second program after the first.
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
    """Recursive-descent core: parse one sub-expression starting at ``idx``.

    Implements the grammar production ``sexpr ::= ATOM | "(" OPNAME
    sexpr* ")"``. Index-passing style (no shared mutable cursor) keeps
    the parser thread-safe and easy to reason about.

    Args:
        tokens: The full token stream (read-only).
        idx: Index into ``tokens`` at which this sub-expression starts.

    Returns:
        A tuple ``(node, next_idx)`` — the parsed AST node and the
        index of the first token *after* it. The caller advances its
        own cursor to ``next_idx``.

    Raises:
        ParseError: On premature EOF, missing operator name after
            ``(``, unclosed ``(``, or stray ``)``.

    Called by:
        :func:`parse_sexpr` (initially) and itself recursively for
        each argument of an :class:`Op`.
    Calls:
        :func:`_parse_atom`, itself.
    """
    # Bounds check: reaching here with no tokens left means the caller
    # expected an arg that was never written.
    if idx >= len(tokens):
        raise ParseError("Unexpected end of input")
    tok = tokens[idx]
    # --- compound form: "(" OPNAME args* ")" -----------------------
    if tok.value == "(":
        # The token immediately after "(" must be the operator name.
        # We refuse "()" and "((" because VecLang has no zero-name op.
        if idx + 1 >= len(tokens):
            raise ParseError(f"Unexpected end of input after '(' at position {tok.pos}")
        op_tok = tokens[idx + 1]
        if op_tok.value in ("(", ")"):
            raise ParseError(f"Expected operator after '(' at position {op_tok.pos}")
        # Collect zero-or-more arguments until we see the matching ")".
        # Each recursive call returns its own next_idx, which we adopt
        # before reading the next sibling — this is the standard
        # recursive-descent loop.
        args: List[Expr] = []
        idx = idx + 2
        while idx < len(tokens) and tokens[idx].value != ")":
            arg, idx = _parse_tokens(tokens, idx)
            args.append(arg)
        # Either we ran out of tokens (truly unclosed) or we landed on
        # a non-")" token (which we cannot, given the loop condition,
        # but the redundant guard preserves the explicit error).
        if idx >= len(tokens) or tokens[idx].value != ")":
            raise ParseError(f"Unclosed '(' at position {tok.pos}")
        # Build the Op with a tuple — required for dataclass(frozen) to
        # remain hashable.  Skip past the closing ")".
        return Op(op_tok.value, tuple(args)), idx + 1
    # --- stray ")" ---------------------------------------------------
    if tok.value == ")":
        raise ParseError(f"Unexpected ')' at position {tok.pos}")
    # --- atom (Const or Var) ----------------------------------------
    return _parse_atom(tok.value), idx + 1


def _parse_atom(token: str) -> Expr:
    """Classify a single atom token as either :class:`Const` or :class:`Var`.

    The classification rule is purely lexical: if it looks like an
    integer literal (with optional leading ``+`` / ``-`` sign), it
    becomes a ``Const``; otherwise it becomes a ``Var`` regardless of
    how unusual the identifier is. There is no symbol table at this
    layer.

    Args:
        token: The atom's raw text — guaranteed by the tokenizer to be
            non-empty and free of whitespace and parens.

    Returns:
        A new :class:`Const` for integer-shaped tokens, otherwise a
        :class:`Var`.

    Called by:
        :func:`_parse_tokens` (sole caller).
    Calls:
        :func:`_is_int_token`, ``int(...)``.
    """
    # Numeric literal -> Const.  The int() conversion is safe because
    # _is_int_token has already verified the digit shape.
    if _is_int_token(token):
        return Const(int(token))
    # Anything else -> Var.  This includes operator-like tokens that
    # somehow appear outside parens; type/arity checking is deferred.
    return Var(token)


def _is_int_token(token: str) -> bool:
    """Return True iff ``token`` is a syntactically valid signed integer.

    Used only by :func:`_parse_atom` to decide between :class:`Const`
    and :class:`Var`. Accepts an optional ``+`` or ``-`` prefix
    followed by one or more decimal digits (no underscores, no
    floats, no hex). Does *not* validate range — Python ``int`` is
    arbitrary-precision.

    Args:
        token: The atom's raw text. Must be non-empty (callers
            guarantee this).

    Returns:
        ``True`` if the token represents a signed integer literal,
        ``False`` otherwise.

    Called by:
        :func:`_parse_atom`.
    Calls:
        ``str.startswith``, ``str.isdigit``.
    """
    # Optional sign prefix: strip and re-check the rest.  Note that
    # "+" or "-" alone (after the sign) yields token[1:] == "" whose
    # isdigit() is False — so a bare "-" stays a Var, which is exactly
    # what semantics needs for the binary "-" operator.
    if token.startswith(("+", "-")):
        return token[1:].isdigit()
    return token.isdigit()
