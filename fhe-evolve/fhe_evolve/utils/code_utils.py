"""
Utilities for veclang expression parsing and manipulation.

FHE-Evolve always operates on full veclang expressions.
"""

import hashlib
import re
from typing import List, Optional

_VECLANG_FORM_START = re.compile(
    r"\(\s*(?:VecAddRot|VecMinusRot|VecMulRot|VecAdd|VecMinus|VecMul|VecNeg|Vec|<<|\+|\-|\*)"
)


def _extract_balanced_veclang_form(text: str) -> Optional[str]:
    """Return the first balanced VecLang S-expression embedded in *text*.

    This is a recovery path for LLM outputs that include prose before or after
    the actual expression.
    """
    for match in _VECLANG_FORM_START.finditer(text):
        start = match.start()
        depth = 0
        for idx in range(start, len(text)):
            char = text[idx]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1].strip()
    return None


def _fix_nary_ops(text: str) -> str:
    """Fix n-ary + and * into left-associative binary trees.

    LLMs frequently emit ``(+ a b c)`` which VecLang rejects.
    This rewrites it as ``(+ (+ a b) c)`` (left-associative).
    Only applies to ``+`` and ``*`` which are commutative/associative.

    Works on the raw text level using a lightweight recursive parser
    so it can handle arbitrarily nested expressions.
    """
    # Quick check: if no + or * ops at all, skip the expensive parse
    if "+" not in text and "*" not in text:
        return text

    pos = 0
    result: List[str] = []

    def _skip_whitespace():
        nonlocal pos
        while pos < len(text) and text[pos] in " \t\n\r":
            pos += 1

    def _parse_expr() -> str:
        nonlocal pos
        _skip_whitespace()
        if pos >= len(text):
            return ""
        if text[pos] == "(":
            pos += 1  # skip '('
            _skip_whitespace()
            # Read operator
            op_start = pos
            while pos < len(text) and text[pos] not in " \t\n\r()":
                pos += 1
            op = text[op_start:pos]
            # Read arguments
            args: List[str] = []
            while True:
                _skip_whitespace()
                if pos >= len(text) or text[pos] == ")":
                    break
                args.append(_parse_expr())
            if pos < len(text) and text[pos] == ")":
                pos += 1  # skip ')'
            # Fix n-ary + and * into binary
            if op in ("+", "*") and len(args) > 2:
                result_expr = args[0]
                for a in args[1:]:
                    result_expr = f"({op} {result_expr} {a})"
                return result_expr
            # Reconstruct
            if args:
                return f"({op} {' '.join(args)})"
            return f"({op})"
        else:
            # Atom: integer, symbol, etc.
            atom_start = pos
            while pos < len(text) and text[pos] not in " \t\n\r()":
                pos += 1
            return text[atom_start:pos]

    try:
        return _parse_expr()
    except (RecursionError, IndexError):
        return text  # fallback: return original


def parse_full_expression(llm_response: str, language: str = "veclang") -> Optional[str]:
    """Extract a full expression from an LLM response.

    Tries (in order):
    1. Code block with the specified language tag.
    2. Any code block.
    3. The first balanced VecLang S-expression embedded in the response.
    4. The raw response text (stripped).

    After extraction, auto-fixes n-ary ``+`` and ``*`` into binary trees.

    Args:
        llm_response: Raw response from the LLM.
        language: Language tag to look for in fenced blocks.

    Returns:
        Extracted expression string, or None if response is empty.
    """
    if not llm_response or not llm_response.strip():
        return None

    candidate = None

    # Try language-specific code block
    pattern = r"```" + re.escape(language) + r"\s*\n(.*?)```"
    matches = re.findall(pattern, llm_response, re.DOTALL)
    if matches:
        raw = matches[0].strip()
        candidate = _extract_balanced_veclang_form(raw) or raw

    # Try any code block
    if candidate is None:
        matches = re.findall(r"```(?:\w*)\s*\n(.*?)```", llm_response, re.DOTALL)
        if matches:
            raw = matches[0].strip()
            candidate = _extract_balanced_veclang_form(raw) or raw

    if candidate is None:
        candidate = _extract_balanced_veclang_form(llm_response)

    if candidate is None:
        candidate = llm_response.strip()

    # Auto-fix n-ary + and * into binary trees
    candidate = _fix_nary_ops(candidate)

    return candidate


def normalize_expression(expression: str) -> str:
    """Normalize a veclang expression for deduplication.

    - Strips leading/trailing whitespace.
    - Collapses consecutive whitespace to single space.
    - Removes spaces around delimiters: ``( ) , ; [ ]``
    - Lowercases (veclang is case-insensitive for dedup purposes).

    Returns:
        Normalized expression string.
    """
    text = expression.strip()
    text = re.sub(r"\s+", " ", text)
    # Remove spaces around common delimiters for canonical form
    text = re.sub(r"\s*([(),;\[\]])\s*", r"\1", text)
    return text.lower()


def expression_hash(expression: str) -> str:
    """Compute a deterministic hash of a normalized expression.

    Uses SHA-256 of the normalized form.
    """
    normalized = normalize_expression(expression)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def calculate_edit_distance(expr1: str, expr2: str) -> int:
    """Calculate Levenshtein edit distance between two expressions.

    Uses an optimized two-row DP approach for memory efficiency.
    """
    if expr1 == expr2:
        return 0

    m, n = len(expr1), len(expr2)
    if m > n:
        expr1, expr2, m, n = expr2, expr1, n, m

    prev = list(range(n + 1))
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            cost = 0 if expr1[i - 1] == expr2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev

    return prev[n]
