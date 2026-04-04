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


def parse_full_expression(llm_response: str, language: str = "veclang") -> Optional[str]:
    """Extract a full expression from an LLM response.

    Tries (in order):
    1. Code block with the specified language tag.
    2. Any code block.
    3. The first balanced VecLang S-expression embedded in the response.
    4. The raw response text (stripped).

    Args:
        llm_response: Raw response from the LLM.
        language: Language tag to look for in fenced blocks.

    Returns:
        Extracted expression string, or None if response is empty.
    """
    if not llm_response or not llm_response.strip():
        return None

    # Try language-specific code block
    pattern = r"```" + re.escape(language) + r"\s*\n(.*?)```"
    matches = re.findall(pattern, llm_response, re.DOTALL)
    if matches:
        candidate = matches[0].strip()
        return _extract_balanced_veclang_form(candidate) or candidate

    # Try any code block
    matches = re.findall(r"```(?:\w*)\s*\n(.*?)```", llm_response, re.DOTALL)
    if matches:
        candidate = matches[0].strip()
        return _extract_balanced_veclang_form(candidate) or candidate

    candidate = _extract_balanced_veclang_form(llm_response)
    if candidate:
        return candidate

    # Fallback: raw text
    return llm_response.strip()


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
