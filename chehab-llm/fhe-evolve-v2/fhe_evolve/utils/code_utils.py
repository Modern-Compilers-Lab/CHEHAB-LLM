"""
Utilities for veclang expression parsing and manipulation.

FHE-Evolve always operates on full veclang expressions.
"""

import hashlib
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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


def op_count_distance(metrics_a: Dict[str, Any], metrics_b: Dict[str, Any]) -> float:
    """Structural distance between two programs' operation-count signatures.

    Uses a relative-normalized Euclidean distance over the union of op-types
    present in either program. For each op-type, the per-dimension contribution
    is ``((c_a - c_b) / max(c_a, c_b, 1)) ** 2``, yielding per-op-type values
    in ``[0, 1]``. The returned distance is the square root of their sum.

    Properties:
    - Returns 0.0 iff both programs have identical operation_counts.
    - Symmetric: ``op_count_distance(a, b) == op_count_distance(b, a)``.
    - Programs with entirely disjoint op-types are maximally far apart
      (distance = sqrt(|union|)).
    - Robust to missing ``operation_counts`` keys — returns 0.0 if both are
      absent/empty, and treats absence as zero count.

    Args:
        metrics_a: Program metrics dict; may contain ``operation_counts``
            (a ``Dict[str, int]`` mapping op-name -> count).
        metrics_b: Same.

    Returns:
        A non-negative float; larger = more structurally different.
    """
    ops_a = metrics_a.get("operation_counts") if isinstance(metrics_a, dict) else None
    ops_b = metrics_b.get("operation_counts") if isinstance(metrics_b, dict) else None
    ops_a = ops_a or {}
    ops_b = ops_b or {}

    if not ops_a and not ops_b:
        return 0.0

    all_ops = set(ops_a) | set(ops_b)
    squared = 0.0
    for op in all_ops:
        c_a = ops_a.get(op, 0) or 0
        c_b = ops_b.get(op, 0) or 0
        denom = max(abs(c_a), abs(c_b), 1)
        squared += ((c_a - c_b) / denom) ** 2

    return math.sqrt(squared)


def max_min_structural_selection(
    candidates: Sequence[Tuple[Any, Dict[str, Any]]],
    n: int,
    anchors: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Any]:
    """Greedy max-min structural-distance selection.

    Picks up to ``n`` candidates from ``candidates`` that maximise the minimum
    ``op_count_distance`` to (``anchors`` ∪ already-selected candidates).

    The first pick has no selected peers yet; if anchors are empty it falls back
    to picking the candidate with the largest total operation count (the most
    "distinctive" program by volume) to provide a deterministic first choice.

    Args:
        candidates: Iterable of ``(candidate_key, metrics_dict)`` pairs. The
            ``candidate_key`` is returned verbatim (id, dict, Program, …).
        n: Maximum number of selections.
        anchors: Reference points — selected candidates will be distant from
            these. Typically: the parent's metrics, and/or already-selected
            top programs.

    Returns:
        A list of up to ``n`` candidate keys, in selection order (most to least
        diverse given the anchor set). May be shorter than ``n`` if the
        candidate pool is smaller.
    """
    if n <= 0 or not candidates:
        return []

    anchors_list: List[Dict[str, Any]] = list(anchors) if anchors else []

    remaining: List[Tuple[Any, Dict[str, Any]]] = [
        (key, metrics if isinstance(metrics, dict) else {})
        for key, metrics in candidates
    ]

    selected_keys: List[Any] = []
    selected_metrics: List[Dict[str, Any]] = []

    while remaining and len(selected_keys) < n:
        reference = anchors_list + selected_metrics

        best_index = -1
        best_score = -math.inf

        for idx, (_, cand_metrics) in enumerate(remaining):
            if reference:
                # max-min distance to the reference set
                score = min(op_count_distance(cand_metrics, ref) for ref in reference)
            else:
                # No references and no picks yet: tiebreak on op-count volume
                ops = cand_metrics.get("operation_counts") or {}
                score = float(sum(ops.values())) if ops else 0.0

            if score > best_score:
                best_score = score
                best_index = idx

        if best_index < 0:
            break

        key, metrics = remaining.pop(best_index)
        selected_keys.append(key)
        selected_metrics.append(metrics)

    return selected_keys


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
