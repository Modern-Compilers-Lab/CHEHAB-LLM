"""
Utilities for veclang expression parsing and manipulation.

FHE-Evolve always operates on full veclang expressions.

Module purpose
==============
This module is the bridge between the unstructured *strings* the LLM emits
and the structured S-expressions the rest of FHE-Evolve consumes. It
provides:

* **Robust extraction** from messy LLM output (fenced code blocks, prose
  with embedded expressions, n-ary operator forms, etc.).
* **Canonicalisation** for de-duplication — two textually different but
  semantically identical expressions hash to the same key.
* **Structural-distance metrics** used by parent / inspiration sampling to
  pick *diverse* programs as references for the next mutation.
* **Edit distance** for diff-style telemetry.

Algorithmic role
----------------
The evolutionary loop deduplicates candidates (so we do not waste evaluator
budget on repeats) using :func:`expression_hash`, and the prompt sampler
picks structurally distinct inspirations using
:func:`max_min_structural_selection` over op-count signatures via
:func:`op_count_distance`. These are cheap, metrics-only proxies — no AST
walk, no compilation — chosen for sub-millisecond latency in the inner loop.

Public API
----------
* :func:`parse_full_expression`         — LLM-output → expression string.
* :func:`normalize_expression`          — canonical form.
* :func:`expression_hash`               — SHA-256 of canonical form.
* :func:`op_count_distance`             — Euclidean distance over op counts.
* :func:`max_min_structural_selection`  — greedy diverse subset selection.
* :func:`calculate_edit_distance`       — Levenshtein over characters.

Used by
-------
* ``fhe_evolve.database``              — dedup hashes, parent sampling.
* ``fhe_evolve.process_parallel``      — parses LLM responses; structural picks.
* ``fhe_evolve.prompt.sampler``        — picks diverse inspirations.
* ``tests/test_fhe_evolve.py``         — extraction unit tests.
* ``tests/test_structural_inspirations.py`` — distance unit tests.
* ``tests/_audit_e2e.py``              — end-to-end audit fixture.
"""

import hashlib
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Pre-compiled regex matching the *opening* of a balanced VecLang
# S-expression. We keep this list narrow on purpose — broad matches like
# "any '('" would gobble unrelated parentheses inside prose.
#
# Operator alphabet (kept in sync with the VecLang grammar):
#   - Vec*Rot family: rotated vector adds/subs/muls.
#   - Vec*: plain vector adds/subs/muls/negation/literal.
#   - "<<": rotation operator.
#   - +, -, *: scalar arithmetic (also used inside VecLang).
_VECLANG_FORM_START = re.compile(
    r"\(\s*(?:VecAddRot|VecMinusRot|VecMulRot|VecAdd|VecMinus|VecMul|VecNeg|Vec|<<|\+|\-|\*)"
)


def _extract_balanced_veclang_form(text: str) -> Optional[str]:
    """Return the first balanced VecLang S-expression embedded in *text*.

    This is a recovery path for LLM outputs that include prose before or after
    the actual expression.

    Algorithm:
        1. Scan ``text`` for every position where a known VecLang head form
           appears (matched by :data:`_VECLANG_FORM_START`).
        2. From each such position, walk forward counting paren depth: ``(``
           increments, ``)`` decrements. The first time depth returns to 0
           we have a balanced span — return it.
        3. If no candidate balances, return ``None``.

    This deliberately does NOT understand string literals, comments, or
    escapes — VecLang has none, so a pure paren count is sufficient.

    Args:
        text: Arbitrary text potentially containing one or more VecLang
              expressions surrounded by prose / markdown / etc.

    Returns:
        The first balanced VecLang form (whitespace-stripped), or ``None``
        if no balanced form starts at any of the candidate positions.

    Called by:
        * :func:`parse_full_expression` — recovery path when fenced-block
          extraction does not give a clean expression.

    Calls:
        * :data:`_VECLANG_FORM_START.finditer` — yields candidate start positions.
    """
    for match in _VECLANG_FORM_START.finditer(text):
        start = match.start()
        depth = 0
        # Walk forward counting parens. Once depth returns to 0 we have a
        # complete S-expression starting at `start`.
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
    """Fix n-ary ``+`` and ``*`` into left-associative binary trees.

    LLMs frequently emit ``(+ a b c)`` which VecLang rejects.
    This rewrites it as ``(+ (+ a b) c)`` (left-associative).
    Only applies to ``+`` and ``*`` which are commutative/associative.

    Works on the raw text level using a lightweight recursive parser
    so it can handle arbitrarily nested expressions.

    Why left-associative? VecLang's evaluator treats ``+`` and ``*`` as
    binary; the LLM-friendly n-ary syntax is mathematically equivalent
    under associativity, so any binary tree is fine. We pick left-assoc
    for determinism and for the slight readability of "fold from the left".

    Algorithm — recursive-descent S-expression parser with rewrite:
        * Position cursor ``pos`` advances through ``text``.
        * ``_skip_whitespace`` swallows runs of separators.
        * ``_parse_expr`` returns the next atom (bare token) or full
          parenthesised expression as a *string*. When it sees ``(op a b c
          ...)`` with ``op in {"+", "*"}`` and ≥3 args, it folds into
          ``(op (op a b) c) ...``.
        * Anything else is reconstructed verbatim.

    Args:
        text: Raw text containing zero or more S-expressions.

    Returns:
        Same expression with all ``(+ a b c …)`` and ``(* a b c …)`` forms
        rewritten to binary. On parser error (malformed input,
        :class:`RecursionError`), returns the *original* ``text`` unchanged.

    Called by:
        * :func:`parse_full_expression` — last cleanup step before returning.

    Calls:
        Local helpers ``_skip_whitespace`` and ``_parse_expr`` (recursive).
    """
    # Quick check: if no + or * ops at all, skip the expensive parse
    if "+" not in text and "*" not in text:
        return text

    pos = 0
    # Reserved for future use; currently the recursive parser builds and
    # returns strings directly, so this list is unused.
    result: List[str] = []

    def _skip_whitespace():
        # Advance `pos` past any run of ASCII whitespace characters.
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
            # Read operator (the first whitespace/paren-terminated token).
            op_start = pos
            while pos < len(text) and text[pos] not in " \t\n\r()":
                pos += 1
            op = text[op_start:pos]
            # Read arguments — recurse for each one.
            args: List[str] = []
            while True:
                _skip_whitespace()
                if pos >= len(text) or text[pos] == ")":
                    break
                args.append(_parse_expr())
            if pos < len(text) and text[pos] == ")":
                pos += 1  # skip ')'
            # Fix n-ary + and * into binary by left-folding the args list:
            #   (+ a b c d) → (+ (+ (+ a b) c) d)
            if op in ("+", "*") and len(args) > 2:
                result_expr = args[0]
                for a in args[1:]:
                    result_expr = f"({op} {result_expr} {a})"
                return result_expr
            # Reconstruct any non-rewritten form (op + 0 or more args).
            if args:
                return f"({op} {' '.join(args)})"
            return f"({op})"
        else:
            # Atom: integer, symbol, etc. Atoms terminate at whitespace or paren.
            atom_start = pos
            while pos < len(text) and text[pos] not in " \t\n\r()":
                pos += 1
            return text[atom_start:pos]

    try:
        return _parse_expr()
    except (RecursionError, IndexError):
        # Defensive: malformed/oversized input returns unchanged so we never
        # corrupt the candidate.
        return text  # fallback: return original


def parse_full_expression(llm_response: str, language: str = "veclang") -> Optional[str]:
    """Extract a full expression from an LLM response.

    Tries (in order):
    1. Code block with the specified language tag.
    2. Any code block.
    3. The first balanced VecLang S-expression embedded in the response.
    4. The raw response text (stripped).

    After extraction, auto-fixes n-ary ``+`` and ``*`` into binary trees.

    The four-tier fallback is what makes the system resilient to LLM
    chattiness: even if the model wraps the expression in prose, omits the
    fence language tag, or returns an unfenced raw expression, one of the
    tiers will recover something runnable.

    Args:
        llm_response: Raw response from the LLM.
        language: Language tag to look for in fenced blocks.

    Returns:
        Extracted expression string, or ``None`` if ``llm_response`` is
        empty / whitespace.

    Called by:
        * :mod:`fhe_evolve.process_parallel` (lines 460, 590, 621) — primary
          consumer; called on every LLM mutation reply.
        * Tests in ``tests/test_fhe_evolve.py`` (multiple cases).

    Calls:
        * :mod:`re` — :func:`re.findall`, :func:`re.escape`.
        * :func:`_extract_balanced_veclang_form` — recovery path.
        * :func:`_fix_nary_ops` — final cleanup.
    """
    if not llm_response or not llm_response.strip():
        return None

    candidate = None

    # Tier 1: language-tagged fenced block, e.g. ```veclang\n...\n```
    # `re.escape(language)` lets us reuse this for other future languages.
    pattern = r"```" + re.escape(language) + r"\s*\n(.*?)```"
    matches = re.findall(pattern, llm_response, re.DOTALL)
    if matches:
        raw = matches[0].strip()
        # If there is a balanced VecLang form *inside* the block, prefer it;
        # otherwise take the block contents verbatim.
        candidate = _extract_balanced_veclang_form(raw) or raw

    # Tier 2: any fenced block (no language tag, or wrong language).
    if candidate is None:
        matches = re.findall(r"```(?:\w*)\s*\n(.*?)```", llm_response, re.DOTALL)
        if matches:
            raw = matches[0].strip()
            candidate = _extract_balanced_veclang_form(raw) or raw

    # Tier 3: scan the entire response for an embedded VecLang S-expression.
    if candidate is None:
        candidate = _extract_balanced_veclang_form(llm_response)

    # Tier 4: last-resort — just trust the response is the expression.
    if candidate is None:
        candidate = llm_response.strip()

    # Auto-fix n-ary + and * into binary trees so the VecLang parser
    # downstream does not reject otherwise-correct candidates.
    candidate = _fix_nary_ops(candidate)

    return candidate


def normalize_expression(expression: str) -> str:
    """Normalize a veclang expression for deduplication.

    - Strips leading/trailing whitespace.
    - Collapses consecutive whitespace to single space.
    - Removes spaces around delimiters: ``( ) , ; [ ]``
    - Lowercases (veclang is case-insensitive for dedup purposes).

    The output is *not* a VecLang-runnable string in general (lowercasing
    breaks `Vec*` keywords); it is a *canonical key* whose only job is to
    make hashable two textually different but semantically identical forms.

    Args:
        expression: A VecLang expression as text.

    Returns:
        Normalized expression string suitable as a dedup key.

    Called by:
        * :func:`expression_hash` — feeds the SHA-256.
        * Tests in ``tests/test_fhe_evolve.py``.

    Calls:
        * :mod:`re` — :func:`re.sub`.
    """
    text = expression.strip()
    # Step 1: collapse runs of whitespace (incl. newlines, tabs) to one space.
    text = re.sub(r"\s+", " ", text)
    # Step 2: remove spaces around common delimiters for canonical form.
    # Result: "( + a b )" → "(+a b)" (then lowercased below).
    text = re.sub(r"\s*([(),;\[\]])\s*", r"\1", text)
    return text.lower()


def expression_hash(expression: str) -> str:
    """Compute a deterministic hash of a normalized expression.

    Uses SHA-256 of the normalized form.

    SHA-256 is overkill for collision avoidance at population sizes the
    project uses (typical N is a few thousand), but the constant-time hex
    digest makes it equally good as a database key and trivially serializes.

    Args:
        expression: A VecLang expression as text.

    Returns:
        64-character lowercase hex SHA-256 digest of the normalized form.

    Called by:
        * :class:`fhe_evolve.database.Database` (multiple call sites
          including ``_get_expression_hash`` and direct usage during program
          insertion at lines 208, 242, 259, 265, 394, 757) — used as the
          per-island dedup key.
        * Tests in ``tests/test_fhe_evolve.py``.

    Calls:
        * :func:`normalize_expression`.
        * :func:`hashlib.sha256`.
    """
    normalized = normalize_expression(expression)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def op_count_distance(metrics_a: Dict[str, Any], metrics_b: Dict[str, Any]) -> float:
    """Structural distance between two programs' operation-count signatures.

    Uses a relative-normalized Euclidean distance over the union of op-types
    present in either program. For each op-type, the per-dimension contribution
    is ``((c_a - c_b) / max(c_a, c_b, 1)) ** 2``, yielding per-op-type values
    in ``[0, 1]``. The returned distance is the square root of their sum.

    Mathematical formula (per dimension ``op``):

        d_op = ((c_a - c_b) / max(|c_a|, |c_b|, 1))^2

    Total:

        D = sqrt( Σ_{op ∈ ops_a ∪ ops_b} d_op )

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

    Called by:
        * :func:`max_min_structural_selection` (this module).
        * :class:`fhe_evolve.database.Database` (line 526 area, sampling).
        * Tests in ``tests/test_structural_inspirations.py``.

    Calls:
        * :mod:`math` — :func:`math.sqrt`.
    """
    # Defensive coercion: callers may pass ``None`` or non-dict; we degrade
    # gracefully to "no signal" rather than raising.
    ops_a = metrics_a.get("operation_counts") if isinstance(metrics_a, dict) else None
    ops_b = metrics_b.get("operation_counts") if isinstance(metrics_b, dict) else None
    ops_a = ops_a or {}
    ops_b = ops_b or {}

    # No data on either side → distance is 0 (no structural signal).
    if not ops_a and not ops_b:
        return 0.0

    # Union of op-types — any op present in EITHER program contributes a
    # dimension. Missing ops on the other side default to 0.
    all_ops = set(ops_a) | set(ops_b)
    squared = 0.0
    for op in all_ops:
        # Treat missing/None as 0 — robust to partially-populated metrics.
        c_a = ops_a.get(op, 0) or 0
        c_b = ops_b.get(op, 0) or 0
        # Relative normalisation: divide by the larger side's magnitude so
        # a "5 vs 0" gap counts the same as a "50 vs 0" gap (both score 1.0
        # on this dimension). The "or 1" prevents division-by-zero when
        # both counts happen to be 0 for an op present in the union (rare
        # but possible after future refactors).
        denom = max(abs(c_a), abs(c_b), 1)
        squared += ((c_a - c_b) / denom) ** 2

    # Euclidean: sqrt(Σ per-dim contributions).
    return math.sqrt(squared)


def max_min_structural_selection(
    candidates: Sequence[Tuple[Any, Dict[str, Any]]],
    n: int,
    anchors: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Any]:
    """Greedy max-min structural-distance selection.

    Picks up to ``n`` candidates from ``candidates`` that maximise the minimum
    ``op_count_distance`` to (``anchors`` ∪ already-selected candidates).

    Algorithm (k-centre style greedy diversity):
        On each round, evaluate every remaining candidate ``c``:

            score(c) = min_{r ∈ anchors ∪ selected} op_count_distance(c, r)

        The candidate with the *largest* score is picked (it is the one whose
        nearest reference is the farthest away — i.e. the most "novel"
        relative to the current reference set). Ties are broken by first
        index encountered (we keep the first ``best_score`` strict-greater).

    First-pick bootstrap: when ``anchors`` is empty AND nothing has been
    selected yet, ``min(...)`` over an empty reference set is undefined; we
    fall back to picking the candidate with the *largest total op count*
    (sum of values in ``operation_counts``). This is a deterministic seed
    that prefers the most "distinctive by volume" candidate so that the
    next round's max-min has a meaningful anchor.

    Complexity: O(n · |candidates| · |reference|) per call, dominated by the
    inner :func:`op_count_distance` loop. Acceptable for the inner-loop
    sizes (≤ a few dozen) used in inspiration sampling.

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

    Called by:
        * :class:`fhe_evolve.database.Database` — line 545 (parent sampling)
          and line 1327 (inspiration picks).
        * :mod:`fhe_evolve.process_parallel` — line 1940 (Phase 1 selection).
        * :mod:`fhe_evolve.prompt.sampler` — line 1147 (inspiration sampler).
        * Tests in ``tests/test_structural_inspirations.py`` and
          ``tests/_audit_e2e.py``.

    Calls:
        * :func:`op_count_distance`.
    """
    # Trivial early exit: nothing requested, or empty pool.
    if n <= 0 or not candidates:
        return []

    # Materialise anchors so we can iterate them multiple times.
    anchors_list: List[Dict[str, Any]] = list(anchors) if anchors else []

    # Snapshot of the candidate pool we will pop from.
    # Coerce non-dict metrics to {} so downstream lookups never KeyError.
    remaining: List[Tuple[Any, Dict[str, Any]]] = [
        (key, metrics if isinstance(metrics, dict) else {})
        for key, metrics in candidates
    ]

    selected_keys: List[Any] = []
    selected_metrics: List[Dict[str, Any]] = []

    # Greedy loop: keep picking the most-distant candidate until we have n.
    while remaining and len(selected_keys) < n:
        # Reference set = anchors plus everything we've already chosen.
        reference = anchors_list + selected_metrics

        best_index = -1
        best_score = -math.inf

        for idx, (_, cand_metrics) in enumerate(remaining):
            if reference:
                # Standard max-min: candidate's score is its distance to the
                # *closest* reference, which we then maximise across cands.
                score = min(op_count_distance(cand_metrics, ref) for ref in reference)
            else:
                # Bootstrap fallback: no anchors and no prior pick yet → use
                # raw op-count volume to deterministically seed the first
                # selection.
                ops = cand_metrics.get("operation_counts") or {}
                score = float(sum(ops.values())) if ops else 0.0

            # Strict-greater tie-break preserves first-seen order on ties.
            if score > best_score:
                best_score = score
                best_index = idx

        if best_index < 0:
            # Defensive: should be unreachable since `remaining` is non-empty
            # at the top of the loop.
            break

        # Pop the winner from `remaining`, append to selections.
        key, metrics = remaining.pop(best_index)
        selected_keys.append(key)
        selected_metrics.append(metrics)

    return selected_keys


def calculate_edit_distance(expr1: str, expr2: str) -> int:
    """Calculate Levenshtein edit distance between two expressions.

    Uses an optimized two-row DP approach for memory efficiency.

    Standard Levenshtein:

        d[i][j] = d[i-1][j-1]                  if s1[i-1] == s2[j-1]
                = 1 + min(d[i-1][j],            (deletion)
                          d[i][j-1],            (insertion)
                          d[i-1][j-1])          (substitution)
                                                otherwise

    Memory optimisation: at any time we only need the *previous* row to
    compute the current row, so we keep two rolling 1-D arrays
    (``prev`` and ``curr``) instead of the full O(m·n) table — bringing
    auxiliary memory from O(m·n) to O(min(m,n)+1).

    Symmetry trick: we swap inputs so that ``m ≤ n``, ensuring the
    two-row arrays sized at ``n+1`` use the smaller dimension as the
    outer loop and the larger as the inner — this is faster on Python
    (less work per outer iteration) and lets us bound the loop count.

    Args:
        expr1: First expression (any string).
        expr2: Second expression (any string).

    Returns:
        Non-negative integer edit distance — 0 iff the strings are equal.

    Called by:
        * Tests in ``tests/test_fhe_evolve.py`` (line 117 onwards).
        * Imported but not yet used by :class:`fhe_evolve.database.Database`
          (line 24) — reserved for future telemetry.
    """
    # Equality short-circuit: avoids allocating arrays in the common dedup case.
    if expr1 == expr2:
        return 0

    m, n = len(expr1), len(expr2)
    # Ensure m ≤ n so the outer loop is the *shorter* string.
    if m > n:
        expr1, expr2, m, n = expr2, expr1, n, m

    # Initial row 0: distance from empty prefix to prefix of expr2 = length.
    prev = list(range(n + 1))
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        # Distance from prefix of length i of expr1 to empty expr2 = i.
        curr[0] = i
        for j in range(1, n + 1):
            # Substitution cost: 0 if chars match, 1 otherwise.
            cost = 0 if expr1[i - 1] == expr2[j - 1] else 1
            # Recurrence: deletion / insertion / substitution.
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        # Swap rows for next iteration; reusing buffers avoids reallocation.
        prev, curr = curr, prev

    # Final answer is in `prev` because of the last swap.
    return prev[n]
