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

Algorithmic role
----------------
The evolutionary loop deduplicates candidates (so we do not waste evaluator
budget on repeats) using :func:`expression_hash`, and the prompt sampler
picks structurally distinct inspirations using
:func:`max_min_structural_selection` over min-max-normalised op-count
signatures. These are cheap, metrics-only proxies — no AST walk, no
compilation — chosen for sub-millisecond latency in the inner loop.

Public API
----------
* :func:`parse_full_expression`         — LLM-output → expression string.
* :func:`normalize_expression`          — canonical form.
* :func:`expression_hash`               — SHA-256 of canonical form.
* :func:`max_min_structural_selection`  — greedy diverse subset selection.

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


def _compute_op_ranges(
    metrics_iter: Sequence[Dict[str, Any]],
) -> Dict[str, Tuple[float, float]]:
    """Compute per-op (min, max) ranges across a metrics population.

    Used by :func:`max_min_structural_selection` to scale every op-count
    dimension to ``[0, 1]`` by global range. Min-max scaling keeps the
    distance comparable across the full archive: a 1-rotation difference
    in a low-rotation program no longer counts the same as a 10-rotation
    difference in a heavy-rotation program — both are
    expressed as a fraction of the global rotation spread.

    Args:
        metrics_iter: Sequence of metrics dicts. Only ``operation_counts``
            sub-dicts are read; everything else is ignored.

    Returns:
        ``Dict[op_name, (min, max)]``. Ops absent from every program in
        ``metrics_iter`` do not appear in the returned dict.
    """
    ranges: Dict[str, List[float]] = {}
    for m in metrics_iter:
        if not isinstance(m, dict):
            continue
        ops = m.get("operation_counts") or {}
        for op, count in ops.items():
            try:
                c = float(count)
            except (TypeError, ValueError):
                continue
            cur = ranges.get(op)
            if cur is None:
                ranges[op] = [c, c]
            else:
                if c < cur[0]:
                    cur[0] = c
                if c > cur[1]:
                    cur[1] = c
    return {op: (lo, hi) for op, [lo, hi] in ranges.items()}


def _op_count_distance_minmax(
    metrics_a: Dict[str, Any],
    metrics_b: Dict[str, Any],
    ranges: Dict[str, Tuple[float, float]],
) -> float:
    """Min-max-normalised Manhattan distance over op counts.

    Each op dimension is scaled by its global ``(max - min)`` range from
    ``ranges`` so dimensions are commensurable. Manhattan (L1) is used
    instead of Euclidean (L2) so a single dominant dimension can't drown
    out the others — a difference on every op contributes linearly. Ops
    with zero range (constant across the population) contribute nothing.

    Formula (per dimension ``op``):

        d_op = |c_a - c_b| / (max_op - min_op)            if max_op > min_op
                 0                                         otherwise

        D    = Σ_{op ∈ keys(ranges)} d_op

    Args:
        metrics_a: Program metrics dict; reads ``operation_counts``.
        metrics_b: Same.
        ranges: Per-op ``(min, max)`` from :func:`_compute_op_ranges`.

    Returns:
        Non-negative float; larger = more structurally different. Bounded
        above by ``len(ranges)`` (each dim contributes at most 1.0).
    """
    if not ranges:
        return 0.0
    ops_a = metrics_a.get("operation_counts") if isinstance(metrics_a, dict) else None
    ops_b = metrics_b.get("operation_counts") if isinstance(metrics_b, dict) else None
    ops_a = ops_a or {}
    ops_b = ops_b or {}
    total = 0.0
    for op, (lo, hi) in ranges.items():
        spread = hi - lo
        if spread <= 0.0:
            continue
        c_a = ops_a.get(op, 0) or 0
        c_b = ops_b.get(op, 0) or 0
        total += abs(float(c_a) - float(c_b)) / spread
    return total


def max_min_structural_selection(
    candidates: Sequence[Tuple[Any, Dict[str, Any]]],
    n: int,
    anchors: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Any]:
    """Greedy max-min structural-distance selection.

    Picks up to ``n`` candidates from ``candidates`` that maximise the minimum
    op-count distance to (``anchors`` ∪ already-selected candidates).

    Distance metric: **min-max-normalised Manhattan** over op counts.
    Per-op (min, max) is computed once from the union of ``anchors`` and
    ``candidates`` so every dimension contributes on the same [0, 1]
    scale. This replaces the older pair-relative Euclidean distance,
    which made low-volume ops dominate when paired against high-volume
    ones.

    Algorithm (k-centre style greedy diversity):
        On each round, evaluate every remaining candidate ``c``:

            score(c) = min_{r ∈ anchors ∪ selected} d_minmax(c, r)

        The candidate with the *largest* score is picked. Ties broken by
        first-seen order (strict-greater).

    First-pick bootstrap: when ``anchors`` is empty AND nothing has been
    selected yet, the max-min over an empty reference set is undefined;
    we fall back to picking the candidate with the *largest total op
    count* (sum of values in ``operation_counts``).

    Complexity: O(n · |candidates| · |reference|) per call.

    Args:
        candidates: Iterable of ``(candidate_key, metrics_dict)`` pairs.
        n: Maximum number of selections.
        anchors: Reference points the selections should be distant from.

    Returns:
        Up to ``n`` candidate keys in selection order.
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

    # Compute per-op ranges once over the full pool (anchors + candidates).
    # Done once up front rather than per-pair so the distance scale stays
    # stable across the greedy loop.
    pool_metrics: List[Dict[str, Any]] = list(anchors_list) + [
        m for _, m in remaining
    ]
    op_ranges = _compute_op_ranges(pool_metrics)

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
                score = min(
                    _op_count_distance_minmax(cand_metrics, ref, op_ranges)
                    for ref in reference
                )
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
