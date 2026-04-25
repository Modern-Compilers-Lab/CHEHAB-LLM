"""
Pattern matcher for FHE-Evolve Phase 3.

Given an input VecLang expression, score each pattern in the KB and return the
top-K most relevant ones. Scoring is deterministic, purely local, and does NOT
require an LLM call — matching at mutation time must be cheap.

Scoring recipe (per pattern)::

    score = keyword_weight * keyword_hit_rate + regex_weight * regex_hit_rate
    keyword_hit_rate  = matched_keywords / max(total_keywords, 1)
    regex_hit_rate    = sum(w_i * I[regex_i matches]) / max(sum(w_i), 1)

Both rates live in ``[0, 1]`` so the combined score also lies in ``[0, 1]``. A
pattern with no detection signals returns a score of 0.0 (it cannot claim
relevance to any expression without evidence).

What lives in this module:
    - :class:`PatternMatch` — frozen ``(pattern, score, keyword_hits,
      regex_hits)`` 4-tuple returned by both the per-pattern scorer and the
      top-K matcher.
    - :func:`_normalise` — whitespace cleanup applied to the candidate
      expression so regexes don't trip on incidental newlines.
    - :func:`score_pattern` — the core scoring function. Pure; no IO; no LLM.
    - :class:`PatternMatcher` — convenience wrapper that pairs a
      :class:`fhe_evolve.memory.kb.PatternKB` with K, threshold, and
      keyword/regex weights, exposing a ``match(expression)`` method.

Where retrieval feeds back into the algorithm:
    The matched patterns are surfaced to the LLM via
    :func:`fhe_evolve.prompt.sampler.format_applicable_patterns`, which
    builds a Markdown ``## Applicable patterns`` section listing each match's
    name, relevance score, applies-when / does-not-apply guardrails, and the
    optimal-structure VecLang template. That section is injected into the
    mutation prompt by the parallel worker.

Determinism contract:
    Ties in ``score`` break by ``pattern_name`` (lexicographic ascending) so
    repeated calls on the same expression always return matches in the same
    order — important for reproducible runs and stable test fixtures.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from fhe_evolve.memory.kb import Pattern, PatternKB

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PatternMatch:
    """One ``(pattern, score)`` tuple returned by the matcher.

    ``frozen=True`` makes instances hashable and immutable — useful when the
    matcher results are kept inside sets or dict keys (e.g. for de-dup in
    downstream prompt assembly).

    Attributes:
        pattern: The :class:`fhe_evolve.memory.kb.Pattern` that scored.
        score: Combined relevance score in ``[0, 1]``. ``0.0`` when the
            pattern has no detection signals at all.
        keyword_hits: Count of ``detection.keywords`` that appeared as
            substrings in the (normalised) expression. Diagnostic — not
            used in the score directly (the score is a *rate*).
        regex_hits: Count of ``detection.regex`` entries that matched.
            Same diagnostic intent as ``keyword_hits``.

    Called by:
        - :func:`score_pattern` (constructs the result).
        - :meth:`PatternMatcher.match` (returns a sorted list of these).
        - :func:`fhe_evolve.prompt.sampler.format_applicable_patterns`
          (reads ``pattern`` + ``score``).
        - ``tests/test_pattern_memory.py``.
    """

    pattern: Pattern
    score: float
    keyword_hits: int
    regex_hits: int


def _normalise(expression: str) -> str:
    """Collapse whitespace but keep parentheses / operators for regex fidelity.

    Args:
        expression: Raw VecLang source. May contain newlines and inconsistent
            spacing as it comes from various stages of the search loop.

    Returns:
        The same expression with every run of whitespace collapsed to a
        single space and surrounding whitespace stripped. Parentheses,
        operators, and identifiers pass through untouched so the seeded
        regex patterns (which target ``\\(<<...\\)`` shapes etc.) keep
        working.

    Called by:
        - :func:`score_pattern`.

    Calls:
        - ``re.sub`` (compiled inline — pattern is trivial).
    """
    return re.sub(r"\s+", " ", expression.strip())


def score_pattern(
    expression: str,
    pattern: Pattern,
    keyword_weight: float = 0.6,
    regex_weight: float = 0.4,
) -> PatternMatch:
    """Score one pattern against one expression.

    ``keyword_weight + regex_weight`` need not sum to 1.0 — the caller may bias
    toward either signal kind. Default weights are 0.6 / 0.4 (keywords cheap
    and abundant; regex precise but fewer per pattern).

    Algorithm:
        1. Normalise whitespace in the expression.
        2. Compute ``keyword_rate`` = (matched keyword count) / (total).
        3. Compute ``regex_rate`` = (sum of matching weights) / (sum of all
           non-zero weights). Malformed regexes are logged at DEBUG and
           skipped without contributing.
        4. If the pattern has neither keywords nor regex weights at all,
           return ``score=0.0`` — the pattern has no claim to relevance.
        5. Otherwise: blend the two rates by ``keyword_weight`` and
           ``regex_weight``, dropping the side that has no signals so a
           keyword-only or regex-only pattern can still reach score 1.0.

    Args:
        expression: The VecLang code to score against.
        pattern: A :class:`Pattern` whose :attr:`Pattern.detection` block
            supplies the signals.
        keyword_weight: Mixing weight for the keyword-rate component.
            Default 0.6.
        regex_weight: Mixing weight for the regex-rate component. Default
            0.4.

    Returns:
        A :class:`PatternMatch` with ``score`` in ``[0, 1]``. Diagnostic
        ``keyword_hits`` / ``regex_hits`` counts are also populated.

    Raises:
        Never. Bad regexes are logged + skipped, not raised.

    Called by:
        - :meth:`PatternMatcher.match` (per pattern in the KB).
        - ``tests/test_pattern_memory.py``.

    Calls:
        - :func:`_normalise`.
        - ``re.search`` per regex entry (best-effort; ``re.error`` swallowed).
    """
    # Step 1: normalise whitespace once. ``norm`` is reused for every keyword
    # check and regex search below.
    norm = _normalise(expression)
    detection = pattern.detection

    # --- Keyword hit rate ---
    # Hit-rate metric: fraction of expected keywords that actually appeared.
    # Empty-keywords patterns yield 0.0 here and rely on regex (or are
    # caught by the no-signal short-circuit later).
    total_keywords = len(detection.keywords)
    keyword_hits = 0
    if total_keywords > 0:
        for kw in detection.keywords:
            # Skip falsy entries (empty strings, ``None`` after coercion).
            if kw and kw in norm:
                keyword_hits += 1
        keyword_rate = keyword_hits / total_keywords
    else:
        keyword_rate = 0.0

    # --- Regex hit rate (weighted) ---
    # Each regex entry contributes its ``weight`` to the denominator. The
    # numerator gets the same weight if the regex matches anywhere in the
    # normalised expression. Result: rate in [0, 1] biased toward regexes
    # the pattern author judged most discriminative.
    total_regex_weight = 0.0
    matched_regex_weight = 0.0
    regex_hits = 0
    for entry in detection.regex:
        pat = entry.get("pattern")
        if not pat:
            # Defensive: an entry without a pattern is unusable.
            continue
        # ``or 0.0`` covers ``weight: null`` shapes from buggy YAML.
        w = float(entry.get("weight", 1.0) or 0.0)
        if w <= 0.0:
            # Zero / negative weight = "do not count this regex"; skip
            # entirely so it doesn't pollute the denominator.
            continue
        total_regex_weight += w
        try:
            if re.search(pat, norm):
                matched_regex_weight += w
                regex_hits += 1
        except re.error as exc:
            # A bad regex in a curated pattern is a maintainer bug, but we
            # don't want it to crash the search loop — log at DEBUG and
            # continue (the regex's weight already counted in the
            # denominator, dragging the rate down naturally).
            logger.debug(
                "Pattern %s has malformed regex %r: %s",
                pattern.pattern_name, pat, exc,
            )

    regex_rate = (
        matched_regex_weight / total_regex_weight if total_regex_weight > 0 else 0.0
    )

    # A pattern with NO detection signals at all cannot claim relevance.
    # Return early to skip the weight-folding maths below (which would
    # divide by zero anyway).
    if total_keywords == 0 and total_regex_weight == 0.0:
        return PatternMatch(pattern=pattern, score=0.0, keyword_hits=0, regex_hits=0)

    # If one signal type is absent, fold its weight into the other so patterns
    # that only use keywords (or only regex) can still reach score 1.0.
    # Concretely: a pattern with keywords but no regex still gets a score of
    # exactly ``keyword_rate`` because ``active_rx`` is zero and the weighted
    # average collapses.
    active_kw = keyword_weight if total_keywords > 0 else 0.0
    active_rx = regex_weight if total_regex_weight > 0 else 0.0
    total_weight = active_kw + active_rx
    if total_weight <= 0.0:
        # Caller passed zero weights for both kinds — nothing useful to say.
        score = 0.0
    else:
        # Standard weighted average of the two rates.
        score = (active_kw * keyword_rate + active_rx * regex_rate) / total_weight

    return PatternMatch(
        pattern=pattern,
        score=float(score),
        keyword_hits=keyword_hits,
        regex_hits=regex_hits,
    )


class PatternMatcher:
    """Retrieve the top-K patterns relevant to a given expression.

    The matcher is a thin wrapper around :func:`score_pattern`; it exists so
    callers can hold a KB reference + threshold + K in one object.

    Attributes:
        kb: A :class:`fhe_evolve.memory.kb.PatternKB` to draw candidate
            patterns from.
        top_k: Maximum number of matches to return per call to :meth:`match`.
        threshold: Minimum score required for a match to survive filtering.
            Patterns scoring strictly below this are discarded entirely.
        keyword_weight: Mixing weight passed through to :func:`score_pattern`.
        regex_weight: Mixing weight passed through to :func:`score_pattern`.

    Called by:
        - :meth:`fhe_evolve.controller.Controller._seed_initial_population_with_patterns`
          (controller.py:561 / 580).
        - :class:`fhe_evolve.process_parallel.ParallelController` constructor
          (process_parallel.py:969) — held per worker so mutation prompts
          can call :meth:`match` cheaply.
        - ``tests/test_pattern_memory.py``, ``tests/_audit_e2e.py``.
    """

    def __init__(
        self,
        kb: PatternKB,
        top_k: int = 3,
        threshold: float = 0.5,
        keyword_weight: float = 0.6,
        regex_weight: float = 0.4,
    ) -> None:
        """Capture the KB reference and retrieval hyper-parameters.

        Args:
            kb: Pre-loaded knowledge base.
            top_k: Maximum results returned by :meth:`match`. Default 3 —
                a sweet spot between informing the LLM and spamming context.
            threshold: Score floor in ``[0, 1]``. Default 0.5 keeps weak
                matches out of the prompt.
            keyword_weight: Forwarded to :func:`score_pattern`. Default 0.6.
            regex_weight: Forwarded to :func:`score_pattern`. Default 0.4.
        """
        self.kb = kb
        self.top_k = top_k
        self.threshold = threshold
        self.keyword_weight = keyword_weight
        self.regex_weight = regex_weight

    def match(self, expression: str) -> List[PatternMatch]:
        """Return up to ``top_k`` patterns with score ≥ ``threshold``.

        Results are sorted by descending score; ties broken by pattern_name
        (lexicographic) to make the output deterministic — important for
        reproducible runs.

        Args:
            expression: The VecLang expression to retrieve patterns for.
                Empty strings short-circuit to ``[]``.

        Returns:
            A list of up to :attr:`top_k` :class:`PatternMatch` instances,
            highest-scoring first. Empty when the expression is empty, the
            KB is empty, or no pattern reaches :attr:`threshold`.

        Called by:
            - :meth:`fhe_evolve.controller.Controller._seed_initial_population_with_patterns`
              (controller.py:587).
            - :class:`fhe_evolve.process_parallel.ParallelController` (per
              mutation, to enrich the prompt — see process_parallel.py
              around line 2108 for the cross-process hand-off).
            - ``tests/test_pattern_memory.py``.

        Calls:
            - :meth:`PatternKB.is_empty`, :meth:`PatternKB.all_patterns`.
            - :func:`score_pattern` once per candidate pattern.
        """
        # Fast paths: empty input or empty KB cannot produce matches.
        if not expression or self.kb.is_empty():
            return []
        scored: List[PatternMatch] = []
        for pattern in self.kb.all_patterns():
            match = score_pattern(
                expression,
                pattern,
                keyword_weight=self.keyword_weight,
                regex_weight=self.regex_weight,
            )
            # Threshold filter happens before the sort so we don't waste
            # comparisons on obvious non-matches.
            if match.score >= self.threshold:
                scored.append(match)
        # Sort key: descending score (negate to flip ascending sort), then
        # ascending pattern_name to break ties deterministically.
        scored.sort(key=lambda m: (-m.score, m.pattern.pattern_name))
        return scored[: self.top_k]

    def names(self, matches: Sequence[PatternMatch]) -> List[str]:
        """Convenience: project a list of matches to just their pattern names.

        Args:
            matches: A sequence of :class:`PatternMatch`, typically the
                return value of :meth:`match`.

        Returns:
            ``[m.pattern.pattern_name for m in matches]`` in the same order.
            Useful for logging and trace records that don't need the full
            match object.
        """
        return [m.pattern.pattern_name for m in matches]
