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
    """One ``(pattern, score)`` tuple returned by the matcher."""

    pattern: Pattern
    score: float
    keyword_hits: int
    regex_hits: int


def _normalise(expression: str) -> str:
    """Collapse whitespace but keep parentheses / operators for regex fidelity."""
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
    """
    norm = _normalise(expression)
    detection = pattern.detection

    # --- Keyword hit rate ---
    total_keywords = len(detection.keywords)
    keyword_hits = 0
    if total_keywords > 0:
        for kw in detection.keywords:
            if kw and kw in norm:
                keyword_hits += 1
        keyword_rate = keyword_hits / total_keywords
    else:
        keyword_rate = 0.0

    # --- Regex hit rate (weighted) ---
    total_regex_weight = 0.0
    matched_regex_weight = 0.0
    regex_hits = 0
    for entry in detection.regex:
        pat = entry.get("pattern")
        if not pat:
            continue
        w = float(entry.get("weight", 1.0) or 0.0)
        if w <= 0.0:
            continue
        total_regex_weight += w
        try:
            if re.search(pat, norm):
                matched_regex_weight += w
                regex_hits += 1
        except re.error as exc:
            logger.debug(
                "Pattern %s has malformed regex %r: %s",
                pattern.pattern_name, pat, exc,
            )

    regex_rate = (
        matched_regex_weight / total_regex_weight if total_regex_weight > 0 else 0.0
    )

    # A pattern with NO detection signals at all cannot claim relevance.
    if total_keywords == 0 and total_regex_weight == 0.0:
        return PatternMatch(pattern=pattern, score=0.0, keyword_hits=0, regex_hits=0)

    # If one signal type is absent, fold its weight into the other so patterns
    # that only use keywords (or only regex) can still reach score 1.0.
    active_kw = keyword_weight if total_keywords > 0 else 0.0
    active_rx = regex_weight if total_regex_weight > 0 else 0.0
    total_weight = active_kw + active_rx
    if total_weight <= 0.0:
        score = 0.0
    else:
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
    """

    def __init__(
        self,
        kb: PatternKB,
        top_k: int = 3,
        threshold: float = 0.5,
        keyword_weight: float = 0.6,
        regex_weight: float = 0.4,
    ) -> None:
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
        """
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
            if match.score >= self.threshold:
                scored.append(match)
        scored.sort(key=lambda m: (-m.score, m.pattern.pattern_name))
        return scored[: self.top_k]

    def names(self, matches: Sequence[PatternMatch]) -> List[str]:
        return [m.pattern.pattern_name for m in matches]
