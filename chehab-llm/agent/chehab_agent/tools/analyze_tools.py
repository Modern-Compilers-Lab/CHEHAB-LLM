"""Pareto filter and ranking helpers.

We optimize two objectives jointly:
  - ``execution_time_ms`` (minimize)
  - ``remaining_noise_budget`` (maximize — equivalent to minimizing ``-budget``)

A candidate dominates another iff it is strictly better on at least one
objective and not worse on the other. Candidates with missing metrics are
considered non-comparable and are dropped from the front.
"""

from __future__ import annotations

from chehab_agent.models import Candidate, ParetoFront


def _usable(c: Candidate) -> bool:
    return (
        c.error is None
        and c.metrics is not None
        and c.metrics.execution_time_ms is not None
        and c.metrics.remaining_noise_budget is not None
    )


def _dominates(a: Candidate, b: Candidate) -> bool:
    assert a.metrics is not None and b.metrics is not None
    a_t = a.metrics.execution_time_ms
    b_t = b.metrics.execution_time_ms
    a_n = a.metrics.remaining_noise_budget
    b_n = b.metrics.remaining_noise_budget
    assert a_t is not None and b_t is not None and a_n is not None and b_n is not None
    not_worse = (a_t <= b_t) and (a_n >= b_n)
    strictly_better = (a_t < b_t) or (a_n > b_n)
    return not_worse and strictly_better


def pareto_filter(candidates: list[Candidate]) -> ParetoFront:
    """Return the non-dominated subset of ``candidates``."""
    usable = [c for c in candidates if _usable(c)]
    front: list[Candidate] = []
    for c in usable:
        if any(_dominates(other, c) for other in usable if other is not c):
            continue
        front.append(c)
    return ParetoFront(candidates=front)


def rank_by_time(candidates: list[Candidate]) -> list[Candidate]:
    usable = [c for c in candidates if _usable(c)]
    return sorted(usable, key=lambda c: c.metrics.execution_time_ms)  # type: ignore[arg-type,return-value]


def pick_best(candidates: list[Candidate], baseline: Candidate) -> Candidate:
    """Select the best candidate with a simple lexicographic policy.

    Strictly prefer candidates that don't regress noise_budget vs baseline;
    among those, minimize execution_time_ms. Fall back to the baseline if
    no usable candidate qualifies.
    """
    usable = [c for c in candidates if _usable(c)]
    if not _usable(baseline):
        return rank_by_time(usable)[0] if usable else baseline
    assert baseline.metrics is not None
    baseline_budget = baseline.metrics.remaining_noise_budget
    viable = [
        c
        for c in usable
        if c.metrics is not None
        and c.metrics.remaining_noise_budget is not None
        and baseline_budget is not None
        and c.metrics.remaining_noise_budget >= baseline_budget
    ]
    pool = viable or usable
    if not pool:
        return baseline
    return min(pool, key=lambda c: c.metrics.execution_time_ms)  # type: ignore[return-value]
