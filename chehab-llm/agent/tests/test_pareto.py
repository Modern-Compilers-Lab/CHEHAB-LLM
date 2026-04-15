from chehab_agent.models import Candidate, ConfigSpec, EvalMetrics
from chehab_agent.tools.analyze_tools import pareto_filter, pick_best, rank_by_time


def _c(name: str, t: float, n: float | int) -> Candidate:
    return Candidate(
        expression=name,
        config=ConfigSpec(),
        source="test",
        metrics=EvalMetrics(execution_time_ms=t, remaining_noise_budget=n),
    )


def test_pareto_filter_drops_dominated():
    a = _c("a", t=100, n=20)
    b = _c("b", t=200, n=10)  # dominated by a (slower AND less budget)
    c = _c("c", t=80, n=15)   # better time than a, worse budget
    front = pareto_filter([a, b, c])
    names = {x.expression for x in front.candidates}
    assert names == {"a", "c"}


def test_pareto_filter_drops_candidates_with_missing_metrics():
    a = _c("a", t=100, n=20)
    bad = Candidate(expression="bad", config=ConfigSpec(), source="test", error="boom")
    front = pareto_filter([a, bad])
    assert [x.expression for x in front.candidates] == ["a"]


def test_pick_best_prefers_non_regression_on_noise_budget():
    baseline = _c("base", t=100, n=20)
    faster_less_budget = _c("fast", t=50, n=15)  # faster, regresses noise
    same_budget_faster = _c("safe", t=90, n=20)  # faster AND same budget
    best = pick_best([baseline, faster_less_budget, same_budget_faster], baseline)
    assert best.expression == "safe"


def test_pick_best_falls_back_when_no_viable_candidate():
    baseline = _c("base", t=100, n=20)
    regressor = _c("r", t=200, n=5)
    best = pick_best([baseline, regressor], baseline)
    # Only baseline preserves the budget, so it must remain the best.
    assert best.expression == "base"


def test_rank_by_time_sorts_ascending():
    ranked = rank_by_time([_c("a", 100, 10), _c("b", 50, 5), _c("c", 75, 20)])
    assert [r.expression for r in ranked] == ["b", "c", "a"]
