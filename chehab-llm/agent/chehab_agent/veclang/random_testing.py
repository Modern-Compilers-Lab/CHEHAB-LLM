"""Randomized equivalence testing for VecLang expressions.

Fast, deterministic pre-filter before we invoke SMT. Two expressions are
considered ``probably equivalent`` if they agree on ``num_trials`` random
input assignments drawn from a bounded integer range. Disagreement on any
trial is a definitive non-equivalence proof.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from chehab_agent.veclang.evaluator import EvalError, evaluate
from chehab_agent.veclang.parser import parse_veclang
from chehab_agent.veclang.parser import collect_symbols


@dataclass(frozen=True)
class RandomTestResult:
    equivalent: bool
    trials_run: int
    first_disagreement: dict | None = None
    error: str | None = None


def _symbols_in(expr: str) -> set[str]:
    return collect_symbols(parse_veclang(expr))


def random_equivalence(
    expr_a: str,
    expr_b: str,
    *,
    num_trials: int = 32,
    slot_count: int = 4,
    value_range: tuple[int, int] = (-8, 8),
    seed: int = 0xC4E4A6,
) -> RandomTestResult:
    """Return a ``RandomTestResult`` reporting equivalence on random inputs."""
    try:
        symbols = _symbols_in(expr_a) | _symbols_in(expr_b)
    except Exception as exc:  # noqa: BLE001 — parser errors surface as a single error
        return RandomTestResult(equivalent=False, trials_run=0, error=f"parse error: {exc}")

    rng = random.Random(seed)
    lo, hi = value_range
    for trial in range(num_trials):
        inputs = {
            name: [rng.randint(lo, hi) for _ in range(slot_count)] for name in symbols
        }
        try:
            out_a = evaluate(expr_a, inputs, slot_count=slot_count)
            out_b = evaluate(expr_b, inputs, slot_count=slot_count)
        except EvalError as exc:
            return RandomTestResult(
                equivalent=False,
                trials_run=trial,
                error=f"eval error on trial {trial}: {exc}",
            )
        if out_a != out_b:
            return RandomTestResult(
                equivalent=False,
                trials_run=trial + 1,
                first_disagreement={
                    "inputs": inputs,
                    "out_a": list(out_a),
                    "out_b": list(out_b),
                },
            )
    return RandomTestResult(equivalent=True, trials_run=num_trials)
