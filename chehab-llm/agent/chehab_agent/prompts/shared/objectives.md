# Objectives and acceptance rules

Every candidate is judged on the two objectives defined in
[cost_model.md](cost_model.md):

1. `multiplicative_depth` (minimise)
2. `weighted_proxy_cost` (minimise)

## Acceptance rule

- A candidate that improves at least one objective **without worsening**
  the other is accepted.
- A candidate that improves **both** strictly dominates the baseline.
- A candidate that worsens both is rejected outright.
- A candidate that trades depth for cost (or vice versa) is retained if
  both fall inside the Pareto-non-dominated set.

## Validity gate (hard fail)

A candidate is rejected *regardless of its objective scores* if any of:

- Verification rejects it (parse / random testing / SMT / polynomial
  canonicalization) - see [verification_stack.md](verification_stack.md).
- Measured `remaining_noise_budget <= 0` (execution failure).
- Measured `remaining_noise_budget` is meaningfully below baseline AND
  execution time is not at least 30% faster.

## Noise band (measurement discipline)

When two candidates' `execution_time_ms` differ by less than ~3%, treat
them as tied on runtime. Use static `weighted_proxy_cost` as the
tiebreaker; if still tied, prefer the baseline (no change). "Wins" inside
this band are typically measurement noise, not real.

## When to return nothing / pick the baseline

- The proposer MUST return an empty list when it cannot produce a
  rewrite that plausibly improves at least one objective.
- The selector MUST return the baseline (`choice_index = 0`) when no
  verified candidate dominates it on any dimension.
- Guessing is not rewarded. A measured "no change" beats an unverified
  rewrite.
