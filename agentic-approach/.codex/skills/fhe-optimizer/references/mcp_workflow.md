# MCP Workflow Reference

## Required CHEHAB MCP Tool Order

Use this order when evaluating VecLang expressions with real HE execution:

1. `tools/list`
2. `chehab.configure_build`
3. `chehab.build`
4. `chehab.run_veclang_expression`

Call `chehab.configure_build` and `chehab.build` once per session unless build configuration changes.

## Actual-Metric Evaluation

Use `chehab.run_veclang_expression` and read:

- `he_metrics.execution_time_ms`
- `he_metrics.remaining_noise_budget`

Recommended ranking in actual mode:

1. Lower `execution_time_ms`
2. Keep `remaining_noise_budget` above required threshold (if provided)
3. Tie-break with proxy metrics (`multiplicative_depth`, operation counts)

## Estimated-Metric Evaluation

When runtime is expensive, rank candidates with local proxy metrics:

1. `multiplicative_depth`
2. `total_operations`
3. `expression_depth`
4. expensive op counts (`*`, rotations)

Then run actual MCP execution on top candidates (usually top 1-3) before final recommendation.

## Mode Selection Heuristic

Use actual mode when:

- expected runtime per candidate is short (for example <= 60-120 seconds), or
- candidate count is small.

Use estimated mode when:

- runtime per candidate is high, or
- candidate set is large.

Always perform at least one final actual check if feasible.
