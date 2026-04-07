# MCP Workflow Reference

## Execution-Tool MCP Policy

For the `fhe-optimizer` skill, use only these CHEHAB MCP tools:

1. `chehab.run_veclang_expression`
2. `chehab.run_veclang_expression_repeated`

Do not call other MCP tools in this workflow, including:

- `tools/list`
- `chehab.configure_build`
- `chehab.build`
- `chehab.compile_benchmark`
- `chehab.egraph_optimize`
- any other `chehab.*` tool not listed above

## Evaluation Context Calibration

When calling `chehab.run_veclang_expression` or
`chehab.run_veclang_expression_repeated`, keep runtime context consistent.

Keep execution context fixed across compared candidates:

1. Same `vector_width`
2. Same `input_slot_count`
3. Same input policy (`default_input_value` or explicit `input_values`)

Use self-contained calibration, not benchmark-name suffix heuristics:

1. Set `input_slot_count` from the input-symbol semantics visible in the prompt
   or expression:
   - if symbols like `in_<row>_<col>`, `v_i`, or similar each denote one
     logical scalar input, use `input_slot_count = 1`
   - only use `input_slot_count > 1` when the prompt explicitly states that
     each symbol already carries packed lanes or provides per-symbol slot
     vectors
2. Set `vector_width` from explicit task context or expression semantics, then
   keep it fixed for baseline and all candidate evaluations in the same run.
3. Never infer `input_slot_count` from a trailing benchmark suffix like `_<N>`.
4. Pass the same `default_input_value` (or explicit `input_values`) for all
   candidates in the same comparison.
5. Do not compare candidates evaluated under different `input_slot_count`,
   `vector_width`, or input settings.

## Actual-Metric Evaluation

Use one of:

- `chehab.run_veclang_expression`: read `he_metrics.execution_time_ms` and
  `he_metrics.remaining_noise_budget`
- `chehab.run_veclang_expression_repeated`: read
  `he_metrics_mean.execution_time_ms` and
  `he_metrics_mean.remaining_noise_budget`

If `remaining_noise_budget` is missing, treat it as unknown rather than as an
automatic failure.

Recommended ranking in actual mode:

1. Lower `execution_time_ms`
2. Keep `remaining_noise_budget` above required threshold (if provided)
3. Tie-break with proxy metrics (`multiplicative_depth`, `weighted_proxy_cost`)

For noisy benchmarks, use repeated measurements:

1. Run one warmup call per finalist.
2. Run 3-5 measured calls per finalist.
3. Rank by median `execution_time_ms` (not a single run).
4. Prefer "no change" when runtime differences are within a small noise band
   (for example <= 3%).

Layout preservation is not required by default. If a layout-changing candidate
is faster and acceptable for the task, it is preferred.

## Estimated-Metric Evaluation

When runtime is expensive, rank candidates with local proxy metrics:

1. `multiplicative_depth` (lower is better)
2. `weighted_proxy_cost` (lower is better — captures multiplications, rotations, and
   the pt-ct distinction; see references/metrics.md for the weight table)

A candidate that improves one objective without worsening the other is always
better. Keep both sides of a trade-off alive until actual execution arbitrates.

Then run actual MCP execution on top candidates (usually top 2-3) before final recommendation.
If you run an actual check, use only
`chehab.run_veclang_expression` or `chehab.run_veclang_expression_repeated`.

## Smart Multi-Candidate Search

Recommended strategy:

1. Start from baseline plus a small diverse seed set.
2. Keep a bounded active set (4-8 candidates).
3. For each candidate, generate mixed rewrite classes:
   - algebraic reassociation/distribution/factoring
   - vectorization/fusion rewrites
   - layout-changing rewrites (packing, rotations, lane regrouping)
4. Rank with estimated metrics and keep only non-dominated candidates.
5. Run actual checks only for top 2-3 candidates each round.
6. Continue until plateau (no improvement for 2-3 rounds) or budget limit.

This balances exploration breadth with runtime cost.

## Mode Selection Heuristic

Use actual mode when:

- expected runtime per candidate is short (for example <= 60-120 seconds), or
- candidate count is small.

Use estimated mode when:

- runtime per candidate is high, or
- candidate set is large.

Always perform at least one final actual check if feasible.

## Reporting Rule

For the lite schema used by this skill:

- Do not emit legacy fields such as `mcp_tools_used` or `equivalence_report`.
- Keep rationale in `think` only.

When output layout differs from baseline, include that fact explicitly in
`think`.
