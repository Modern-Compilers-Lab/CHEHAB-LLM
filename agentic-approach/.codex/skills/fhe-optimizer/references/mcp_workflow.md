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

Ranking in actual mode:

1. Minimize `multiplicative_depth` and `weighted_proxy_cost` (the two objectives).
2. Use `execution_time_ms` as a secondary validation signal for finalist ranking.
3. Treat `remaining_noise_budget` as a validity gate: reject or penalize
   candidates where the budget is exhausted.

For noisy benchmarks, use repeated measurements:

1. Run one warmup call per finalist.
2. Run 3-5 measured calls per finalist.
3. If you use `chehab.run_veclang_expression_repeated`, each call yields a
   mean runtime (`he_metrics_mean.execution_time_ms`) across internal repeats;
   rank finalists by the median of those per-call means.
4. Prefer "no change" when runtime differences are within a small noise band
   (for example <= 3%).

## Estimated-Metric Evaluation

When runtime is expensive, rank candidates with local proxy metrics:

1. `multiplicative_depth` (lower is better)
2. `weighted_proxy_cost` (lower is better — captures multiplications, rotations, and
   the pt-ct distinction; see references/metrics.md for the weight table)

Then run actual MCP execution on top candidates (usually top 2-3) before final recommendation.
If you run an actual check, use only
`chehab.run_veclang_expression` or `chehab.run_veclang_expression_repeated`.

## Mode Selection Heuristic

Use actual mode when:

- expected runtime per candidate is short (for example <= 60-120 seconds), or
- candidate count is small.

Use estimated mode when:

- runtime per candidate is high, or
- candidate set is large.

Always perform at least one final actual check if feasible.

## Output Constraints

The output JSON schema is defined in SKILL.md. Two reminders for MCP runs:

- Do not add fields beyond those in the `lite-1.0` schema.
- If final output layout differs from baseline, state that in `think`.
