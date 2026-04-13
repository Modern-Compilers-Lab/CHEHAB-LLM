# Execution Workflow Reference

## Execution Tool Policy

For this skill, use only the local VecLang execution tools in
`tools/veclang_execution.py`:

1. `run_veclang_expression`
2. `run_veclang_expression_repeated`

Do not call CHEHAB MCP execution tools in this workflow.

## Evaluation Context Calibration

When calling `run_veclang_expression` or `run_veclang_expression_repeated`,
keep runtime context consistent.

Use this deterministic calibration order:

1. Choose `input_slot_count`:
   - Use only prompt-visible semantics and expression structure.
   - If symbols like `in_<row>_<col>`, `v_i`, or similar each denote one logical
     scalar input, use `input_slot_count = 1`.
   - If the prompt explicitly says that each symbol already represents packed
     slots or gives per-symbol slot vectors, use that stated slot count.
   - `tree_<regime>-<depth>_poly` style singleton-input benchmarks also use
     `input_slot_count = 1`.
   - Never set `input_slot_count` from a trailing benchmark suffix alone.
2. `run_veclang_expression` defaults `input_slot_count` to `1` and auto-infers
   `vector_width` from the expression. Only pass `vector_width` explicitly when
   the task states a specific window/subvector width.
3. Keep `vector_width` fixed for baseline and all candidate evaluations in the same run.
4. Remember that in the direct VecLang runner, the seed IO/header uses
   `input_slot_count` while the vectorized-code footer uses `vector_width`;
   later compiler adaptation may set the effective runtime/function slot count
   from the footer width.
5. Pass the same `default_input_value` (or explicit `input_values`) for all
   candidates in the same comparison.
6. Do not compare candidates evaluated under different `input_slot_count`,
   `vector_width`, or input settings.

## Actual-Metric Evaluation

Use one of:

- `run_veclang_expression`: read `he_metrics.execution_time_ms` and
  `he_metrics.remaining_noise_budget`
- `run_veclang_expression_repeated`: read
  `he_metrics_mean.execution_time_ms` and
  `he_metrics_mean.remaining_noise_budget`

Recommended ranking in actual mode:

1. Lower `execution_time_ms`
2. Keep `remaining_noise_budget` above required threshold (if provided)
3. Tie-break with proxy metrics (`multiplicative_depth`, operation counts)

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

1. `multiplicative_depth`
2. `total_operations`
3. `expression_depth`
4. expensive op counts (`*`, rotations)

Then run actual execution on top candidates (usually top 2-3) before final recommendation.
If you run an actual check, use only
`run_veclang_expression` or `run_veclang_expression_repeated`.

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

## See Also

1. [../SKILL.md](../SKILL.md)
2. [data_layout.md](data_layout.md)
3. [verification_contracts.md](verification_contracts.md)
4. [metrics.md](metrics.md)
