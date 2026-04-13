# Verification Contracts for Layout-Changing Rewrites

This reference defines when and how to use adapter-based contracts for
equivalence checking in layout optimization.

Read after:

1. [data_layout.md](data_layout.md)
2. [veclang_spec.md](veclang_spec.md)

## 1) Why Contracts Are Needed

Layout optimization can change lane order, grouping, or observed shape while
preserving benchmark-level semantics.

Strict lane-by-lane equality can reject valid layout transformations.
Contracts define the allowed observation relation explicitly.

## 2) Contract Types Used by This Skill

1. `strict_contract()`:
   - identity vs identity
   - requires same width and lane-wise equality.
2. `input_projection_contract()`:
   - applies `identity` on the left and `input_projection` on the right
   - requires `left_width <= right_width`
   - resolves to `N = left_width`
   - compares the full left output against the first `N` lanes of the right output.

## 3) Contract Selection Policy (Mandatory Order)

1. Start with `strict`.
2. Expand only to benchmark-justified contracts.
3. Never use weaker contracts without explicit observation semantics.

If no allowed contract proves equivalence, reject candidate.

## 4) Safety Rules

1. `inconclusive` is not proof.
2. Treat `left_width > right_width` as a contract error.
3. Do not use `input_projection_contract()` unless benchmark semantics genuinely ignore lanes beyond the input-size prefix.
4. Record selected contract and failed candidates in `think`.

## 5) Example: Prefix-Projection Success

Case:

1. `strict` is invalid because the optimized expression returns more lanes.
2. `input_projection` proved because the optimized output matches the original output on its first `N` lanes.

This is valid only when benchmark semantics permit projecting the wider
output back to the original observed width.

## 6) Runtime Coupling

Contract proof is necessary but not sufficient.
Final acceptance also requires runtime/noise checks with fixed evaluation
context.

See [mcp_workflow.md](mcp_workflow.md) and [metrics.md](metrics.md).

## See Also

1. [../SKILL.md](../SKILL.md)
2. [data_layout.md](data_layout.md)
3. [veclang_spec.md](veclang_spec.md)
4. [mcp_workflow.md](mcp_workflow.md)
