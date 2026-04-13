# FHE Optimization Metrics

## Expression Metrics

### multiplicative_depth

Maximum number of multiplication nodes (`*`, `VecMul`, `VecMulRot`) on any
path from a leaf to the root.

**Why it matters:** In FHE, each multiplication consumes noise budget. The
multiplicative depth determines the minimum encryption parameters needed,
directly affecting performance. Reducing multiplicative depth is almost always
the highest priority.

### expression_depth

Maximum tree depth of the expression (counting all operator types).
Leaves have depth **1**, so a single variable has depth 1.

**Why it matters:** Deeper trees generally mean longer computation chains.
Shallower trees can enable more parallelism in encrypted execution.

### total_operations

Count of all operator nodes (any node with children), including `Vec` and
vector ops.

**Why it matters:** Fewer operations mean less encrypted computation time.
However, this is lower priority than depth metrics — a vectorized expression
may have more nodes but execute faster due to SIMD batching.

### operation_counts

Per-operator breakdown. Example:

```json
{
  "+": 12, "*": 4, "-": 2, "<<": 1,
  "Vec": 3, "VecAdd": 2, "VecMul": 1, "VecAddRot": 1
}
```

## Metric Priority

For comparing candidates, use this fixed order:

1. **multiplicative_depth** (lower is better)
2. **total_operations** (lower is better)
3. **expression_depth** (lower is better)

Compare lexicographically: only move to the next metric if the current one is
tied.

## Weighted Proxy Cost (Runtime-Oriented Tie-Break)

When depth is tied and many candidates look similar in raw op counts, use a
weighted proxy to better reflect HE runtime differences:

- scalar `*`, `+`, `-` are high-cost
- vector `VecAdd` / `VecMinus` / `VecNeg` are low-cost
- `VecMul` is moderate/high-cost
- layout conversion operations add movement overhead

In this skill, use weighted proxy only as a tie-break under equal
`multiplicative_depth` (or equal first two lexicographic metrics), not as a
replacement for depth-first priority.

In actual mode, rank by:

1. `execution_time_ms`
2. `remaining_noise_budget` (threshold constraint if provided)
3. Proxy metrics above for tie-breaks
4. Weighted proxy cost as final tie-break

## Interpreting Tradeoffs

1. A transformation that increases `total_operations` but reduces `multiplicative_depth`
   is almost always an improvement — take it.
2. Vectorization may increase node count but enables SIMD execution, which
   reduces actual runtime. Prefer vectorization when multiplicative depth does
   not worsen.
3. Temporary regressions in `expression_depth` or `total_operations` can be
   worthwhile if they set up a follow-up improvement that reduces
   `multiplicative_depth`.
4. Seed-like transformations (e.g., identity padding) appear to worsen metrics
   locally but can enable vectorization in subsequent steps.
5. Layout-changing rewrites are valid candidates. Do not penalize layout changes
   directly; penalize only measured or proxy cost regressions.

## Search-Space Efficiency Heuristics

Use bounded, diversity-aware search rather than a single greedy path:

1. Maintain 4-8 active candidates per round.
2. Generate 4-12 expansions per candidate (mix algebraic + vector/layout
   transformations).
3. Deduplicate by canonical expression string.
4. Drop candidates that are worse on all tracked metrics than another candidate.
5. Run actual HE checks on top 2-3 candidates per round.
6. Stop when no frontier improvement appears for 2-3 rounds.

## Delta Reporting

Report deltas relative to both:

- **Current state** — how this step changed things
- **Baseline** — cumulative improvement from the original input

## See Also

1. [../SKILL.md](../SKILL.md)
2. [data_layout.md](data_layout.md)
3. [verification_contracts.md](verification_contracts.md)
4. [mcp_workflow.md](mcp_workflow.md)
