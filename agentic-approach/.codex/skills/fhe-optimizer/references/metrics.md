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

## Metric Priority (Lexicographic)

For comparing candidates, use this fixed order:

1. **multiplicative_depth** (lower is better)
2. **expression_depth** (lower is better)
3. **total_operations** (lower is better)

Do not use weighted scoring. Compare lexicographically: only move to the next
metric if the current one is tied.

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

## Delta Reporting

Report deltas relative to both:
- **Current state** — how this step changed things
- **Baseline** — cumulative improvement from the original input
