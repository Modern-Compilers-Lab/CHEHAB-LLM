# FHE Optimization Metrics

## Two Objectives (Both Minimised)

### Objective 1: multiplicative_depth

Maximum number of multiplication nodes (`*`, `VecMul`, `VecMulRot`) on any
path from a leaf to the root.

**Why it matters:** In FHE, each multiplication consumes noise budget. The
multiplicative depth determines the minimum encryption parameters needed,
directly affecting performance. A depth reduction from 3 to 2 can mean
2-4x smaller parameters and proportionally faster execution of every operation.

### Objective 2: weighted_proxy_cost

FHE-calibrated proxy for actual execution time. Sums per-operation weights
calibrated from SEAL BFV benchmarks:

| Operation | Weight | FHE reality |
| --- | --- | --- |
| `+`, `-`, `VecAdd`, `VecMinus`, `VecNeg` | **1** | Polynomial addition — cheapest |
| `*`, `VecMul` (ct x ct) | **200** | Polynomial multiplication + relinearization |
| `*`, `VecMul` (x constant) | **15** | `multiply_plain` — no relinearization |
| `<<` | **150** | Key switching — comparable to multiplication |
| `VecAddRot`, `VecMinusRot` | **151** | Rotation + addition |
| `VecMulRot` (ct x ct) | **350** | Rotation + multiplication |
| `Vec` | **0** | Plaintext packing (setup cost) |

Key insights:

- **Scalar and vector additions cost the same** (`+` and `VecAdd` both compile
  to `evaluator.add()` in SEAL).
- **Multiplications are 200x more expensive than additions.** Removing one
  multiplication is worth removing 200 additions.
- **Rotations are 150x more expensive than additions** and comparable to
  multiplications. Do not add rotations to save additions.
- **Multiplying by a constant is 13x cheaper** than multiplying two encrypted
  values (no relinearization needed).
- **Rotation amount does not affect cost:** `(<< v 1)` and `(<< v 100)` cost
  the same — one key-switching operation.

## Supporting Metrics

### expression_depth

Maximum tree depth of the expression (counting all operator types).
Leaves have depth **1**, so a single variable has depth 1.

### total_operations

Count of all operator nodes (any node with children), including `Vec` and
vector ops.

### operation_counts

Per-operator breakdown. Example:

```json
{
  "+": 12, "*": 4, "-": 2, "<<": 1,
  "Vec": 3, "VecAdd": 2, "VecMul": 1, "VecAddRot": 1
}
```

### rotation_count

Count of rotation-like operators (`<<`, `VecAddRot`, `VecMinusRot`, `VecMulRot`).

## Metric Priority

For comparing candidates when actual execution is unavailable:

1. **multiplicative_depth** (lower is better) — highest priority
2. **weighted_proxy_cost** (lower is better) — FHE-calibrated cost

A candidate that improves one objective without worsening the other is always
better. A candidate that improves both dominates and replaces weaker solutions.
Trade-offs (better on one, worse on the other) should both be kept alive.

In actual mode, rank by:

1. `execution_time_ms`
2. `remaining_noise_budget` (threshold constraint if provided)
3. Proxy metrics above for tie-breaks

## Interpreting Tradeoffs

1. A transformation that increases `total_operations` but reduces `multiplicative_depth`
   is almost always an improvement — take it.
2. A transformation that removes multiplications (weight 200) or rotations (weight 150)
   at the expense of adding additions (weight 1) is a clear win on weighted cost.
3. Multiplying by a constant (weight 15) is much cheaper than multiplying two
   ciphertexts (weight 200). Restructuring to expose constant operands helps.
4. Temporary regressions in `expression_depth` or `total_operations` can be
   worthwhile if they set up a follow-up improvement that reduces
   `multiplicative_depth`.
5. Layout-changing rewrites are valid candidates. Do not penalize layout changes
   directly; penalize only measured or proxy cost regressions.

## Search-Space Efficiency Heuristics

Use bounded, diversity-aware search rather than a single greedy path:

1. Maintain 4-8 active candidates per round.
2. Generate 4-12 expansions per candidate (mix algebraic + vector/layout
   transformations).
3. Deduplicate by canonical expression string.
4. Drop candidates that are worse on BOTH tracked objectives than another candidate.
5. Run actual HE checks on top 2-3 candidates per round.
6. Stop when no frontier improvement appears for 2-3 rounds.

## Delta Reporting

Report deltas relative to both:

- **Current state** — how this step changed things
- **Baseline** — cumulative improvement from the original input
