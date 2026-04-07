# General FHE Optimization Principles

This reference is intentionally compiler-agnostic and focuses on practical
concepts that guide optimization decisions for encrypted computation.

## 1) Why Encrypted Compute Is Expensive

Encrypted arithmetic is slow because each high-level operation expands into
heavier low-level polynomial arithmetic and metadata management. Some operation
types are much more expensive than others, and cost differences can be large.

Practical implication:

- Optimization should prioritize removing the most expensive operation patterns,
  not only reducing total node count.

## 2) The Three Main Cost Drivers

### A. Multiplicative chain length

Long multiplication chains are usually the strongest predictor of both latency
and budget consumption. A shallower multiplication structure often enables
smaller parameters and faster execution.

### B. Data movement overhead

Packing values into lanes improves throughput, but lane alignment and movement
can become expensive. A plan that increases packing while causing excessive lane
movement can be slower overall.

### C. Total work and expensive-op mix

Even with similar depth, two expressions can differ a lot in runtime due to
different counts of expensive operations and movement-heavy patterns.

## 3) Optimization Is a Global Problem

Local rewrites can look beneficial but create expensive downstream alignment or
depth issues. Good results usually come from evaluating the full sequence of
changes, not isolated single-step gains.

Practical implication:

- Prefer multi-step planning and candidate tracking over one-step greedy
  selection.

## 4) Layout Is a Degree of Freedom

When allowed by the task, changing data layout can unlock large gains. Forcing
the original layout may block better schedules.

Practical implication:

- Treat layout choices as optimization variables.
- Preserve original layout only when it is explicitly required by the caller.

## 5) Recommended Search Strategy

Use a bounded multi-candidate search:

1. Keep several active candidates per round.
2. Expand each candidate with diverse rewrites (algebraic, reassociation,
   vector/lane-layout changes).
3. Deduplicate aggressively by canonical form.
4. Prune candidates that are worse on all tracked metrics than another
   available candidate.
5. Run expensive real executions only for top candidates.
6. Stop when improvement plateaus.

This balances exploration quality with search cost.

## 6) Ranking and Decision Rules

When only proxy metrics are available, use two objectives (both minimised):

1. **Multiplicative chain length** — strongest cost predictor; determines parameter sizes.
2. **Weighted execution cost** — captures the mix of expensive operations (multiplications,
   rotations) and cheap ones (additions), weighted by their real FHE cost ratios.

A candidate that improves one objective without worsening the other is always
preferred. When candidates trade off (better depth, worse cost or vice versa),
keep both alive until real execution can arbitrate.

When real execution metrics are available, prioritize:

1. Lower execution time
2. Sufficient remaining budget margin
3. Proxy metrics as tie-breakers

## 7) Equivalence and Safety

Allowing layout changes requires stronger validation discipline:

- Validate semantics, not surface structure.
- If exact proof is unavailable, state confidence level explicitly and explain
  why the candidate is still considered.
- Keep a verified-safe fallback candidate.

## 8) High-Value Heuristics

- Prefer rewrites that reduce deep multiplication bottlenecks.
- Avoid over-packing that creates heavy lane movement.
- Group computations that naturally share aligned operands.
- Reassess candidate quality after each round with both structural and runtime
  signals.

## 9) Practical Conclusion

Strong FHE optimization comes from jointly handling arithmetic structure and
data layout under a budgeted search process. The best candidates are rarely the
ones with only the fewest nodes; they are the ones that balance depth, movement
cost, and measured runtime.
