---
name: vecadd_chain_tree_balance
type: pattern
description: Rebalance a left-leaning VecAdd reduction chain into a balanced binary
  tree to shrink expression depth and enable parallel addition scheduling without
  affecting mul_depth.
benchmarks:
- matrix_mul_5
best_execution_time_ms: 984.83
evidence_count: 2
author: curator
---

## Description
A long left-associative chain `(VecAdd (VecAdd (VecAdd ... t0 t1) t2) t3 ...)` has depth O(K) but the sum is associative, so the same K terms can be combined as a balanced binary tree of depth O(log K). Under FHE costing this leaves the multiplicative depth and the total number of VecAdd/VecMul ops untouched, but the additive depth (and therefore the latency/critical path) drops, usually yielding measurable runtime wins.

## When it applies
- The root is a VecAdd (or any other associative reduction operator) whose left child is itself a chain of the same operator.
- All leaves of the chain are independent (no shared mutable state / rotation dependencies that force serialisation).
- mul_depth and weighted_cost stay fixed — the rewrite is a pure depth reduction, so it is safe whenever the cost model rewards shallower additive critical paths.
- Particularly effective after a matrix/inner-product vectorisation step has produced K VecMul terms summed by a linear chain.

## Example transformation
Before (depth 5 over 5 products):
```
(VecAdd (VecAdd (VecAdd (VecAdd m0 m1) m2) m3) m4)
```
After (depth 3, balanced):
```
(VecAdd (VecAdd m0 m1)
        (VecAdd m2 (VecAdd m3 m4)))
```
More generally, split the K operands roughly in half and recurse: `balance([m0..mK-1]) = VecAdd(balance(left_half), balance(right_half))`.
## Evidence — 2026-05-04T21:03:04Z
Benchmark: `matrix_mul_5`  ·  execution_time_ms = 1260.19

> The child simply rebalances the left-leaning VecAdd chain of 5 partial products into a balanced binary tree — exactly the existing vecadd_chain_tree_balance pattern.
On matrix_mul_5, rebalancing the left-leaning 5-term VecAdd chain ((((t0+t1)+t2)+t3)+t4) into a balanced tree ((t0+t1) + ((t2+t3)+t4)) reduced execution time from 1469.41ms to 1260.19ms (14.24% speedup). Confirms the pattern generalises to 5-term reductions arising from K=5 matrix multiplication partial-product accumulation.
