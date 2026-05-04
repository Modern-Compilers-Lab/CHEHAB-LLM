---
name: matrix_mul_3
type: benchmark
description: Offline-generated description of the matrix_mul_3 benchmark
benchmarks:
- matrix_mul_3
evidence_count: 1
author: benchmark_describer
---

## What this benchmark computes

This benchmark computes a 3x3 matrix-matrix product `C = A · B` and
flattens the resulting 3x3 matrix into a single 9-lane output vector.
Each of the 9 output positions is an inner product of one row of `A`
with one column of `B`, i.e. a sum of 3 element-wise scalar products.

## Structural call-outs

- 9 independent dot-products of length 3, packed into one `Vec` of
  width 9.
- Dominant ops: 27 scalar multiplications and 18 additions; no
  non-linear ops.
- Arithmetic depth is shallow: multiplications all at depth 1,
  followed by left-leaning chains of depth 2 per output lane.
- Highly regular outer-product structure: row-`i` × column-`j` for
  every `(i,j)` in [0,3) x [0,3).
- All operands are scalar inputs — no nested arithmetic blocking
  vectorisation.

## Optimisation hints

- Pack the 3 columns of A as broadcast vectors and the 3 rows of B as
  tiled vectors, replacing the 27 scalar multiplications with 3
  `VecMul` operations followed by 2 `VecAdd` reductions
  (matrix-mul outer-product unrolling).
- Hoist the shared `a_i_k` entries that are reused across multiple
  output lanes to avoid re-packing.
- Re-balance the per-lane `+` chains into shallower trees if
  vectorisation is partial — left-leaning chains add unnecessary
  multiplicative depth concerns under FHE noise budgets.
