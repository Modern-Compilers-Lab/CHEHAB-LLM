---
name: matrix_mul_5
type: benchmark
description: Offline-generated description of the matrix_mul_5 benchmark
benchmarks:
- matrix_mul_5
evidence_count: 1
author: benchmark_describer
---

## What this benchmark computes

This benchmark computes a 5x5 matrix-matrix product `C = A · B` and
flattens the 5x5 result into a 25-lane output vector. Each of the 25
output positions is the inner product of one row of `A` with one
column of `B`, summed over an inner index of length 5.

## Structural call-outs

- 25 independent dot-products of length 5, packed into one `Vec` of
  width 25.
- Dominant ops: 125 scalar multiplications and 100 additions.
- Arithmetic depth is shallow: multiplications at depth 1, then a
  per-lane reduction tree of depth 3 (left-leaning `((a+b)+(c+d+e))`
  pattern in the seed).
- Width-25 doesn't fit a power-of-two SIMD slot evenly; vectorisation
  schemes need to handle the awkward width either by padding to 32
  lanes or by splitting into smaller sub-products.
- Same outer-product structure as smaller matrix_mul sizes.

## Optimisation hints

- Apply the matrix-mul outer-product unrolling: 5 `VecMul`s on
  column-broadcast / row-tiled vectors, reduced by 4 `VecAdd`s.
  Replaces 125 scalar muls with 5 SIMD muls.
- The non-power-of-two width may trigger lane-padding overhead;
  diagonal (Halevi-Shoup) packing of B can be more efficient at this
  size when the slot count is 32 or 64.
- Re-balance the asymmetric `((a+b)+(c+d+e))` reduction trees into
  shallower binary trees of depth 3 to reduce multiplicative-depth
  pressure on the noise budget.
- Pre-vectorise A as a 5x5-tile broadcast pattern that aligns with
  the column-major layout of B.
