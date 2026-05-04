---
name: matrix_mul_4
type: benchmark
description: Offline-generated description of the matrix_mul_4 benchmark
benchmarks:
- matrix_mul_4
evidence_count: 1
author: benchmark_describer
---

## What this benchmark computes

This benchmark computes a 4x4 matrix-matrix product `C = A · B` and
flattens the 4x4 result into a 16-lane output vector. Each of the 16
output positions is the inner product of one row of `A` with one
column of `B`, summed over an inner index of length 4.

## Structural call-outs

- 16 independent dot-products of length 4, packed into one `Vec` of
  width 16.
- Dominant ops: 64 scalar multiplications and 48 additions; no
  non-linear ops.
- Arithmetic depth is shallow: multiplications at depth 1, then a
  balanced tree of depth 2 per output lane (`(+ (+ . .) (+ . .))`).
- Strong outer-product structure with regular `(i,k,j)` indexing,
  ideal for SIMD packing.

## Optimisation hints

- Apply the matrix-mul outer-product unrolling: 4 `VecMul`s on
  column-broadcast / row-tiled vector packings, reduced by 3
  `VecAdd`s. Replaces 64 scalar muls with 4 SIMD muls.
- The shared `a_i_k` row entries appear 4 times each across output
  lanes; pre-pack them as broadcast vectors to enable hoisting.
- Consider diagonal (Halevi-Shoup) packing of `B` so the full
  product becomes 4 `VecMul`s plus a single rotate-and-accumulate
  chain over the diagonal-packed B.
- Pre-vectorise A as a 4x4-tile broadcast pattern that aligns with
  the column-major layout of B.
