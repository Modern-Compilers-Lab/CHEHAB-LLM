---
name: matrix_mul_8
type: benchmark
description: Offline-generated description of the matrix_mul_8 benchmark
benchmarks:
- matrix_mul_8
evidence_count: 1
author: benchmark_describer
---

## What this benchmark computes

This benchmark computes an 8x8 matrix-matrix product `C = A · B` and
flattens the 8x8 result into a 64-lane output vector. Each of the 64
output positions is the inner product of one row of `A` with one
column of `B`, summed over an inner index of length 8.

## Structural call-outs

- 64 independent dot-products of length 8, packed into one `Vec` of
  width 64.
- Dominant ops: 512 scalar multiplications and 448 additions.
- Arithmetic depth: multiplications all at depth 1, then a balanced
  binary reduction tree of depth 3 per lane (`(+ (+ (+ . .) (+ . .))
  (+ (+ . .) (+ . .)))`).
- Power-of-two width 64 vectorises cleanly under SIMD packing.
- Strong outer-product structure: shared `a_i_k` entries repeat 8
  times across output lanes per `k`, ideal for broadcast-and-multiply.

## Optimisation hints

- Apply the matrix-mul outer-product unrolling: 8 `VecMul`s on
  column-broadcast / row-tiled vector packings, reduced by 7
  `VecAdd`s. Replaces 512 scalar muls with 8 SIMD muls.
- Consider diagonal (Halevi-Shoup) packing of B so the full product
  becomes 8 `VecMul`s plus a rotate-and-accumulate chain of length 8
  — the dominant scheme for medium-large square matrix-vector
  products in FHE.
- The seed uses a balanced binary reduction tree per lane; preserve
  that shape under any vectorised rewrite to keep multiplicative
  depth at log2(8) = 3.
- Hoist the shared row vectors of A into broadcast ciphertexts that
  are reused across all 8 output positions per row block.
- Use `VecAddRot` log-depth reductions over the packed product
  vectors when the SIMD layout permits.
