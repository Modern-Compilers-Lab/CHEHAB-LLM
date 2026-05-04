---
name: matrix_mul_16
type: benchmark
description: 1x16 row-vector x 16x16 matrix product packed into a single Vec of width 16.
benchmarks:
- matrix_mul_16
evidence_count: 1
author: benchmark_describer
---

## What this benchmark computes
This benchmark computes a row-vector × matrix product: a single 1×16 row vector `a` is multiplied by a 16×16 matrix `b`, producing a 1×16 result vector. Each of the 16 output lanes is an inner product of the shared `a` row with one column of `b`, i.e. a sum of 16 element-wise products.

## Structural call-outs
- 16 independent dot-products of length 16, packed into one `Vec` of width 16.
- Dominant ops: 256 scalar multiplications and 240 additions; no non-linear ops.
- Arithmetic depth is shallow: multiplications are all at depth 1, followed by a balanced binary reduction tree of depth 4 per lane.
- Strong vectorisable pattern: the `a` row is reused across every output lane (broadcast), while `b` is accessed column-wise — ideal for rotate-and-sum or diagonal-packing schemes.
- Additions form 16 parallel balanced reduction trees of identical shape, highly regular.

## Optimisation hints
- Fold the per-lane balanced `+` trees into `VecAddRot` log-depth reductions over packed product vectors.
- Pre-vectorise the shared `a_0_*` row once (broadcast ciphertext) and reuse across all 16 output lanes rather than re-packing per column.
- Consider a diagonal (Halevi–Shoup) packing of `b` so the full matrix-vector product becomes 16 `VecMul`s plus a single rotate-accumulate chain, eliminating per-column reduction trees.
- Hoist common `(* a_0_k b_k_*)` product vectors so multiplications are shared across output lanes where packing permits.
- Exploit associativity to re-group additions into wider `VecAdd`s before reduction, shrinking ciphertext op count.
