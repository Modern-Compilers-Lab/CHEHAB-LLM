---
name: mat_vec_outer_product_broadcast
type: pattern
description: Vectorize matrix-product expressions by packing column-broadcast and
  row-tiled scalars into VecMul + VecAdd reductions, replacing the scalar inner-product
  chain with K SIMD multiplications.
benchmarks:
- matrix_mul_3
- matrix_mul_4
best_execution_time_ms: 457.79566666666665
evidence_count: 8
author: curator
---

## Description

A nested-scalar matrix or matrix-vector product of the form
``output[i,j] = sum_k A[i,k] * B[k,j]`` can be rewritten as ``K``
``VecMul`` operations on tile-packed vectors, reduced by ``K-1``
``VecAdd`` operations. Each ``VecMul`` captures one ``k`` slice:

- The A-operand is the ``k``-th column of ``A``, with each entry
  broadcast across the row width.
- The B-operand is the ``k``-th row of ``B``, tiled across the column
  width so it aligns with the broadcast A-entries.

The output of each ``VecMul`` is a vector of all ``A[i,k] * B[k,j]``
products for that ``k``, laid out in the same order as the desired
output positions. ``VecAdd`` reduces across ``k`` to produce the final
flat output vector.

## When it applies

- The expression is a flat sum of products of scalar matrix entries
  with regular ``a_i_k * b_k_j`` index structure summed over a single
  inner index ``k``.
- All entries of the output vector compute the same shape of inner
  product (i.e., a matrix-matrix or matrix-vector product, not an
  irregular per-lane formula).
- The packed vector width fits in a single ``Vec`` literal under the
  configured SIMD slot count.
- Operands are scalar inputs of the form ``a_i_k`` and ``b_k_j``; no
  nested arithmetic that would force separate per-lane evaluation
  before vectorisation.

## Example transformation

**Before** (3x3 matrix product, scalar form):

```
(Vec
  ( + ( + ( * a_0_0 b_0_0 ) ( * a_0_1 b_1_0 ) ) ( * a_0_2 b_2_0 ) )
  ( + ( + ( * a_0_0 b_0_1 ) ( * a_0_1 b_1_1 ) ) ( * a_0_2 b_2_1 ) )
  ( + ( + ( * a_0_0 b_0_2 ) ( * a_0_1 b_1_2 ) ) ( * a_0_2 b_2_2 ) )
  ( + ( + ( * a_1_0 b_0_0 ) ( * a_1_1 b_1_0 ) ) ( * a_1_2 b_2_0 ) )
  ; ... 5 more output positions
)
```

**After** (vectorised via outer-product unrolling):

```
(VecAdd
  (VecAdd
    (VecMul
      (Vec a_0_0 a_0_0 a_0_0 a_1_0 a_1_0 a_1_0 a_2_0 a_2_0 a_2_0)
      (Vec b_0_0 b_0_1 b_0_2 b_0_0 b_0_1 b_0_2 b_0_0 b_0_1 b_0_2))
    (VecMul
      (Vec a_0_1 a_0_1 a_0_1 a_1_1 a_1_1 a_1_1 a_2_1 a_2_1 a_2_1)
      (Vec b_1_0 b_1_1 b_1_2 b_1_0 b_1_1 b_1_2 b_1_0 b_1_1 b_1_2)))
  (VecMul
    (Vec a_0_2 a_0_2 a_0_2 a_1_2 a_1_2 a_1_2 a_2_2 a_2_2 a_2_2)
    (Vec b_2_0 b_2_1 b_2_2 b_2_0 b_2_1 b_2_2 b_2_0 b_2_1 b_2_2)))
```

**Why this is cheaper.** The 27 scalar ``*`` operations collapse to 3
``VecMul`` (per-lane SIMD amortisation of multiplicative cost). The
deep ``+``-chain becomes ``K-1`` shallow ``VecAdd`` reductions.

**Generalisation.** The K columns of A and K rows of B yield K
``VecMul`` terms regardless of matrix size, so the same rewrite
template applies to larger products by extending the broadcast/tile
patterns.
## Evidence — 2026-05-03T11:30:00Z
Benchmark: `matrix_mul_3`  ·  execution_time_ms = 477.36

> Same outer-product vectorisation template at size 3
Observed on `matrix_mul_3` at iteration 19: parent execution_time 1108 ms, child 477 ms (56.9% improvement). raw_weighted_cost delta -4816, raw_total_ops delta -35.
## Evidence — 2026-05-03T11:30:00Z
Benchmark: `matrix_mul_3`  ·  execution_time_ms = 601.28

> Same outer-product vectorisation template at size 3
Observed on `matrix_mul_3` at iteration 98: parent execution_time 1058 ms, child 601 ms (43.2% improvement). raw_weighted_cost delta -4816, raw_total_ops delta -35.
## Evidence — 2026-05-03T11:30:00Z
Benchmark: `matrix_mul_4`  ·  execution_time_ms = 639.51

> Same outer-product vectorisation template at size 4
Observed on `matrix_mul_4` at iteration 85: parent execution_time 1106 ms, child 640 ms (42.2% improvement). raw_weighted_cost delta -12045, raw_total_ops delta -98.
## Evidence — 2026-05-03T11:30:00Z
Benchmark: `matrix_mul_4`  ·  execution_time_ms = 777.75

> Same outer-product vectorisation template at size 4
Observed on `matrix_mul_4` at iteration 72: parent execution_time 1106 ms, child 778 ms (29.7% improvement). raw_weighted_cost delta -12045, raw_total_ops delta -98.
## Evidence — 2026-05-03T11:30:00Z
Benchmark: `matrix_mul_4`  ·  execution_time_ms = 790.29

> Same outer-product vectorisation template at size 4
Observed on `matrix_mul_4` at iteration 61: parent execution_time 1106 ms, child 790 ms (28.6% improvement). raw_weighted_cost delta -12045, raw_total_ops delta -98.
## Evidence — 2026-05-03T11:30:00Z
Benchmark: `matrix_mul_3`  ·  execution_time_ms = 984.25

> Same outer-product vectorisation template at size 3
Observed on `matrix_mul_3` at iteration 1: parent execution_time 1108 ms, child 984 ms (11.2% improvement). raw_weighted_cost delta -4816, raw_total_ops delta -35.
## Evidence — 2026-05-03T11:30:00Z
Benchmark: `matrix_mul_3`  ·  execution_time_ms = 1007.59

> Same outer-product vectorisation template at size 3
Observed on `matrix_mul_3` at iteration 3: parent execution_time 1108 ms, child 1008 ms (9.1% improvement). raw_weighted_cost delta -4816, raw_total_ops delta -35.
