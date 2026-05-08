---
name: mat_vec_outer_product_broadcast
type: pattern
description: Vectorize matrix-product expressions by packing column-broadcast and
  row-tiled scalars into VecMul + VecAdd reductions, replacing the scalar inner-product
  chain with K SIMD multiplications.
benchmarks:
- matrix_mul_3
- matrix_mul_4
- matrix_mul_5
best_execution_time_ms: 457.79566666666665
evidence_count: 11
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
## Evidence — 2026-05-04T19:35:56Z
Benchmark: `matrix_mul_5`  ·  execution_time_ms = 1117.70

> Existing mat_vec_outer_product_broadcast pattern exactly describes this K-outer-product SIMD packing of matmul; adding evidence at a new size.
Applied to matrix_mul_5 (5x5 × 5x5 matmul): parent scalar sum-of-products expression (125 scalar ct×ct multiplies) was restructured into 5 VecMul operations over length-25 vectors (one per shared k-index of the inner product) followed by 4 VecAdd reductions. Each VecMul broadcasts a_i_k across the 5 output columns of row i and tiles b_k_j across j=0..4, matching the outer-product-by-k layout. Weighted cost dropped from ~25100 to ~1004 while preserving mul_depth=1. Execution time improved 1252.60ms → 1117.70ms (10.77%). Confirms the pattern generalizes from smaller matmul sizes to 5x5.
## Evidence — 2026-05-04T19:36:27Z
Benchmark: `matrix_mul_5`  ·  execution_time_ms = 956.21

> Same outer-product-broadcast matmul vectorization already captured by existing pattern; adds scaling evidence at K=5.
On matrix_mul_5 (5×5 × 5×5), lifting the scalar inner-product form into 5 `VecMul`s (broadcasting each `a_i_k` five times across rows and tiling `b_k_j` across columns) plus a 4-deep `VecAdd` reduction reduced execution time from 1252.60ms → 956.21ms (23.66% speed-up). Confirms the pattern scales to K=5: the outer-product-over-k decomposition yields exactly K vector multiplies of length N·M regardless of matrix size, keeping `mul_depth` at 1.
## Evidence — 2026-05-04T20:56:53Z
Benchmark: `matrix_mul_5`  ·  execution_time_ms = 1027.70

> The child converts the remaining scalar-multiplication Vec literals (k=3, k=4 slices) into VecMul broadcast+tiled form — exactly the existing mat_vec_outer_product_broadcast pattern, so this is additional evidence rather than a new pattern.
On matrix_mul_5, lifting the last two scalar-`*` Vec literals into proper `VecMul` broadcast/tiled forms (promoting the remaining `(Vec (* a_i_3 b_3_j) ...)` and `(Vec (* a_i_4 b_4_j) ...)` terms to `(VecMul (Vec a_i_3...) (Vec b_3_j...))` and the k=4 counterpart) reduced execution time from 1738.35ms → 1027.70ms (40.88% speed-up). Confirms that every k-slice of the K-reduction should be expressed as a broadcast×tiled `VecMul`, never as a `Vec` of scalar products, even when some slices were already vectorised.
