---
pattern_name: matrix_multiply_partial_vec
description: >-
  Matrix-vector and small matrix-matrix products benefit from the "diagonal"
  (Halevi-Shoup) trick: pack each diagonal of the matrix into a ciphertext,
  multiply elementwise against rotated copies of the input vector, and sum.
  The resulting expression is depth-1 in ct×ct multiplication even though
  the matrix dimension is in the inner dot.
detection:
  keywords:
    - "VecMul"
    - "<<"
    - "VecAdd"
  regex:
    - pattern: '\(VecMulRot\s'
      description: "fused multiply-then-rotate on a diagonal-packed matrix"
      weight: 1.0
    - pattern: '\(VecMul\s+\(Vec\s+[^)]+\)\s+\(<<'
      description: "ciphertext × rotated-ciphertext (diagonal slice)"
      weight: 1.0
    - pattern: '\(\+.*\(\+.*\(\+'
      description: "n-way reduction over diagonals"
      weight: 0.3
example_benchmark: matrix_mul_3
example_score: 81.0
applies_when: >-
  The reference expression computes M × v or a small M1 × M2 with M of size
  n x n and n modest (≤ 8). Good fit whenever the input is already a SIMD
  vector and the matrix can be packed row-major into diagonals.
does_not_apply_when: >-
  Matrix dimension exceeds one SIMD ciphertext width, or the matrix is sparse
  enough that the dense-diagonal cost dominates a direct scalar sum.
tags:
  - matrix_multiply
  - diagonal_packing
  - rotation_fusion
---

## Optimal structure template

```veclang
(VecAdd (VecMulRot (Vec diag0) (Vec v) 0)
        (VecAdd (VecMulRot (Vec diag1) (Vec v) 1)
                (VecMulRot (Vec diag2) (Vec v) 2)))
```

## Notes

Emit one `VecMulRot` per diagonal (`diag_i` holds the i-th diagonal, the
third argument is the corresponding rotation offset). All multiplications
are depth 1; the outer `VecAdd` chain is a straight reduction. Prefer
left-associative reduction - depth stays 1 in any case, and the compiler
does not have to re-balance.
