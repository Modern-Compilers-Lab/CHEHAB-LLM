---
pattern_name: 2d_convolution_sum
description: >-
  Two-dimensional convolutions (box blur, Gaussian, Sobel, etc.) over a single
  input vector collapse to a weighted sum of rotated copies of the input. The
  optimal VecLang structure fuses each rotation + multiply-by-scalar + add
  into a single VecAddRot (or VecMulRot when the tap is a constant multiply)
  so that the ciphertext is rotated at most once per stencil tap and the
  expression has depth 1 in terms of ct×ct multiplication.
detection:
  keywords:
    - "<<"
    - "Vec"
    - "+"
  regex:
    - pattern: '\(<<[^()]*-?\d+\s*\)'
      description: "explicit rotation by an integer offset"
      weight: 1.0
    - pattern: '\(\+\s*\(\+'
      description: "left-associative + chain (typical convolution reduction)"
      weight: 0.5
    - pattern: '\(\*\s*\(Vec'
      description: "scalar-weighted vector tap"
      weight: 0.5
example_benchmark: box_blur_5
example_score: 92.78
applies_when: >-
  The reference expression is a sum of (shift + scalar-multiply) copies of one
  input vector. Typical: separable 1D/2D convolution kernels, mean/variance
  pooling, simple derivative filters.
does_not_apply_when: >-
  The expression has multiple independent inputs, non-separable kernels, or
  cross-input products. Patterns involving matrix-vector products belong in
  matrix_multiply_partial_vec instead.
tags:
  - convolution
  - rotation_fusion
  - vectorization
---

## Optimal structure template

```veclang
(+ (VecAddRot (Vec input) (Vec input) tap_1)
   (VecAddRot (Vec input) (Vec input) tap_2))
```

## Notes

Each `tap_i` is an integer rotation offset. When a tap carries a non-unit
weight, use `VecMulRot` with the scalar coefficient:
`(VecMulRot (Vec input) (Vec coef) tap_i)`. The overall expression depth
should stay ≤ 1 in ct×ct multiplications.
