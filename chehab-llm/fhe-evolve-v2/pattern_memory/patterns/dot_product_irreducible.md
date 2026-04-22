---
pattern_name: dot_product_irreducible
description: >-
  A dot product between two ciphertext vectors reduces to one SIMD element-wise
  product followed by a log-tree of rotations that sum the lanes together. Use
  VecMulRot for the elementwise term and a power-of-two rotate-and-add fold.
  Avoid scalarising the dot product into a sum of per-lane products - that
  blows up weighted cost and wastes the SIMD slot layout.
detection:
  keywords:
    - "VecMul"
    - "<<"
    - "+"
  regex:
    - pattern: '\(VecMul\s'
      description: "ciphertext-ciphertext elementwise multiply"
      weight: 1.0
    - pattern: '\(\+\s*\(<<'
      description: "rotate-and-add reduction"
      weight: 0.8
    - pattern: '\(<<[^)]+\s+(1|2|4|8|16)\s*\)'
      description: "power-of-two rotation (reduction fold)"
      weight: 0.6
example_benchmark: matrix_mul_3
example_score: 89.5
applies_when: >-
  Two ciphertext operands of the same length need their elementwise product
  summed to a single scalar lane. Classic instances: dot product, inner
  product of activation vectors, variance accumulation.
does_not_apply_when: >-
  One operand is a plaintext vector (use cheaper mul-by-constant instead), or
  the output needs to be broadcast back across lanes afterwards (different
  pattern: dot_product_with_broadcast).
tags:
  - dot_product
  - rotate_and_add
  - vectorization
---

## Optimal structure template

```veclang
(+ (VecMul (Vec a) (Vec b))
   (+ (<< (VecMul (Vec a) (Vec b)) 1)
      (+ (<< (VecMul (Vec a) (Vec b)) 2)
         (<< (VecMul (Vec a) (Vec b)) 4))))
```

## Notes

Let `n = next_power_of_two(vec_length)`. Emit `log2(n)` rotations with offsets
`1, 2, 4, ..., n/2`. If lane 0 holds the final sum, the expression depth is 1
in ct×ct multiplication and the reduction itself is purely additive. Share
the `(VecMul (Vec a) (Vec b))` subtree across rotations when the compiler
permits common sub-expression elimination.
