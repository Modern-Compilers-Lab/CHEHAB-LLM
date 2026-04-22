---
pattern_name: horner_polynomial
description: >-
  Polynomial evaluation over a single ciphertext variable minimises both
  multiplicative depth and weighted cost when rewritten in Horner form:
  nested (x * a_i + a_{i-1}). This balances the multiplication tree to depth
  log-free in the number of terms and exposes every coefficient as a
  multiply-by-constant (cost 15) rather than ct×ct (cost 200).
detection:
  keywords:
    - "+"
    - "*"
    - "Vec"
  regex:
    - pattern: '\(\*\s+\(\*'
      description: "nested multiplications (polynomial term)"
      weight: 1.0
    - pattern: '\(\+\s*\(\*.*\(\*.*\(\*'
      description: "sum of successive powers of x"
      weight: 0.8
    - pattern: '(Vec\s+[A-Za-z_][A-Za-z0-9_]*)'
      description: "named scalar/vector coefficients"
      weight: 0.3
example_benchmark: lin_reg_3
example_score: 96.0
applies_when: >-
  The reference expression evaluates a polynomial in a single ciphertext
  variable with (small) scalar coefficients - classic regression, activation
  approximations, and ranking polynomials.
does_not_apply_when: >-
  The expression evaluates multivariate polynomials or uses ciphertext-by-
  ciphertext cross-terms extensively. Those should remain in a structured
  form that preserves sparsity.
tags:
  - polynomial
  - depth_reduction
  - scalar_multiply
---

## Optimal structure template

```veclang
(+ (* (+ (* (+ (* x a_n) a_{n-1}) x) a_{n-2}) x) a_0)
```

## Notes

Always pair the innermost multiplication against the scalar coefficient (cost
15) rather than forming ct×ct products. For degree 3 the template is
`(+ (* (+ (* (+ (* x c3) c2) x) c1) x) c0)`; generalise one nesting per
additional degree.
