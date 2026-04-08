# VecLang Specification

VecLang is the prefix S-expression language used by CHEHAB's FHE compiler.
All optimizer inputs and outputs must conform to this specification.

## Grammar (Informal)

```
expr        := const | symbol | op
op          := "(" op_name expr+ ")"
const       := integer
symbol      := /[A-Za-z_][A-Za-z0-9_]*|in_<row>_<col>|c<id>/

; scalar ops (binary + and *)
op_name     := "+" | "*" | "-"
op_name     := "<<" | "Vec" | "VecAdd" | "VecMinus" | "VecMul"
op_name     := "VecNeg" | "VecAddRot" | "VecMinusRot" | "VecMulRot"
```

Notes:

- `+` and `*` are **strictly binary**.
- `-` is unary or binary only.
- Rotation shift (`<<`, `Vec*Rot`) must be an **integer literal**.

## Terminals

- **Input symbols**: any non-reserved symbol. The compiler emits `in_<row>_<col>`
  or labels like `c<id>`. Preserve existing names; do not invent new symbols.
- **Integer literals**: `0`, `1`, `-3`, etc.

## Scalar Operations (prefix S-expression)

| Operator       | Form        | Notes                            |
| -------------- | ----------- | -------------------------------- |
| Addition       | `(+ a b)` | Binary only                      |
| Multiplication | `(* a b)` | Binary only                      |
| Subtraction    | `(- a b)` | Binary                           |
| Negation       | `(- a)`   | Unary. No separate `neg` token |

## Vector Operations

| Operator         | Form                   | Notes                                                            |
| ---------------- | ---------------------- | ---------------------------------------------------------------- |
| Pack             | `(Vec e0 e1 ... en)` | Space-separated scalar expressions. No `Vec*` ops inside lanes |
| Left rotate      | `(<< v k)`           | `k` is an integer literal                                      |
| Vector add       | `(VecAdd v1 v2)`     |                                                                  |
| Vector subtract  | `(VecMinus v1 v2)`   |                                                                  |
| Vector multiply  | `(VecMul v1 v2)`     |                                                                  |
| Vector negate    | `(VecNeg v)`         |                                                                  |
| Fused add+rotate | `(VecAddRot v k)`    | `k` is an integer literal                                      |
| Fused sub+rotate | `(VecMinusRot v k)`  | `k` is an integer literal                                      |
| Fused mul+rotate | `(VecMulRot v k)`    | `k` is an integer literal                                      |

## Operators That Do NOT Exist

- No `VecRot`, `>>`, or standalone `neg` operator
- No n-ary `+` or `*` — these must always be binary
- No `let` bindings or CSE forms

## Structural Rules

1. `+` and `*` are strictly binary. N-ary forms are invalid.
2. The typical optimizer input is a single outer `(Vec ...)` wrapping scalar
   expressions.
3. Vector ops appear after vectorization has been applied.
4. CSE/`let` bindings are never allowed in optimized expressions.
5. If a `vector_width` is specified, the outermost `Vec` length must match
   exactly. A mismatch makes the expression invalid.

## Quick Examples

Valid:

```lisp
(+ a b)                             ; binary scalar addition
(Vec (+ a b) (* c d))               ; 2-lane vector of scalar expressions
(VecAdd (Vec a b) (Vec c d))         ; element-wise vector addition
(<< (Vec a b c d) 2)                 ; left rotation by 2 positions
(VecMulRot (Vec a b c d) 2)          ; v * rotate(v, 2), fused
(* a 3)                              ; multiply by constant (pt-ct, cheaper)
```

Invalid:

```lisp
(+ a b c)                            ; ✗ + is strictly binary
(let x (+ a b) (* x x))             ; ✗ no let bindings / CSE
(Vec (VecAdd v1 v2) a)               ; ✗ Vec elements must be scalar
(VecRot v 2)                         ; ✗ VecRot does not exist
(<< v k)  ; k is a variable          ; ✗ shift must be integer literal
```

## Layout-Flexible Optimization Policy

Changing data layout (lane ordering, packing, vector shape) is allowed unless
the user explicitly requires layout preservation. Syntax/type validity must
still hold.

## Verification Policy (Skill Tools)

Equivalence is contract-based. A verifier checks:

`A_left(actual_output) == A_right(optimized_output)`

where `A_left` and `A_right` are explicit output adapters.

Default contract:

- `strict_contract()`:
  - left adapter: identity
  - right adapter: identity
  - requires same output width and lane-wise equality

Shape-changing contracts (must be explicit):

- `input_projection_contract()`:
  - left adapter: `identity`
  - right adapter: `input_projection`
  - requires `left_width <= right_width`
  - resolves to `N = left_width`
  - keeps only right-side lanes `0..N-1`, so the optimized wider output is projected back to the original width

This policy affects equivalence checking only (`tools/verify.py`, `tools/smt.py`).
It does not relax expression syntax/typing validation.

Important guidance:

- Treat `left_width > right_width` as a contract error.
- Do not use `input_projection_contract()` unless benchmark semantics genuinely observe only the original-width prefix on the right.

## Fused Rotation Semantics (Vec*Rot)

`VecAddRot`, `VecMinusRot`, and `VecMulRot` are interpreted as:

```
v = (Vec ...)
rot = (<< v k)
op(v, rot)
```

When used for vectorization, `v` is typically a packed vector of length `2N`
and `k = N`, so the rotation aligns the two halves lane-wise.

## SIMD Batching

If SIMD batching is claimed, it must be explicit in the expression. The
optimized form must contain vector operations (`VecAdd`, `VecMinus`, `VecMul`,
`VecNeg`, `VecAddRot`, `VecMinusRot`, `VecMulRot`, `<<`) or intermediate
`Vec(...)` packing beyond just the outermost result vector.
