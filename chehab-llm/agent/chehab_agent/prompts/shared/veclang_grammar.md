# VecLang grammar (authoritative)

Prefix S-expressions only. One complete expression per output slot. No
comments, no `let` bindings, no CSE, no tuple/record syntax, no lane
extraction like `v[0]`. Every head and arity below mirrors
[egraphs/src/veclang.rs](../../../../../egraphs/src/veclang.rs) and is the
single source of truth; deviation is a hard syntax error.

## Terminals

- Integer literals: `0`, `1`, `-3`, `42`, ...
- Identifiers: match `/[A-Za-z_][A-Za-z0-9_]*/`. Common shapes: `a`, `b`,
  `in_0_3`, `c5`. **Preserve the exact symbols present in the baseline.**
  Never invent a new identifier, never rename, never drop one.

## Scalar operators

| Head | Arity | Meaning |
| --- | --- | --- |
| `(+ a b)` | 2 | scalar addition |
| `(* a b)` | 2 | scalar multiplication |
| `(- a b)` | 2 | scalar subtraction |
| `(- a)` | 1 | unary negation |

`+` and `*` are **strictly binary**. N-ary forms (`(+ a b c)`) are invalid.

## Vector operators

| Head | Arity | Meaning |
| --- | --- | --- |
| `(Vec e0 e1 ... en)` | >=1 | pack scalar lanes into one ciphertext |
| `(<< v k)` | 2 | cyclic left-rotate by the **integer literal** `k` |
| `(VecAdd v1 v2)` | 2 | element-wise add |
| `(VecMinus v1 v2)` | 2 | element-wise subtract |
| `(VecMul v1 v2)` | 2 | element-wise multiply |
| `(VecNeg v)` | 1 | element-wise negate |
| `(VecAddRot v k)` | 2 | fused `VecAdd(v, (<< v k))`, `k` integer literal |
| `(VecMinusRot v k)` | 2 | fused `VecMinus(v, (<< v k))`, `k` integer literal |
| `(VecMulRot v k)` | 2 | fused `VecMul(v, (<< v k))`, `k` integer literal |

Rotation amounts in `<<`, `VecAddRot`, `VecMinusRot`, `VecMulRot` **must**
be integer literals. Variables or arithmetic expressions there are invalid.

`Vec` lanes must be **scalar**. No nested `Vec*` ops inside a `Vec` slot.
When a task fixes a `vector_width`, the outermost `Vec` length must match.

## Operators that DO NOT exist

`VecRot`, `>>`, standalone `neg`, n-ary `+` / `*`, `let`, `letrec`, `if`,
`lambda`, `define`, tuple / record / list literals, numeric types other
than integer literals, floats.

If a construct you need is not in the table above, the expression is
invalid — restructure until it fits the grammar rather than inventing
syntax.
