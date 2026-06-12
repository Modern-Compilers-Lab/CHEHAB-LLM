#!/usr/bin/env python3
# Builder for verification_walkthrough.ipynb.
# Re-creates a fully self-contained, heavily-annotated notebook that re-implements
# the FHE equivalence-verification toolchain from scratch.
#
# Cell sources are stored as r'''...''' literals: raw triple-quoted strings so that
# backslashes (LaTeX in markdown, "\n" in code) are preserved verbatim. No cell
# source may contain a triple single-quote.

import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ===========================================================================
# Section 0 - Title & overview
# ===========================================================================
md(r'''
# Verifying FHE Data-Layout Rewrites: A From-Scratch Walkthrough

A compiler that optimizes Fully Homomorphic Encryption (FHE) programs rewrites a
vectorized expression into an equivalent but *cheaper* one: packing data into
ciphertext slots differently, folding rotations, sharing common subterms.
Every such rewrite raises the same question:

> **Does the optimized expression compute exactly the same result as the original?**

This notebook builds, **entirely from scratch**, the toolchain that answers that
question with a machine-checkable proof, and then **replays** that proof to show it
is reproducible and tamper-evident.

We work on the *Chehab VecLang* intermediate language: small S-expressions such as
`(VecAdd (Vec a b c d) (<< (Vec a b c d) 1))`. The pipeline we reconstruct is:

```
┌────────────────────────────────────────────────────────────┐
│                   VecLang  source  text                    │
└────────────────────────────────────────────────────────────┘
                               │   parse
                               ▼
┌────────────────────────────────────────────────────────────┐
│                abstract syntax tree  (AST)                 │
│           recursive-descent S-expression parser            │
└────────────────────────────────────────────────────────────┘
                               │   type-check
                               ▼
┌────────────────────────────────────────────────────────────┐
│            scalar / vector[n]  width inference             │
└────────────────────────────────────────────────────────────┘
                               │
                               ▼
╔════════════════════ verify_equivalence ════════════════════╗
║                                                            ║
║ Stage 1   random / edge-value testing   fast falsifier     ║
║ Stage 2   symbolic normal form          polynomial PROOF   ║
║ Stage 3   SMT decision procedure  (z3)  fallback PROOF     ║
║                                                            ║
╚════════════════════════════════════════════════════════════╝
                               │
                               ▼
┌────────────────────────────────────────────────────────────┐
│                       proof artifact                       │
│          manifest.json + certificate + SMT query           │
└────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌────────────────────────────────────────────────────────────┐
│                           replay                           │
│    re-check:  hashes . status . solver . counterexample    │
└────────────────────────────────────────────────────────────┘
```

Each section explains *what* a component does and *why*, gives the relevant
mathematics, re-implements it, and demonstrates it on concrete examples.
''')

md(r'''
## Libraries and methods used

Everything here runs on the Python **standard library** plus a single external
dependency, the **z3** SMT solver. No part of the original package is imported: we rebuild it.

| Library | Role in this notebook |
|---|---|
| `dataclasses` | Immutable AST nodes (`Const`, `Var`, `Op`) and result records |
| `typing` | Type aliases such as `Poly = Dict[Monomial, int]` |
| `random` | Reproducible (seeded) random test inputs for Stage 1 |
| `hashlib` (`sha256`) | Hashing expressions and polynomial certificates for tamper-evidence |
| `json` | Serializing proof artifacts (manifest, certificate, counterexample) |
| `datetime`, `uuid`, `platform` | Timestamping / naming artifacts, recording tool versions |
| `subprocess`, `shutil` | Optionally corroborating z3 with an *external* solver binary |
| `z3` (z3-solver) | The in-process SMT decision procedure (Stage 3) |

**Methods** assembled across the sections: recursive-descent parsing, a tree-walking
type checker and interpreter, multivariate-polynomial canonicalization, a layered
verification cascade (random testing → symbolic proof → SMT), SMT encoding of integer
arithmetic, and content-addressed (hash-based) proof artifacts with a replay checker.
''')

md(r'''
### Setup for Google Colab / fresh environments

The notebook needs only the Python standard library plus **z3**. On Google Colab (or any
machine without z3), run the next cell once to install it. It is a no-op when z3 is
already present, so it is safe to run anywhere.
''')

code(r'''
# Install third-party dependencies when missing (e.g. on Google Colab). Safe to re-run.
import importlib.util
import subprocess
import sys


def _ensure(pip_spec: str, import_name: str) -> None:
    if importlib.util.find_spec(import_name) is None:
        print(f"installing {pip_spec} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_spec], check=True)
        print(f"installed {pip_spec}")
    else:
        print(f"{import_name} already available")


try:
    import google.colab  # noqa: F401
    print("Google Colab detected.")
except Exception:
    print("Not on Colab (local / Jupyter environment).")

# z3-solver is the ONLY third-party dependency used in this notebook.
_ensure("z3-solver==4.15.8.0", "z3")
''')

code(r'''
# Standard-library imports (the whole notebook depends only on these + z3).
import sys
import platform
import shutil
import subprocess
import json
import random
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import (
    Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple,
)

print("Python", platform.python_version())

# z3 is the one external dependency (Stage 3). We detect it rather than assume it.
try:
    import z3
    HAVE_Z3 = True
    print("z3 (in-process):", z3.get_version_string())
except Exception as exc:  # pragma: no cover
    HAVE_Z3 = False
    print("z3 unavailable:", exc)

# External solver *binaries* are optional and only used for corroboration.
# When absent (common for cvc5), the pipeline degrades gracefully - it never fails.
for _solver in ("cvc5", "z3"):
    print(f"external solver binary {_solver!r}:", shutil.which(_solver) or "not found")


# Small content hash used throughout (expressions and polynomial certificates).
# It is re-introduced in Section 8 where proof artifacts are discussed.
def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()
''')

# ===========================================================================
# Section 1 - The VecLang language
# ===========================================================================
md(r'''
## 1. The VecLang language and the FHE intuition

A VecLang program is an S-expression built from three kinds of node:

- **integer constants**, e.g. `7`, `-2`;
- **variables**, e.g. `a`, `x` (each denotes a secret input);
- **operator applications** `(op arg1 ... argk)`.

The operators fall into three families.

**Scalar arithmetic** (operands and result are single integers):

$$ +,\quad -,\quad *  $$

**Vector construction and element-wise ops.** A *vector* of width $n$ models an FHE
ciphertext whose $n$ **SIMD slots** are filled with packed plaintext values. Under the
hood, BFV/CKKS encryption lets us add or multiply two ciphertexts *slot-wise* in a
single homomorphic operation:

$$ (\mathrm{VecAdd}\;u\;v)_i = u_i + v_i,\qquad
   (\mathrm{VecMinus}\;u\;v)_i = u_i - v_i,\qquad
   (\mathrm{VecMul}\;u\;v)_i = u_i\, v_i, $$
$$ (\mathrm{VecNeg}\;v)_i = -\,v_i, \qquad i = 0,\dots,n-1. $$

**Rotations.** The one operation that lets slots *interact* is a cyclic rotation of the
slot vector. A left-rotation by $k$ is

$$ (\rho_k v)_i \;=\; v_{(i+k)\bmod n}. $$

Concretely `(<< (Vec a b c) 1) = (Vec b c a)`. The fused rotate-and-combine operators
apply an element-wise op between a vector and its own rotation:

$$ (\mathrm{VecAddRot}\;v\;k)_i = v_i + v_{(i+k)\bmod n},\qquad
   (\mathrm{VecMulRot}\;v\;k)_i = v_i\cdot v_{(i+k)\bmod n}. $$

The internal rewrite used by every implementation below normalizes the shift and
splits the list:

$$ k_{\mathrm{norm}} = k \bmod n,\qquad \rho_k v = v[k_{\mathrm{norm}{:}}] \;\Vert\; v[{:}k_{\mathrm{norm}}]. $$

Why this matters here: a layout rewrite changes *how* the slots are combined, so we
must **prove** that the rewritten expression still produces the same slot-wise result as
the original. That proof is the entire subject of this notebook.
''')

# ===========================================================================
# Section 2 - AST + parser
# ===========================================================================
md(r'''
## 2. Abstract syntax tree and parser

We first need an in-memory representation of a program and a way to read one from
text. The AST has exactly three node types, all **immutable** (frozen dataclasses) so
that expressions are hashable and safe to share.

`to_sexpr` is the inverse of parsing (AST → canonical text) and `walk` is a
depth-first traversal we reuse for variable collection and metrics.
''')

code(r'''
class Expr:
    # Base class (marker) for all AST nodes.
    pass


@dataclass(frozen=True)
class Const(Expr):
    value: int            # an integer literal


@dataclass(frozen=True)
class Var(Expr):
    name: str             # a variable / symbol name


@dataclass(frozen=True)
class Op(Expr):
    op: str               # operator name, e.g. "Vec", "VecAdd", "<<"
    args: Tuple[Expr, ...] # zero or more operands


def to_sexpr(expr: Expr) -> str:
    # Render an AST back to canonical S-expression text.
    if isinstance(expr, Const):
        return str(expr.value)
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Op):
        if not expr.args:
            return f"({expr.op})"
        inner = " ".join(to_sexpr(a) for a in expr.args)
        return f"({expr.op} {inner})"
    raise TypeError(f"Unknown Expr node: {type(expr)}")


def walk(expr: Expr) -> Iterable[Expr]:
    # Yield this node, then recurse into operator arguments (depth-first).
    yield expr
    if isinstance(expr, Op):
        for a in expr.args:
            yield from walk(a)
''')

md(r'''
The parser is a classic two-phase **recursive-descent** S-expression reader:

1. `tokenize` scans the string into parentheses and atom tokens (tracking positions
   for good error messages);
2. `_parse_tokens` consumes `(`, reads the operator, then recursively reads operands
   until the matching `)`.

An atom is an integer literal when it matches `[+-]?\d+`, otherwise it is a variable.
Any structural problem raises `ParseError`.
''')

code(r'''
class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class Token:
    value: str
    pos: int


def tokenize(s: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("(", ")"):
            tokens.append(Token(ch, i))
            i += 1
            continue
        start = i
        while i < len(s) and (not s[i].isspace()) and s[i] not in ("(", ")"):
            i += 1
        tokens.append(Token(s[start:i], start))
    return tokens


def parse_sexpr(s: str) -> Expr:
    tokens = tokenize(s)
    if not tokens:
        raise ParseError("Empty input")
    expr, idx = _parse_tokens(tokens, 0)
    if idx != len(tokens):
        trailing = tokens[idx:]
        raise ParseError(
            f"Unexpected trailing tokens at position {trailing[0].pos}: "
            f"{[t.value for t in trailing]}"
        )
    return expr


def _parse_tokens(tokens: List[Token], idx: int) -> Tuple[Expr, int]:
    if idx >= len(tokens):
        raise ParseError("Unexpected end of input")
    tok = tokens[idx]
    if tok.value == "(":
        if idx + 1 >= len(tokens):
            raise ParseError(f"Unexpected end of input after '(' at position {tok.pos}")
        op_tok = tokens[idx + 1]
        if op_tok.value in ("(", ")"):
            raise ParseError(f"Expected operator after '(' at position {op_tok.pos}")
        args: List[Expr] = []
        idx = idx + 2
        while idx < len(tokens) and tokens[idx].value != ")":
            arg, idx = _parse_tokens(tokens, idx)
            args.append(arg)
        if idx >= len(tokens) or tokens[idx].value != ")":
            raise ParseError(f"Unclosed '(' at position {tok.pos}")
        return Op(op_tok.value, tuple(args)), idx + 1
    if tok.value == ")":
        raise ParseError(f"Unexpected ')' at position {tok.pos}")
    return _parse_atom(tok.value), idx + 1


def _parse_atom(token: str) -> Expr:
    if _is_int_token(token):
        return Const(int(token))
    return Var(token)


def _is_int_token(token: str) -> bool:
    if token.startswith(("+", "-")):
        return token[1:].isdigit()
    return token.isdigit()
''')

code(r'''
# Demo: parse an expression and pretty-print the tree it produces.
def show_tree(expr: Expr, indent: int = 0) -> None:
    pad = "  " * indent
    if isinstance(expr, Const):
        print(f"{pad}Const {expr.value}")
    elif isinstance(expr, Var):
        print(f"{pad}Var {expr.name}")
    elif isinstance(expr, Op):
        print(f"{pad}Op {expr.op!r}")
        for a in expr.args:
            show_tree(a, indent + 1)


_src = "(VecAdd (Vec a b c d) (<< (Vec a b c d) 1))"
_ast = parse_sexpr(_src)
print("input :", _src)
print("re-rendered:", to_sexpr(_ast))
print("round-trips:", to_sexpr(_ast) == _src)
print("\nAST:")
show_tree(_ast)
''')

# ===========================================================================
# Section 3 - Semantics
# ===========================================================================
md(r'''
## 3. Semantics: type checking and concrete evaluation

Before reasoning about equivalence we must know two things about each expression: its
**type** (is it a scalar, or a vector of some width $n$?) and its **value** under a
given assignment of integers to variables.

### Type checking

`validate_chehab` infers a `TypeInfo` of kind `"scalar"` or `"vector"`. The key
invariant is **width unification**: every vector in a single expression must have the
same width $n$, enforced by `TypeContext.register_vec_len`. Rotation shifts must be
integer constants. A violation raises `ValidationError`.
''')

code(r'''
SCALAR_OPS = {"+", "-", "*"}
VECTOR_OPS = {
    "Vec", "VecAdd", "VecMinus", "VecMul", "VecNeg",
    "<<", "VecAddRot", "VecMinusRot", "VecMulRot",
}
VECTOR_BINARY_OPS = {"VecAdd", "VecMinus", "VecMul"}
VECTOR_UNARY_OPS = {"VecNeg"}
VECTOR_ROT_OPS = {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}
ALLOWED_OPS = SCALAR_OPS | VECTOR_OPS


class ValidationError(ValueError):
    pass


@dataclass(frozen=True)
class TypeInfo:
    kind: str                       # "scalar" or "vector"
    vec_len: Optional[int] = None   # width n for vectors, None for scalars


@dataclass
class TypeContext:
    expected_vec_len: Optional[int] = None

    def register_vec_len(self, length: int) -> None:
        # All vectors in one expression must share a single width.
        if self.expected_vec_len is None:
            self.expected_vec_len = length
            return
        if self.expected_vec_len != length:
            raise ValidationError(
                f"Vector length mismatch: expected {self.expected_vec_len}, got {length}"
            )


def validate_chehab(expr: Expr) -> TypeInfo:
    return _infer_type(expr, TypeContext())


def _infer_type(expr: Expr, ctx: TypeContext) -> TypeInfo:
    if isinstance(expr, (Const, Var)):
        return TypeInfo("scalar")
    if not isinstance(expr, Op):
        raise ValidationError(f"Unknown node type: {type(expr)}")

    op, args = expr.op, expr.args
    if op not in ALLOWED_OPS:
        raise ValidationError(f"Unknown operator '{op}'")

    if op == "Vec":
        if len(args) < 1:
            raise ValidationError("Vec requires at least 1 element")
        for child in args:
            if _infer_type(child, ctx).kind != "scalar":
                raise ValidationError("Vec elements must be scalar expressions")
        ctx.register_vec_len(len(args))
        return TypeInfo("vector", len(args))

    if op in VECTOR_UNARY_OPS:
        if len(args) != 1:
            raise ValidationError(f"{op} expects 1 operand")
        t = _infer_type(args[0], ctx)
        if t.kind != "vector":
            raise ValidationError(f"{op} operand must be vector")
        ctx.register_vec_len(t.vec_len or 0)
        return TypeInfo("vector", t.vec_len)

    if op in VECTOR_BINARY_OPS:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands")
        t1 = _infer_type(args[0], ctx)
        t2 = _infer_type(args[1], ctx)
        if t1.kind != "vector" or t2.kind != "vector":
            raise ValidationError(f"{op} operands must be vectors")
        if t1.vec_len != t2.vec_len:
            raise ValidationError(f"{op} operands must have same vector length")
        ctx.register_vec_len(t1.vec_len or 0)
        return TypeInfo("vector", t1.vec_len)

    if op in VECTOR_ROT_OPS:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands (vector, shift)")
        tvec = _infer_type(args[0], ctx)
        tshift = _infer_type(args[1], ctx)
        if tvec.kind != "vector":
            raise ValidationError(f"{op} first operand must be vector")
        if tshift.kind != "scalar" or not isinstance(args[1], Const):
            raise ValidationError(f"{op} shift must be an integer Const")
        ctx.register_vec_len(tvec.vec_len or 0)
        return TypeInfo("vector", tvec.vec_len)

    if op in {"+", "*"}:
        if len(args) != 2:
            raise ValidationError(f"{op} expects 2 operands")
        for child in args:
            if _infer_type(child, ctx).kind != "scalar":
                raise ValidationError(f"{op} operands must be scalars")
        return TypeInfo("scalar")

    if op == "-":
        if len(args) not in (1, 2):
            raise ValidationError("'-' expects 1 or 2 operands")
        for child in args:
            if _infer_type(child, ctx).kind != "scalar":
                raise ValidationError("'-' operands must be scalars")
        return TypeInfo("scalar")

    raise ValidationError(f"Unhandled operator '{op}'")
''')

md(r'''
### Variable collection and concrete evaluation

`collect_variables` gathers the free variables (the inputs we will quantify over).
`evaluate_expr` is a straightforward tree-walking interpreter implementing exactly the
slot-wise semantics from Section 1: scalars evaluate to `int`, vectors to a Python
`list`. This interpreter is what Stage 1 (random testing) executes.
''')

code(r'''
def collect_variables(expr: Expr) -> Set[str]:
    return {node.name for node in walk(expr) if isinstance(node, Var)}


def generate_random_assignments(expr, min_val=-100, max_val=100, seed=None) -> Dict[str, int]:
    rng = random.Random(seed)
    return {v: rng.randint(min_val, max_val) for v in sorted(collect_variables(expr))}


def evaluate_expr(expr: Expr, env: Dict[str, Any]) -> Any:
    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Var):
        if expr.name not in env:
            raise ValueError(f"Variable '{expr.name}' not in environment")
        return env[expr.name]
    if not isinstance(expr, Op):
        raise TypeError(f"Unknown Expr node {expr}")

    op, args = expr.op, expr.args

    if op == "+":
        return evaluate_expr(args[0], env) + evaluate_expr(args[1], env)
    if op == "*":
        return evaluate_expr(args[0], env) * evaluate_expr(args[1], env)
    if op == "-":
        if len(args) == 1:
            return -evaluate_expr(args[0], env)
        return evaluate_expr(args[0], env) - evaluate_expr(args[1], env)

    if op == "Vec":
        return [evaluate_expr(a, env) for a in args]

    if op in VECTOR_UNARY_OPS:  # VecNeg
        v = evaluate_expr(args[0], env)
        return [-x for x in v]

    if op in VECTOR_BINARY_OPS:
        a = evaluate_expr(args[0], env)
        b = evaluate_expr(args[1], env)
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise ValueError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            return [x + y for x, y in zip(a, b)]
        if op == "VecMinus":
            return [x - y for x, y in zip(a, b)]
        return [x * y for x, y in zip(a, b)]  # VecMul

    if op in VECTOR_ROT_OPS:
        v = evaluate_expr(args[0], env)
        k = args[1].value                      # shift is a Const (checked by the typer)
        if len(v) == 0:
            return v
        k_norm = k % len(v)                    # normalize, then split-concat (Section 1)
        rot = v[k_norm:] + v[:k_norm]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            return [x + y for x, y in zip(v, rot)]
        if op == "VecMinusRot":
            return [x - y for x, y in zip(v, rot)]
        return [x * y for x, y in zip(v, rot)]  # VecMulRot

    raise ValueError(f"Unsupported operator '{op}'")
''')

code(r'''
# Demo: type-check and evaluate.
_e = parse_sexpr("(VecAddRot (Vec a b c d) 1)")
print("type   :", validate_chehab(_e))           # vector of width 4
print("vars   :", sorted(collect_variables(_e)))
_env = {"a": 10, "b": 20, "c": 30, "d": 40}
print("env    :", _env)
print("value  :", evaluate_expr(_e, _env))        # [a+b, b+c, c+d, d+a]
print("check  : lane0 = a+b =", _env["a"] + _env["b"])
''')

# ===========================================================================
# Section 4 - Symbolic normal form
# ===========================================================================
md(r'''
## 4. Symbolic normal form: turning equivalence into polynomial identity

This is the mathematical heart of the verifier. Every VecLang expression over the
operations $+,-,*$ (and their vector/rotation lifts) computes, in each output slot, a
**polynomial** in the input variables. Two expressions are equivalent exactly when
their per-slot polynomials are *identical*.

A **monomial** in variables $x_1,\dots,x_m$ is $x^{\alpha}=\prod_j x_j^{\alpha_j}$,
which we represent as a sorted tuple of `(name, exponent)` pairs. A **polynomial** is a
map from monomials to nonzero integer coefficients:

$$ p(x) = \sum_{\alpha} c_\alpha\, x^{\alpha}, \qquad c_\alpha \in \mathbb{Z}\setminus\{0\}. $$

```python
Monomial = Tuple[Tuple[str, int], ...]   # e.g. (("x", 2), ("y", 1)) is x^2 * y
Poly     = Dict[Monomial, int]           # e.g. {(("x",1),): 3, ((),): -1} is 3x - 1
```

By always combining like terms and dropping zero coefficients, this representation is a
**canonical form**: two polynomials are equal as functions $\mathbb{Z}^m\to\mathbb{Z}$
**iff** they are equal as these dictionaries. (Over an infinite integral domain such as
$\mathbb{Z}$, equal polynomial *functions* are equal *formal* polynomials.) Hence

$$ A \equiv B \iff \forall\,\text{lane}\ \ell:\quad p^{A}_{\ell} = p^{B}_{\ell}. $$

A `dict` comparison gives us a **proof** of equivalence: no sampling, no solver.
''')

code(r'''
class SymbolicError(RuntimeError):
    pass


class SymbolicComplexityError(SymbolicError):
    pass


Monomial = Tuple[Tuple[str, int], ...]
Poly = Dict[Monomial, int]


@dataclass(frozen=True)
class SymbolicLimits:
    # Guards against term blow-up: polynomials can grow exponentially under multiply.
    max_terms_per_poly: int = 50000
    max_total_terms: int = 400000


def poly_const(value: int) -> Poly:
    return {} if value == 0 else {tuple(): value}   # {} is the zero polynomial


def poly_var(name: str) -> Poly:
    return {((name, 1),): 1}


def poly_is_equal(a: Poly, b: Poly) -> bool:
    return a == b                                   # canonical form => dict equality


def poly_to_string(poly: Poly, max_terms: int = 6) -> str:
    if len(poly) == 0:
        return "0"
    parts: List[str] = []
    for i, (mono, coeff) in enumerate(sorted(poly.items(), key=lambda x: x[0])):
        if i >= max_terms:
            parts.append("...")
            break
        if len(mono) == 0:
            parts.append(str(coeff)); continue
        factors = [v if e == 1 else f"{v}^{e}" for v, e in mono]
        monostr = "*".join(factors)
        parts.append(monostr if coeff == 1 else (f"-{monostr}" if coeff == -1 else f"{coeff}*{monostr}"))
    return " + ".join(parts)


def _check_poly_size(poly: Poly, limits: SymbolicLimits) -> None:
    if len(poly) > limits.max_terms_per_poly:
        raise SymbolicComplexityError(
            f"Polynomial term limit exceeded: {len(poly)} > {limits.max_terms_per_poly}")


def _check_vector_size(vec: Sequence[Poly], limits: SymbolicLimits) -> None:
    total = 0
    for poly in vec:
        _check_poly_size(poly, limits)
        total += len(poly)
        if total > limits.max_total_terms:
            raise SymbolicComplexityError(
                f"Total polynomial term limit exceeded: {total} > {limits.max_total_terms}")


def poly_add(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    out: Poly = dict(a)
    for mon, coeff in b.items():
        new = out.get(mon, 0) + coeff
        if new == 0:
            out.pop(mon, None)          # drop cancelled terms -> stays canonical
        else:
            out[mon] = new
        _check_poly_size(out, limits)
    return out


def poly_neg(a: Poly) -> Poly:
    return {mon: -coeff for mon, coeff in a.items()}


def poly_sub(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    return poly_add(a, poly_neg(b), limits)


def poly_scale(k: int, a: Poly) -> Poly:
    if k == 0 or len(a) == 0:
        return {}
    if k == 1:
        return dict(a)
    return {mon: k * coeff for mon, coeff in a.items() if k * coeff != 0}


def _mul_monomials(a: Monomial, b: Monomial) -> Monomial:
    # Multiplying monomials adds exponents per variable.
    exps: Dict[str, int] = {}
    for v, e in a:
        exps[v] = exps.get(v, 0) + e
    for v, e in b:
        exps[v] = exps.get(v, 0) + e
    return tuple(sorted((v, e) for v, e in exps.items() if e != 0))


def poly_mul(a: Poly, b: Poly, limits: SymbolicLimits) -> Poly:
    if len(a) == 0 or len(b) == 0:
        return {}
    out: Poly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            mon = _mul_monomials(ma, mb)
            new = out.get(mon, 0) + ca * cb
            if new == 0:
                out.pop(mon, None)
            else:
                out[mon] = new
            _check_poly_size(out, limits)
    return out
''')

md(r'''
`encode_polynomial_expr` lifts the polynomial algebra over the AST, returning a **list
of polynomials** (one per output slot). Scalars are width-1 lists; `Vec` concatenates
its lanes; the element-wise and rotation operators map the scalar polynomial ops over
the lanes, using exactly the same `k_norm`/split-concat rotation rule as the
interpreter, but on polynomials instead of integers.
''')

code(r'''
def _as_scalar(vec: Sequence[Poly], ctx: str) -> Poly:
    if len(vec) != 1:
        raise SymbolicError(f"{ctx} expects scalar expression but got vector width {len(vec)}")
    return vec[0]


def _encode(expr: Expr, limits: SymbolicLimits) -> List[Poly]:
    if isinstance(expr, Const):
        return [poly_const(expr.value)]
    if isinstance(expr, Var):
        return [poly_var(expr.name)]
    if not isinstance(expr, Op):
        raise SymbolicError(f"Unknown Expr node {expr}")

    op, args = expr.op, expr.args

    if op == "+":
        return [poly_add(_as_scalar(_encode(args[0], limits), "+"),
                         _as_scalar(_encode(args[1], limits), "+"), limits)]
    if op == "*":
        return [poly_mul(_as_scalar(_encode(args[0], limits), "*"),
                         _as_scalar(_encode(args[1], limits), "*"), limits)]
    if op == "-":
        if len(args) == 1:
            return [poly_neg(_as_scalar(_encode(args[0], limits), "-"))]
        return [poly_sub(_as_scalar(_encode(args[0], limits), "-"),
                         _as_scalar(_encode(args[1], limits), "-"), limits)]

    if op == "Vec":
        out = [_as_scalar(_encode(c, limits), "Vec") for c in args]
        _check_vector_size(out, limits)
        return out

    if op in {"VecAdd", "VecMinus", "VecMul"}:
        a = _encode(args[0], limits)
        b = _encode(args[1], limits)
        if len(a) != len(b):
            raise SymbolicError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            out = [poly_add(x, y, limits) for x, y in zip(a, b)]
        elif op == "VecMinus":
            out = [poly_sub(x, y, limits) for x, y in zip(a, b)]
        else:
            out = [poly_mul(x, y, limits) for x, y in zip(a, b)]
        _check_vector_size(out, limits)
        return out

    if op == "VecNeg":
        out = [poly_neg(x) for x in _encode(args[0], limits)]
        _check_vector_size(out, limits)
        return out

    if op in {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}:
        v = _encode(args[0], limits)
        shift = args[1]
        if not isinstance(shift, Const):
            raise SymbolicError(f"{op} shift must be Const int")
        if len(v) == 0:
            raise SymbolicError(f"{op} vector operand cannot be empty")
        k = shift.value % len(v)
        rot = v[k:] + v[:k]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            out = [poly_add(x, y, limits) for x, y in zip(v, rot)]
        elif op == "VecMinusRot":
            out = [poly_sub(x, y, limits) for x, y in zip(v, rot)]
        else:
            out = [poly_mul(x, y, limits) for x, y in zip(v, rot)]
        _check_vector_size(out, limits)
        return out

    raise SymbolicError(f"Unsupported operator '{op}'")


def encode_polynomial_expr(expr: Expr, limits: SymbolicLimits = SymbolicLimits()) -> List[Poly]:
    vec = _encode(expr, limits)
    _check_vector_size(vec, limits)
    return vec
''')

code(r'''
# Two layouts of the same computation: a naive sum of four rotations and a
# rotation-folded form. Syntactically different - do they compute the same thing?
naive  = parse_sexpr("(VecAdd (VecAdd (Vec a b c d) (<< (Vec a b c d) 1)) "
                     "        (VecAdd (<< (Vec a b c d) 2) (<< (Vec a b c d) 3)))")
folded = parse_sexpr("(VecAddRot (VecAddRot (Vec a b c d) 1) 2)")

# Both normalize to the SAME per-lane polynomials => provably equivalent.
pa = encode_polynomial_expr(naive)
pb = encode_polynomial_expr(folded)
print("naive  lanes:", [poly_to_string(p) for p in pa])
print("folded lanes:", [poly_to_string(p) for p in pb])
print("identical per-lane polynomials:", pa == pb, "  => provably equivalent\n")

# A genuinely different rewrite differs in at least one lane.
wrong = encode_polynomial_expr(parse_sexpr("(VecAddRot (VecAddRot (Vec a b c d) 1) 3)"))
print("wrong  lanes:", [poly_to_string(p) for p in wrong])
print("equal to naive:", wrong == pa)
mismatch = next(i for i, (x, y) in enumerate(zip(pa, wrong)) if x != y)
print(f"first differing lane = {mismatch}: {poly_to_string(pa[mismatch])}  vs  {poly_to_string(wrong[mismatch])}")
''')

# ===========================================================================
# Section 5 - Contracts
# ===========================================================================
md(r'''
## 5. Equivalence contracts: what "equal output" means

A layout rewrite does not always have to produce a *bit-identical* ciphertext. It is
common for an optimized expression to compute the answer in the first $w$ slots and
leave junk in the rest (a *wider* output). An **equivalence contract** specifies, via an
**output adapter** on each side, which slots we actually observe before comparing.

- `identity`: observe all $n$ slots.
- `input_projection(width=w)`: observe only the prefix $\;\mathrm{obs}=(y_0,\dots,y_{w-1})$.

`strict_contract()` puts `identity` on both sides (require full equality).
`input_projection_contract()` keeps the left full and projects the right to the left's
width, i.e. "the right expression must reproduce the left's output as a prefix."
`resolve` infers the projection width and validates that both observed widths match.
''')

code(r'''
class ContractError(ValueError):
    pass


AdapterKind = Literal["identity", "input_projection"]


@dataclass(frozen=True)
class OutputAdapter:
    kind: AdapterKind
    width: Optional[int] = None

    def output_width(self, input_width: int) -> int:
        if input_width <= 0:
            raise ContractError(f"Input width must be positive, got {input_width}")
        if self.kind == "identity":
            if self.width is not None:
                raise ContractError("identity adapter does not accept 'width'")
            return input_width
        if self.kind == "input_projection":
            if self.width is None or self.width <= 0:
                raise ContractError("input_projection adapter requires positive 'width'")
            if self.width > input_width:
                raise ContractError(
                    f"input_projection width {self.width} exceeds input width {input_width}")
            return self.width
        raise ContractError(f"Unknown adapter kind '{self.kind}'")

    def with_width(self, width: int) -> "OutputAdapter":
        return OutputAdapter(kind=self.kind, width=width)


@dataclass(frozen=True)
class ResolvedContract:
    left: OutputAdapter
    right: OutputAdapter
    output_width: int


@dataclass(frozen=True)
class EquivalenceContract:
    left: OutputAdapter
    right: OutputAdapter
    name: str = "custom"

    def resolve(self, left_width: int, right_width: int) -> ResolvedContract:
        if left_width <= 0 or right_width <= 0:
            raise ContractError(f"Widths must be positive, got {left_width} and {right_width}")
        if left_width > right_width:
            raise ContractError(
                f"input projection requires left_width <= right_width, got {left_width} > {right_width}")
        left, right = self.left, self.right
        projected = left_width
        if left.kind == "input_projection" and left.width is None:
            left = left.with_width(projected)
        if right.kind == "input_projection" and right.width is None:
            right = right.with_width(projected)
        left_out = left.output_width(left_width)
        right_out = right.output_width(right_width)
        if left_out != right_out:
            raise ContractError(
                f"Contract output width mismatch after adapters: left={left_out}, right={right_out}")
        return ResolvedContract(left=left, right=right, output_width=left_out)


def strict_contract() -> EquivalenceContract:
    return EquivalenceContract(OutputAdapter("identity"), OutputAdapter("identity"), name="strict")


def input_projection_contract() -> EquivalenceContract:
    return EquivalenceContract(
        OutputAdapter("identity"), OutputAdapter("input_projection", width=None),
        name="input_projection")


def adapter_to_dict(adapter: OutputAdapter) -> Dict[str, Any]:
    out: Dict[str, Any] = {"kind": adapter.kind}
    if adapter.width is not None:
        out["width"] = adapter.width
    return out


def adapter_from_dict(raw: Mapping[str, Any]) -> OutputAdapter:
    kind = raw.get("kind")
    if kind not in {"identity", "input_projection"}:
        raise ContractError(f"Unknown adapter kind '{kind}'")
    extra = set(raw.keys()) - {"kind", "width"}
    if extra:
        raise ContractError(f"Unknown adapter fields: {', '.join(sorted(extra))}")
    width = raw.get("width")
    if width is not None and not isinstance(width, int):
        raise ContractError("Adapter field 'width' must be int")
    return OutputAdapter(kind=kind, width=width)


def contract_to_dict(contract: EquivalenceContract) -> Dict[str, Any]:
    return {"name": contract.name,
            "left": adapter_to_dict(contract.left),
            "right": adapter_to_dict(contract.right)}


def contract_from_dict(raw: Mapping[str, Any]) -> EquivalenceContract:
    if "left" not in raw or "right" not in raw:
        raise ContractError("Contract must contain 'left' and 'right' adapters")
    return EquivalenceContract(adapter_from_dict(raw["left"]), adapter_from_dict(raw["right"]),
                               name=str(raw.get("name", "custom")))


def apply_adapter_generic(adapter: OutputAdapter, values: Sequence[Any], *,
                          add_fn=None, mul_const_fn=None, zero_fn=None) -> List[Any]:
    # Works over any value domain (ints OR polynomials OR z3 terms): it only slices.
    adapter.output_width(len(values))
    if adapter.kind == "identity":
        return list(values)
    if adapter.kind == "input_projection":
        assert adapter.width is not None
        return list(values[: adapter.width])
    raise ContractError(f"Unhandled adapter kind '{adapter.kind}'")


def apply_adapter_values(adapter: OutputAdapter, values: Sequence[int]) -> List[int]:
    return apply_adapter_generic(adapter, values)
''')

code(r'''
# Demo: a rewrite whose right side is WIDER. Strict comparison rejects it;
# the input-projection contract accepts it because the prefix matches.
left_vals  = [11, 22, 33]            # width 3
right_vals = [11, 22, 33, 99, 99]    # width 5, correct on the first 3 lanes

res = input_projection_contract().resolve(len(left_vals), len(right_vals))
print("resolved output width:", res.output_width)
print("left  observed:", apply_adapter_values(res.left, left_vals))
print("right observed:", apply_adapter_values(res.right, right_vals))
print("match under input_projection:",
      apply_adapter_values(res.left, left_vals) == apply_adapter_values(res.right, right_vals))

try:
    strict_contract().resolve(len(left_vals), len(right_vals))
except ContractError as e:
    print("strict contract refuses unequal widths:", e)
''')

# ===========================================================================
# Section 6 - the verifier cascade (stages)
# ===========================================================================
md(r'''
## 6. The verification cascade

`verify_equivalence` runs three stages of increasing power and cost. The ordering is
deliberate:

1. **Random / edge-value testing**: *cheap falsification*. We evaluate both sides on a
   handful of deterministic edge assignments $\{0,1,-1,2,-2\}$ followed by random
   integers in $[-10^4,10^4]$. A single mismatch **disproves** equivalence and yields a
   concrete counterexample. (Passing does not prove anything; it only fails to refute.)
2. **Symbolic normal form**: a *proof*. If the per-lane polynomials match, the
   expressions are equivalent for **all** inputs (Section 4); if they differ, disproved.
   This is exact and returns immediately. It is skipped only if the polynomials exceed
   the complexity limits.
3. **SMT** (Section 7): the *fallback proof* for cases the symbolic path skips.

We first build the result type and the two cheap stages, and demonstrate them; the full
driver is assembled in Section 8 once SMT and artifacts exist.
''')

code(r'''
VerifyStatus = Literal["proved", "disproved", "inconclusive", "invalid"]


@dataclass(frozen=True)
class VerifyResult:
    status: VerifyStatus
    message: str
    counterexample: Optional[Dict[str, Any]] = None
    smt_result: Optional["SmtResult"] = None
    proof_artifact_dir: Optional[str] = None
    proof_manifest_path: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "proved"


def _as_value_vector(value) -> List[int]:
    if isinstance(value, list):
        out: List[int] = []
        for item in value:
            if not isinstance(item, int):
                raise ValueError(f"Expected integer lane value, got {item!r}")
            out.append(item)
        return out
    if not isinstance(value, int):
        raise ValueError(f"Expected integer scalar value, got {value!r}")
    return [value]


def _resolve_contract(a: Expr, b: Expr, contract: EquivalenceContract) -> ResolvedContract:
    ta, tb = validate_chehab(a), validate_chehab(b)
    wa = 1 if ta.kind == "scalar" else int(ta.vec_len or 0)
    wb = 1 if tb.kind == "scalar" else int(tb.vec_len or 0)
    if wa <= 0 or wb <= 0:
        raise ContractError(f"Invalid inferred widths: left={wa}, right={wb}")
    return contract.resolve(wa, wb)


# ---- Stage 1: random / edge-value testing ----------------------------------
def run_random_stage(a, b, resolved, trials, seed):
    vars_all = sorted(collect_variables(a) | collect_variables(b))
    rng = random.Random(seed)
    edge_values = [0, 1, -1, 2, -2]
    for i in range(trials):
        if i < len(edge_values):
            env = {v: edge_values[(i + idx) % len(edge_values)] for idx, v in enumerate(vars_all)}
        else:
            env = {v: rng.randint(-10000, 10000) for v in vars_all}
        va = _as_value_vector(evaluate_expr(a, env))
        vb = _as_value_vector(evaluate_expr(b, env))
        lo = apply_adapter_values(resolved.left, va)
        ro = apply_adapter_values(resolved.right, vb)
        if lo != ro:
            return ("disproved", env, {"failed_trial": i + 1, "observed_left": lo, "observed_right": ro})
    return ("passed", None, {"executed_trials": trials})


# ---- Stage 2: symbolic certificate -----------------------------------------
def _poly_digest(poly: Poly) -> str:
    rows = [[[[v, e] for v, e in mon], coeff]
            for mon, coeff in sorted(poly.items(), key=lambda it: it[0])]
    return sha256_text(json.dumps(rows, sort_keys=True, separators=(",", ":")))


def _symbolic_certificate(left_obs, right_obs) -> Dict[str, Any]:
    lanes, all_equal = [], True
    for idx, (lp, rp) in enumerate(zip(left_obs, right_obs)):
        eq = poly_is_equal(lp, rp)
        all_equal = all_equal and eq
        lanes.append({"lane": idx, "equal": eq,
                      "left_sha256": _poly_digest(lp), "right_sha256": _poly_digest(rp),
                      "left_preview": poly_to_string(lp), "right_preview": poly_to_string(rp)})
    return {"kind": "symbolic_polynomial_certificate",
            "lane_count": len(lanes), "all_lanes_equal": all_equal, "lanes": lanes}


def _symbolic_check(a, b, resolved, limits) -> Tuple[VerifyResult, Dict[str, Any]]:
    left_poly = encode_polynomial_expr(a, limits)
    right_poly = encode_polynomial_expr(b, limits)
    left_obs = apply_adapter_generic(resolved.left, left_poly)
    right_obs = apply_adapter_generic(resolved.right, right_poly)
    cert = _symbolic_certificate(left_obs, right_obs)
    for i, (lp, rp) in enumerate(zip(left_obs, right_obs)):
        if not poly_is_equal(lp, rp):
            return (VerifyResult("disproved",
                    f"Symbolic proof found mismatch at lane {i}: "
                    f"left={poly_to_string(lp)} vs right={poly_to_string(rp)}"), cert)
    return (VerifyResult("proved", "Symbolic normalization proved contract equivalence"), cert)
''')

code(r'''
# Demo Stage 1 (random falsification) on a wrong rewrite.
A = parse_sexpr("(VecAddRot (VecAddRot (Vec a b c d) 1) 2)")
B = parse_sexpr("(VecAddRot (VecAddRot (Vec a b c d) 1) 3)")   # wrong: shift 3 != 2
res = _resolve_contract(A, B, strict_contract())
status, cex, info = run_random_stage(A, B, res, trials=50, seed=0)
print("Stage 1:", status, "| counterexample:", cex, "| info:", info)

# Demo Stage 2 (symbolic proof) on a correct rewrite (naive vs folded from earlier).
res2 = _resolve_contract(naive, folded, strict_contract())
sym, cert = _symbolic_check(naive, folded, res2, SymbolicLimits())
print("Stage 2:", sym.status, "-", sym.message)
print("certificate all_lanes_equal:", cert["all_lanes_equal"], "| lanes:", cert["lane_count"])
''')

# ===========================================================================
# Section 7 - SMT
# ===========================================================================
md(r'''
## 7. The SMT backend (z3)

When the symbolic path is skipped (too many terms), we fall back to a **decision
procedure**. We encode each side into z3 integer terms and ask whether the outputs can
*differ*. Equivalence is the **unsatisfiability** of the disequality:

$$ A \equiv B \quad\Longleftrightarrow\quad
   \neg\,\exists\, x_1,\dots,x_m \in \mathbb{Z}.\ \bigvee_{\ell} \big(A_\ell(x) \ne B_\ell(x)\big). $$

So we assert $\bigvee_\ell (A_\ell \ne B_\ell)$ and check satisfiability:

- **UNSAT** ⇒ no differing input exists ⇒ **proved**;
- **SAT** ⇒ z3's model is a **counterexample** ⇒ **disproved**;
- **unknown/timeout** ⇒ **inconclusive**.

For independent assurance we can **corroborate** with an external solver binary
(`cvc5`, `z3`) over the exported SMT-LIB2 query. If that binary is missing, the result
is recorded as `unavailable` and the in-process z3 answer stands; corroboration never
blocks the pipeline. A *disagreement* (z3 says proved, another says SAT) downgrades the
verdict to `inconclusive`.
''')

code(r'''
class SmtError(RuntimeError):
    pass


SmtStatus = Literal["proved", "disproved", "inconclusive", "invalid"]
ExternalSolverStatus = Literal["sat", "unsat", "unknown", "unavailable", "timeout", "error"]


@dataclass(frozen=True)
class ExternalSolverResult:
    solver: str
    status: ExternalSolverStatus
    raw_output: Optional[str] = None
    error: Optional[str] = None
    version: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {"solver": self.solver, "status": self.status,
                "raw_output": self.raw_output, "error": self.error, "version": self.version}


@dataclass(frozen=True)
class SmtResult:
    status: SmtStatus
    message: str
    counterexample: Optional[Dict[str, Any]] = None
    reason_unknown: Optional[str] = None
    smt2_query: Optional[str] = None
    corroboration: Optional[List[ExternalSolverResult]] = None
    backend: str = "z3"

    @property
    def equivalent(self) -> bool:
        return self.status == "proved"


def _type_width(t: TypeInfo) -> int:
    return 1 if t.kind == "scalar" else int(t.vec_len or 0)


def _as_vector(value: Any) -> List[Any]:
    return value if isinstance(value, list) else [value]


def encode_expr(expr: Expr, env: Dict[str, Any], z3mod: Any) -> Any:
    # Translate an AST into z3 Int terms (scalars) or lists of them (vectors).
    if isinstance(expr, Const):
        return z3mod.IntVal(expr.value)
    if isinstance(expr, Var):
        if expr.name not in env:
            env[expr.name] = z3mod.Int(expr.name)     # one z3 Int per variable
        return env[expr.name]
    if not isinstance(expr, Op):
        raise SmtError(f"Unknown Expr node {expr}")

    op, args = expr.op, expr.args
    if op == "+":
        return encode_expr(args[0], env, z3mod) + encode_expr(args[1], env, z3mod)
    if op == "*":
        return encode_expr(args[0], env, z3mod) * encode_expr(args[1], env, z3mod)
    if op == "-":
        if len(args) == 1:
            return -encode_expr(args[0], env, z3mod)
        return encode_expr(args[0], env, z3mod) - encode_expr(args[1], env, z3mod)
    if op == "Vec":
        return [encode_expr(a, env, z3mod) for a in args]
    if op in {"VecAdd", "VecMinus", "VecMul"}:
        a = encode_expr(args[0], env, z3mod)
        b = encode_expr(args[1], env, z3mod)
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise SmtError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            return [x + y for x, y in zip(a, b)]
        if op == "VecMinus":
            return [x - y for x, y in zip(a, b)]
        return [x * y for x, y in zip(a, b)]
    if op == "VecNeg":
        return [-x for x in encode_expr(args[0], env, z3mod)]
    if op in {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}:
        v = encode_expr(args[0], env, z3mod)
        k = args[1]
        if not isinstance(k, Const):
            raise SmtError(f"{op} shift must be Const int")
        k_norm = k.value % len(v)
        rot = v[k_norm:] + v[:k_norm]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            return [x + y for x, y in zip(v, rot)]
        if op == "VecMinusRot":
            return [x - y for x, y in zip(v, rot)]
        return [x * y for x, y in zip(v, rot)]
    raise SmtError(f"Unsupported operator '{op}'")


def _extract_counterexample(solver: Any, env: Dict[str, Any]) -> Dict[str, Any]:
    try:
        model = solver.model()
        cex: Dict[str, Any] = {}
        for name, sym in env.items():
            val = model.evaluate(sym, model_completion=True)
            try:
                cex[name] = val.as_long()
            except Exception:
                cex[name] = str(val)
        return cex
    except Exception:
        return {}
''')

code(r'''
# External-solver corroboration helpers (subprocess-based, fully optional).
def _solver_command(solver: str) -> Optional[List[str]]:
    if solver == "cvc5":
        return ["cvc5", "--lang=smt2", "--produce-models"]
    if solver == "z3":
        return ["z3", "-smt2", "-in"]
    return None


def _parse_solver_output(text: str) -> Optional[str]:
    for line in text.splitlines():
        token = line.strip().lower()
        if token in {"sat", "unsat", "unknown"}:
            return token
    return None


def _run_external_solver(solver: str, smt2_query: str, timeout_ms: int) -> ExternalSolverResult:
    cmd = _solver_command(solver)
    if cmd is None:
        return ExternalSolverResult(solver, "error", error="unsupported solver")
    if shutil.which(cmd[0]) is None:
        return ExternalSolverResult(solver, "unavailable", error=f"binary '{cmd[0]}' not found")
    timeout_s = None if timeout_ms <= 0 else max(timeout_ms / 1000.0, 0.001)
    try:
        proc = subprocess.run(cmd, input=smt2_query, text=True, capture_output=True,
                              timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return ExternalSolverResult(solver, "timeout", error="timeout")
    except Exception as exc:
        return ExternalSolverResult(solver, "error", error=str(exc))
    combined = "\n".join(p for p in [proc.stdout, proc.stderr] if p).strip()
    parsed = _parse_solver_output(combined)
    if parsed in {"sat", "unsat", "unknown"}:
        return ExternalSolverResult(solver, parsed, raw_output=combined[:4000] or None)
    status = "error" if proc.returncode != 0 else "unknown"
    return ExternalSolverResult(solver, status, raw_output=combined[:4000] or None,
                                error=f"unrecognized solver output (exit={proc.returncode})")


def _run_corroboration(solvers, smt2_query, timeout_ms) -> List[ExternalSolverResult]:
    if smt2_query is None or len(solvers) == 0:
        return []
    return [_run_external_solver(s, smt2_query, timeout_ms) for s in solvers]


def _has_corroboration_conflict(primary_status, corroboration) -> bool:
    expected = {"proved": "unsat", "disproved": "sat"}.get(primary_status)
    if expected is None:
        return False
    return any(r.status in {"sat", "unsat"} and r.status != expected for r in corroboration)


def _format_corroboration(corroboration) -> str:
    return ", ".join(f"{r.solver}={r.status}" for r in corroboration)


def check_equivalence(expr_a: Expr, expr_b: Expr,
                      contract: Optional[EquivalenceContract] = None,
                      timeout_ms: int = 5000,
                      corroborate_with: Optional[Sequence[str]] = ("cvc5",)) -> SmtResult:
    if contract is None:
        contract = input_projection_contract()
    if corroborate_with is None:
        corroborate_with = ()

    try:
        ta, tb = validate_chehab(expr_a), validate_chehab(expr_b)
    except ValidationError as exc:
        return SmtResult("invalid", f"Validation failed: {exc}")
    try:
        resolved = contract.resolve(_type_width(ta), _type_width(tb))
    except ContractError as exc:
        return SmtResult("invalid", f"Contract resolution failed: {exc}")
    if not HAVE_Z3:
        return SmtResult("inconclusive", "SMT unavailable: z3 not importable")

    env: Dict[str, Any] = {}
    try:
        a_enc = encode_expr(expr_a, env, z3)
        b_enc = encode_expr(expr_b, env, z3)
    except SmtError as exc:
        return SmtResult("invalid", f"Encoding error: {exc}")

    a_obs = apply_adapter_generic(resolved.left, _as_vector(a_enc))
    b_obs = apply_adapter_generic(resolved.right, _as_vector(b_enc))

    neq_lanes = [x != y for x, y in zip(a_obs, b_obs)]
    neq_constraint = z3.BoolVal(False) if not neq_lanes else z3.Or(neq_lanes)

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(neq_constraint)
    try:
        smt2_query = solver.to_smt2()
    except Exception:
        smt2_query = None

    res = solver.check()
    corr = _run_corroboration(corroborate_with, smt2_query, timeout_ms)
    suffix = f"; corroboration: {_format_corroboration(corr)}" if corr else ""

    if res == z3.unsat:
        if _has_corroboration_conflict("proved", corr):
            return SmtResult("inconclusive", f"SMT backend disagreement under '{contract.name}'{suffix}",
                             smt2_query=smt2_query, corroboration=corr)
        return SmtResult("proved", f"SMT proved equivalence under contract '{contract.name}'{suffix}",
                         smt2_query=smt2_query, corroboration=corr)
    if res == z3.sat:
        cex = _extract_counterexample(solver, env)
        if _has_corroboration_conflict("disproved", corr):
            return SmtResult("inconclusive", f"SMT backend disagreement under '{contract.name}'{suffix}",
                             counterexample=cex, smt2_query=smt2_query, corroboration=corr)
        return SmtResult("disproved", f"SMT found a counterexample under contract '{contract.name}'{suffix}",
                         counterexample=cex, smt2_query=smt2_query, corroboration=corr)

    reason = None
    try:
        reason = solver.reason_unknown()
    except Exception:
        reason = None
    msg = f"SMT returned unknown under contract '{contract.name}'"
    if reason:
        msg += f" (reason: {reason})"
    return SmtResult("inconclusive", msg + suffix, reason_unknown=reason,
                     smt2_query=smt2_query, corroboration=corr)
''')

code(r'''
# Demo: SMT proves a correct rewrite and refutes a wrong one (with a model).
ok = check_equivalence(naive, folded, contract=strict_contract(), corroborate_with=("cvc5", "z3"))
print("proved case :", ok.status, "-", ok.message)
print("corroboration:", [r.as_dict()["solver"] + "=" + r.as_dict()["status"] for r in (ok.corroboration or [])])

bad = check_equivalence(A, B, contract=strict_contract(), corroborate_with=())
print("\nwrong case  :", bad.status, "-", bad.message)
print("z3 counterexample:", bad.counterexample)

print("\n--- exported SMT-LIB2 query (first lines) ---")
print("\n".join((ok.smt2_query or "").splitlines()[:8]))
''')

# ===========================================================================
# Section 8 - proof artifacts + full driver
# ===========================================================================
md(r'''
## 8. Proof artifacts and the assembled driver

A verdict is only useful if it is **reproducible**. We persist every run as a small
bundle under schema `fhe-proof-v1`:

- `manifest.json`: the master record: both expressions **and their SHA-256 hashes**,
  the contract, the config (trials/seed/timeout/solvers), per-stage results, the final
  verdict, tool versions, and a replay command;
- `symbolic_certificate.json`: the per-lane polynomial previews and **hashes**;
- `query.smt2`: the exact SMT query, runnable by any SMT-LIB2 solver;
- `counterexample.json`: the refuting assignment, when disproved.

Hashing the expressions makes the artifact **content-addressed**: any later edit to the
recorded text changes the hash, so tampering is detectable (Section 9). With SMT and
artifacts in hand we now assemble the full `verify_equivalence` driver, wiring the three
stages and the optional artifact emission together exactly in cascade order.
''')

code(r'''
ARTIFACT_SCHEMA_VERSION = "fhe-proof-v1"


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def tool_versions() -> Dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    versions["z3"] = z3.get_version_string() if HAVE_Z3 else "unavailable"
    return versions


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_artifact_dir(base_dir) -> Path:
    root = Path(base_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = root / f"verify_{stamp}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def write_artifacts(base_dir, *, expr_a_text, expr_b_text, contract, verify_status,
                    verify_message, config, random_stage, symbolic_stage, smt_stage,
                    smt2_query, symbolic_certificate, counterexample) -> Dict[str, str]:
    out_dir = create_artifact_dir(base_dir)
    files: Dict[str, str] = {}
    if smt2_query is not None:
        (out_dir / "query.smt2").write_text(smt2_query, encoding="utf-8")
        files["smt2_query"] = "query.smt2"
    if symbolic_certificate is not None:
        _write_json(out_dir / "symbolic_certificate.json", symbolic_certificate)
        files["symbolic_certificate"] = "symbolic_certificate.json"
    if counterexample is not None:
        _write_json(out_dir / "counterexample.json", dict(counterexample))
        files["counterexample"] = "counterexample.json"
    files["manifest"] = "manifest.json"
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at_utc": utc_timestamp(),
        "tool_versions": tool_versions(),
        "inputs": {
            "left_expression": expr_a_text,
            "right_expression": expr_b_text,
            "left_sha256": sha256_text(expr_a_text),
            "right_sha256": sha256_text(expr_b_text),
            "contract": contract_to_dict(contract),
        },
        "config": dict(config),
        "stages": {"random": dict(random_stage), "symbolic": dict(symbolic_stage), "smt": dict(smt_stage)},
        "result": {"status": verify_status, "message": verify_message},
        "files": files,
        "replay": {"module": "tools.replay_proof",
                   "command": "python -m tools.replay_proof <path/to/manifest.json>"},
    }
    _write_json(out_dir / "manifest.json", manifest)
    return {"artifact_dir": str(out_dir), "manifest_path": str(out_dir / "manifest.json")}
''')

code(r'''
def verify_equivalence(expr_a, expr_b, contract: Optional[EquivalenceContract] = None,
                       trials: int = 50, seed: int = 0, smt_timeout_ms: int = 5000,
                       symbolic_limits: SymbolicLimits = SymbolicLimits(),
                       smt_corroborate_with: Optional[Sequence[str]] = ("cvc5",),
                       proof_output_dir: Optional[str] = None) -> VerifyResult:
    if contract is None:
        contract = input_projection_contract()

    try:
        a = parse_sexpr(expr_a) if isinstance(expr_a, str) else expr_a
        b = parse_sexpr(expr_b) if isinstance(expr_b, str) else expr_b
    except ParseError as exc:
        return VerifyResult("invalid", f"Parse error: {exc}")

    expr_a_text, expr_b_text = to_sexpr(a), to_sexpr(b)
    config = {
        "trials": trials, "seed": seed, "smt_timeout_ms": smt_timeout_ms,
        "symbolic_limits": {"max_terms_per_poly": symbolic_limits.max_terms_per_poly,
                            "max_total_terms": symbolic_limits.max_total_terms},
        "smt_corroborate_with": list(smt_corroborate_with) if smt_corroborate_with is not None else [],
    }
    random_stage: Dict[str, Any] = {"status": "not_run", "executed_trials": 0}
    symbolic_stage: Dict[str, Any] = {"status": "not_run"}
    smt_stage: Dict[str, Any] = {"status": "not_run"}
    symbolic_certificate = None
    smt2_query = None

    def emit(result):
        if proof_output_dir is None:
            return result
        try:
            paths = write_artifacts(
                proof_output_dir, expr_a_text=expr_a_text, expr_b_text=expr_b_text,
                contract=contract, verify_status=result.status, verify_message=result.message,
                config=config, random_stage=random_stage, symbolic_stage=symbolic_stage,
                smt_stage=smt_stage, smt2_query=smt2_query,
                symbolic_certificate=symbolic_certificate, counterexample=result.counterexample)
            return replace(result, proof_artifact_dir=paths["artifact_dir"],
                           proof_manifest_path=paths["manifest_path"])
        except Exception as exc:
            return replace(result, message=f"{result.message}; proof artifact emission failed: {exc}")

    try:
        resolved = _resolve_contract(a, b, contract)
    except (ValidationError, ContractError) as exc:
        return emit(VerifyResult("invalid", f"Contract/type validation failed: {exc}"))

    # ---- Stage 1: random / edge-value testing ----
    random_stage["status"] = "running"
    status, cex_env, info = run_random_stage(a, b, resolved, trials, seed)
    if status == "disproved":
        random_stage.update({"status": "disproved", **info})
        return emit(VerifyResult("disproved",
            f"Random contract check failed at trial {info['failed_trial']} with assignments "
            f"{cex_env}: observed {info['observed_left']} vs {info['observed_right']}",
            counterexample=cex_env))
    random_stage.update({"status": "passed", "executed_trials": trials})

    # ---- Stage 2: symbolic normal form ----
    symbolic_skip_reason = None
    try:
        symbolic_stage["status"] = "running"
        sym_res, symbolic_certificate = _symbolic_check(a, b, resolved, symbolic_limits)
        symbolic_stage.update({"status": sym_res.status, "message": sym_res.message})
        if sym_res.status in {"proved", "disproved", "invalid"}:
            return emit(sym_res)
    except SymbolicComplexityError as exc:
        symbolic_skip_reason = f"symbolic path skipped due to complexity: {exc}"
        symbolic_stage.update({"status": "skipped", "reason": symbolic_skip_reason})
    except SymbolicError as exc:
        symbolic_skip_reason = f"symbolic path skipped: {exc}"
        symbolic_stage.update({"status": "skipped", "reason": symbolic_skip_reason})

    # ---- Stage 3: SMT ----
    smt_res = check_equivalence(a, b, contract=contract, timeout_ms=smt_timeout_ms,
                                corroborate_with=smt_corroborate_with)
    smt2_query = smt_res.smt2_query
    smt_stage = {"status": smt_res.status, "message": smt_res.message, "backend": smt_res.backend,
                 "reason_unknown": smt_res.reason_unknown,
                 "corroboration": [e.as_dict() for e in (smt_res.corroboration or [])]}
    base = smt_res.message if symbolic_skip_reason is None else f"{symbolic_skip_reason}; {smt_res.message}"

    if smt_res.status == "proved":
        result = VerifyResult("proved", base, smt_result=smt_res)
    elif smt_res.status == "disproved":
        result = VerifyResult("disproved", base, counterexample=smt_res.counterexample, smt_result=smt_res)
    elif smt_res.status == "invalid":
        result = VerifyResult("invalid", base, smt_result=smt_res)
    else:
        result = VerifyResult("inconclusive", f"{base} (note: {trials} random contract checks passed)",
                              smt_result=smt_res)
    return emit(result)
''')

code(r'''
# Demo: run the full driver and emit a proof artifact.
ART_ROOT = Path("proof_artifacts")
demo = verify_equivalence(naive, folded, contract=strict_contract(),
                          smt_corroborate_with=(), proof_output_dir=str(ART_ROOT))
print("status      :", demo.status)
print("message     :", demo.message)
print("artifact dir:", demo.proof_artifact_dir)

manifest = json.loads(Path(demo.proof_manifest_path).read_text())
print("\nfiles emitted:", sorted(manifest["files"].values()))
print("left_sha256 :", manifest["inputs"]["left_sha256"][:16], "...")
print("verdict     :", manifest["result"]["status"])
print("\nmanifest excerpt:")
print(json.dumps({k: manifest[k] for k in ("schema_version", "result", "files")}, indent=2))
''')

# ===========================================================================
# Section 9 - Replay proof
# ===========================================================================
md(r'''
## 9. The replay proof

The replay checker re-validates a saved manifest from scratch and answers: *is this
proof still authentic and reproducible?* It performs four independent checks:

1. **Hash check**: recompute SHA-256 of the stored expressions and compare to the
   recorded hashes. A mismatch means the recorded text was altered (tampering).
2. **Status re-match**: re-run `verify_equivalence` with the saved config and confirm
   the verdict is identical.
3. **Solver re-run**: feed the saved `query.smt2` back through the external solvers and
   confirm `unsat`/`sat` agrees with the verdict.
4. **Counterexample re-check**: for disproved runs, re-evaluate the saved assignment
   and confirm it still makes the two sides differ under the contract.

A check is `None` when it does not apply (e.g. no counterexample for a proved run);
`True`/`False` otherwise. We then deliberately **tamper** with a manifest and watch the
hash check flip to `False`.
''')

code(r'''
def _query_solver_match(expected_status, replay_rows) -> Optional[bool]:
    expected = {"proved": "unsat", "disproved": "sat"}.get(expected_status)
    if expected is None:
        return None
    saw = False
    for row in replay_rows:
        if row.get("status") in {"sat", "unsat"}:
            saw = True
            if row["status"] != expected:
                return False
    return True if saw else None


def _counterexample_match(manifest_file, files, expected_status, left_expr, right_expr, contract_raw):
    if expected_status != "disproved":
        return None
    cex_name = files.get("counterexample")
    if not isinstance(cex_name, str):
        return None
    cex_path = manifest_file.parent / cex_name
    if not cex_path.exists():
        return None
    try:
        raw = json.loads(cex_path.read_text(encoding="utf-8"))
        env = {str(k): int(v) for k, v in raw.items()}
        a, b = parse_sexpr(left_expr), parse_sexpr(right_expr)
        contract = contract_from_dict(contract_raw)
        ta, tb = validate_chehab(a), validate_chehab(b)
        wa = 1 if ta.kind == "scalar" else int(ta.vec_len or 0)
        wb = 1 if tb.kind == "scalar" else int(tb.vec_len or 0)
        resolved = contract.resolve(wa, wb)
        va = _as_vector(evaluate_expr(a, env))
        vb = _as_vector(evaluate_expr(b, env))
        oa = apply_adapter_values(resolved.left, [int(x) for x in va])
        ob = apply_adapter_values(resolved.right, [int(x) for x in vb])
        return oa != ob
    except Exception:
        return None


def replay_manifest(manifest_path) -> Dict[str, Any]:
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {manifest.get('schema_version')!r}")

    inputs, config = manifest["inputs"], manifest["config"]
    expected, files = manifest["result"], manifest["files"]
    left, right = inputs["left_expression"], inputs["right_expression"]
    contract_raw = inputs["contract"]
    contract = contract_from_dict(contract_raw)

    # (1) hash checks
    left_hash_ok = sha256_text(left) == inputs.get("left_sha256")
    right_hash_ok = sha256_text(right) == inputs.get("right_sha256")

    limits_cfg = config.get("symbolic_limits", {})
    symbolic_limits = SymbolicLimits(int(limits_cfg.get("max_terms_per_poly", 50000)),
                                     int(limits_cfg.get("max_total_terms", 400000)))
    corroborate_with = config.get("smt_corroborate_with") or ()

    # (2) status re-match
    replay = verify_equivalence(left, right, contract=contract,
                                trials=int(config.get("trials", 50)),
                                seed=int(config.get("seed", 0)),
                                smt_timeout_ms=int(config.get("smt_timeout_ms", 5000)),
                                symbolic_limits=symbolic_limits,
                                smt_corroborate_with=corroborate_with, proof_output_dir=None)

    # (3) solver re-run over the saved SMT2 query
    query_replay: List[Dict[str, Any]] = []
    query_name = files.get("smt2_query")
    if isinstance(query_name, str):
        query_path = manifest_file.parent / query_name
        if query_path.exists():
            smt2 = query_path.read_text(encoding="utf-8")
            for solver in corroborate_with:
                query_replay.append(_run_external_solver(str(solver), smt2,
                                    int(config.get("smt_timeout_ms", 5000))).as_dict())
    query_match = _query_solver_match(expected.get("status"), query_replay)

    # (4) counterexample re-check
    cex_match = _counterexample_match(manifest_file, files, expected.get("status"),
                                      left, right, contract_raw)

    return {
        "schema_version": manifest.get("schema_version"),
        "manifest_path": str(manifest_file),
        "hash_checks": {"left_expression": left_hash_ok, "right_expression": right_hash_ok},
        "expected_status": expected.get("status"),
        "replayed_status": replay.status,
        "status_match": replay.status == expected.get("status"),
        "replayed_message": replay.message,
        "query_solver_replay": query_replay,
        "query_solver_match": query_match,
        "counterexample_match": cex_match,
    }
''')

code(r'''
# Replay the artifact emitted in Section 8 - every applicable check should pass.
report = replay_manifest(demo.proof_manifest_path)
print("hash checks      :", report["hash_checks"])
print("expected status  :", report["expected_status"])
print("replayed status  :", report["replayed_status"])
print("status match     :", report["status_match"])
print("solver re-match  :", report["query_solver_match"], "(None = no external solver available)")
print("counterexample   :", report["counterexample_match"], "(None = not a disproved run)")

all_ok = (report["hash_checks"]["left_expression"] and report["hash_checks"]["right_expression"]
          and report["status_match"] and report["query_solver_match"] is not False
          and report["counterexample_match"] is not False)
print("\nREPLAY VERDICT:", "AUTHENTIC + REPRODUCIBLE" if all_ok else "FAILED")
''')

code(r'''
# Tamper demonstration: silently rewrite the recorded left expression, then replay.
tampered_dir = Path(demo.proof_artifact_dir + "_tampered")
if tampered_dir.exists():
    shutil.rmtree(tampered_dir)
shutil.copytree(demo.proof_artifact_dir, tampered_dir)

tm_path = tampered_dir / "manifest.json"
tm = json.loads(tm_path.read_text())
print("original left_expression:", tm["inputs"]["left_expression"])
tm["inputs"]["left_expression"] = "(VecAdd (Vec a b c d) (Vec a b c d))"   # changed, hash NOT updated
tm_path.write_text(json.dumps(tm, indent=2, sort_keys=True) + "\n")

tampered_report = replay_manifest(tm_path)
print("tampered left_expression:", tm["inputs"]["left_expression"])
print("\nhash checks after tampering:", tampered_report["hash_checks"])
print("=> left_expression hash check flipped to:", tampered_report["hash_checks"]["left_expression"],
      "- tampering detected.")
''')

# ===========================================================================
# Section 10 - worked examples gallery
# ===========================================================================
md(r'''
## 10. Worked-examples gallery

We now run the full pipeline on a suite of contrasting cases and summarize each:
the verdict and the **deciding stage** of the cascade. The cases exercise every path
through the verifier.
''')

code(r'''
def deciding_stage(result: VerifyResult) -> str:
    msg = result.message
    if msg.startswith("Parse error") or "validation failed" in msg.lower():
        return "input"
    if msg.startswith("Random contract check failed"):
        return "random"
    if msg.startswith("Symbolic") or "Symbolic normalization" in msg:
        return "symbolic"
    if "SMT" in msg:
        return "smt"
    return "?"


# Build the symbolic-limit fallback case programmatically: a product of many distinct
# pairwise sums expands to 2^(#sums) monomials, tripping a small term limit so Stage 2
# is skipped and Stage 3 (SMT) decides. Both sides are identical => SMT proves quickly.
def big_product(n_pairs: int) -> str:
    factors = [f"(+ a{2*i} a{2*i+1})" for i in range(n_pairs)]
    expr = factors[-1]
    for f in reversed(factors[:-1]):
        expr = f"(* {f} {expr})"
    return expr


heavy = big_product(11)   # 2^11 = 2048 monomials > the 2000-term limit we pass below

CASES = [
    {"name": "commutativity (+)",        "left": "(+ a b)",  "right": "(+ b a)",
     "contract": strict_contract(),      "limits": SymbolicLimits()},
    {"name": "rotation fold (correct)",  "left": to_sexpr(naive), "right": to_sexpr(folded),
     "contract": strict_contract(),      "limits": SymbolicLimits()},
    {"name": "wrong rewrite",            "left": to_sexpr(A), "right": to_sexpr(B),
     "contract": strict_contract(),      "limits": SymbolicLimits()},
    {"name": "widened (projection)",     "left": "(Vec a b)",
     "right": "(Vec a b (+ a a) (+ b b))",
     "contract": input_projection_contract(), "limits": SymbolicLimits()},
    {"name": "widened (strict fails)",   "left": "(Vec a b)",
     "right": "(Vec a b (+ a a) (+ b b))",
     "contract": strict_contract(),      "limits": SymbolicLimits()},
    {"name": "SMT fallback (deep mul)",  "left": heavy, "right": heavy,
     "contract": strict_contract(),      "limits": SymbolicLimits(max_terms_per_poly=2000,
                                                                  max_total_terms=8000)},
]

rows = []
for c in CASES:
    r = verify_equivalence(c["left"], c["right"], contract=c["contract"],
                           symbolic_limits=c["limits"], smt_corroborate_with=())
    rows.append((c["name"], r.status, deciding_stage(r)))

print(f"{'case':26s} {'status':12s} {'deciding stage':14s}")
print("-" * 54)
for name, status, stage in rows:
    print(f"{name:26s} {status:12s} {stage:14s}")
''')

code(r'''
# Inspect two interesting cases in detail.
proj = verify_equivalence("(Vec a b)", "(Vec a b (+ a a) (+ b b))",
                          contract=input_projection_contract(), smt_corroborate_with=())
print("projection case :", proj.status, "-", proj.message)

strict_fail = verify_equivalence("(Vec a b)", "(Vec a b (+ a a) (+ b b))",
                                 contract=strict_contract(), smt_corroborate_with=())
print("same, strict    :", strict_fail.status, "-", strict_fail.message)

fb = verify_equivalence(heavy, heavy, contract=strict_contract(),
                        symbolic_limits=SymbolicLimits(max_terms_per_poly=2000, max_total_terms=8000),
                        smt_corroborate_with=())
print("\nSMT-fallback    :", fb.status)
print("message         :", fb.message[:120], "...")
''')

# ===========================================================================
# Section 11 - tracing appendix
# ===========================================================================
md(r'''
## 11. Appendix: transparent tool tracing

For an automated optimizer it is valuable to record *every* call to the verification
tools: inputs, outputs, timing, and errors. A small decorator can do this transparently: the wrapped function keeps its signature and return value, while one JSON line per call
is appended to a trace file. This is the audit log that complements the per-run proof
artifacts.

Below we re-implement that idea and wrap `verify_equivalence`. (Because `time` is the
only extra dependency and it is purely observational, this section is optional.)
''')

code(r'''
import time
import functools
from dataclasses import asdict, is_dataclass


def _safe_serialize(obj: Any, max_len: int = 200) -> Any:
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj if len(obj) <= max_len else obj[:max_len] + "..."
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _safe_serialize(v, max_len) for k, v in asdict(obj).items()}
    if isinstance(obj, Mapping):
        return {str(k): _safe_serialize(v, max_len) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(v, max_len) for v in obj]
    s = repr(obj)
    return s if len(s) <= max_len else s[:max_len] + "..."


def make_traced(trace_path: Path):
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            error = None
            try:
                out = fn(*args, **kwargs)
                return out
            except Exception as exc:
                error = repr(exc)
                raise
            finally:
                elapsed = (time.perf_counter() - start) * 1000.0
                record = {
                    "tool": fn.__name__,
                    "elapsed_ms": round(elapsed, 3),
                    "inputs": {"args": _safe_serialize(args), "kwargs": _safe_serialize(kwargs)},
                    "output": _safe_serialize(out if error is None else None),
                    "error": error,
                }
                with trace_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
        return wrapper
    return decorator


TRACE = Path("tool_trace.jsonl")
if TRACE.exists():
    TRACE.unlink()

traced_verify = make_traced(TRACE)(verify_equivalence)

# Two calls, one correct and one wrong, both logged.
traced_verify("(+ a b)", "(+ b a)", contract=strict_contract(), smt_corroborate_with=())
traced_verify("(+ a b)", "(+ a (+ b 1))", contract=strict_contract(), smt_corroborate_with=())

print("trace file:", TRACE.resolve())
for line in TRACE.read_text().splitlines():
    rec = json.loads(line)
    print(f"  {rec['tool']}  {rec['elapsed_ms']:>7.2f} ms  -> status={rec['output'].get('status')}")
''')

# ===========================================================================
# Section 11 - summary
# ===========================================================================
md(r'''
## 12. Summary

We rebuilt, end to end, a verifier for FHE data-layout rewrites:

- **Parsing & semantics**: an S-expression AST, a width-unifying type checker, and a
  slot-wise interpreter realizing the rotation rule $(\rho_k v)_i = v_{(i+k)\bmod n}$.
- **A three-stage proof cascade**:
  1. *random / edge-value testing* cheaply **refutes** wrong rewrites with a concrete
     counterexample;
  2. *symbolic normal form* turns equivalence into **polynomial identity**
     ($A\equiv B \iff p^A_\ell = p^B_\ell$ for every lane), an exact proof;
  3. *SMT* decides the rest via **unsatisfiability of the disequality**, optionally
     corroborated by an external solver.
- **Contracts** let a rewrite legitimately widen its output while we compare only the
  observed prefix.
- **Proof artifacts** record the run as content-addressed JSON, and the **replay**
  checker re-verifies hashes, status, solver answer, and counterexample, making each
  verdict reproducible and tamper-evident.

The proof chain in one line:

> random falsification → polynomial certificate → SMT decision → hashed, replayable artifact.

| Method | Guarantee |
|---|---|
| Random / edge testing | Sound **refutation** only (fast counterexamples) |
| Symbolic normal form | **Proof** of equivalence over all integer inputs |
| SMT (z3) | **Proof** or counterexample; fallback for complex cases |
| External corroboration | Independent cross-check of the SMT verdict |
| Hashed artifact + replay | **Reproducibility** and **tamper-evidence** |
''')

# ---------------------------------------------------------------------------
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "FHE Verify (uv)", "language": "python", "name": "fhe-verify-demo"},
    "language_info": {"name": "python"},
}

out_path = Path(__file__).resolve().parent / "verification_walkthrough.ipynb"
with out_path.open("w", encoding="utf-8") as fh:
    nbf.write(nb, fh)
print("wrote", out_path, "with", len(cells), "cells")
