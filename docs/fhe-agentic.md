# Agentic FHE Optimizer

Code-level documentation for the **agentic approach to Fully Homomorphic
Encryption (FHE) circuit optimization**
([chehab-llm/agentic-approach/](../chehab-llm/agentic-approach/)): an
*LLM-as-optimizer* system in which a reasoning coding agent rewrites CHEHAB
**VecLang** programs, while a passive, audit-grade Python toolbox parses, scores,
and *proves* every candidate before it is accepted.

The central design claim is a clean separation of concerns:

> **The agent does the optimization. The tools do the verification.**
>
> Search, candidate generation, and trade-off resolution live entirely in the
> language model. The Python code never rewrites an expression, never makes an
> optimization decision, and never silently downgrades a correctness guarantee.

This split is what makes the approach defensible: an LLM is free to be creative
because every rewrite it proposes is checked by a deterministic pipeline
(random testing → symbolic normalization → SMT) and, where a built backend is
available, *executed end-to-end* through real homomorphic-encryption parameters
(CHEHAB codegen → SEAL/BFV compilation → binary execution).

This is a sibling of the other two LLM-facing systems documented here: where
[mcp-server.md](mcp-server.md) exposes the compiler as typed MCP tools and
[fhe-assistant.md](fhe-assistant.md) is a PydanticAI agent that calls that
surface, the agentic optimizer packages FHE optimization knowledge as **skills**
that an off-the-shelf coding agent (Codex, Claude, OpenCode/Kimi, Haiku) loads
and executes directly.

## Contents

1. [System architecture](#1-system-architecture)
2. [The VecLang language](#2-the-veclang-language)
3. [Cost model and metrics](#3-cost-model-and-metrics)
4. [Verification pipeline](#4-verification-pipeline)
5. [Toolbox reference](#5-toolbox-reference)
6. [The optimization workflow](#6-the-optimization-workflow)
7. [Skills and agents](#7-skills-and-agents)
8. [Dependencies and setup](#8-dependencies-and-setup)
9. [Running and reproducing](#9-running-and-reproducing)
10. [Output schema and results](#10-output-schema-and-results)

### At a glance

- **Problem.** FHE compilation is dominated by multiplicative depth, an
  expensive and uneven operation mix (a ciphertext–ciphertext multiply costs
  ~200× an addition; a rotation ~150×), and data-layout choices. Classical
  compiler passes optimize one driver at a time; an LLM can reason about all
  three jointly.
- **Approach.** Package the optimization knowledge as **skills** (a `SKILL.md`
  contract plus reference documents plus a Python `tools/` library) that a
  coding agent loads and executes. The agent proposes rewrites; the tools score
  and verify them.
- **Safety.** Every accepted rewrite is proved equivalent under an explicit
  *observation contract*, using a layered verifier that fails safely
  (`inconclusive` is never treated as proof). Each verification can emit a
  replayable proof bundle.
- **Realism.** A SEAL-calibrated proxy guides the search cheaply; finalists are
  compiled and executed against real HE parameters to obtain genuine
  `execution_time_ms` and `remaining_noise_budget`.
- **Implementation.** The toolbox is **pure standard-library Python** plus an
  optional `z3-solver` (and an optional `cvc5` CLI for cross-checking). No
  heavyweight symbolic-math or parsing dependency is used — the parser, the
  polynomial canonicalizer, and the cost model are all hand-written and audited.

The canonical, most self-contained skill is
[`.codex/skills/fhe-optimizer-tools-only/`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only);
this document uses it as the primary reference and notes where the other skills
diverge.

---

## 1. System architecture

### 1.1 The central idea: optimizer vs. verifier

The system is an **LLM-as-optimizer**. A reasoning coding agent (OpenAI Codex,
GitHub Copilot, Claude, OpenCode/Kimi, or a smaller model such as Haiku) is
handed a CHEHAB **VecLang** program and asked to produce a cheaper, *provably
equivalent* program. The agent is the only component that searches the space of
rewrites.

Everything shipped in Python is a **passive toolbox**. It answers questions —
*"is this expression well-typed?"*, *"how expensive is it?"*, *"is it equivalent
to the original?"*, *"how fast does it actually run under FHE?"* — but it never
makes a decision and never mutates an expression on its own.

```
                 +---------------------------------------------+
                 |                  AGENT (LLM)                |
                 |  reads SKILL.md + references, then:         |
                 |   * plans the optimization                 |
                 |   * generates candidate rewrites           |
                 |   * resolves cost/safety trade-offs        |
                 |   * selects the final expression           |
                 +---------------------------------------------+
                        | calls tools          ^ reads results
                        v                       |
   +------------------------------------------------------------------+
   |                       PASSIVE TOOLBOX (tools/)                    |
   |                                                                  |
   |  parse_sexpr -> validate_chehab -> compute_metrics               |
   |                                    weighted_proxy_cost           |
   |                                                                  |
   |  verify_equivalence:  random -> symbolic -> SMT (+ corroboration)|
   |                                    |                             |
   |                                    +-> proof artifacts (replay)  |
   |                                                                  |
   |  run_veclang_expression[_repeated]:                              |
   |      codegen -> cmake configure -> cmake build -> HE binary run  |
   |      +-> execution_time_ms, remaining_noise_budget               |
   +------------------------------------------------------------------+
```

This is the architectural commitment that everything else follows from:

1. **Tools are passive.** They never optimize, never auto-rewrite, never
   silently fall back to a weaker guarantee.
2. **Fail safely.** Verification layers escalate (random → symbolic → SMT) and a
   single-backend `proved` is downgraded to `inconclusive` if an independent
   solver disagrees.
3. **Measure, don't guess.** A calibrated proxy guides the cheap inner search,
   but finalists are run end-to-end against real HE parameters.
4. **Reproducible artifacts.** Any verification can persist a manifest + SMT
   query + symbolic certificate + counterexample that an independent checker
   re-derives from scratch.

### 1.2 What a "skill" is

A *skill* is the unit of packaging that a coding agent loads. Each skill folder
contains:

```
<skill>/
|- SKILL.md            # the contract/prompt the agent reads on invocation
|- requirements.txt    # python dependencies (z3-solver)
|- agents/openai.yaml  # display name, default prompt, invocation policy
|- references/         # markdown loaded into the agent's context
|   |- veclang_spec.md
|   |- metrics.md
|   |- fhe_optimization_principles.md
|   `- mcp_workflow.md
|- tools/              # the passive Python toolbox (see section 5)
`- tests/              # pytest regression + dataset suites
```

When the agent is invoked, it reads `SKILL.md` (which references the documents in
`references/`), then drives the functions in `tools/`. The reference documents
are not decoration — they are the agent's *prompt context*, loaded in a
prescribed order, and they encode the FHE domain knowledge that an off-the-shelf
model would not otherwise have.

### 1.3 The four skill variants

All four skills share the same workflow, the same output schema, and roughly 80%
of the Python toolbox. **They differ only in how real HE metrics are obtained**
(and, for the layout variant, in the cost weights and the extra reference
literature).

| Skill | Real-execution backend | Use when |
|-------|------------------------|----------|
| **`fhe-optimizer`** | CHEHAB **MCP server** (`chehab.run_veclang_expression*` tools) | A CHEHAB MCP server is reachable. |
| **`fhe-optimizer-tools-only`** | In-process Python ([`tools/veclang_runner.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/veclang_runner.py)) | No MCP available — same pipeline, no server. *(canonical reference)* |
| **`fhe-optimizer-symbolic`** | *None* — symbolic ranking only | Real execution unavailable; rank by proxy + verified equivalence. |
| **`fhe-data-layout-optimizer`** | Hardened in-process Python ([`tools/veclang_execution.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-data-layout-optimizer/tools/veclang_execution.py)) | Layout-first; ships packing literature; **exhaustive** (not bounded) search; a layout-tuned cost table. |

The differences in detail:

- **`fhe-optimizer` (MCP-backed).** Real metrics come from exactly two MCP tools
  and nothing else (never `tools/list`, never `egraph_optimize`, never
  `compile_benchmark`). Bounded multi-candidate search; finalists measured as
  1 warm-up + 3 measured runs, ranked by the median.
- **`fhe-optimizer-tools-only` (no MCP).** Identical search policy, but real
  metrics come from a direct Python call into `veclang_runner.py`. It requires
  `CHEHAB_WORKSPACE_ROOT` to point at a built CHEHAB tree, and it forbids every
  `chehab.*` MCP call by policy.
- **`fhe-optimizer-symbolic`.** Drops the real-execution backend entirely;
  execution metrics are reported as `null`. Used when only the static proxy and
  the equivalence proof are available.
- **`fhe-data-layout-optimizer` (layout-first).** Adds a mandatory
  documentation-reading graph (`packing_foundations → data_layout →
  slot_assignment → verification_contracts → …`), classifies the bottleneck into
  one of six packing buckets, keeps *every* verified candidate (no
  proxy-dominated pruning), ranks primarily by measured runtime, and uses a
  simpler layout-tuned weight table (see section 3).

### 1.4 Life of one optimization run

A single run, end to end:

1. **Invocation.** A driver (or a human) invokes the skill with a VecLang
   expression and an optional benchmark name and vector width.
2. **Parse & validate.** The agent calls `parse_sexpr` then `validate_chehab` to
   confirm the input is well-formed and well-typed.
3. **Baseline.** `compute_metrics` and `weighted_proxy_cost` give the static cost
   of the original; optionally the runner gives a real-execution baseline.
4. **Search.** The agent runs a bounded multi-candidate loop: expand → dedupe →
   score with the proxy → prune dominated candidates → measure the top few for
   real → record the selected and the strongest rejected candidates.
5. **Verify.** Each promising candidate is checked with `verify_equivalence`
   under an explicit observation contract. Only `proved` candidates may be
   accepted; `disproved`/`invalid` are rejected; `inconclusive` is treated as
   unproved.
6. **Emit.** The agent returns a strict JSON object (`schema_version:
   "lite-1.0"`) containing the baseline and optimized expressions, the
   before/after metrics, and a `<think>…</think>` block that records the full,
   evidence-based optimization trace.

Throughout, every significant tool call is appended to an audit trace
(`results/agentic_tool_trace.jsonl`) by the `@trace_tool` decorator, so a run is
fully reconstructible after the fact.

### 1.5 Where this sits in the wider project

The agentic approach is one of several optimization strategies in the CHEHAB
research codebase, alongside an e-graph rewriter, a reinforcement-learning
optimizer, and evolutionary methods (see [fhe-evolve.md](fhe-evolve.md)). They
share the same VecLang runtime and HE template, so their results are directly
comparable on a common benchmark set (image kernels such as `box_blur`,
`gx_kernel`, `roberts_cross`; linear-algebra kernels such as `matrix_mul`,
`lin_reg`; and synthetic `tree_*_poly` circuits). Comparison harnesses evaluate
every optimizer through the *same* `veclang_runtime + he_template` path so that
the only variable is the optimized expression itself.

---

## 2. The VecLang language

VecLang is CHEHAB's S-expression intermediate representation for homomorphic
circuits. It is the *object* of optimization: the agent receives a VecLang
program and must return a cheaper VecLang program with identical observable
semantics. The full grammar lives in each skill's
[`references/veclang_spec.md`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/references/veclang_spec.md);
this section is the self-contained reference.

### 2.1 Grammar

```
expr   := const | symbol | "(" op_name expr+ ")"
const  := integer                          ; e.g. 0, 1, -3
symbol := /[A-Za-z_][A-Za-z0-9_]*/         ; e.g. in_0_0, in_<row>_<col>, c12
```

A program is therefore a prefix-notation tree of constants, symbols, and
operator applications. There are no binding forms — VecLang deliberately has **no
`let`, no common-subexpression bindings, and no variables introduced by the
program itself**. Every symbol is an input.

### 2.2 Operators

VecLang has two layers: a **scalar** layer and a **vector** (SIMD-packed) layer.
The vector layer is what makes FHE optimization interesting, because a single
ciphertext packs many plaintext slots, and operating on the packed vector is far
cheaper than operating on each lane separately.

| Operator | Form | Meaning / notes |
|----------|------|-----------------|
| Add | `(+ a b)` | scalar addition — **strictly binary** |
| Multiply | `(* a b)` | scalar multiplication — **strictly binary** |
| Subtract | `(- a b)` | scalar subtraction (binary form) |
| Negate | `(- a)` | unary negation |
| Pack | `(Vec e0 e1 … en)` | build a vector from scalar lanes |
| Rotate | `(<< v k)` | cyclic rotation of vector `v` by `k`; **`k` must be an integer literal** |
| Vector add | `(VecAdd v1 v2)` | lane-wise add of equal-length vectors |
| Vector subtract | `(VecMinus v1 v2)` | lane-wise subtract |
| Vector multiply | `(VecMul v1 v2)` | lane-wise multiply |
| Vector negate | `(VecNeg v)` | lane-wise negate |
| Fused rotate-add | `(VecAddRot v k)` | semantically `VecAdd(v, <<(v, k))` |
| Fused rotate-sub | `(VecMinusRot v k)` | semantically `VecMinus(v, <<(v, k))` |
| Fused rotate-mul | `(VecMulRot v k)` | semantically `VecMul(v, <<(v, k))` |

The **fused rotation operators** are the workhorses of FHE vectorization: a
"rotate-and-reduce" pattern (used in dot products, convolutions, and reductions)
collapses into a chain of fused operators, each of which is one rotation plus one
arithmetic op.

### 2.3 Typing rules

Type checking is performed by `validate_chehab`
([`tools/semantics.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/semantics.py)).
Every expression has a `TypeInfo` that is either a **scalar** or a **vector of a
fixed width**, and the validator enforces:

1. **`+` and `*` are strictly binary.** N-ary forms such as `(+ a b c)` are a
   validation error. This keeps the cost model and the polynomial canonicalizer
   unambiguous.
2. **`-` is unary or binary** — `(- a)` negates, `(- a b)` subtracts.
3. **Rotation amounts must be `Const` integer literals.** `(<< v k)` where `k` is
   a symbol is rejected; the shift must be statically known so the cost and the
   semantics are well-defined.
4. **One consistent vector width per expression.** Every `Vec`/`VecAdd`/… inside
   a single expression must agree on width; mixing a 16-lane and a 32-lane vector
   is a type error.
5. **`Vec` lanes are scalars.** A `Vec` packs scalar expressions; you cannot nest
   a `VecAdd` directly inside a `Vec`.

The operator sets are defined explicitly:

```python
SCALAR_OPS = {"+", "-", "*"}
VECTOR_OPS = {"Vec", "VecAdd", "VecMinus", "VecMul", "VecNeg",
              "<<", "VecAddRot", "VecMinusRot", "VecMulRot"}
ALLOWED_OPS = SCALAR_OPS | VECTOR_OPS
```

### 2.4 Forbidden constructs

The following are explicitly **not** part of VecLang, and the validator (or the
`SKILL.md` contract) rejects them:

- `VecRot` and `>>` — only `<<` exists, and only with a literal amount.
- N-ary `+` / `*`.
- `let` bindings or any form of CSE — the agent may not introduce names.

Forbidding CSE is a deliberate choice: it keeps the IR a pure tree, which is what
makes random testing, polynomial canonicalization, and SMT encoding all
straightforward and sound.

### 2.5 Reference semantics

`tools/semantics.py` also ships a **reference interpreter**, `evaluate_expr`, that
evaluates a VecLang tree over a concrete environment (a mapping from symbol name
to integer). Scalars evaluate to integers; vectors evaluate to Python lists of
integers; rotation is cyclic on the lane list; fused operators expand to their
definitions. This interpreter is the ground truth used by the random testing
stage of the verifier (see section 4).

### 2.6 Worked examples

```lisp
; valid — a 2-lane packed vector of scalar sums
(Vec (+ a b) (+ c d))

; valid — fused rotate-and-multiply: v * rotate(v, 2)
(VecMulRot (Vec a b c d) 2)

; valid — multiply by a plaintext constant (cheaper pt-ct path)
(* a 3)

; INVALID — n-ary add
(+ a b c)

; INVALID — Vec lane is itself a vector op
(Vec (VecAdd v1 v2) a)

; INVALID — rotation amount is a symbol, not a literal
(<< v k)
```

A real before/after pair from the saved results illustrates the *scale* of the
rewrites the agent performs. The `matrix_mul_16` benchmark starts as a fully
unrolled scalar tree with **4096 scalar multiplications and 3840 scalar
additions** (7937 total operator nodes); the agent rewrites it into a packed form
with **16 `VecMul` and 15 `VecAdd`** (63 total nodes) at the same multiplicative
depth — a two-orders-of-magnitude reduction in operation count that the verifier
then proves equivalent. See section 10 for the full example.

---

## 3. Cost model and metrics

Optimization needs a notion of "better." FHE makes this subtle, because the cost
of an operation depends not just on *what* it is but on *what its operands are*
(plaintext vs. ciphertext) and on the *depth* of multiplications above it. This
section describes the cost model implemented in
[`tools/metrics.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/metrics.py)
and the ranking objectives the agent optimizes.

### 3.1 Why these three drivers

FHE compilation cost is dominated by three things:

| Driver | Why it matters |
|--------|----------------|
| **Multiplicative depth** | Sets the minimum encryption parameters. Reducing depth from 3 → 2 can mean 2–4× smaller parameters and a proportional speedup of *every* operation in the circuit. It is the single strongest predictor of latency and noise consumption. |
| **Weighted operation mix** | Operations are wildly uneven. A ciphertext–ciphertext multiply costs ~200× a polynomial add; a rotation ~150×; a multiply by a *plaintext* constant is ~13× cheaper than ciphertext–ciphertext. Two circuits of equal depth can differ by an order of magnitude in runtime. |
| **Data layout** | Slot placement determines how many rotations and repacking steps a circuit needs. A locally good rewrite can become globally bad if it breaks downstream layout compatibility. |

Classical compiler passes attack one driver at a time. The agentic approach lets
the LLM reason about all three jointly — but only because the cost model below
gives it a cheap, faithful way to compare candidates without compiling each one.

### 3.2 The metrics

`compute_metrics(expr)` returns a `Metrics` dataclass with:

- **`multiplicative_depth`** — the longest chain of multiplicative operators
  (`*`, `VecMul`, `VecMulRot`) from a leaf to the root. This is the dominant FHE
  objective.
- **`expression_depth`** — the maximum tree depth.
- **`total_operations`** — the count of operator nodes.
- **`operation_counts`** — a per-operator histogram (e.g. `{"VecMul": 16,
  "VecAdd": 15, "Vec": 32}`).
- **`rotation_count`** — the number of rotation-like operators.

The multiplicative and rotation operator sets are defined explicitly:

```python
MUL_OPS      = {"*", "VecMul", "VecMulRot"}
ROTATION_OPS = {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}
```

### 3.3 The SEAL/BFV-calibrated weight table

`weighted_proxy_cost(expr)` sums per-node weights calibrated against a real SEAL
BFV backend. The weights are the actual table from `tools/metrics.py`:

```python
_WEIGHT_ADD       = 1     # polynomial add            (~7 us)
_WEIGHT_MUL_PT_CT = 15    # multiply_plain, no relin   (~100 us)
_WEIGHT_MUL_CT_CT = 200   # tensor product + relin     (~3.5 ms)
_WEIGHT_ROTATION  = 150   # key switching              (~3 ms)

OP_WEIGHTS_CT_CT = {
    "+": 1, "-": 1, "*": 200, "<<": 150,
    "Vec": 0,                       # plaintext packing is free
    "VecAdd": 1, "VecMinus": 1, "VecNeg": 1, "VecMul": 200,
    "VecAddRot":   150 + 1,         # rotation + add  = 151
    "VecMinusRot": 150 + 1,         # = 151
    "VecMulRot":   150 + 200,       # rotation + mul  = 350
}

OP_WEIGHTS_PT_CT = {                # cheaper plaintext-operand variants
    "*": 15, "VecMul": 15,
    "VecMulRot": 150 + 15,          # = 165
}
```

| Operator | Weight | Real SEAL BFV cost it models |
|----------|-------:|------------------------------|
| `+`, `-`, `VecAdd`, `VecMinus`, `VecNeg` | 1 | polynomial add (~7 us) |
| `*`, `VecMul` (× plaintext constant) | 15 | `multiply_plain`, no relinearization (~100 us) |
| `*`, `VecMul` (ct × ct) | 200 | tensor product + relinearization (~3.5 ms) |
| `<<` | 150 | key switching (~3 ms) |
| `VecAddRot`, `VecMinusRot` | 151 | rotation + add |
| `VecMulRot` (ct × ct) | 350 | rotation + multiply |
| `Vec` | 0 | plaintext packing — free |

Two properties of this model are important and easy to miss:

1. **It is type-aware.** `weighted_proxy_cost` auto-detects plaintext operands — a
   `Const`, or a `Vec` whose lanes are all `Const` — and charges the cheaper
   `pt-ct` weight (15) instead of the `ct-ct` weight (200). This is why `(* a 3)`
   is far cheaper than `(* a b)`: multiplying by a constant never relinearizes.
   The detection is done by `_has_plaintext_operand`.
2. **Rotation amount does not affect cost.** Every SEAL rotation is one
   key-switching operation regardless of the shift, so `(<< v 1)` and `(<< v 17)`
   cost the same 150. (The layout-first skill is the one exception — see below.)

### 3.4 The layout-first variant's weights

The `fhe-data-layout-optimizer` skill uses a different, simpler, layout-tuned
weight table, because its objective is to expose *layout* trade-offs rather than
to precisely model SEAL micro-costs. Its weights are: scalar ops 250, `<<` 50,
`VecAdd*` family 1, `VecMul` 100, `VecMulRot` 120, **plus `abs(rotation_amount)`
per rotation node**. Unlike the calibrated table, this variant *does* let the
rotation distance influence cost, which nudges the agent toward layouts that keep
data local.

### 3.5 Ranking objectives and decision priorities

The agent does not optimize a single scalar. It optimizes a small lexicographic
priority order, defined in
[`references/metrics.md`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/references/metrics.md):

1. **Minimize `multiplicative_depth` and `weighted_proxy_cost` jointly** (equal
   priority). These are the two primary objectives; trade-offs between them are
   kept alive until measured evidence separates them.
2. **`execution_time_ms` is a secondary validation signal** — used to rank
   finalists, not to drive the inner search.
3. **`remaining_noise_budget` is a validity gate, not an objective** — a
   candidate that exhausts the noise budget is rejected or penalized; a candidate
   is never rewarded merely for having *more* budget.
4. **Deterministic tie-break order:** `multiplicative_depth →
   weighted_proxy_cost → execution_time_ms → total_operations →
   expression_depth`.
5. The agent returns `no_more_actions` only when its tested finalists are not
   better than the baseline beyond the runtime noise margin (≤ 3%).

The cost proxy is fast enough to score thousands of candidates, which is exactly
why the search can be broad while the (expensive) real-execution backend is
reserved for the handful of finalists.

---

## 4. Verification pipeline

The verifier is the heart of the safety story. Because the LLM is free to propose
any rewrite, *nothing* it proposes may be trusted until the toolbox has proved it
equivalent to the baseline. This section describes the equivalence contracts, the
three-stage verifier, and the replayable proof artifacts.

The single entry point is
[`verify_equivalence`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/verify.py)
in `tools/verify.py`:

```python
from tools.contracts import strict_contract, input_projection_contract
from tools.verify import verify_equivalence

result = verify_equivalence(
    "(+ a b)", "(+ b a)",
    contract=strict_contract(),
    proof_output_dir="/tmp/fhe_proofs",   # optional -> emits replayable artifacts
)
# result.status in {"proved", "disproved", "inconclusive", "invalid"}
```

### 4.1 Observation contracts

Equivalence is only meaningful *relative to what an observer can see*. Many useful
FHE rewrites change the **width** of the output — a layout change might compute
the answer in the first N lanes of a wider vector while leaving the rest as
scratch. A naive lane-for-lane comparison would wrongly reject such a rewrite.

Contracts ([`tools/contracts.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/contracts.py))
make the observation policy explicit. An `EquivalenceContract` pairs a left and a
right `OutputAdapter`, where an adapter is either:

- **`identity`** — observe the whole output, or
- **`input_projection(width=N)`** — observe only the first `N` lanes.

Two contracts ship:

| Contract | Left adapter | Right adapter | Comparison |
|----------|--------------|---------------|------------|
| `strict_contract()` | identity | identity | full lane-wise equality; both sides must have the same width |
| `input_projection_contract()` | identity | `input_projection` (width inferred = left width) | compare the full left output to the first-`N` lanes of the right; requires `left_width ≤ right_width` |

The discipline the `SKILL.md` enforces is: **try `strict_contract()` first**, and
only widen to `input_projection_contract()` when the benchmark's semantics
genuinely observe a prefix of a wider result. The contract is always passed
explicitly — the verifier never guesses the observation policy.

### 4.2 The three stages

`verify_equivalence` runs three stages **in order**, escalating from cheap and
incomplete to expensive and complete. The first stage to reach a definitive
verdict wins.

**Stage 1 — Random differential testing.** The reference interpreter
(`evaluate_expr`) is run on both expressions over many random assignments — 50
trials by default. The first 5 trials use deterministic edge-value mixes drawn
from `[0, 1, -1, 2, -2]` (to catch the common cases that random sampling misses);
the rest are random integers in `[-10000, 10000]`. The outputs are compared
*through the contract's adapters*. The first mismatch ⇒ **`disproved`**, with a
JSON counterexample (the offending assignment and the two differing outputs).
This is fast and is the common way bad rewrites die. If all trials agree, the
verifier continues — passing random tests is evidence, not proof.

**Stage 2 — Symbolic normalization.** Both expressions are encoded as **canonical
multivariate polynomials** with integer coefficients
([`tools/normal_form.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/normal_form.py)).
A polynomial is a `Dict[Monomial, int]`, where a monomial is a sorted tuple of
`(variable, exponent)` pairs. Two expressions are equivalent **iff their
canonical polynomials are equal**, which reduces to exact dictionary comparison.
This stage is *sound and complete for the polynomial fragment* — which is most of
what these circuits are — and it is exact (no floating point, no sampling). It is
bounded by `SymbolicLimits(max_terms_per_poly=50_000, max_total_terms=400_000)`.
On overflow the stage is **skipped, not failed**: verification falls through to
SMT rather than returning a wrong answer.

**Stage 3 — SMT with cross-solver corroboration.** The final stage encodes the
disequality `left ≠ right` (through the contract) as an SMT query and asks a
solver whether it is satisfiable
([`tools/smt.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/smt.py)):
**UNSAT ⇒ `proved`** (no input makes them differ); **SAT ⇒ `disproved`**, with
the satisfying assignment as a counterexample; **solver unavailable / `unknown` ⇒
`inconclusive`**. Z3 is the primary solver (lazy-imported; if `z3-solver` is
missing the stage returns `inconclusive` rather than crashing). Crucially, the
result is **corroborated** against an independent external solver — **cvc5** by
default, invoked as a subprocess (`cvc5 --lang=smt2 --produce-models`). If a
corroborator *disagrees* with the primary verdict, the result is **downgraded to
`inconclusive`**. A missing corroborator does not change the verdict; only an
actual disagreement does. This guards against a single-solver bug silently
certifying a wrong rewrite.

#### Final verdicts

| Status | Meaning | Agent action |
|--------|---------|--------------|
| `proved` | equivalence established | accept the candidate |
| `disproved` | a counterexample exists | reject; keep a verified fallback |
| `inconclusive` | no stage could decide (or solvers disagreed) | **treat as unproved**; document the uncertainty |
| `invalid` | an input failed to parse or type-check | reject |

The contract is explicit that `inconclusive` is **never** proof.

### 4.3 Replayable proof artifacts

When `proof_output_dir` is supplied, the verifier writes a self-describing,
tamper-evident bundle
([`tools/proof_artifacts.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/proof_artifacts.py))
into a timestamped directory `verify_<UTC>_<8-hex-uuid>/`:

- **`manifest.json`** (schema `fhe-proof-v1`) — both expressions and their
  SHA-256 hashes, the contract, the run configuration, the per-stage status
  (`random` / `symbolic` / `smt`), tool versions (Python, platform, Z3), a file
  index, and the exact replay command.
- **`query.smt2`** — the exact SMT query that was solved (when SMT ran).
- **`symbolic_certificate.json`** — a per-lane SHA-256 plus a human-readable
  preview of the canonical polynomial.
- **`counterexample.json`** — the failing assignment (when `disproved`).

### 4.4 Independent replay

[`tools/replay_proof.py`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools/replay_proof.py)
is a CLI that re-derives the verdict from a manifest **without trusting it**:

```bash
python -m tools.replay_proof /path/to/verify_<UTC>_<uuid>/manifest.json
```

It (1) re-hashes both expressions and confirms they match the recorded SHA-256
(detecting tampering); (2) re-runs `verify_equivalence` with the recorded
configuration and compares the fresh verdict to the recorded one; (3) replays
each external solver against the saved `query.smt2`; (4) re-evaluates the saved
counterexample to confirm it still violates the contract; and (5) exits 0 **only
if every check passes**.

This is what makes the proofs *audit-grade*: a reviewer who does not trust the
agent, the tools, or the recorded result can independently reconstruct the
verdict from the artifacts alone.

### 4.5 Test coverage

The verifier is itself covered by a pytest suite (in each skill's `tests/`):

- `test_results_json_suite.py` — runs all historical benchmark cases through
  parser round-trip, type validation, metric equality against the recorded
  before/after, and the strict / input-projection equivalence policy.
- `test_smt_modes.py` — strict vs. prefix contracts, missing-Z3 ⇒ `inconclusive`,
  unknown-result handling.
- `test_smt_corroboration.py` — backend disagreement ⇒ `inconclusive`; a missing
  solver does not change the verdict.
- `test_proof_artifacts.py`, `test_verify_replay_edges.py` — full write→replay
  round-trip, hash-tampering detection, schema-mismatch rejection.

---

## 5. Toolbox reference

This is a file-by-file reference for the passive Python toolbox. It uses the
canonical skill,
[`.codex/skills/fhe-optimizer-tools-only/tools/`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/tools),
as the source; the other skills share these modules almost verbatim (the
differences are noted in sections 1 and 3).

A design fact worth stating up front: **the entire toolbox is pure Python
standard library plus an optional `z3-solver`.** There is no `sympy`, no `lark`,
no `networkx`, no `pydantic`. The parser, the polynomial canonicalizer, and the
cost model are all hand-written so that every line on the correctness path can be
audited. The only external solver dependency, `cvc5`, is invoked as a CLI
subprocess and is optional.

```
tools/
|- __init__.py          # package marker / docstring
|- ast.py               # the AST node types and tree utilities
|- parser.py            # S-expression tokenizer + recursive-descent parser
|- semantics.py         # type validation + reference interpreter
|- metrics.py           # FHE cost model and metrics
|- normal_form.py       # canonical multivariate-polynomial form
|- smt.py               # Z3 encoding + cross-solver corroboration
|- verify.py            # the three-stage verify_equivalence pipeline
|- contracts.py         # observation contracts for equivalence
|- proof_artifacts.py   # tamper-evident proof bundle writer
|- replay_proof.py      # CLI that re-derives a verdict from a manifest
|- tracing.py           # @trace_tool JSONL audit logger
`- veclang_runner.py    # real HE execution backend (codegen -> cmake -> binary)
```

### 5.1 `ast.py` — the AST

**Imports:** `dataclasses`, `typing`. Three frozen-dataclass node types model the
VecLang tree: `Const(value: int)` (an integer literal), `Var(name: str)` (an
input symbol), and `Op(op: str, args: Tuple[Expr, ...])` (an operator
application). Utilities: `to_sexpr(expr) -> str` serializes an AST back to its
canonical prefix S-expression string (used for deduplication and the result
JSON); `walk(expr) -> Iterable[Expr]` yields every node. Immutability
(`frozen=True`) makes nodes hashable and safe as dictionary keys and set members,
which deduplication and canonicalization rely on.

### 5.2 `parser.py` — parsing

**Imports:** `ast` (own), `typing`, `dataclasses`. `ParseError(ValueError)` is
raised on a syntax error, carrying a byte offset. `tokenize(s) -> List[Token]` is
a hand-written lexer (each `Token` records text + byte position). `parse_sexpr(s)
-> Expr` is the public entry point (traced): tokenize, recursive-descent parse,
error on trailing tokens. Precise byte offsets in errors make agent
self-correction reliable.

### 5.3 `semantics.py` — typing and evaluation

**Imports:** `ast` (own), `dataclasses`, `typing`, `random`. Defines the operator
sets and subsets, `TypeInfo(kind, vec_len)`, `validate_chehab(expr) -> TypeInfo`
(traced; the type checker enforcing the section-2 rules), `collect_variables`,
`generate_random_assignments`, and `evaluate_expr(expr, env)` — the reference
interpreter that is the ground truth for random differential testing.

### 5.4 `metrics.py` — the cost model

**Imports:** `dataclasses`, `typing`, `ast` (own). Holds the weight tables
`OP_WEIGHTS_CT_CT` / `OP_WEIGHTS_PT_CT` and the sets `MUL_OPS` / `ROTATION_OPS`
(full table in section 3); the `Metrics` dataclass; `compute_metrics(expr)`
(traced); `weighted_proxy_cost(expr)` (traced; type-aware via
`_has_plaintext_operand`); `score_expr` / `score_expr_weighted` (lexicographic
ranking keys); and `count_rotations`.

### 5.5 `normal_form.py` — canonical polynomials

**Imports:** `dataclasses`, `typing`, `ast` (own). Types `Monomial = Tuple[Tuple[
str, int], ...]` and `Poly = Dict[Monomial, int]`; `SymbolicError` /
`SymbolicComplexityError`; `SymbolicLimits(max_terms_per_poly=50_000,
max_total_terms=400_000)`; the polynomial algebra (`poly_const`, `poly_var`,
`poly_add`, `poly_sub`, `poly_mul` — each enforcing the limits — `poly_is_equal`,
`poly_to_string`); and `encode_polynomial_expr(expr, limits) -> Poly`. This is the
exact, sampling-free heart of stage 2 of the verifier.

### 5.6 `smt.py` — SMT backend

**Imports:** `dataclasses`, `subprocess`, `typing`, `ast` (own), `contracts`.
`_require_z3()` lazily imports Z3 (raising `SmtError` if absent, which the caller
turns into `inconclusive`); `encode_expr(...)` encodes an AST into Z3
integer/array terms (scalar and vector); `cvc5` is invoked as `cvc5 --lang=smt2
--produce-models` with `_run_corroboration` / `_has_corroboration_conflict` /
`_format_corroboration` implementing the cross-check (default corroborator tuple
`("cvc5",)`); `check_equivalence(...)` (traced) builds `left ≠ right`, solves, and
corroborates, downgrading to `inconclusive` on disagreement.

### 5.7 `verify.py` — the pipeline

**Imports:** `dataclasses`, `json`, `typing`, `ast` (own), plus `contracts`,
`normal_form`, `parser`, `proof_artifacts`, `semantics`, `smt`, `tracing`. The
`VerifyResult` carries `status`, `message`, optional `counterexample`,
`smt_result`, `proof_artifact_dir`, `proof_manifest_path`, and an `ok` property.
`verify_equivalence(...)` (traced) orchestrates random → symbolic → SMT, applies
the contract, and optionally writes proof artifacts (see section 4).

### 5.8 `contracts.py` — observation contracts

**Imports:** `dataclasses`, `typing`, `ast` (own). `OutputAdapter(kind, width)`
(`identity` or `input_projection`); `ResolvedContract`; `EquivalenceContract`
(with `.resolve(left_width, right_width)`); the constructors `strict_contract()`,
`input_projection_contract()`, `contract_from_dict(...)`, and the
adapter-application helpers.

### 5.9 `proof_artifacts.py` — proof bundles

**Imports:** `dataclasses`, `datetime`, `hashlib`, `json`, `pathlib`, `platform`,
`uuid`, `contracts`. Schema constant `"fhe-proof-v1"`; `sha256_text`,
`utc_timestamp`, `tool_versions` (Python/platform/Z3); `create_artifact_dir(base)`
→ `verify_<UTC>_<uuid>/`; `write_artifacts(...)` → `manifest.json`, `query.smt2`,
`symbolic_certificate.json`, `counterexample.json`.

### 5.10 `replay_proof.py` — independent replay

**Imports:** `argparse`, `json`, `pathlib`, `typing`, plus the verification
modules. A CLI (`python -m tools.replay_proof <manifest>`) that re-hashes the
expressions, re-runs the verifier, replays the SMT query against each external
solver, re-checks the counterexample, and exits non-zero on any mismatch (see
section 4.4).

### 5.11 `tracing.py` — audit logging

**Imports:** `functools`, `json`, `os`, `time`, `traceback`, `dataclasses`,
`datetime`, `pathlib`, `typing`. The `@trace_tool` decorator appends one JSONL
line per call to `$AGENTIC_TRACE_DIR/tool_trace.jsonl` (default
`./results/agentic_tool_trace.jsonl`), recording `ts`, `tool`, `elapsed_ms`,
JSON-safe `inputs` and `output`, `error`, and a `benchmark` tag from
`$AGENTIC_BENCHMARK_NAME`. It **never raises** — a tracing failure is swallowed so
the tools stay stable. Decorated entry points: `parse_sexpr`, `validate_chehab`,
`compute_metrics`, `weighted_proxy_cost`, `verify_equivalence`,
`check_equivalence`, `run_veclang_expression`, `run_veclang_expression_repeated`.

### 5.12 `veclang_runner.py` — real HE execution

**Imports:** `logging`, `re`, `shutil`, `subprocess`, `dataclasses`, `pathlib`,
`uuid`, `ast` (own), `parser`, `tracing`. This is the in-process real-execution
backend used by the `tools-only` skill. For each candidate it builds a *fresh*
CHEHAB pipeline under `<build_dir>/veclang_runs/<uuid>/`:

```
veclang_runs/<uuid>/
|- vectorized_code.txt    # "<expr>\n<width width 1 0>\n"
|- inputs.txt             # symbol names + type indicators
`- bench/
   |- fhe_io_example.txt  # input slot values per symbol
   `- he/                 # CMakeLists.txt, main.cpp, utils.* (copied template)
      `- build/main       # the compiled SEAL binary
```

The stages are `codegen` (run `veclang_runtime`) → `he_configure` (`cmake -S . -B
build`) → `he_build` (`cmake --build build`) → `he_execution` (`./main`).
`stdout`/`stderr` are parsed for `execution_time_(ms)` and
`Remaining_noise_budget`. Key types and functions: `VecLangRunnerConfig`
(`workspace_root`, `build_dir`, `vector_width` (inferred if `None`),
`input_slot_count` (default 1), `default_input_value`, `timeout_seconds`,
`execution_runs`); `CommandResult`, `RunResult`, `RepeatedRunResult` (structured
records of each subprocess and the parsed metrics);
`run_veclang_expression(expr, config) -> RunResult` (traced; one full
build-and-run); `run_veclang_expression_repeated(expr, config) ->
RepeatedRunResult` (traced; build once, run the binary `execution_runs` times,
average across non-failing runs). Critically, **the runner never raises** — a
failure surfaces as `RunResult(success=False, error_stage=…)` (one of `codegen`,
`he_configure`, `he_build`, `he_execution`), so the agent can *score* a failing
candidate rather than crash on it.

**The hardened variant.** The `fhe-data-layout-optimizer` skill ships a hardened
backend, `veclang_execution.py`, instead: it uses `subprocess.Popen` with
output-drain threads and a 2 MB output cap, real process-group termination
(`os.killpg`; `CREATE_NEW_PROCESS_GROUP` on Windows), a cooperative
`cancel_event`, and a `_run_checked` that raises `VecLangExecutionError` with a
JSON payload. It also **forces `input_slot_count = 1`** regardless of the caller,
as a deliberate calibration choice.

---

## 6. The optimization workflow

This section describes the contract the agent follows on every run, as written in
each skill's `SKILL.md` and the shared
[`references/fhe_optimization_principles.md`](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer-tools-only/references/fhe_optimization_principles.md).
It is a five-step procedure with an explicit search policy and decision order.

### 6.1 The five steps

**Step 1 — Parse & validate.** Call `parse_sexpr` then `validate_chehab`. Confirm
the operators are in the allowed set, that `+` and `*` are strictly binary, and —
if a `vector_width` was supplied — that the outer `Vec` matches it. No CSE or
`let` is allowed.

**Step 2 — Baseline metrics.** Call `compute_metrics` and `weighted_proxy_cost`
on the input and record `multiplicative_depth`, `expression_depth`,
`total_operations`, `operation_counts`, and the weighted cost. Optionally take a
real-execution baseline via `run_veclang_expression_repeated`.

**Step 3 — Bounded multi-candidate search.** This is where the LLM does its work.
It maintains a small frontier of candidate rewrites and improves it round by
round:

> **expand → dedupe (by canonical string) → score (proxy) → prune dominated →
> record the selected candidates and the strongest rejected alternatives.**

The recommended search knobs:

| Knob | Recommended value |
|------|-------------------|
| Active candidates per round | 4–8 |
| Expansions per candidate per round | 4–12 |
| Real HE checks per round | top 2–3 |
| Early stop | frontier stalled 2–3 rounds |
| Finalist measurement | 1 warm-up + 3 measured runs (rank by median) |
| Noise band for "no change" | ≤ 3% runtime difference |

The proxy cost (cheap) scores *every* candidate; the real-execution backend
(expensive) is spent only on the two or three best candidates per round. This is
the key efficiency lever — broad search guided by a faithful proxy, with real
measurement reserved for the finalists. The kinds of rewrites the agent explores
are diverse on purpose: algebraic identities, reassociation, vectorization
(turning unrolled scalar trees into packed `Vec`/`VecAdd`/`VecMul` forms),
fused-rotation reductions, and data-layout changes. Diversity matters because a
locally good rewrite can block a globally better layout, so the agent is told to
plan multiple steps ahead rather than act greedily.

**Step 4 — Verify equivalence.** Each promising candidate goes through
`verify_equivalence` with an **explicit** contract — `strict_contract()` for
same-shape rewrites, widening to `input_projection_contract()` only when the
benchmark genuinely observes a prefix of a wider output. The verdict gates
acceptance:

| Verdict | Action |
|---------|--------|
| `proved` | accept the candidate |
| `disproved` / `invalid` | reject; keep the verified fallback |
| `inconclusive` | treat as unproved; document the uncertainty in `think` |

**Step 5 — Return JSON.** Emit the strict `lite-1.0` result object (full schema in
section 10), containing the baseline and chosen expressions, the before/after
symbolic and execution metrics, and a `<think>…</think>` block.

### 6.2 The `think` block

The reasoning trace is mandatory and must be **evidence-based and explicit** —
hidden internal-only deliberation is forbidden. It must contain the objective and
constraints, the baseline reading, the candidates explored, the strongest
rejected alternatives (and why), the equivalence/validation evidence, and the
final selection rationale. This requirement is what turns a black-box
optimization into an auditable one: the trace, the tool-call log, and the proof
artifacts together let a reviewer reconstruct *why* a given rewrite was chosen.

### 6.3 Decision priorities (recap)

From section 3, the lexicographic order the agent optimizes is: (1) minimize
`multiplicative_depth` and `weighted_proxy_cost` jointly; (2) use
`execution_time_ms` as a secondary finalist-ranking signal; (3) treat
`remaining_noise_budget` as a validity gate, not an objective; (4) tie-break
`multiplicative_depth → weighted_proxy_cost → execution_time_ms →
total_operations → expression_depth`; (5) return `no_more_actions` only when
finalists are not better than the baseline beyond the noise margin.

### 6.4 Calibration rules

When a real-execution backend is used, the evaluation context must be held
**fixed across all compared candidates**, or the runtime numbers are not
comparable: (1) same `vector_width` (or always rely on inference); (2) same
`input_slot_count`; (3) same input policy (`default_input_value`, or an explicit
`input_values`). The calibration must be **self-contained** — derived from the
expression's own symbol semantics, never from the benchmark name:

- Symbols like `in_<row>_<col>` or `v_i` that each denote one logical scalar ⇒
  `input_slot_count = 1`.
- `input_slot_count > 1` only when the task explicitly states each symbol carries
  packed lanes.
- **Never** infer `input_slot_count` from a trailing `_<N>` suffix in a benchmark
  name (the `_32` in `box_blur_32` is *not* a slot count).
- Never compare two candidates measured under different settings.

---

## 7. Skills and agents

### 7.1 Skill packaging

The skills are packaged in the layout that OpenAI Codex / GitHub Copilot
understand: a directory of `SKILL.md` + `references/` + `tools/`, with an
`agents/openai.yaml` describing the invocation surface. The same skill content is
mirrored for OpenCode under `.opencode/skills/`, and a Copilot plugin manifest
lives under `.copilot-plugin/plugin.json`.

Each skill's `agents/openai.yaml` declares its display name, a short description,
a default prompt, and an invocation policy. For the canonical tools-only skill:

```yaml
interface:
  display_name: "FHE VecLang Optimizer (Tools-Only)"
  short_description: "Optimize VecLang FHE circuits safely using only local tools (no MCP)"
  default_prompt: "Use $fhe-optimizer-tools-only to optimize this VecLang
    expression: minimize multiplicative_depth and weighted_proxy_cost using only
    the local tools in tools/ (parser, metrics, contracts, verify,
    veclang_runner). Do not call any MCP tool ... Get real HE runtime/noise
    metrics by calling tools/veclang_runner.py::run_veclang_expression_repeated
    (or run_veclang_expression) directly from Python; derive input_slot_count
    from symbol semantics rather than benchmark suffixes; keep vector_width and
    input policy fixed across comparisons."

policy:
  allow_implicit_invocation: true
```

`allow_implicit_invocation: true` means the agent may select the skill on its own
when the task matches, in addition to being invoked explicitly with
`$fhe-optimizer-tools-only`.

### 7.2 The `SKILL.md` contract

`SKILL.md` is the prompt the agent reads on invocation. It is not documentation —
it is an *executable contract* that: declares when the skill applies and which
tools are forbidden (the tools-only skill forbids every `chehab.*` MCP call; the
MCP skill forbids the local runner); specifies the order in which the
`references/*.md` files are loaded into context; lays out the five-step workflow
(section 6); pins the exact output JSON schema and its mandatory keys (section
10); and states the calibration rules and decision priorities.

The reference documents loaded by `SKILL.md` carry the FHE domain knowledge:
`veclang_spec.md` (grammar, valid/invalid examples, fused-rotation semantics,
verification policy); `metrics.md` (formal metric definitions + the SEAL weight
table); `fhe_optimization_principles.md` (cost structure, the three drivers, the
multi-candidate search policy, ranking rules); and `mcp_workflow.md` (for the MCP
skill, the single-tool MCP policy, calibration, and measurement protocol). The
`fhe-data-layout-optimizer` skill adds a substantial packing/layout library
(`packing_foundations.md` ~33 KB, `data_layout.md`, `slot_assignment.md`,
`verification_contracts.md`) with a *mandatory reading order* over them.

### 7.3 Which agents drive the skills

The skills are model-agnostic — any coding agent that can read a `SKILL.md` and
call Python can drive them. In this project the same skills have been run under
several agents so their optimization quality can be compared head to head:

- **OpenAI Codex** — the original target (the `.codex/` packaging).
- **Claude** (Claude Code) — `results/fhe-agentic/fhe-agentic-claude/`.
- **OpenCode / Kimi** — `results/fhe-agentic/fhe-agentic-opencode/` (the
  `.opencode/` packaging).
- **A smaller model (Haiku)** — `results/fhe-agentic/fhe-agentic-haiku/`, used to
  probe how much of the result depends on model capability.

Each agent reads the *same* skill contract and uses the *same* passive toolbox,
so a difference in result is attributable to the agent's reasoning, not to a
difference in tooling or scoring. Two execution regimes are recorded per agent:
**without execution** (rank by the static proxy + verified equivalence only) and
**real execution** (finalists compiled and run through SEAL for genuine runtime
and noise numbers).

### 7.4 The MCP-backed variant

The `fhe-optimizer` skill obtains real metrics from a CHEHAB **MCP server** (see
[mcp-server.md](mcp-server.md)) rather than the in-process runner. Its contract
restricts the agent to exactly two MCP tools, `chehab.run_veclang_expression` and
`chehab.run_veclang_expression_repeated`, and forbids the rest of the server's
surface (`tools/list`, `egraph_optimize`, `compile_benchmark`). This keeps the
agent honest: it may *measure* through the server but may not delegate the
optimization to a non-agentic tool. Everything else — the search policy, the
verification flow, the output schema — is identical to the tools-only skill.

---

## 8. Dependencies and setup

### 8.1 Dependency philosophy

The toolbox on the correctness path is deliberately minimal so that every line
can be audited. The complete dependency picture:

| Layer | Dependency | Required? | Used for |
|-------|------------|-----------|----------|
| Static tools (parser, AST, semantics, metrics, normal_form, contracts, tracing, proof artifacts) | **Python standard library only** | yes | parsing, typing, cost model, polynomial canonicalization, proof bundles, audit log |
| SMT stage (primary) | **`z3-solver`** (`z3-solver==4.15.8.0`) | optional | the SMT equivalence stage; if absent, that stage returns `inconclusive` |
| SMT corroboration | **`cvc5`** CLI | optional | independent cross-check of the SMT verdict |
| Real execution backend | a **built CHEHAB tree** (C++ `veclang_runtime` binary, `he_template/`, **SEAL/BFV** via CMake) | only for real metrics | genuine `execution_time_ms` and `remaining_noise_budget` |
| The optimizer itself | a **coding agent** (Codex, Claude, OpenCode/Kimi, Haiku, …) | yes (to run agentically) | the reasoning/search; not needed to use the tools programmatically |

Notably absent: there is **no** `sympy`, `lark`, `networkx`, or `pydantic`. The
S-expression parser, the multivariate-polynomial canonicalizer, and the cost
model are all hand-written. The entire content of `requirements.txt` is one line:

```
z3-solver==4.15.8.0
```

### 8.2 Prerequisites

- **Python 3.10+** (the toolbox uses modern typing and frozen dataclasses).
- **`z3-solver`** — strongly recommended; without it the SMT stage degrades to
  `inconclusive` rather than failing.
- **`cvc5`** on `PATH` — optional; enables cross-solver corroboration.
- **For real execution only:** a built CHEHAB tree providing the `veclang_runtime`
  binary, `benchmarks/veclang_runtime/he_template/`, and SEAL reachable on the
  `cmake` path.

### 8.3 Installing a per-skill virtualenv

Each skill is self-contained and can have its own environment:

```bash
cd chehab-llm/agentic-approach

python -m venv .codex/skills/fhe-optimizer-tools-only/.venv
.codex/skills/fhe-optimizer-tools-only/.venv/bin/pip install \
    -r .codex/skills/fhe-optimizer-tools-only/requirements.txt
```

(The same pattern applies to `fhe-optimizer`, `fhe-optimizer-symbolic`, and
`fhe-data-layout-optimizer`.)

### 8.4 Environment variables

For the in-process real-execution runners:

```bash
export CHEHAB_WORKSPACE_ROOT=/path/to/chehab          # required for real execution
export CHEHAB_BUILD_DIR=$CHEHAB_WORKSPACE_ROOT/build  # optional override
export AGENTIC_TRACE_DIR=./results                    # optional; default ./results
export AGENTIC_BENCHMARK_NAME=box_blur_32             # optional tag in trace lines
```

`CHEHAB_WORKSPACE_ROOT` must point at a built CHEHAB tree containing
`benchmarks/veclang_runtime/he_template/` and a `build/` with the
`veclang_runtime` binary. `AGENTIC_TRACE_DIR` controls where the `@trace_tool`
decorator appends its JSONL audit log; `AGENTIC_BENCHMARK_NAME` is recorded as the
`benchmark` tag on each line.

### 8.5 Running the test suites

```bash
cd .codex/skills/fhe-optimizer-tools-only && pytest -q
cd ../fhe-data-layout-optimizer && pytest -q
```

The suites cover the parser round-trip, type validation, metric equality against
recorded results, every equivalence-contract mode, missing-solver degradation,
solver-disagreement downgrade, and the full proof write→replay cycle (including
tamper detection); see section 4.5.

---

## 9. Running and reproducing

There are three ways to exercise the system, in increasing order of involvement:
(1) use the toolbox programmatically; (2) run a skill under a coding agent; (3)
run the comparison harness.

### 9.1 Programmatic use of the static tools

This needs only Python and (ideally) Z3. It is the fastest thing to show live.

```python
from tools.parser import parse_sexpr
from tools.semantics import validate_chehab
from tools.metrics import compute_metrics, weighted_proxy_cost
from tools.contracts import strict_contract, input_projection_contract
from tools.verify import verify_equivalence

expr = parse_sexpr("(Vec (+ a b) (+ c d))")
validate_chehab(expr)
print(compute_metrics(expr))         # multiplicative_depth, total_operations, ...
print(weighted_proxy_cost(expr))     # SEAL-calibrated cost

# prove a rewrite, and emit a replayable proof bundle
eq = verify_equivalence(
    "(+ a b)", "(+ b a)",
    contract=strict_contract(),
    proof_output_dir="/tmp/fhe_proofs",
)
print(eq.status)                     # "proved" | "disproved" | "inconclusive" | "invalid"
```

Then replay the proof independently — this is the audit-grade part:

```bash
python -m tools.replay_proof /tmp/fhe_proofs/verify_<UTC>_<uuid>/manifest.json
echo $?    # 0 means every check re-derived the recorded verdict
```

**A 30-second sanity check.** Run from `.codex/skills/fhe-optimizer-tools-only/`:

```bash
python -c "
from tools.parser import parse_sexpr
from tools.semantics import validate_chehab
from tools.metrics import compute_metrics, weighted_proxy_cost
from tools.contracts import strict_contract
from tools.verify import verify_equivalence
e = parse_sexpr('(+ a b)'); validate_chehab(e)
print('metrics:', compute_metrics(e))
print('cost:', weighted_proxy_cost(e))
print('reorder (+ a b)==(+ b a):', verify_equivalence('(+ a b)','(+ b a)',contract=strict_contract()).status)
print('bogus  (* a b)==(+ a b):', verify_equivalence('(* a b)','(+ a b)',contract=strict_contract()).status)
"
```

Expected output (verified):

```
metrics: Metrics(multiplicative_depth=0, rotation_count=0, expression_depth=2, total_operations=1, operation_counts={'+': 1})
cost: 1
reorder (+ a b)==(+ b a): proved
bogus  (* a b)==(+ a b): disproved
```

This single command demonstrates the whole correctness story in miniature: a
valid commutative reorder is **proved**, while a wrong rewrite is **disproved**
with a counterexample.

### 9.2 Real execution (genuine HE runtime)

With a built CHEHAB tree and `CHEHAB_WORKSPACE_ROOT` set, the in-process runner
compiles and runs a candidate end-to-end through SEAL:

```python
import os
from pathlib import Path
from tools.veclang_runner import (
    VecLangRunnerConfig, run_veclang_expression, run_veclang_expression_repeated,
)

config = VecLangRunnerConfig(
    workspace_root=Path(os.environ["CHEHAB_WORKSPACE_ROOT"]),
    vector_width=None,      # infer from the outer Vec
    input_slot_count=1,     # one logical scalar per input symbol
    default_input_value=1,
    timeout_seconds=180.0,
    execution_runs=3,       # used by the repeated variant
)

single = run_veclang_expression("(Vec (+ a b) (+ c d))", config)
if single.success:
    print(single.execution_time_ms, single.remaining_noise_budget)
else:
    print("error stage:", single.error_stage, single.error)

repeated = run_veclang_expression_repeated("(Vec (+ a b) (+ c d))", config)
if repeated.success:
    print(repeated.mean_execution_time_ms, repeated.mean_remaining_noise_budget)
```

Remember the calibration rules (section 6.4): hold `vector_width`,
`input_slot_count`, and the input policy fixed across every candidate you intend
to compare.

### 9.3 Running a skill under a coding agent

To perform a *full* optimization (not just verify a known rewrite), invoke the
skill from a coding agent. Conceptually: (1) point the agent at the skill
directory (e.g. `.codex/skills/fhe-optimizer-tools-only/`) so it reads `SKILL.md`
and the `references/`; (2) give it the VecLang expression and, optionally, the
benchmark name and vector width; (3) the agent runs the five-step workflow
(section 6) and emits the `lite-1.0` result JSON. The skill's default prompt
(section 7.1) already encodes the policy. Every tool call the agent makes is
appended to `results/agentic_tool_trace.jsonl` (or `$AGENTIC_TRACE_DIR`), so the
run can be reconstructed afterward.

### 9.4 The comparison harness

The agentic optimizer shares the VecLang runtime and HE template with the
project's other optimizers (an e-graph rewriter and an RL optimizer). The
comparison scripts (in the repository's top-level `scripts/`, e.g.
`run_codex_vs_egraph_rl_benchmarks.py`) evaluate every optimizer through the
*same* `veclang_runtime + he_template` path so the only variable is the optimized
expression. For each benchmark and variant they compile/codegen and build the HE
binary on each outer iteration, run the HE binary multiple times on the final
iteration (keeping only valid runs), aggregate medians, and export a CSV for
plotting. The benchmark families are image kernels (`box_blur`, `gx_kernel`,
`gy_kernel`, `roberts_cross`), linear-algebra kernels (`matrix_mul`, `lin_reg`,
`hamming_dist`, `dot_product`, `l2_distance`), and synthetic polynomial trees
(`tree_<a>-<b>-<depth>_poly`), at a range of slot counts.

### 9.5 A suggested demonstration flow

A clean, self-contained sequence that needs no special infrastructure:

1. **Show the input.** Open a saved baseline, e.g. `matrix_mul_16_result.json` —
   point out the original expression is a fully unrolled scalar tree (4096 `*`,
   3840 `+`).
2. **Show the cost model.** In a Python REPL, `compute_metrics` and
   `weighted_proxy_cost` on a small expression; show that `(* a 3)` (plaintext
   constant) is far cheaper than `(* a b)` (ciphertext–ciphertext).
3. **Show the verifier.** Run the 30-second sanity check from section 9.1 — a
   valid reorder is `proved`, a wrong rewrite is `disproved`.
4. **Show audit-grade proof.** Emit a proof bundle with `proof_output_dir`, then
   `python -m tools.replay_proof …` and show it exits 0; optionally edit one
   character of an expression in the manifest and show replay now fails.
5. **Show the result.** Open `matrix_mul_16_result.json` again and walk the
   `think` block and the before/after metrics: 7937 → 63 operator nodes at the
   same multiplicative depth, proved equivalent.

This flow tells the whole story — language, cost model, verification,
reproducibility, and an end-to-end result — in a few minutes and without needing
a live agent or a CHEHAB build on stage.

---

## 10. Output schema and results

The agent's deliverable is a single strict JSON object. This section gives the
schema, the audit trace format, and a real worked before/after example.

### 10.1 The result schema (`lite-1.0`)

Every top-level key is mandatory:

```json
{
  "schema_version": "lite-1.0",
  "benchmark_name": "<name>",
  "status": "completed | no_more_actions | unsafe_trace_rejected | invalid_expression | codex_error | codex_timeout | invalid_json_response | unknown",
  "attempts": 1,
  "elapsed_seconds": 0.0,
  "expressions": {
    "actual_expression": "<canonical baseline VecLang>",
    "optimized_expression": "<canonical optimized VecLang>"
  },
  "think": "<think>full optimization trace ...</think>",
  "metrics": {
    "symbolic": {
      "before": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
      "after":  { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} }
    },
    "execution": {
      "before": { "execution_time_ms": null, "remaining_noise_budget": null },
      "after":  { "execution_time_ms": null, "remaining_noise_budget": null }
    }
  }
}
```

Field notes:

- **`status`** — `completed` when a better, proved expression was found;
  `no_more_actions` when no candidate beat the baseline beyond the noise margin;
  the remaining values are error/abort states from the driver.
- **`expressions`** — both the canonical baseline and the chosen optimized form,
  as canonical S-expression strings.
- **`think`** — the full, evidence-based reasoning trace, wrapped in
  `<think>…</think>` (section 6.2).
- **`metrics.symbolic`** — the static metrics before and after (from
  `compute_metrics`).
- **`metrics.execution`** — real HE numbers before and after when a real backend
  ran; `null` for symbolic-only runs.

### 10.2 The tool-call audit trace

Independently of the result JSON, every traced tool call is appended as one JSONL
line to `$AGENTIC_TRACE_DIR/tool_trace.jsonl` (default
`results/agentic_tool_trace.jsonl`):

```json
{
  "ts": "2026-05-10T17:51:16.146746+00:00",
  "tool": "parse_sexpr",
  "elapsed_ms": 0.255,
  "inputs": { "s": "(Vec ...)" },
  "output": { "op": "Vec", "args": ["..."] },
  "error": null,
  "benchmark": "box_blur_32"
}
```

The traced entry points are `parse_sexpr`, `validate_chehab`, `compute_metrics`,
`weighted_proxy_cost`, `verify_equivalence`, `check_equivalence`,
`run_veclang_expression`, and `run_veclang_expression_repeated`. Together with the
result JSON and any proof bundles, the trace makes a run fully reconstructible.

### 10.3 Worked example — `matrix_mul_16`

This is the saved result `matrix_mul_16_result.json`, and it is the clearest
single illustration of what the system does.

**Before (baseline).** A 16×16 matrix multiply, `C[i][j] = Σ_k a_i_k · b_k_j`,
expressed as a fully unrolled scalar tree:

| Metric | Value |
|--------|------:|
| `multiplicative_depth` | 1 |
| `expression_depth` | 6 |
| `total_operations` | 7937 |
| `operation_counts` | `{ "*": 4096, "+": 3840, "Vec": 1 }` |
| `weighted_proxy_cost` | ≈ 823 040 |

**After (optimized).** The agent vectorizes: it packs the 256 output slots into
vectors and, for each `k` in `0..15`, forms one packed `VecMul` of the
broadcast/replicated operands, accumulating with `VecAdd`:

| Metric | Value |
|--------|------:|
| `multiplicative_depth` | 1 (unchanged) |
| `expression_depth` | 7 |
| `total_operations` | 63 |
| `operation_counts` | `{ "VecMul": 16, "VecAdd": 15, "Vec": 32 }` |

The headline: **7937 → 63 operator nodes**, and **4096 scalar multiplications → 16
`VecMul`**, at the *same* multiplicative depth — a >100× reduction in the
operation count that the proxy cost reflects directly. The agent's `think` block
records the derivation (`"16x16 matmul: C[i][j]=sum_k a_i_k*b_k_j. Original: 4096
scalar *, 3840 scalar +, 1 Vec. Cost=823040, mdepth=1. Optimization: vectorize by
packing 256 output slots into vectors. For each k (0..15), …"`), and the rewrite
is checked for equivalence before it is reported.

This is exactly the kind of *joint* reasoning — algebraic structure plus packing
strategy — that the introduction motivates: a classical single-driver pass would
not discover the packed form, but an LLM constrained to emit only valid VecLang,
to measure with a calibrated proxy, and to prove equivalence, does.

### 10.4 Other saved examples

The `chehab-llm/agentic-approach/` root carries several saved outputs that
exercise the same schema — image kernels (`box_blur_32_result.json`,
`gx_kernel_32_result.json`, `gy_kernel_32_result.json`,
`roberts_cross_16_result.json`, `roberts_cross_32_result.json`), a verified
matrix-multiply (`matrix_mul_16_result_verified.json`), and a symbolic-only run
(`matrix_mul_32_symbolic_result.json`) — plus plain-text companions of the
optimized expressions (e.g. `box_blur_32_optimized_expression.txt`). The larger
aggregated agent-by-agent and real-vs-symbolic result sets live under the
repository's `results/fhe-agentic/` tree.

---

## Related material

- [mcp-server.md](mcp-server.md) — the CHEHAB MCP server; the backend behind the
  `fhe-optimizer` (MCP) skill's two measurement tools.
- [fhe-assistant.md](fhe-assistant.md) — the PydanticAI agent that drives the MCP
  server; a different LLM-facing optimization path (config sweep + LLM rewrites).
- [fhe-evolve.md](fhe-evolve.md) — the evolutionary optimizer, another strategy
  evaluated through the same shared VecLang runtime.
- [../chehab-llm/agentic-approach/README.md](../chehab-llm/agentic-approach/README.md)
  — the project's own README for the agentic approach.
