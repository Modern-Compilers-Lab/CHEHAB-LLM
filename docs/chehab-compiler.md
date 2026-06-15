# CHEHAB FHE Compiler (Baseline)

CHEHAB is a domain-specific compiler for **Fully Homomorphic Encryption (FHE)**. A
user writes an arithmetic circuit over encrypted vectors in a small C++ embedded
DSL; CHEHAB lowers that circuit into an intermediate representation, optimises it
(constant folding, common-subexpression elimination, term rewriting, and an
external e-graph vectoriser), selects encryption parameters, and emits standalone
C++ that calls **Microsoft SEAL** to evaluate the circuit homomorphically under
the **BFV** scheme. The compiler core lives in [src/fheco/](../src/fheco); the
e-graph rewrite/vectorisation engine is a separate Rust crate in
[egraphs/](../egraphs); the test programs the compiler is measured on are in
[benchmarks/](../benchmarks).

> **This is the inherited baseline, not a contribution of this thesis.** CHEHAB,
> the `fheco` C++ core, and the Rust e-graph engine all pre-exist this work. They
> are the *system being optimised for*: the LLM-driven optimisation layer
> documented elsewhere (FHE-Evolve, FHE-Agentic, the SFT/GRPO models, the MCP
> server) treats CHEHAB as a fixed back-end — it generates VecLang expressions,
> compiles them through CHEHAB, and measures the homomorphic execution that
> results. This document exists so a reader understands that perimeter: what
> CHEHAB consumes, what it produces, which knobs exist, and which metrics it
> reports. Nothing here is claimed as novel; it is described so the rest of the
> work can be read against it.

---

## 1. What it does, in one paragraph

A benchmark executable builds an FHE circuit by running ordinary C++ in which
`Ciphertext` and `Plaintext` objects overload `+ - * <<` ([ops_overloads.hpp](../src/fheco/dsl/ops_overloads.hpp));
each operator call inserts a `Term` into the active function's data-flow DAG
([Expr](../src/fheco/ir/expr.hpp), [Func](../src/fheco/ir/func.hpp)). The circuit
is optionally **vectorised** — its scalar outputs are serialised to an
S-expression, handed to the external Rust **e-graph** binary
([egraphs-vectorization](../egraphs/src/main.rs)), which runs equality saturation
over a rewrite system that turns scalar/lane operations into packed `VecAdd` /
`VecMul` / rotation operations and extracts the lowest-cost equivalent, then read
back and re-materialised into the IR. The IR is then **simplified** by an
in-process term-rewriting system ([trs::TRS](../src/fheco/trs/trs.hpp)) under one
of four rulesets (`depth`, `ops_cost`, `joined`, `simplification`). Lowering to HE
runs three passes — rotation-key reduction ([reduce_rotation_keys](../src/fheco/passes/reduce_rotation_keys.hpp)),
relinearisation insertion ([insert_relin](../src/fheco/passes/insert_relin.hpp)),
and code generation ([code_gen::gen_func](../src/fheco/code_gen/gen_func.hpp)) —
producing a `_gen_he_fhe.{hpp,cpp}` pair that, optionally with automatically
selected encryption parameters ([param_select](../src/fheco/param_select/param_selector.hpp)),
is built against SEAL and run as a `main` executable that encrypts the example
inputs, evaluates, decrypts, and prints runtime and remaining-noise-budget
metrics. Throughout, a [Quantifier](../src/fheco/util/quantifier.hpp) reports
static circuit metrics — depth, multiplicative depth, operation counts, and a
weighted circuit cost.

---

## 2. Core concepts

### 2.1 The embedded DSL

CHEHAB's "front-end" is not a parser; it is a **C++ embedded DSL**. A program
includes [fheco/fheco.hpp](../src/fheco/fheco.hpp) and constructs values of two
handle types:

- **`Ciphertext`** ([dsl/ciphertext.hpp](../src/fheco/dsl/ciphertext.hpp)) — an
  encrypted value.
- **`Plaintext`** ([dsl/plaintext.hpp](../src/fheco/dsl/plaintext.hpp)) — an
  encoded-but-unencrypted value.

Both are thin handles: each carries an `id_` referencing a `Term` in the active
function's IR, a `shape_` (e.g. `{}` for a scalar, a width for a vector), an
`idx_` for subscripting, and an optional `example_val_` (a `PackedVal`) used for
clear-data evaluation. Operator overloads ([dsl/ops_overloads.hpp](../src/fheco/dsl/ops_overloads.hpp))
implement `+ - * += -= *=`, rotation `<<` / `>>`, unary `-`, `encrypt(...)`, and
helpers such as `square`, `add_many`, `mul_many`, `exponentiate`, `reduce_add`,
`SumVec`. Every overload routes through `Compiler::active_func()` and calls
`Func::operate_unary` / `Func::operate_binary`, which deduce the result type,
evaluate the example values, and insert the new IR term. The DSL example from the
README:

```cpp
#include "fheco/fheco.hpp"
using namespace fheco;

void example()
{
  Ciphertext c0("c0");
  Ciphertext c1 = c0 << 1;
  Ciphertext c2 = c0 << 5;
  Ciphertext c3 = c0 << 6;
  Ciphertext c4 = c1 + c0;
  Ciphertext c5 = c2 + c3;
  Ciphertext c6 = c4 + c5;
  c6.set_output("c6");
}
```

### 2.2 Ciphertext vs plaintext

Whether a value is encrypted or not is a *type* on every IR term
([Term::Type](../src/fheco/ir/term.hpp): `cipher`, `plain`, `undefined`) and it
drives both code generation and cost. For a binary arithmetic op the result type
is the *minimum* of its operands' types: if either operand is `plain`, the result
is `plain`; only when both are `cipher` is the result `cipher`. This distinction
matters because the cheap path exists only when one operand is plaintext: SEAL
exposes `add_plain` / `sub_plain` / `multiply_plain`, and a ciphertext-by-plaintext
multiply needs no relinearisation. A ciphertext-by-ciphertext multiply is the
expensive case — it grows the ciphertext degree and requires a `relinearize`
afterwards.

### 2.3 The IR: a data-flow DAG of Terms

The IR is a single shared, deduplicated DAG. A **`Term`**
([ir/term.hpp](../src/fheco/ir/term.hpp)) has a unique `id_`, an `OpCode`, a
vector of operand `Term*`, its deduced `Type`, and a back-set of `parents_`. An
**`Expr`** ([ir/expr.hpp](../src/fheco/ir/expr.hpp)) is the container: it owns the
term set, tracks input / constant / output term metadata, maintains the
op-term hash map that powers CSE, and provides a lazily-cached topological sort
plus dead-code pruning (`prune_unreachabe_terms`). A **`Func`**
([ir/func.hpp](../src/fheco/ir/func.hpp)) wraps an `Expr` together with the
circuit's slot count, plaintext modulus, cyclic-rotation flag, and a
`ClearDataEval` used to compute example output values as the circuit is built.

### 2.4 OpCode

Operations are described by an **`OpCode`** ([ir/op_code.hpp](../src/fheco/ir/op_code.hpp)),
a `(Type, generators, arity, commutativity, str_repr)` record. The `OpCode::Type`
enumeration is:

| `OpCode::Type` | Arity | Commutative | Meaning |
|----------------|------:|:-----------:|---------|
| `nop` | 0 | — | Leaf term (input / constant) |
| `encrypt` | 1 | no | Plaintext → ciphertext |
| `add` | 2 | yes | Addition |
| `sub` | 2 | no | Subtraction |
| `negate` | 1 | — | Unary negation |
| `rotate` | 1 | — | Cyclic rotation by a step (`generators = {steps}`) |
| `square` | 1 | — | Square |
| `mul` | 2 | yes | Multiplication |
| `mod_switch` | 1 | — | Modulus switching |
| `relin` | 1 | — | Relinearisation |
| `SumVec` | 1 | — | Vector sum reduction (`generators = {size}`) |

`generators()` carries op parameters (rotation steps, `SumVec` size);
`commutativity()` lets CSE and operand-ordering treat `add`/`mul` operand order as
irrelevant.

### 2.5 Multiplicative depth and noise budget

Two FHE-specific quantities govern correctness and cost. **Multiplicative depth**
(the longest chain of ciphertext multiplications, called `xdepth` in the
[Quantifier](../src/fheco/util/quantifier.hpp)) is the dominant consumer of the
**noise budget** — the headroom in a ciphertext before decryption fails. Every
homomorphic operation adds noise; multiplications add the most. CHEHAB's
optimisations exist to reduce multiplicative depth and the weighted operation
count, and its parameter selector ([param_select](../src/fheco/param_select/param_selector.hpp))
sizes the encryption parameters so the worst-case output still has a positive
remaining noise budget. The benchmark `main` prints the **remaining noise budget**
per output after evaluation; a non-positive value means the chosen parameters were
too small for the circuit.

### 2.6 The e-graph and equality saturation

Vectorisation is delegated to an **e-graph** ([egraphs/](../egraphs)) — a data
structure that compactly represents a large set of equivalent expressions by
merging equal subterms into equivalence classes. **Equality saturation** applies a
rewrite ruleset repeatedly until the e-graph stops growing (saturates) or a
budget is hit, after which an **extractor** picks the single lowest-cost
representative. The engine's language is **VecLang**
([egraphs/src/veclang.rs](../egraphs/src/veclang.rs)), the rewrite rules turn
scalar/lane patterns into packed vector operations
([egraphs/src/rules.rs](../egraphs/src/rules.rs)), and the cost model
([egraphs/src/cost.rs](../egraphs/src/cost.rs)) prices each operation so the
extractor prefers vectorised, rotation-light circuits.

### 2.7 SEAL / BFV back-end

The only target runtime is **Microsoft SEAL** under the **BFV** scheme (integer
arithmetic with batching). Code generation
([code_gen/gen_func.cpp](../src/fheco/code_gen/gen_func.cpp)) emits C++ that uses
SEAL's `BatchEncoder`, `Encryptor`, `Evaluator`, `RelinKeys`, and `GaloisKeys`,
mapping each IR op to the corresponding `Evaluator` method (Section 6). The
generated code is placed under each benchmark's `he/` folder and linked against
SEAL by a small CMake project.

---

## 3. Architecture at a glance

```text
   Benchmark .cpp (C++ embedded DSL: Ciphertext/Plaintext, + - * <<)
        |
        |  operator overloads -> Func::operate_* -> Expr::insert_op
        v
+-------------------------------------------------------------+
|  IR  (src/fheco/ir)                                         |
|    Func -> Expr (data-flow DAG of Term, OpCode)             |
|    CSE / op-term dedup, const folding, topological sort     |
+-------------------------------------------------------------+
        |
        |  (optional) Compiler::gen_vectorized_code
        v
+-------------------------------------------------------------+
|  Vectorisation (external)                                   |
|    outputs -> S-expression (expression.txt)                |
|    egraphs-vectorization  (Rust, egg)                       |
|      equality saturation over VecLang rules                 |
|      cost-based extraction (greedy / SA / exhaustive)       |
|    <- vectorized_code.txt  (re-materialised into IR)        |
|    [optional alternative: RL vectoriser, fhe_rl]            |
+-------------------------------------------------------------+
        |
        |  Compiler::compile(func, Ruleset, RewriteHeuristic)
        v
+-------------------------------------------------------------+
|  In-process TRS  (src/fheco/trs)                            |
|    greedy term rewriting: depth | ops_cost | joined |       |
|    simplification ruleset; bottom_up / top_down             |
+-------------------------------------------------------------+
        |
        |  Compiler::gen_he_code
        v
+-------------------------------------------------------------+
|  Lowering passes  (src/fheco/passes)                        |
|    reduce_rotation_keys  -> minimal rotation-key set (NAF)  |
|    insert_relin          -> relin after ctxt*ctxt mul       |
|    param selection       -> EncParams (poly deg, coeff mod) |
+-------------------------------------------------------------+
        |
        |  code_gen::gen_func
        v
+-------------------------------------------------------------+
|  Generated C++  (benchmarks/<x>/he/_gen_he_fhe.{hpp,cpp})   |
|    SEAL BatchEncoder / Encryptor / Evaluator calls (BFV)    |
+-------------------------------------------------------------+
        |
        |  cmake + make, link Microsoft SEAL
        v
+-------------------------------------------------------------+
|  he/build/main                                              |
|    encrypt example inputs -> evaluate -> decrypt -> verify  |
|    prints execution time (ms) + remaining noise budget      |
+-------------------------------------------------------------+
```

The two phases the README calls out map onto this diagram: the **first execution**
of `./<benchmark>` runs everything from the DSL down through `code_gen` (producing
`he/`), and the **second execution** of `he/build/main` is the concrete
homomorphic evaluation.

---

## Package / source layout

### Top-level

| Path | Role |
|------|------|
| [CMakeLists.txt](../CMakeLists.txt) | Root build: builds the `fheco` static library from `src/fheco`, then adds each benchmark as a subdirectory. |
| [src/fheco/](../src/fheco) | The C++ compiler core (DSL, IR, passes, TRS, code-gen, parameter selection, utilities). |
| [src/fheco/fheco.hpp](../src/fheco/fheco.hpp) | Umbrella header that pulls in the whole public API. |
| [egraphs/](../egraphs) | The Rust e-graph vectorisation engine (`egraphs-vectorization` binary, `egraphslib` lib). |
| [benchmarks/](../benchmarks) | The benchmark suite (one directory per FHE program) plus the shared harness. |
| `RL/` | The reinforcement-learning vectoriser (`fhe_rl`), an alternative to the e-graph path (selected by `optimization_method = 1`). |
| `mcp/` | The MCP server that drives this compiler programmatically (documented separately in [mcp-server.md](mcp-server.md)). |

### `src/fheco/dsl/` — the embedded DSL and the Compiler facade

| File | Key type / API | Responsibility |
|------|----------------|----------------|
| [ciphertext.hpp](../src/fheco/dsl/ciphertext.hpp) | `Ciphertext` | Encrypted-value handle (`id_`, `shape_`, `idx_`, optional `example_val_`); subscripting, `set_output`. |
| [plaintext.hpp](../src/fheco/dsl/plaintext.hpp) | `Plaintext` | Encoded-value handle with the same structure. |
| [ops_overloads.hpp](../src/fheco/dsl/ops_overloads.hpp) | `operator+ - * << >>`, `encrypt`, `square`, `add_many`, `mul_many`, `reduce_add`, `SumVec` | Build IR terms via the active `Func`. |
| [compiler.hpp](../src/fheco/dsl/compiler.hpp) / [compiler.cpp](../src/fheco/dsl/compiler.cpp) | `Compiler` | Static facade: function table (`create_func`/`get_func`/`set_active_func`), feature flags (CSE, const-folding, operand ordering, scalar-vector shape, auto param selection), and the pipeline entry points `compile`, `gen_vectorized_code`, `gen_he_code`, plus `call_egraph_vectorizer` / `call_rl_vectorizer`. |
| [compiler_simplification.{hpp,cpp}](../src/fheco/dsl/compiler_simplification.hpp), [compiler_helper_functions.{hpp,cpp}](../src/fheco/dsl/compiler_helper_functions.hpp) | — | Simplification entry points and helper routines used by the facade. |
| [common.{hpp,cpp}](../src/fheco/dsl/common.hpp) | `integer` (`int64_t`), `PackedVal` (`vector<integer>`), `SecurityLevel` | Shared DSL scalar/vector value types. |

`Compiler::Ruleset` (an enum on the facade: `depth`, `ops_cost`, `joined`,
`simplification_ruleset`) selects which TRS ruleset `compile` runs.

### `src/fheco/ir/` — the intermediate representation

| File | Key type / API | Responsibility |
|------|----------------|----------------|
| [term.hpp](../src/fheco/ir/term.hpp) / term.cpp | `Term`, `Term::Type` (`cipher`/`plain`/`undefined`) | DAG node: `id_`, `op_code_`, `operands_`, deduced `type_`, `parents_`; result-type deduction (`min` of operand types for arithmetic; `encrypt` lifts plain→cipher). |
| [op_code.hpp](../src/fheco/ir/op_code.hpp) / op_code.cpp | `OpCode`, `OpCode::Type` | Operation descriptor with arity, commutativity, and generators (rotation steps, `SumVec` size). |
| [expr.hpp](../src/fheco/ir/expr.hpp) / expr.cpp | `Expr` | Data-flow DAG container: `insert_op` (CSE via the `op_terms_` hash map, operand sorting for commutative ops), `insert_input`, `insert_const`, `replace`, `prune_unreachabe_terms`, cached topological sort. |
| [func.hpp](../src/fheco/ir/func.hpp) / func.cpp | `Func` | A named circuit: owns an `Expr`, slot count, plaintext modulus, cyclic-rotation flag, and a `ClearDataEval`; `init_input`/`init_const`/`operate_unary`/`operate_binary`/`set_output`, constant-folding via `can_fold`. |
| [common.{hpp,cpp}](../src/fheco/ir/common.hpp) | `PackedVal`, `IOValues`, info maps | Shared IR value/metadata types. |

### `src/fheco/passes/` — lowering passes

| File | Key API | Responsibility |
|------|---------|----------------|
| [passes.hpp](../src/fheco/passes/passes.hpp) | — | Umbrella header for all passes. |
| [insert_relin.hpp](../src/fheco/passes/insert_relin.hpp) | `relin_after_ctxt_ctxt_mul(func)`, `lazy_relin_heuristic(func, ctxt_size_threshold = 3)` | Insert `relin` terms after ciphertext-ciphertext multiplications; lazy variant defers until the ciphertext size threshold is reached. |
| [get_rotation_keys_steps.hpp](../src/fheco/passes/get_rotation_keys_steps.hpp) | `get_rotation_keys_steps(func)` | Collect the set of rotation steps used by the circuit. |
| [reduce_rotation_keys.hpp](../src/fheco/passes/reduce_rotation_keys.hpp) | `reduce_rotation_keys(func, keys_threshold = 29)` | Decompose large rotation steps (NAF) to minimise the rotation-key set. |
| [cse_commut.hpp](../src/fheco/passes/cse_commut.hpp) | `cse_commut(func)` | Common-subexpression elimination with commutative operand ordering. |
| [scalar_mul_to_add.hpp](../src/fheco/passes/scalar_mul_to_add.hpp) | `convert_scalar_mul_to_add(func, conv_threshold = 20)` | Rewrite small-constant scalar multiplies into repeated additions. |
| [prepare_code_gen.hpp](../src/fheco/passes/prepare_code_gen.hpp) | `prepare_code_gen(func)` | Final IR normalisation for codegen (ciphertext-first operand ordering for SEAL, `plain - cipher` → `negate + add`). |

### `src/fheco/trs/` — the in-process term-rewriting system

| File | Key type / API | Responsibility |
|------|----------------|----------------|
| [trs.hpp](../src/fheco/trs/trs.hpp) / trs.cpp | `TRS` | Greedy rewrite engine: `run(RewriteHeuristic, ...)`, `apply_rule`, pattern matching and RHS construction. |
| [rule.hpp](../src/fheco/trs/rule.hpp) / rule.cpp | `Rule` | A rewrite rule: LHS `TermMatcher`, static or dynamic RHS, optional condition; predicates such as `is_not_const`, `has_less_ctxt_leaves`. |
| [ruleset.hpp](../src/fheco/trs/ruleset.hpp) / ruleset.cpp | `Ruleset` | Factory for named rulesets; rules indexed by root op type (`RulesByRootOp`). |
| [term_matcher.hpp](../src/fheco/trs/term_matcher.hpp) | `TermMatcher`, `TermMatcherType` (`cipher`/`term`/`plain`/`const_`) | LHS/RHS pattern tree with labelled variables and optional concrete values. |
| [substitution.hpp](../src/fheco/trs/substitution.hpp) | `Substitution` | Binds matcher variables to IR terms and op-generator variables to ints. |
| [common.hpp](../src/fheco/trs/common.hpp) | `RewriteHeuristic` (`bottom_up`, `top_down`), `TermMatcherType` | Shared TRS enums and helpers. |
| [depth_ruleset.cpp](../src/fheco/trs/depth_ruleset.cpp), [ops_cost_ruleset.cpp](../src/fheco/trs/ops_cost_ruleset.cpp), [joined_ruleset.cpp](../src/fheco/trs/joined_ruleset.cpp), [simplification_ruleset.cpp](../src/fheco/trs/simplification_ruleset.cpp) | `Ruleset::*_ruleset(func)` | The four primary rulesets selected by `Compiler::Ruleset`. |
| [halide_adapted_ruleset.cpp](../src/fheco/trs/halide_adapted_ruleset.cpp), [depth_after_simplify_ruleset.cpp](../src/fheco/trs/depth_after_simplify_ruleset.cpp) | — | Additional rulesets (Halide-derived identities; simplify-then-depth). |
| [op_gen_matcher.hpp](../src/fheco/trs/op_gen_matcher.hpp), [term_op_code.hpp](../src/fheco/trs/term_op_code.hpp), [fold_op_gen_matcher.hpp](../src/fheco/trs/fold_op_gen_matcher.hpp) | `OpGenMatcher`, `TermOpCode` | Matching machinery for op generators (rotation steps etc.) and constant folding inside rules. |
| [reduct_order/](../src/fheco/trs/reduct_order) | `check_ruleset` | Termination/confluence checking utilities for rulesets. |

### `src/fheco/code_gen/` — SEAL/BFV code generation

| File | Key API | Responsibility |
|------|---------|----------------|
| [gen_func.hpp](../src/fheco/code_gen/gen_func.hpp) / gen_func.cpp | `gen_func(func, rotation_steps, header_os, header_name, source_os, security_level, automatic_enc_params)` | Emit the `_gen_he_fhe.{hpp,cpp}` pair: input/const loading, per-term SEAL `Evaluator` calls, output storing, ciphertext reuse. |
| [constants.hpp](../src/fheco/code_gen/constants.hpp) | `operation_mapping` | Map each `(OpCode::Type, operand types)` to a SEAL `Evaluator` method name; SEAL type/identifier string constants. |

### `src/fheco/param_select/` — encryption parameters and noise

| File | Key type / API | Responsibility |
|------|----------------|----------------|
| [enc_params.hpp](../src/fheco/param_select/enc_params.hpp) / enc_params.cpp | `EncParams`, `EncParams::SecurityLevel` (`none`, `tc128`, `tc192`, `tc256`, …) | Hold poly modulus degree, plaintext modulus bit size, coefficient-modulus prime bit sizes; security-bound lookup. |
| [param_selector.hpp](../src/fheco/param_select/param_selector.hpp) / param_selector.cpp | `ParameterSelector::select_params` | Auto-select BFV parameters by simulating noise growth per term and inserting mod-switches when the budget would be exceeded. |
| [param_selector/](../src/fheco/param_selector) (`noise_growth_estimation`) | — | Empirical noise-growth estimation data/code used by selection. |

### `src/fheco/util/` — metrics, evaluation, printing

| File | Key type / API | Responsibility |
|------|----------------|----------------|
| [quantifier.hpp](../src/fheco/util/quantifier.hpp) / quantifier.cpp | `Quantifier` | Compute and print static metrics: depth and multiplicative depth (`xdepth`), term/operation counts (ctxt-ctxt mul, ctxt-plain mul, square, relin, rotate, mod-switch, add), key counts/sizes, and a weighted `circuit_cost_`. |
| [clear_data_eval.hpp](../src/fheco/util/clear_data_eval.hpp) / clear_data_eval.cpp | `ClearDataEval` | SIMD modular-arithmetic simulator that tracks example values through the circuit. |
| [eval_on_clear.hpp](../src/fheco/util/eval_on_clear.hpp) / eval_on_clear.cpp | `evaluate_on_clear(func, inputs)` | Reference plaintext interpreter for validation. |
| [expr_printer.hpp](../src/fheco/util/expr_printer.hpp) / expr_printer.cpp | `ExprPrinter` | Serialise the IR to prefix/infix/postfix expression strings (the prefix form is what is fed to the e-graph vectoriser). |
| [draw_ir.hpp](../src/fheco/util/draw_ir.hpp) / draw_ir.cpp | `draw_ir` | Emit Graphviz DOT for the DAG / rules. |
| [common.{hpp,cpp}](../src/fheco/util/common.hpp) | `hash_combine`, helpers | Shared utilities (hashing for CSE, etc.). |

### `egraphs/` — the Rust e-graph engine

| File | Key item | Responsibility |
|------|----------|----------------|
| [Cargo.toml](../egraphs/Cargo.toml) | crate `egraphs-vectorization`, lib `egraphslib`, `egg = 0.9.5` | Build manifest; depends on `egg`, `clap`, `lexpr`, `itertools`, `indexmap`, `rand`, `rayon`, `log`. |
| [src/main.rs](../egraphs/src/main.rs) | `fn main` | CLI entry point: reads an expression file, runs the saturation loop over a ruleset cycle, extracts, prints the result. |
| [src/veclang.rs](../egraphs/src/veclang.rs) | `VecLang` (`define_language!`), `ConstantFold` analysis | The language definition and bottom-up constant folding. |
| [src/cost.rs](../egraphs/src/cost.rs) | `VecCostFn` | The extraction cost model (Section 7.3). |
| [src/runner.rs](../egraphs/src/runner.rs) | runner, `BackoffScheduler`, `StopReason` | Equality-saturation driver with per-rule backoff and iteration/node/time limits. |
| [src/rules.rs](../egraphs/src/rules.rs), [src/new_rules.rs](../egraphs/src/new_rules.rs) | rule-family builders | The rewrite rules, grouped into families addressed by index (Section 7.4). |
| [src/extractor.rs](../egraphs/src/extractor.rs) | `GreedyExtractor` | Fast greedy bottom-up extraction (the default). |
| [src/extractor_sa.rs](../egraphs/src/extractor_sa.rs) | `SimulatedAnnealingExtractor` | Annealing-based extraction. |
| [src/extractor_exhaustive.rs](../egraphs/src/extractor_exhaustive.rs) | `ExhaustiveExtractor` | Exhaustive (optimal, expensive) extraction. |
| [src/config.rs](../egraphs/src/config.rs), [src/lib.rs](../egraphs/src/lib.rs) | cost constants, module tree | Global constants and crate module declarations. |
| [common.py](../egraphs/common.py) | helpers | Test/CI helper utilities (logging, dir-change, results paths). |

### `benchmarks/` — the suite

| File | Role |
|------|------|
| [utils.hpp](../benchmarks/utils.hpp) / [utils.cpp](../benchmarks/utils.cpp) | Shared harness: parse `fhe_io_example.txt`, encrypt/encode inputs, decrypt outputs, print noise budget and values. |
| [global_variables.hpp](../benchmarks/global_variables.hpp) / [global_variables.cpp](../benchmarks/global_variables.cpp) | Global compiler flags (`VECTORIZATION_ENABLED`, `SIMPLIFICATION_ENABLED`, structural-output thresholds). |
| `benchmarks/<name>/<name>.cpp` | The benchmark's DSL circuit plus an argv-driven `main`. |
| `benchmarks/<name>/CMakeLists.txt` | Build the benchmark executable against `fheco`. |
| `benchmarks/<name>/generate_<name>.py` | Generate random inputs, compute the reference plaintext result, write `fhe_io_example.txt`. |
| `benchmarks/<name>/he/` | Output directory for the generated `_gen_he_fhe.{hpp,cpp}`, plus `main.cpp` / `CMakeLists.txt` to build and run them. |
| [benchmarks/veclang_runtime/](../benchmarks/veclang_runtime) | Special target that generates HE code from an externally supplied vectorised expression rather than a hardcoded DSL function (Section 8.4). |

---

## 4. The compilation pipeline, phase by phase

The orchestration lives in [Compiler](../src/fheco/dsl/compiler.cpp). The static
feature flags default to: CSE **off**, operand-ordering **off**, const-folding
**off**, scalar-vector-shape **on**, automatic encryption-parameter selection
**off** ([compiler.cpp:39-47](../src/fheco/dsl/compiler.cpp#L39)); a benchmark's
`main` turns the relevant ones on per its argv.

### Phase 1 — DSL construction → IR

Running the C++ circuit builds the DAG. `Func::create_func` registers and activates
a function; each overloaded operator inserts an op term through
`Expr::insert_op`, which, when CSE is enabled, sorts commutative operands and
returns an existing term on a hash hit instead of creating a duplicate
([expr.cpp](../src/fheco/ir/expr.cpp)). Constant folding (when enabled) collapses
all-constant operand sets via `Func::can_fold`. Example values flow alongside via
`ClearDataEval`, so the IR always knows what each term should evaluate to on the
clear inputs.

### Phase 2 — Vectorisation (optional, external)

When `vectorize_code` is set, `Compiler::gen_vectorized_code`
([compiler.cpp:182+](../src/fheco/dsl/compiler.cpp#L182)) serialises the circuit's
outputs into a single prefix S-expression of the form `(Vec out1 out2 …)`, writes
`inputs.txt` / `expression.txt`, optionally pads to a `VECTOR_WIDTH` environment
value, and calls the vectoriser. `call_vectorizer(vector_width,
optimization_method)` dispatches to `call_egraph_vectorizer`
(`optimization_method = 0`) or `call_rl_vectorizer` (`optimization_method = 1`).
The vectoriser writes `vectorized_code.txt` (the optimised expression plus width
metadata), which `format_vectorized_code` reads back and re-materialises into the
IR. The windowed overload of `gen_vectorized_code` first runs the `joined` TRS
bottom-up, then splits the outputs into sub-vectors of size `window` and vectorises
each independently.

### Phase 3 — Simplification (in-process TRS)

`Compiler::compile(func, ruleset, rewrite_heuristic)`
([compiler.cpp:137](../src/fheco/dsl/compiler.cpp#L137)) constructs a `trs::TRS`
for the requested ruleset and runs it greedily under the chosen heuristic
(`bottom_up` or `top_down`):

```cpp
void Compiler::compile(shared_ptr<ir::Func> func, Ruleset ruleset, trs::RewriteHeuristic rewrite_heuristic)
{
  switch (ruleset)
  {
  case Ruleset::simplification_ruleset: { trs::TRS t{trs::Ruleset::simplification_ruleset(func)}; t.run(rewrite_heuristic); break; }
  case Ruleset::depth:                  { trs::TRS t{trs::Ruleset::depth_ruleset(func)};          t.run(rewrite_heuristic); break; }
  case Ruleset::ops_cost:               { trs::TRS t{trs::Ruleset::ops_cost_ruleset(func)};       t.run(rewrite_heuristic); break; }
  case Ruleset::joined:                 { trs::TRS t{trs::Ruleset::joined_ruleset(func)};         t.run(rewrite_heuristic); break; }
  }
}
```

A trailing `cse_commut` call and a `SumVec` reduction TRS are present but commented
out in the current source. Note that `compile` performs *only* the TRS step;
HE lowering is a separate call.

### Phase 4 — HE lowering and code generation

`Compiler::gen_he_code` ([compiler.cpp:55](../src/fheco/dsl/compiler.cpp#L55))
runs three steps in order:

1. **Rotation-key reduction** — `passes::reduce_rotation_keys(func, rotation_keys_threshold)`
   returns the minimal set of rotation steps (NAF-decomposing large steps).
2. **Relinearisation insertion** — `passes::lazy_relin_heuristic(func)` when
   `lazy_relin` is set, otherwise `passes::relin_after_ctxt_ctxt_mul(func)`.
3. **Code generation** — `code_gen::gen_func(func, rotation_steps_keys, header_os,
   header_name, source_os, security_level, auto_enc_params_selection_enabled())`,
   which (when auto selection is enabled) drives the parameter selector and emits
   the SEAL/BFV C++.

### Phase 5 — SEAL build and homomorphic execution

The generated `he/` folder is configured and built with CMake against SEAL, and
`he/build/main` encrypts the inputs from `fhe_io_example.txt`, evaluates the
circuit, decrypts, verifies against the expected outputs, and prints the execution
time and remaining noise budget (Section 9).

### Static metrics (any time after Phase 1)

A [Quantifier](../src/fheco/util/quantifier.hpp) over the (post-optimisation) IR
computes the metrics the optimisation work cares about: `depth` and multiplicative
depth `xdepth`, term/operation counts split by kind (ctxt-ctxt mul, ctxt-plain
mul, square, relin, rotate, mod-switch, add), key counts and sizes, and a weighted
`circuit_cost_`. These are what `call_quantifier = 1` prints at compile time.

---

## 5. The e-graph rewrite engine

The engine is a standalone Rust crate ([egraphs/](../egraphs)) built on the
[`egg`](../egraphs/Cargo.toml) equality-saturation library (v0.9.5). It is invoked
as a subprocess by the C++ compiler (and, in the LLM tooling, directly), reading a
VecLang expression and printing an equivalent, vectorised, lower-cost one.

### 5.1 Invocation contract

The `egraphs-vectorization` binary takes three **positional** arguments
([main.rs:42-60](../egraphs/src/main.rs#L42)):

| Position | Name | Meaning |
|---------:|------|---------|
| 1 | `INPUT` | Path to a file containing one VecLang S-expression. |
| 2 | `vector_width` | Target vector width (`usize`). |
| 3 | `rewrite_rule_family_index` | Index of the ruleset to start the cycle from. |

It reads and parses the file into a `RecExpr<VecLang>`, runs the saturation loop,
and prints two lines to **stdout** ([main.rs:140+](../egraphs/src/main.rs#L140)):
the best expression as a string, then a metadata line of four integers
`current_vector_width current_vector_width stop_reached iteration`. Diagnostics go
to stderr.

### 5.2 VecLang

VecLang is defined by `egg`'s `define_language!`
([veclang.rs:3-27](../egraphs/src/veclang.rs#L3)):

| Variant | Symbol | Arity | Meaning |
|---------|--------|------:|---------|
| `Num(i32)` | — | leaf | Integer constant |
| `Symbol` | — | leaf | Variable / input identifier |
| `Add` | `+` | 2 | Scalar addition |
| `Mul` | `*` | 2 | Scalar multiplication |
| `Minus` | `-` | 2 | Scalar subtraction |
| `Neg` | `-` | 1 | Scalar negation |
| `Rot` | `<<` | 2 | Rotation (value, amount) |
| `Vec` | `Vec` | n | Vector literal (variable arity) |
| `VecAdd` | `VecAdd` | 2 | Lane-wise vector addition |
| `VecMinus` | `VecMinus` | 2 | Lane-wise vector subtraction |
| `VecMul` | `VecMul` | 2 | Lane-wise vector multiplication |
| `VecNeg` | `VecNeg` | 1 | Lane-wise vector negation |
| `VecAddRot` | `VecAddRot` | 2 | Vector add combined with a rotation |
| `VecMinusRot` | `VecMinusRot` | 2 | Vector subtract combined with a rotation |
| `VecMulRot` | `VecMulRot` | 2 | Vector multiply combined with a rotation |

The `ConstantFold` analysis ([veclang.rs:39-78](../egraphs/src/veclang.rs#L39))
propagates `Option<i32>` constants bottom-up over the scalar operators (adding a
folded `Num` node into the e-class) and abstains on the vector operators.

### 5.3 The extraction cost model

`VecCostFn` ([cost.rs](../egraphs/src/cost.rs)) assigns these literal weights;
total cost is the operator weight plus the cost of its children:

| Operation | Cost |
|-----------|-----:|
| `Num`, `Symbol` | 0 |
| `Vec` | 2000 |
| `Add`, `Mul`, `Minus`, `Neg` (scalar) | 10000 |
| `Rot` | 50 |
| `VecAdd`, `VecMinus`, `VecNeg` | 1 |
| `VecMul` | 100 |
| `VecAddRot`, `VecMinusRot` | 1051 |
| `VecMulRot` | 2150 |

The model is the lever that makes the extractor prefer vectorisation: scalar
arithmetic is priced at 10000 while the corresponding lane operations cost 1–100,
so packing many scalar ops into one vector op is strongly rewarded, while
rotations and rotation-fused vector ops carry intermediate penalties.

### 5.4 Rules and rule families

Rewrite rules ([rules.rs](../egraphs/src/rules.rs), with additional rules in
[new_rules.rs](../egraphs/src/new_rules.rs)) are organised into families addressed
by integer index. The vectorisation families turn scalar/lane patterns into packed
vector operations; the associativity families re-associate vector expressions to
expose better extractions. The families observed in the source include:

| Index | Family | Builder |
|------:|--------|---------|
| 2 | Addition (vectorisation) | `addition_rules` |
| 3 | Subtraction (vectorisation) | `minus_rules` |
| 4 | Multiplication (vectorisation) | `multiplication_rules` |
| 9 | Vector associativity — add | `vector_assoc_add_rules` |
| 10 | Vector associativity — minus | `vector_assoc_min_rules` |
| 11 | Vector associativity — mul | `vector_assoc_mul_rules` |
| 12 | Vector associativity — add + mul | `vector_assoc_add_mul_rules` |
| 13 | Vector associativity — add + minus | `vector_assoc_add_min_rules` |
| 14 | Vector associativity — minus + mul | `vector_assoc_min_mul_rules` |
| 15 | Associativity with negation | `assoc_neg_rules` |

Families are generated dynamically from `vector_width` and an expression-depth
parameter. `main.rs` cycles a fixed apply-order (`vec![2, 3, 4]`) starting from the
caller-supplied `rewrite_rule_family_index`, re-running saturation per family and
re-extracting until the extracted cost stops improving across a full cycle, at
which point `stop_reached` is set.

### 5.5 The saturation runner and schedulers

The runner ([runner.rs](../egraphs/src/runner.rs)) drives `egg` saturation with a
`BackoffScheduler`: each rule has a match limit; a rule that matches too often is
temporarily banned for a few iterations and then has its limits doubled, which
prevents explosive rules (associativity in particular) from dominating the search.
Saturation stops on `Saturated`, `IterationLimit`, `NodeLimit`, or `TimeLimit`.
`main.rs` runs with a 300-second timeout and a 100,000-node limit.

### 5.6 Extraction strategies

Three extractors are available, selected by an `extracation_technic` constant in
`main.rs` (`0` by default):

| Value | Extractor | Strategy |
|------:|-----------|----------|
| 0 | `GreedyExtractor` ([extractor.rs](../egraphs/src/extractor.rs)) | Single bottom-up pass picking the min-cost node per e-class. Fast; not guaranteed optimal. |
| 1 | `ExhaustiveExtractor` ([extractor_exhaustive.rs](../egraphs/src/extractor_exhaustive.rs)) | Search over node choices; optimal within the acyclic DAG constraint. Expensive. |
| 2 | `SimulatedAnnealingExtractor` ([extractor_sa.rs](../egraphs/src/extractor_sa.rs)) | Annealing search (configurable iteration count, temperature, cooling rate). |

> The cost weights above ([cost.rs](../egraphs/src/cost.rs)) are the e-graph's own
> extraction model and are distinct from the FHE-calibrated weights used by the
> LLM optimisation layer's static proxy cost; the e-graph weights only steer
> extraction inside the vectoriser.

---

## 6. Code generation (SEAL / BFV)

`code_gen::gen_func` ([gen_func.cpp](../src/fheco/code_gen/gen_func.cpp)) walks the
IR in topological order and emits a header/source pair. It generates input loading
(via SEAL `BatchEncoder` / `Encryptor` and the input maps), constant encoding,
per-term operation calls, and output storing, reusing ciphertext variables where
dependency counts allow. The IR-op → SEAL `Evaluator` mapping
([constants.hpp](../src/fheco/code_gen/constants.hpp), `operation_mapping`):

| `(OpCode::Type, operands)` | SEAL `Evaluator` method |
|----------------------------|-------------------------|
| `add` (cipher, cipher) | `add` |
| `add` (cipher, plain) | `add_plain` |
| `sub` (cipher, cipher) | `sub` |
| `sub` (cipher, plain) | `sub_plain` |
| `negate` (cipher) | `negate` |
| `rotate` (cipher) | `rotate_rows` (step from the op's generator) |
| `square` (cipher) | `square` |
| `mul` (cipher, cipher) | `multiply` |
| `mul` (cipher, plain) | `multiply_plain` |
| `mod_switch` (cipher) | `mod_switch_to_next` |
| `relin` (cipher) | `relinearize` (with `RelinKeys`) |

Rotations require `GaloisKeys` (built from the reduced rotation-step set);
relinearisation requires `RelinKeys`.

---

## 7. Parameter selection and noise

When automatic selection is enabled
([Compiler::enable_auto_enc_params_selection](../src/fheco/dsl/compiler.hpp#L117)),
`ParameterSelector` ([param_selector.cpp](../src/fheco/param_select/param_selector.cpp))
chooses BFV `EncParams` — polynomial modulus degree, plaintext modulus bit size,
and the coefficient-modulus prime bit sizes — by simulating noise growth term by
term against empirical BFV noise estimates and growing the coefficient modulus (or
inserting `mod_switch` terms) until the worst-case output retains a positive noise
budget, subject to the chosen `SecurityLevel` (`tc128` by default). When auto
selection is off, parameters are fixed by the generated `main`/template. The
remaining noise budget the runtime reports is the empirical check that this sizing
was adequate.

---

## 8. The benchmark suite

Each subdirectory under [benchmarks/](../benchmarks) is one FHE program. The root
[CMakeLists.txt](../CMakeLists.txt) builds the `fheco` library and adds the
benchmarks below as subdirectories (`cryptonets` is present in the tree but
commented out of the root build).

### 8.1 Benchmark inventory

| Benchmark | Computation |
|-----------|-------------|
| `box_blur` | 3×3 box-blur convolution over an encrypted image. |
| `sort` | Comparison-based sorting of a few encrypted elements. |
| `max` | Maximum of encrypted elements via conditionals. |
| `dot_product` | Sum of element-wise products of two vectors. |
| `gx_kernel` | Sobel-X 3×3 gradient kernel. |
| `gy_kernel` | Sobel-Y 3×3 gradient kernel. |
| `sobel` | Combined Sobel-X/Sobel-Y gradient response. |
| `roberts_cross` | Roberts-cross 2×2 gradient operators. |
| `hamming_dist` | Hamming distance between two bit vectors. |
| `l2_distance` | Squared Euclidean distance between two vectors. |
| `lin_reg` | Linear-regression prediction (`m·x + b`). |
| `matrix_mul` | Matrix multiplication. |
| `poly_reg` | Polynomial (quadratic) regression fit. |
| `polynomials_coyote` | Polynomial evaluation (Coyote-format expressions). |
| `poly_derivative` | A polynomial and its derivative. |
| `discrete_cosin_transform` | Small 1-D discrete cosine transform. |
| `covariance_numerator` | Covariance numerator `n·Σ(xᵢyᵢ) − Σxᵢ·Σyᵢ`. |
| `variance_numerator` | Variance numerator `n·Σ(xᵢ²) − (Σxᵢ)²`. |
| `single_conv_layer` | A single convolutional layer (multiple 3×3 kernels). |
| `fc_poly_relu` | Fully-connected layer with squared (polynomial) activation. |
| `harris_response` | Harris corner-detection response from Sobel gradients. |
| `veclang_runtime` | Codegen target driven by an external expression (Section 8.4). |
| `cryptonets` | CryptoNets-style network (present but excluded from the default build). |

### 8.2 Anatomy of a benchmark

Using [box_blur](../benchmarks/box_blur/box_blur.cpp) as the canonical example:

- A **DSL function** (often two: an unvectorised reference `fhe(...)` over explicit
  `Ciphertext` arrays, and a packed `fhe_vectorized(...)`).
- A **`main`** that parses argv, creates the function with `Compiler::create_func`,
  runs the chosen DSL function to populate the IR, then drives
  `gen_vectorized_code` (if vectorising), `compile` (if simplifying), and
  `gen_he_code` into the `he/` folder, optionally followed by a `Quantifier` run.
- A **generator script** `generate_<name>.py` that produces random inputs, runs the
  reference plaintext computation, and writes `fhe_io_example.txt` (header
  `slot_count nb_inputs nb_outputs`, then per-input `name is_cipher is_signed
  values…` and per-output `name is_cipher values…`).
- An **`he/` folder** holding the generated `_gen_he_fhe.{hpp,cpp}`, a `main.cpp`
  test harness, and a `CMakeLists.txt` that links SEAL.

### 8.3 The shared harness and argv contract

[utils.cpp](../benchmarks/utils.cpp) / [utils.hpp](../benchmarks/utils.hpp)
provide `parse_inputs_outputs_file`, `prepare_he_inputs`, `get_clear_outputs`,
`print_encrypted_outputs_info` (noise budget), and `print_variables_values`, over
the types `EncryptedArgs` (`map<string, seal::Ciphertext>`), `EncodedArgs`,
`ClearArgInfo`, and `ClearArgsInfo`. Every benchmark `main` accepts the same
positional argument vector:

```bash
./<benchmark> <vectorize_code> <slot_count> <optimization_method> <window> <call_quantifier> <cse> <const_folding>
```

| Argument | Meaning |
|----------|---------|
| `vectorize_code` | `0` scalar / `1` vectorised (selects the DSL function and the vectorisation phase). |
| `slot_count` | Number of input slots / problem size. |
| `optimization_method` | Vectoriser: `0` = e-graph, `1` = RL. |
| `window` | Vectorisation window size (`0` = whole expression). |
| `call_quantifier` | `0/1` — collect and print static metrics. |
| `cse` | `0/1` — enable common-subexpression elimination. |
| `const_folding` | `0/1` — enable constant folding. |

### 8.4 `veclang_runtime`

[veclang_runtime](../benchmarks/veclang_runtime/veclang_runtime.cpp) is not a
hardcoded circuit; it is the codegen stage used when the *expression itself* is
supplied externally (e.g. by the LLM tooling or the MCP server). It creates a
function, calls `Compiler::format_vectorized_code` to materialise the
already-vectorised expression into the IR, then `Compiler::gen_he_code` to emit the
`he/` sources, and prints a success marker. This is the bridge that lets an
arbitrary VecLang expression be compiled and homomorphically executed through
CHEHAB without writing a new benchmark.

---

## 9. Building and running

### Build the compiler

Prerequisites (from the README): a C++17 compiler, CMake (≥ 3.13), **Microsoft
SEAL v4.1** installed, Rust (for the e-graph engine), and Python (for the RL
vectoriser and the generator scripts).

```bash
cmake -S . -B build
cd build
make
```

The root [CMakeLists.txt](../CMakeLists.txt) builds `fheco` as a static library
(`cxx_std_17`, `FHECO_LOGGING` optional) and each benchmark executable. The e-graph
engine is built separately with Cargo:

```bash
cd egraphs
cargo build --release        # produces egraphs-vectorization
```

### Run a benchmark — phase 1 (compile to HE)

```bash
cd build/benchmarks/box_blur
python3 generate_box_blur.py --slot_count 4   # writes fhe_io_example.txt
./box_blur 1 4 1 0 1 1 1                       # vectorise, slot 4, RL, ...
```

The first execution runs the full pipeline and populates `he/` with the generated
SEAL/BFV code.

### Run a benchmark — phase 2 (homomorphic evaluation)

```bash
cd he
mkdir build
cmake -S . -B build
cd build
make
./main
```

`main` encrypts the inputs from `fhe_io_example.txt`, evaluates the generated
circuit, decrypts, checks the result against the expected outputs, and prints the
execution time and the remaining noise budget per output.

### Programmatic invocation

The pipeline is also driven without the shell: the [MCP server](mcp-server.md)
exposes `chehab.compile_benchmark`, `chehab.build_he`, `chehab.run_he`,
`chehab.egraph_optimize`, and `chehab.run_veclang_expression(_repeated)` as tools
that map directly onto the executables and the `egraphs-vectorization` binary
described here.

---

## Design invariants

These properties hold across the baseline and are worth stating explicitly,
because the optimisation layer built on top of CHEHAB relies on them:

1. **One shared, deduplicated IR.** All terms live in a single `Expr` DAG keyed by
   `OpCode` + operands; CSE and constant folding are properties of insertion, not
   separate rebuilds. The same node is never represented twice when CSE is on.
2. **Ciphertext/plaintext is a type, and it determines cost.** Result types deduce
   to `min(operands)`; the plaintext-operand fast paths (`add_plain`,
   `multiply_plain`, no relinearisation) exist only because that type is tracked on
   every term.
3. **Optimisation preserves semantics.** TRS rules and e-graph rewrites are
   equality-preserving by construction; example values are carried through
   `ClearDataEval` and the benchmark `main` verifies the decrypted result against
   the reference outputs.
4. **Vectorisation is an out-of-process contract.** The compiler talks to the
   e-graph (or RL) vectoriser only through files and a fixed CLI: an input
   expression in, a vectorised expression plus width metadata out. The vectoriser
   is replaceable without touching the C++ core.
5. **Multiplicative depth and the noise budget are the governing resources.** The
   rulesets (`depth`, `ops_cost`, `joined`), the relinearisation passes, the
   rotation-key reduction, and the parameter selector all exist to keep depth and
   weighted op-cost low enough that the worst-case output decrypts with budget to
   spare.
6. **Metrics are reported, not assumed.** The `Quantifier` reports static depth and
   op-counts at compile time, and the runtime reports execution time and remaining
   noise budget — the two numbers the optimisation work optimises against.
