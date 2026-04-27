# The fhe-agentic Method

## 1. Method overview

*fhe-agentic* is a method for optimizing VecLang expressions in which a frontier large language model is the active component of the optimizer and the Python code shipped with the system is a strictly *passive verifier and measurer*. The model proposes rewrites, plans the search, decides when to commit a real homomorphic measurement, interprets the returned numbers, adjudicates between candidates, and writes the final answer. The Python code never proposes a rewrite, never prunes the search by heuristic, and never decides which candidate to report; its only contributions are to parse, type-check, compute cost metrics, run the HE backend, and certify equivalence. The clean line between these two roles is the most important architectural invariant of the system, and every later design decision — the structure of the tool surface, the cost function, the contract framework, the proof-artifact format — exists to keep that line sharp.

Two consequences follow. First, the optimizer's *quality* is a property of the model and its prompting, while the optimizer's *correctness floor* is a property of the Python pipeline; the two can be evaluated independently. Second, swapping the model — Anthropic Claude for OpenAI Codex for Moonshot Kimi-K2 — is methodologically meaningful, because all three are doing the same job against the same substrate.

The method is therefore organised as a *(driver × skill) experimental matrix*. The *driver* dimension chooses which LLM, in which CLI, with which permission and tool model, runs the optimization loop. The *skill* dimension chooses the tool surface and the optimization regime loaded into the agent's context. Three skills (`fhe-optimizer`, `fhe-optimizer-tools-only`, `fhe-data-layout-optimizer`) and four driver branches (`fhe-agentic-claude`, `fhe-agentic-codex`, `fhe-agentic-haiku`, `fhe-agentic-opencode`) span the matrix; all cells share the same verification pipeline, the same contract framework, the same proof-artifact format, the same tracing layer, and the same output schema. Holding these invariants fixed is what makes cross-cell comparison interpretable: differences are attributable to the (driver × skill) choice, not to differences in what "correct" means.

The remainder of the chapter develops the method in four parts. §2 presents the substrate: representation, cost function, contract framework, three-stage verifier, proof artifacts, tracing, and the three real-execution backends. §3 specifies the agent loop that all skills share. §4 describes the three skills and what differs between them. §5 describes the four driver branches as variants of the method. §6 lays out the cross-cutting analysis framework.

---

## 2. The substrate

This section describes the parts of *fhe-agentic* that are identical across every cell of the matrix. The substrate is conceptually a passive object: it does not optimise, it does not search, it does not decide. It parses, costs, runs, and certifies.

### 2.1 Failure discipline

Three classes of failure are absorbed quietly so that the agent can recover without crashing the run.

*Parse and validation failures* raise typed exceptions (`ParseError`, `TypeError`) with byte offsets and operator names; the agent inspects the failure and proposes a corrected candidate. The substrate never silently coerces.

*Symbolic blow-up* in the polynomial normalisation stage is bounded by explicit limits (`SymbolicLimits.max_terms_per_poly = 50_000`, `max_total_terms = 400_000`) and signalled with a dedicated `SymbolicComplexityError` that the verifier interprets as "skip this stage and fall through to SMT", not as a hard failure.

*Backend failures* in the HE measurement pipeline are represented as structured `error_stage` fields on a result dataclass rather than as exceptions. The agent receives a measurement record either way, and a failed candidate is scored as infeasible.

A fourth invariant: *tracing must never break the tool*. The tracing decorator wraps every public entry point but swallows all exceptions inside the trace appender; a corrupted trace file or a serialisation bug never propagates to the caller.

### 2.2 Representation

The internal representation is a frozen-dataclass AST in `tools/ast.py` with three node types: `Const(value: int)`, `Var(name: str)`, and `Op(op: str, args: Tuple[Expr, ...])`. A `to_sexpr` function pretty-prints the AST back to canonical S-expression form, so any candidate normalises to a string for deduplication, hashing, and tracing.

The parser in `tools/parser.py` is a hand-written tokenizer and recursive-descent S-expression reader, carrying source positions on every token so that error messages identify exactly where a malformed expression diverged from the grammar. Atoms become `Const(int)` if they parse as integers (with optional sign) and `Var(name)` otherwise; trailing tokens after the top-level form are an error. The choice to refuse silent recovery is deliberate: the agent is in a position to fix a broken candidate, and a substrate that accepts ambiguous input would let bugs propagate into verification.

### 2.3 Type system and reference interpreter

`tools/semantics.py` defines a two-level type system whose only types are `scalar` and `vector(n)` for some fixed `n`. The operator set is partitioned:

- **Scalar operators**: `+`, `-`, `*`, with `+` and `*` strictly binary and `-` unary or binary.
- **Vector operators**: `Vec` (lifts `n` scalars), `VecAdd`, `VecMinus`, `VecMul`, `VecNeg`, `<<` (unfused rotation), and the fused-rotation triple `VecAddRot`, `VecMinusRot`, `VecMulRot`.

`validate_chehab(expr)` is the type checker. Three invariants are load-bearing:

1. Every `Vec` shares a single global vector width, registered in a `TypeContext` and enforced across the whole expression.
2. Binary vector operators require equal lengths on both sides.
3. Rotation operators require the rotation amount to be a *literal* `Const`, never an expression — both because the FHE code generator can only compile literal shifts and because the SMT encoder constant-folds them.

Unknown operators are rejected.

`evaluate_expr(expr, env)` is the reference Python interpreter that mirrors the validator and is used by the random-trial verifier and the proof-replay tool. Rotation semantics are concretely fixed: for a vector `v` of length `n` and rotation amount `k`, the result is `v[k % n :] + v[: k % n]` — a left-rotate matching SEAL's `rotate_rows` convention. This is a point where an informal spec would be insufficient: agent and verifier must agree on a single rotation direction, and the reference interpreter is the ground truth.

### 2.4 The cost function

`tools/metrics.py` is the file in which the substrate's opinions about FHE cost are made explicit. The default cost function (used by `fhe-optimizer` and `fhe-optimizer-tools-only`) is calibrated against measured SEAL BFV operation costs at `N=8192`:

| Operation                   | Approx. real cost | Weight |
| --------------------------- | ----------------- | -----: |
| add / sub / neg             | ≈ 7 µs            |      1 |
| multiply by plaintext       | ≈ 100 µs          |     15 |
| key-switching (rotation)    | ≈ 3.0 ms          |    150 |
| multiply + relinearization  | ≈ 3.5 ms          |    200 |

Two weight tables are maintained in parallel — `OP_WEIGHTS_CT_CT` for ciphertext-by-ciphertext multiplications and `OP_WEIGHTS_PT_CT` for plaintext-by-ciphertext multiplications — and the weighted-cost function chooses between them per node. Notable per-operator weights:

- `Vec` is weight 0 (just plaintext packing).
- `VecAddRot` and `VecMinusRot` are `150 + 1` (one rotation plus one add).
- `VecMulRot` is `150 + 200` ct-ct (one rotation plus one ciphertext multiplication).

#### 2.4.1 `weighted_proxy_cost`

The function is *type-aware*. For `*` and `VecMul`, it inspects whether either operand is a `Const` or a `Vec` whose lanes are all `Const`, and if so applies the cheaper plaintext-times-ciphertext weight (15) instead of the ciphertext-times-ciphertext weight (200). This rewards the agent for exposing constants in a position where SEAL can take advantage of them; it is one of the more consequential calibration choices in the substrate.

`VecMulRot` is *never* treated as plaintext-times-ciphertext, because its `Const` argument is a rotation amount rather than a multiplier. The substrate would otherwise systematically under-count `VecMulRot` cost, with downstream effects on candidate ranking.

Rotation amount does not affect cost: every rotation in SEAL is one key-switching operation regardless of distance, and the proxy reflects this.

#### 2.4.2 `compute_metrics`

A second function returns a tuple of structural metrics:

- **`multiplicative_depth`** — the longest chain of nodes whose operator is in the multiplication set `{*, VecMul, VecMulRot}`. Primary structural objective.
- **`expression_depth`** — generic tree depth (leaves = 1).
- **`total_operations`** — count of all operator nodes.
- **`operation_counts`** — dictionary keyed by operator.
- **`rotation_count`** — count of nodes in the rotation set `{<<, VecAddRot, VecMinusRot, VecMulRot}`.

Multiplicative depth is the primary structural objective, both because it bounds the noise budget and because it is the most architecturally consequential property of an FHE program.

#### 2.4.3 The data-layout cost variant

The data-layout skill ships a different weight table:

| Operation               | Weight                          |
| ----------------------- | ------------------------------- |
| scalar ops              | 250                             |
| `<<` (plain rotation)   | `50 + abs(rotation_amount)`     |
| `VecAdd*` family        | 1                               |
| `VecMul`                | 100                             |
| `VecMulRot`             | `120 + abs(rotation_amount)`    |

The intention is not greater accuracy but a *different attractor* in the rewrite landscape: the table heavily penalises uncompressed scalar work, makes vector additions almost free, and includes `abs(rotation_amount)` so that small, locality-friendly shifts are preferred. Two skills can disagree about the cost function while sharing the same verification pipeline; cost-model accuracy and rewrite quality are then separable empirical questions.

### 2.5 The equivalence-contract framework

The most subtle piece of the substrate is the contract framework in `tools/contracts.py`. Naïvely, equivalence between two VecLang expressions means lane-by-lane equality of their evaluated outputs — but layout-changing rewrites can move the original answer into a *prefix* of a wider vector, or re-pack it into a re-encoded layout that an outside observer sees through an explicit adapter. A strict lane-by-lane checker would falsely reject many of the most valuable rewrites.

A **contract** is a pair of `OutputAdapter`s, one for each side of the comparison. An adapter has a `kind` and a `width`, and exposes an `output_width(input_width)` function used by the verifier to compute the comparison shape. Two adapter kinds are implemented:

- **`identity`** returns the input unchanged.
- **`input_projection`** truncates to a specified width, with the precondition that the requested width does not exceed the input width.

The two contract presets are:

- **`strict_contract()`** — `identity` on both sides; full lane-wise equality at the same width. Default.
- **`input_projection_contract()`** — `identity` on the left, `input_projection(width=None)` on the right; compares the full left side to the first-`N` lanes of the right side, where `N` is auto-resolved from the original (left) width.

`resolve(left_width, right_width)` performs consistency checking when a contract is instantiated: both widths must be positive, the left must not exceed the right, an `input_projection` adapter with `width=None` is auto-set to `left_width`, and both adapters must produce the same output width.

Two design choices are load-bearing for the rest of the chapter.

First, the contract framework is *generic over the value algebra*. `apply_adapter_generic` takes parametric `add_fn`, `mul_const_fn`, and `zero_fn` arguments, so the same adapter machinery applies to Python `int` evaluation (random testing), to polynomial values (symbolic normalisation), and to Z3 terms (SMT). The verifier therefore guarantees that all three stages compare expressions through the *same* adapter, eliminating an entire class of "the random check accepted it but the SMT check used a different shape" bugs.

Second, contracts are *dict-serialisable* (`contract_to_dict`, `from_dict` on both contracts and adapters), so a contract embeds in a proof artifact and the replay tool re-applies exactly the same observation policy offline.

The data-layout skill's `verification_contracts.md` reference document supplies a normative ordering on top of the framework: *strict first; expand only with benchmark justification*. An agent claiming equivalence under a non-strict contract must record why in its reasoning trace, because a sufficiently permissive contract can be made to certify almost anything. The framework enforces no such norm at the code level — the reference document and the agent's discipline do — but the framework makes the norm enforceable by giving the contract a first-class, auditable representation.

### 2.6 The three-stage verification pipeline

`tools/verify.py` exposes `verify_equivalence`, the function every cell of the matrix calls before reporting an optimized candidate. It runs three stages in sequence, reflecting a *fast → exact → exhaustive* progression. The result is a `VerifyResult` with status in `{proved, disproved, inconclusive, invalid}`, a human-readable message, a counterexample (when `disproved`), an `SmtResult` substructure, and optional pointers to a written proof-artifact directory.

#### 2.6.1 Stage 1 — random differential testing

The verifier evaluates both expressions on a sequence of integer assignments, applies the contract's adapters to each side, and compares lane-by-lane. By default it runs 50 trials, of which the first 5 are *deterministic edge-value mixes* drawn from `[0, 1, -1, 2, -2]` — the values most likely to expose off-by-one bugs and sign mistakes — and the rest are uniform random in `[-10000, 10000]`.

The first failing trial yields an immediate `disproved` verdict, with the failing assignment, the two evaluated outputs, and the lane index serialised into a JSON-able counterexample. The pipeline does not continue once a candidate has been disproved by a witness.

The intent is not to *prove* equivalence — random testing of an integer-valued function on a finite sample cannot — but to *cheaply rule out* the obviously wrong rewrites that would otherwise consume seconds of SMT time. Empirically, the random stage catches a substantial fraction of off-by-one and rotation-direction bugs at near-zero cost.

#### 2.6.2 Stage 2 — symbolic polynomial normalisation

`tools/normal_form.py` encodes each side as a vector of multivariate polynomials with integer coefficients, where each polynomial represents a single output lane. The internal type is `Poly = Dict[Monomial, int]` and `Monomial = Tuple[Tuple[varname, exponent], ...]` sorted lexicographically by variable name, with zero-exponent entries dropped — a canonical representation of every monomial.

Exact polynomial arithmetic is implemented over this representation: `poly_add`, `poly_neg`, `poly_sub`, `poly_scale`, `poly_mul`. Every mutating operation calls `_check_poly_size`, which raises `SymbolicComplexityError` when the per-polynomial term count or the global term count exceeds the limits in `SymbolicLimits`. Because each lane is a fully expanded polynomial, equality reduces to dict equality — a constant-time comparison of canonical forms.

Contract adapters are applied at the polynomial level using the same `apply_adapter_generic` plumbing as the integer and Z3 evaluators, with `poly_add` for `add_fn`, `poly_scale` for `mul_const_fn`, and the zero polynomial for `zero_fn`. This guarantees that the symbolic stage and the SMT stage compare under the same contract, which in turn is what makes the proof artifact written in §2.7 meaningful.

When the symbolic stage succeeds, it produces a *symbolic certificate*: for each output lane, the SHA-256 of the canonical polynomial representation, together with a short string preview. The certificate is small, deterministic, and replayable, and is written into the proof artifact so that a future audit can confirm any lane equality without re-running the full pipeline.

When the symbolic stage *exceeds* its limits, it raises `SymbolicComplexityError` and the verifier records a "symbolic skipped" reason in the result message. Verification falls through to SMT. This is *desirable*, not a failure: the substrate refuses to allocate unbounded memory on a benchmark whose expanded polynomial form is too large to materialise, and instead defers to a solver that can reason about the equivalence without expanding it.

#### 2.6.3 Stage 3 — SMT with corroboration

`tools/smt.py` builds Z3 terms in parallel with the AST traversal: `Const(c)` becomes `IntVal(c)`, `Var(x)` becomes a fresh `Int(x)` registered in an environment, each operator becomes its Z3 counterpart, and vectors are represented as Python lists of Z3 ints. Contract adapters are applied at the Z3 level using Z3's own arithmetic primitives. The negation of equivalence is then the disjunction `Or(neq_lane_0, ..., neq_lane_{n-1})` — the solver is asked to find any lane on which the two adapted outputs disagree.

The three Z3 outcomes map to the three substantive verdicts:

- **`unsat`** ⇒ `proved` (no input makes any lane disagree).
- **`sat`** ⇒ `disproved`. The model is queried for each variable to extract a concrete counterexample.
- **`unknown`** ⇒ `inconclusive`. Z3's `reason_unknown` is propagated so the agent knows whether a timeout, non-linearity, or internal heuristic is responsible.

Two design choices distinguish this stage from a textbook SMT call.

First, the substrate captures the SMT-LIB2 query (`solver.to_smt2()`) and stores it in the result. The proof is reproducible from a third party's solver: an auditor with `cvc5` and `z3` installed re-runs the same query without trusting the substrate's implementation.

Second, the substrate runs *external solvers as corroborators*. By default, a candidate Z3 declared `proved` is also handed to `cvc5` (and optionally a second `z3`) by shelling out to `cvc5 --lang=smt2 --produce-models` or `z3 -smt2 -in` with a per-solver timeout. Each external run is recorded as an `ExternalSolverResult`. If any corroborator disagrees with Z3 — for example returns `sat` where Z3 returned `unsat` — the verdict is *downgraded* to `inconclusive` rather than reporting the optimistic answer. A solver that is unavailable, times out, or errors does not change the verdict; only an active disagreement does.

This corroboration discipline is the substrate's safety net against solver bugs. SMT solvers occasionally produce wrong answers, especially on non-linear integer arithmetic; a single-backend `proved` is not sufficient to certify a rewrite that will be deployed inside an FHE program. The cost of running a second solver is small relative to a real HE measurement, and the substrate pays it on every proof.

### 2.7 Proof artifacts and offline replay

`tools/proof_artifacts.py` writes a tamper-evident bundle for every successful equivalence check (and every disproof, when the agent wants the witness archived). The schema version is fixed at `fhe-proof-v1`. An artifact directory is named `verify_<UTC>_<8-hex-uuid>/` and contains:

- **`manifest.json`** — schema version, UTC timestamp, recorded tool versions (Python, platform, Z3), both expressions and their SHA-256 hashes, the contract dict, the per-stage status (random / symbolic / smt) with messages and reasons, the final result, an index of the other files, and the literal replay command (`python -m tools.replay_proof <manifest>`).
- **`query.smt2`** — the SMT-LIB2 query, when one was produced.
- **`symbolic_certificate.json`** — per-lane SHA-256 plus preview, when the symbolic stage succeeded.
- **`counterexample.json`** — the disproving assignment, when the candidate was disproved.

`tools/replay_proof.py` is the matched offline checker. Given a manifest path, it loads the manifest, validates the schema version, recomputes SHA-256 of both stored expressions and compares against the recorded hashes, re-runs `verify_equivalence` with exactly the recorded random trials, seed, timeout, symbolic limits, and corroborator list, and records `replayed_status` and `status_match`. If a saved `query.smt2` exists, the replayer re-runs each external solver against the raw query and reports per-solver verdicts; `_query_solver_match` confirms each solver's verdict agrees with the recorded outcome (`proved → unsat`, `disproved → sat`). For disproved manifests, `_counterexample_match` re-evaluates the saved counterexample to confirm it still produces a contract violation.

Replay returns exit code 0 if and only if every check passes: hash match, status match, no solver conflict, counterexample still witnesses. Any number reported anywhere in the chapter is conditional on the existence of a manifest the replay tool accepts.

### 2.8 Tracing

`tools/tracing.py` provides the `trace_tool` decorator, applied to every public entry point: `parse_sexpr`, `validate_chehab`, `compute_metrics`, `weighted_proxy_cost`, `verify_equivalence`, `check_equivalence`, `run_veclang_expression`, and `run_veclang_expression_repeated`. Each call appends a JSON line to `$AGENTIC_TRACE_DIR/tool_trace.jsonl` (default `./results/agentic_tool_trace.jsonl`) containing a UTC timestamp, the tool name, elapsed milliseconds, JSON-safe truncated inputs and outputs, any error, and a benchmark name read from the environment.

Two design choices keep tracing safe. `_safe_serialize` recursively walks dataclasses, dicts, lists, and sets and falls back to `repr()` with truncation; strings are truncated at 2 KB, which matters because expressions can be very large. `_append_trace` swallows all exceptions internally; a corrupted trace file or a disk-full condition cannot break a tool call. The result is a JSONL file accumulated across runs of the matrix that is the data source for §6's harness-robustness analysis.

### 2.9 Real HE measurement backends

Three real-execution backends are exposed, one per skill, all returning conceptually similar measurement records (an `execution_time_ms`, a `remaining_noise_budget`, an `error_stage` if any) but differing in robustness and operational discipline.

#### 2.9.1 MCP backend (used by `fhe-optimizer`)

When a CHEHAB MCP server is reachable, the agent issues `chehab.run_veclang_expression` or `chehab.run_veclang_expression_repeated` calls directly through MCP. The substrate plays no role in the request itself; the MCP server compiles, builds, and runs the candidate and returns a structured result. The skill's `mcp_workflow.md` reference document fixes the request shape and the calibration rules — `vector_width` and `input_slot_count` held constant across compared candidates, no inference of `input_slot_count` from a benchmark-name suffix.

#### 2.9.2 In-process runner (used by `fhe-optimizer-tools-only`)

`tools/veclang_runner.py` is a standalone Python pipeline that replicates what the MCP server does, with one operational difference: it never raises across the runner boundary. Failures are surfaced as an `error_stage` field on the returned `RunResult`.

The runner's stages are:

1. **Parse and infer vector width.** Failure ⇒ `error_stage="validation"`.
2. **Materialise the candidate to disk** in a fresh `<build_dir>/veclang_runs/<uuid>/{,bench/{,he/}}` tree: `vectorized_code.txt` containing the expression and a metadata footer (`<width> <width> 1 0`); an `inputs.txt` with the symbol names and per-symbol type tags; a `bench/fhe_io_example.txt` in CHEHAB's expected format (`<input_slot_count> <num_symbols> 1`, then per-symbol value rows, then an output row); and a copy of CHEHAB's HE template (`CMakeLists.txt`, `main.cpp`, `utils.cpp`, `utils.hpp`) into `bench/he/`.
3. **Codegen.** Run `<build_dir>/benchmarks/veclang_runtime/veclang_runtime` in `bench/`. Failure ⇒ `error_stage="codegen"`.
4. **HE configure.** `cmake -S . -B build` in `bench/he/`. Failure ⇒ `error_stage="he_configure"`.
5. **HE build.** `cmake --build build`. Failure ⇒ `error_stage="he_build"`.
6. **HE run.** Execute `bench/he/build/main`, parse `execution_time_ms` and `remaining_noise_budget` from combined stdout and stderr using fixed regular expressions, with a per-ciphertext fallback row for noise that takes the minimum across reported ciphertexts. Failure ⇒ `error_stage="he_execution"`.

`run_veclang_expression_repeated` performs the full build on the first call, then re-executes the binary `execution_runs - 1` more times in the same `bench/he/build/` directory with no rebuild, collecting per-run metrics and computing means over non-`None` samples. `execution_runs ≥ 2` is enforced; per-run failures are logged as warnings and the rest continue. The workspace root is resolved from the `CHEHAB_WORKSPACE_ROOT` environment variable, which must point at a built CHEHAB tree.

A subtle calibration choice is the handling of `input_slot_count`. The skill instructs the agent to derive this from input symbol semantics — for example, an input named `in_<row>_<col>` is a single-slot scalar — and never to infer it from a benchmark-name suffix. The runner respects whatever value the agent supplies; the convention is established by the reference document and verified, in part, by the integration tests.

#### 2.9.3 Hardened in-process pipeline (used by `fhe-data-layout-optimizer`)

`tools/veclang_execution.py` is the production-hardened variant. Same conceptual stages, plus:

- **A `ProcessRunner` with bounded output capture.** `subprocess.Popen` is invoked with dedicated stdout and stderr drain threads and an `_OutputCollector` that hard-caps captured output at `2_000_000` bytes per stream, replacing further bytes with a truncation marker. Without this cap, a chatty HE binary can OOM the agent process; with it, output is bounded and the metric lines are still recovered from the head.
- **Real process-group termination.** On POSIX the subprocess starts in its own process group and is terminated with `os.killpg(SIGTERM)`, escalating to `SIGKILL` after a 2-second wait if the group has not exited; on Windows the equivalent `CREATE_NEW_PROCESS_GROUP` and group-signal mechanisms are used. A misbehaving HE build can spawn descendant processes that survive a naïve `Popen.kill()`.
- **A cooperative cancellation event.** A `threading.Event` is polled in a 50 ms loop, which the agent or its harness can set to abort a long-running candidate without forcibly killing the runner thread.
- **Strict failure semantics at the runner boundary.** The hardened pipeline raises `CommandExecutionError` and `VecLangExecutionError` with JSON-serialised payloads, which the skill's wrapper catches and converts back into a structured score. The strictness is local; the agent never sees an uncaught exception.
- **A deliberate calibration override.** `input_slot_count = 1` is forced regardless of the parameter value, matching the skill's "scalar inputs by default" rule.

The functional shape of the returned dictionary is identical across the standalone runner and the hardened pipeline (`mode`, `run_id`, `run_root`, `bench_dir`, `vectorized_expression`, `inputs`, `codegen_result`, `he_build_results`, `he_run_result`, `he_metrics`, with the repeated variant adding `execution_runs`, `he_run_results`, `he_metrics_runs`, `he_metrics_mean`). Holding the metric extraction regex and the reported field names identical across the three backends is what allows §6 to compare execution-time numbers across drivers and skills without correcting for backend-specific definitions.

---

## 3. The agent loop

The workflow that all three skills share is described in `SKILL.md` as a *five-step protocol*, supplemented by a *bounded multi-candidate search policy*, a *decision priority and tie-break order*, and a *strict output schema*.

### 3.1 The five-step protocol

**Step 1 — parse and validate.** The agent calls `parse_sexpr` and `validate_chehab` on the input expression. The validator enforces the operator set, binary `+`/`*`, the absence of `let`/CSE, vector-width consistency, and the literal-only restriction on rotation amounts.

**Step 2 — compute baseline metrics.** The agent calls `compute_metrics` and `weighted_proxy_cost` on the input. The five returned metrics constitute the baseline against which every later candidate is compared. For real-execution skills, the agent also issues a single grounded measurement of the baseline (`run_veclang_expression_repeated` with one warmup and three measured runs) so that proxy cost and real execution time can both be referenced in the final report.

**Step 3 — bounded multi-candidate search.** The agent generates rewrite candidates by reasoning: applying associativity and commutativity, reshuffling multiplication chains to reduce depth, fusing rotations into the `VecAddRot` / `VecMinusRot` / `VecMulRot` operators, lifting constants into plaintext-times-ciphertext positions, reorganising vector packings, and so on. Candidates are *not* generated by code in the substrate; they are the agent's contribution. For each candidate the agent re-validates, re-computes proxy metrics, and decides whether to commit a real HE measurement or to expand further from a still-cheaper alternative.

The bounded search policy specifies:

- 4–8 active candidates kept alive at any time.
- 4–12 expansions generated per active candidate per round.
- Deduplication by canonical S-expression string.
- Pruning of dominated candidates (worse on every metric than another live candidate).
- Real HE measurement on the top 2–3 candidates per round, ranked by proxy.
- Early stop after 2–3 rounds without frontier improvement, defined as a ≥3% reduction in either depth or proxy cost.

For the data-layout skill the policy is modified: every remaining valid candidate is kept (no beam pruning by proxy), and final ranking is by measured runtime first.

**Step 4 — verify equivalence.** For every candidate reported as a finalist, the agent calls `verify_equivalence` with an *explicit contract*. The default is `strict_contract()`; only when the candidate's structure requires it (a layout change that widens the output, a re-encoded packing that requires an adapter) does the agent escalate to `input_projection_contract()`, and the choice is recorded in the reasoning trace. The verification's three-stage outcome determines admissibility: `proved` is the only safe verdict; `disproved` and `invalid` reject the candidate; `inconclusive` causes the candidate to be retained as a *fallback* only if a proved alternative is unavailable, and the inconclusiveness is named explicitly in the report.

**Step 5 — return a strict `lite-1.0` JSON object.** The output schema is specified in §3.4. All keys are mandatory.

### 3.2 Bounded multi-candidate search

The search policy is bounded in three senses. *Width-bounded*: only 4–8 candidates are kept alive, so the search does not balloon into a graph the agent cannot reason about coherently. *Depth-bounded*: only 4–12 expansions per round, so the agent must commit to a small number of structural directions before exploring them. *Termination-bounded*: a small number of stalled rounds ends the search, so an agent that has plateaued does not consume an unbounded number of measurements chasing diminishing returns.

The policy is *not* greedy. A candidate currently best on proxy but structurally close to a known dead end can be pruned in favour of a slightly worse candidate that opens a new structural direction. The agent's reasoning trace is expected to make this decision explicit, because §6's analysis treats the trace itself as data.

The data-layout skill's exhaustive-over-valid-set variant trades width-boundedness for empirical fidelity: the layout cost model is sufficiently approximate that a dominated candidate may still be the runtime winner, so the skill prefers to measure rather than to prune.

### 3.3 Decision priority and tie-break order

The decision priority is fixed by `metrics.md` and reiterated in `SKILL.md`:

1. **Minimise multiplicative depth and weighted proxy cost jointly** (equal weight). A candidate improving both is unambiguously preferred; a candidate improving one and worsening the other is evaluated by the next priorities.
2. **Tie-break by execution time** (real, not proxy), measured under the repeated-run protocol of §3.4.
3. **Tie-break by total operation count.**
4. **Tie-break by expression depth.**
5. **Reject candidates whose remaining noise budget is exhausted**, regardless of any other metric.

If the best finalist does not improve over the baseline by at least the early-stop threshold (≈3%) on either depth or proxy, the agent reports `no_more_actions` rather than a marginal change. The chapter's later analysis treats `no_more_actions` as a substantive verdict, not a failure: it indicates the agent searched and concluded that no improvement was available.

### 3.4 The `lite-1.0` output schema

The agent's final output is a JSON object with eight mandatory top-level keys:

```json
{
  "schema_version": "lite-1.0",
  "benchmark_name": "...",
  "status": "improved | no_more_actions | infeasible | error",
  "attempts": <int>,
  "elapsed_seconds": <float>,
  "expressions": {
    "actual_expression": "...",
    "optimized_expression": "..."
  },
  "think": "<think>... full reasoning trace ...</think>",
  "metrics": {
    "symbolic":  { "before": {...}, "after": {...} },
    "execution": { "before": {...}, "after": {...} }
  }
}
```

Two properties of the schema are load-bearing for the matrix.

First, the `think` field is *part of the output*, not metadata. The agent populates it with the full optimization narrative — the objective, the baseline reading, every selected and rejected candidate with reasons, the contract used, the runtime and noise evidence, and the final rationale. This makes the agent's reasoning trace persistent and replayable, and is what allows §6 to evaluate harness behaviour and decision quality offline without re-running the agent.

Second, the schema is *strict*. Drivers may not add fields, may not omit fields, and may not relax the type discipline. The schema is what `tests/test_results_json_suite.py` validates against the 55-case `results_cases.py` regression set, and is what makes the matrix's results machine-comparable across cells.

---

## 4. The three skills

Each skill is, structurally, a `SKILL.md` prompt the agent reads on activation, an `agents/openai.yaml` stub describing display name and default prompt, a `references/` directory of markdown documents the agent reads in a prescribed order, a `tools/` directory built around the shared substrate, a `tests/` directory with pytest-runnable regression tests, and a `requirements.txt` pinning Python dependencies. The skills share roughly 80% of their code; the differences are the real-execution backend, the cost-function weight table, the reference set, and the optimization regime described in `SKILL.md`.

### 4.1 `fhe-optimizer`

The MCP-grounded reasoning skill. `SKILL.md` is triggered on requests to optimize, simplify, or reduce the depth or cost of FHE expressions, and makes three policy commitments:

- **Tools-only role.** The local Python tools never optimise; they only validate, measure, and verify. The model is the optimizer.
- **MCP execution policy.** Real measurements are obtained through `chehab.run_veclang_expression` or `chehab.run_veclang_expression_repeated` only; MCP discovery, build, configure, and e-graph tools are forbidden. A candidate's measurement must not depend on which MCP tools the agent happened to chain together.
- **Bounded multi-candidate search.** The numerical policy from §3.2.

The reference set is compact — `fhe_optimization_principles.md`, `metrics.md`, `mcp_workflow.md`, `veclang_spec.md` — because the skill assumes the agent already understands FHE conceptually and only needs the calibration details, the cost-function definitions, the MCP tool surface, and the operator grammar.

### 4.2 `fhe-optimizer-tools-only`

Same conceptual workflow, strict no-MCP policy. `SKILL.md` explicitly forbids `chehab.*` calls and `tools/list` and instructs the agent to obtain real metrics by importing `tools.veclang_runner` directly.

The skill exists for two reasons. *Deployment realism*: several harnesses in the matrix — Codex in restricted sandbox modes, OpenCode without an MCP-capable server, Copilot through its plugin manifest — cannot reach an external MCP server, and an honest comparison across drivers requires an in-process backend that does not pretend the MCP boundary exists. *Experimental control*: splitting the matrix along the "MCP versus tools-only" boundary isolates the question of whether the MCP boundary itself contributes to optimization quality. If the same model with the same `SKILL.md` produces materially different results when its real-execution backend changes, the difference is attributable to the backend.

The skill also adds two calibration rules that the MCP skill leaves implicit. `input_slot_count` must be derived from input symbol semantics (`in_<row>_<col>` ⇒ a single slot per symbol), never from a benchmark-name suffix; `vector_width` must be either explicit or inferred from the outer `Vec` and held fixed across all candidate comparisons in a run. Both are encoded in the runner's behaviour and reinforced by integration tests, but stated in `SKILL.md` because the agent must make them visible in its reasoning trace when a non-default value is used.

### 4.3 `fhe-data-layout-optimizer`

The layout-first specialised skill. Its differences are substantive, not cosmetic.

**Reference set.** A *mandatory read order* the agent must follow before producing candidates: `packing_foundations.md` → `data_layout.md` → `slot_assignment.md` → `verification_contracts.md` → `fhe_optimization_principles.md` → `metrics.md` → `veclang_spec.md` → `mcp_workflow.md`. The first four documents are absent from the other two skills and supply the conceptual machinery for layout-aware reasoning: the four layout dimensions (spatial, channel, replication, gap), the slot-validity states (`LIVE`, `ZERO`, `DEAD`, `REPLICATED`), the layout-problem detection checks, and the catalogue of named packing strategies (`L1`, `L2`, ...) each with definition, trigger condition, before-and-after VecLang rewrite, and constraints. The packing-foundations document classifies bottlenecks into six packing regimes — batch-axis SIMD, logical-layout propagation, diagonal and window-multiplexed schemes, bubble-aware post-encryption fusion, tile-tensor and interleaved layouts, and hybrid channel/replication — and instructs the agent to identify which regime applies before proposing rewrites.

**Cost function.** The re-tuned weight table from §2.4.3. The intent is to push the agent toward layout-friendly rewrites that compress scalar work into vector form and minimise long-distance shifts. The cost function is *less accurate* with respect to wall-clock time on a single benchmark, but more *predictive* of layout quality, and the verification pipeline guarantees that no rewrite produced under this cost function is wrong.

**Search regime.** Exhaustive enumeration over candidates rather than beam-style pruning, on the grounds that layout quality is a non-monotone function of the proxy and dominated candidates may still be the winners under real measurement. Final ranking by *measured runtime first*, then noise budget, then proxy.

**Real-execution backend.** The hardened `tools/veclang_execution.py` pipeline (§2.9.3), because layout candidates are slower to evaluate, more likely to spawn long-running compile chains, and more likely to require cooperative cancellation.

**Contract policy.** `verification_contracts.md` makes the contract framework's normative ordering explicit. Strict equivalence is the default; any expansion must be justified in the agent's reasoning trace. Layout-changing rewrites typically require an `input_projection` contract; adapter-aware contracts may be needed when the optimized expression operates on a re-encoded layout. The framework treats this as a first-class part of the search rather than as an external given.

### 4.4 What differs and why, summarised

| Axis                  | `fhe-optimizer`                           | `fhe-optimizer-tools-only`           | `fhe-data-layout-optimizer`           |
| --------------------- | ----------------------------------------- | ------------------------------------ | ------------------------------------- |
| Real-execution backend| CHEHAB MCP server                         | In-process `tools/veclang_runner.py` | Hardened `tools/veclang_execution.py` |
| Cost function         | SEAL-calibrated default                   | SEAL-calibrated default              | Layout-tuned (small shifts cheap)     |
| Reference set         | Principles + metrics + MCP + spec         | Same as `fhe-optimizer` minus MCP    | Adds packing, layout, slot, contracts |
| Search regime         | Bounded multi-candidate                   | Bounded multi-candidate              | Exhaustive over surviving valid set   |
| Verification pipeline | Three-stage, contract-aware, corroborated | Same                                 | Same                                  |

The matrix is meaningful precisely because the last row is invariant. Comparisons across the first four rows are comparisons of optimization quality on a fixed feasibility region, not comparisons of feasibility regions in disguise.

---

## 5. The four driver branches

Each branch is a particular choice of (CLI, model, permission and tool model, skill, and any harness-supplied search structure). The branches are presented in order of increasing distance from the original Anthropic-and-MCP configuration.

### 5.1 *fhe-agentic-claude*

- **Harness.** Anthropic's Claude Code CLI, with permissions configured to allow the local skill's Python tools and (in the real-execution variant) the CHEHAB MCP server. The CLI's hook surface is unused; behaviour is controlled entirely by `SKILL.md` and the references it loads.
- **Model.** A frontier Claude model.
- **Skill.** `fhe-optimizer` (MCP-grounded).
- **Variants.** *real-execution* — agent has access to the MCP execution tools and uses them for top finalists. *without-execution* — agent has no access to MCP execution; reasons from `compute_metrics` and `weighted_proxy_cost` alone. The verification pipeline is unchanged.
- **What this cell measures.** Within a single frontier model and a single harness, how much of optimization quality is attributable to grounded HE measurements versus the symbolic proxy. The cleanest comparison in the matrix because every variable other than the presence of MCP execution is held fixed.

### 5.2 *fhe-agentic-codex*

- **Harness.** OpenAI's Codex CLI.
- **Model.** A frontier OpenAI coding model.
- **Skill.** Either `fhe-optimizer` (when MCP is reachable from inside the sandbox) or `fhe-optimizer-tools-only` (when it is not). The skill choice is part of the variant.
- **Variants.** `codex_fhe_optimizer_raw` *v1, v2, v3* — three iterations with successive revisions to the prompt, the skill documentation, and the calibration notes. The numbered iterations are not experimental noise but a deliberate progression: v1 establishes baseline behaviour, v2 stabilises observed loop pathologies (parse-error loops, schema drift, repeated rejection of contract-disagreeing candidates), v3 pushes for quality once stability is achieved. `codex_fhe_optimizer_beam_raw` — a beam-search-wrapped variant in which the harness, not the model, supplies the search policy. Round, frontier, depth, branch, and signature counters are exposed to the agent as state, and the harness drives the loop.
- **What this cell measures.** How much harness scaffolding is required to make a frontier coding model behave consistently on this task, and where the trade-off lies between explicit harness search and autonomous model search.

### 5.3 *fhe-agentic-haiku*

- **Harness.** The same Claude Code CLI as *fhe-agentic-claude*, configured identically.
- **Model.** Claude Haiku — small, cheap, fast.
- **Skill.** `fhe-optimizer` (MCP-grounded), with per-benchmark MCP tool traces persisted in dedicated trace folders so the agent's tool-call sequence is fully auditable.
- **Variants.** None at the model level; variation is across benchmarks, with the per-benchmark trace as the unit of analysis.
- **What this cell measures.** Whether a small, cheap model can dominate the cost/quality Pareto frontier when the tool contract is rich enough to do the heavy algebraic lifting and when planning effort is amortised across many low-cost tokens. A Haiku-driven loop can issue an order of magnitude more tool calls than a frontier-Claude-driven loop at the same budget; the substrate is designed to absorb that volume cleanly.

### 5.4 *fhe-agentic-opencode*

- **Harness.** The open-source OpenCode CLI, with no MCP server.
- **Model.** Moonshot AI's Kimi-K2-thinking, via OpenRouter.
- **Skill.** `fhe-optimizer-tools-only`, the no-MCP variant.
- **Variants.** *seed_a* and *seed_b* — two independent seeds capturing run-to-run stochasticity. The substrate is deterministic but the model's sampling is not.
- **What this cell measures.** Whether a fully open driver-and-model stack — open CLI, open-weight model accessed through a third-party router — can match closed frontier stacks once the tool contract is narrowed and execution is moved in-process. The matrix's most aggressive comparison.

---

## 6. The cross-cutting analysis framework

The matrix produces a `lite-1.0` JSON artefact, a tool-call trace, and (for every successful equivalence check) a replayable proof artefact for every cell. This section describes the analysis framework: what is measured uniformly, what comparisons are licit, and what threats to validity the design controls for.

### 6.1 What is measured uniformly

Six quantities are recorded on every run by the substrate, independently of the driver and the skill:

- **Multiplicative depth before and after** — from `compute_metrics`.
- **Weighted proxy cost before and after** — from `weighted_proxy_cost`.
- **Total operation count and operation count by operator before and after.**
- **Real execution time before and after**, when the cell uses a real-execution backend. Protocol: one warmup, three measured runs, median reported.
- **Remaining noise budget before and after**, when the cell uses a real-execution backend. Reported as the minimum across reported ciphertexts (conservative).
- **Attempts, elapsed seconds, and number of tool calls** — from the `lite-1.0` JSON's `attempts` and `elapsed_seconds` fields and the line count of the tool-call trace.

The verification verdict for the reported candidate is recorded as a categorical variable (`proved`, `disproved`, `invalid`, `inconclusive`); the contract used (strict / input-projection / adapter-aware) is recorded as a separate categorical variable. A run is *admissible* in the analysis if and only if its reported candidate has verdict `proved` and its noise budget is non-zero.

### 6.2 Axes of comparison

The matrix supports a small number of comparisons that are licit because the variables not involved in the comparison are held fixed by construction.

1. **Solution quality across cells.** Holding the benchmark fixed, compare execution time, multiplicative depth, and weighted proxy cost. Differences are attributable to the (driver × skill) choice.
2. **Feasibility rate across cells.** The fraction of benchmarks for which a cell produces an admissible run. Reported separately from solution quality.
3. **Sample and token efficiency.** Attempts and elapsed seconds per accepted improvement; from the trace, number of tool calls per accepted improvement, fraction of tool-call time spent in HE execution versus parsing/validation/verification, and cost per `proved` verdict.
4. **Harness robustness.** Brittle modes that only appear when a model is integrated into a real CLI: parse-error loops, shell-quoting failures, JSON-schema drift, MCP unavailability, runner-stage failures. Tabulated per cell.
5. **Symbolic-only versus grounded-execution gap.** Observable both *within* `fhe-agentic-claude` (the with- and without-execution variants) and *across* the MCP versus tools-only skill boundary.
6. **Layout-aware versus algebraic-only gap.** `fhe-data-layout-optimizer` against the other two skills, on benchmarks where layout reorganisation is plausibly useful (matrix multiplications, image kernels, polynomial trees). Interacts with the contract framework, since layout rewrites are the ones that demand non-strict contracts.
7. **Open versus closed stack.** `fhe-agentic-opencode` against the closed-stack cells, on the subset of benchmarks for which both produce admissible runs.

### 6.3 Threats to validity

Three classes of threat are pre-empted by the design and one is acknowledged as residual.

**Definition-of-correct drift** is the most dangerous threat in a multi-driver, multi-skill comparison. The shared substrate eliminates it: the verification pipeline, the contract framework, and the proof-artefact format are byte-identical across cells. A `proved` verdict in one cell is the same proof as a `proved` verdict in any other cell; the offline replay tool can confirm any individual proof in either direction.

**Solver bugs.** A single SMT solver can produce wrong answers on non-linear integer arithmetic. The corroboration policy in `tools/smt.py` runs `cvc5` (and optionally a second `z3`) on every proof and downgrades disagreements to `inconclusive`. A rewrite that survives corroboration is supported by two independent solvers.

**Cost-function gaming.** A model that learns to game the symbolic proxy can produce candidates that look excellent on `weighted_proxy_cost` and execute slowly on the HE backend. The grounded-execution variants of the matrix detect this directly by reporting both proxy cost and real execution time on every admissible run; cells in which the proxy and execution numbers disagree systematically are flagged.

**Backend variability** is the residual threat: real execution times depend on the host machine and on backend version. Execution numbers are reported as ratios against the baseline measured on the same host with the same backend version, not as absolute milliseconds; absolute numbers appear only as supporting context.

---

## 7. Summary

*fhe-agentic* is a method in which a frontier large language model optimizes VecLang expressions on top of a passive verification-and-measurement substrate. The substrate — parser, type system, cost function, contract framework, three-stage verifier with SMT corroboration, proof artefacts, replay tool, tracing, three real-execution backends — never proposes, prunes, or decides; it parses, costs, runs, and certifies. The agent — whichever model, in whichever CLI, with whichever skill — proposes candidates, plans the search, commits real measurements, adjudicates, and reports. The clean separation between the two is what makes the (driver × skill) matrix interpretable: differences observed across cells are differences in optimization quality, not differences in what counts as a valid optimization.

Three skills (`fhe-optimizer`, `fhe-optimizer-tools-only`, `fhe-data-layout-optimizer`) and four driver branches (`fhe-agentic-claude`, `fhe-agentic-codex`, `fhe-agentic-haiku`, `fhe-agentic-opencode`), together with their within-branch variants, span the relevant axes of variation. The shared agent loop — five steps, bounded multi-candidate search, fixed decision priority, strict `lite-1.0` output schema — makes the cells comparable. The shared verification pipeline — random differential testing, polynomial normalisation, SMT with corroboration — makes the comparison meaningful. The proof-artefact and tracing layers make the entire matrix replayable offline. The next chapters apply the analysis framework of §6 to the artefacts the matrix has produced.
