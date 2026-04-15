# Chehab Optimization Agent — Design & Implementation

> Companion reference for `chehab-llm/agent/`. Explains every module, every
> workflow, every design decision, every known limit. Read top-to-bottom
> when onboarding; jump to the Loop sections when debugging.

---

## 1. Context and goals

[Chehab](../../README.md) is an FHE compiler that lowers a C++ DSL (on top of
the `fheco` library) into SEAL-compatible HE code. It already ships:

- A **JSON-RPC MCP server** ([mcp/](../../mcp/)) with 21 tools covering the
  full compile / vectorize / HE-execute pipeline.
- A **VecLang** S-expression IR (definition in [egraphs/src/veclang.rs](../../egraphs/src/veclang.rs)).
- An **egraph optimizer** (Rust, rule-based) and an **RL optimizer** (Python).
- Seven compiler flags surfaced per the project [README](../../README_updated.md):
  `vectorize_code`, `slot_count`, `optimization_method`, `window`,
  `call_quantifier`, `cse`, `const_folding`.
- A `benchmarks/` tree with named FHE kernels (e.g. `box_blur`, `roberts_cross`,
  `matrix_mul`).

What it did **not** have before this work: a single, Python-callable agent
that (a) sweeps those compiler flags for a benchmark, (b) drives an LLM to
propose VecLang rewrites, (c) verifies each rewrite for semantic equivalence,
(d) measures them end-to-end, and (e) makes an agentic final pick. This
package fills that gap.

### Non-negotiables (from user direction)

1. **Provider-agnostic LLM.** Anthropic default; OpenAI + Gemini must be
   drop-in. No code changes to swap providers.
2. **MCP is the single shared surface.** No imports from `fhe-evolve`,
   `agentic-approach`, or `sft-grpo`. If something is missing from MCP, we
   extend MCP rather than reimplementing it in the agent.
3. **Two separate loops, implemented completely.**
   - Loop 1: compiler-parameter optimization (deterministic, metrics-driven).
   - Loop 2: LLM-driven expression optimization with verification (random +
     SMT) and **agentic** final-candidate selection (no Pareto, no fixed
     scalarization).

### Success bar

Both loops run end-to-end through MCP, return typed results, and have unit
+ integration test coverage. On failure, they degrade gracefully (return the
baseline) rather than raising.

---

## 2. Repository layout

```
chehab-llm/agent/
├── pyproject.toml                      # pydantic-ai-slim[mcp,anthropic,openai,google], z3-solver (optional)
├── DESIGN.md                           # this file
├── chehab_agent/
│   ├── __init__.py
│   ├── _version.py
│   ├── settings.py                     # env-driven config: workspace root, model, budgets
│   ├── providers.py                    # model-string resolver ("anthropic:…", "openai:…", "gemini:…")
│   ├── mcp_client.py                   # builds PydanticAI MCPServerStdio for chehab-mcp-server
│   ├── agent.py                        # top-level freeform agent (tool-use via MCP)
│   ├── cli.py                          # three subcommands: optimize / optimize-config / optimize-llm
│   ├── models.py                       # all typed Pydantic domain models
│   │
│   ├── veclang/                        # VecLang semantics — local, dependency-free
│   │   ├── grammar.py                  # allowed heads + arity table (mirrors Rust veclang.rs)
│   │   ├── parser.py                   # S-expression parser + AST + symbol collector
│   │   ├── evaluator.py                # pure-Python evaluator over int vectors
│   │   ├── random_testing.py           # randomized equivalence checker
│   │   ├── smt.py                      # Z3-based equivalence checker (soft dep)
│   │   └── objective.py                # static metrics: mul_depth, op counts
│   │
│   ├── dsl/                            # C++/fheco DSL sanity check (structural)
│   │   └── parser.py                   # balanced brackets / required token check
│   │
│   ├── tools/                          # MCP-backed tools + pure helpers
│   │   ├── veclang_tools.py            # verify_veclang (local → parse_check → optional egraph)
│   │   ├── dsl_tools.py                # verify_dsl_source, verify_benchmark_builds
│   │   ├── config_tools.py             # ConfigSpec grid (Loop 2 expression-level)
│   │   ├── compiler_config_tools.py    # CompilerConfig grid (Loop 1 benchmark-level)
│   │   ├── benchmark_tools.py          # run_benchmark_under_config (Loop 1 pipeline driver)
│   │   ├── optimize_tools.py           # evaluate_candidate (expression-level runner)
│   │   ├── verify_tools.py             # verify_candidate (parse → random → SMT → metrics)
│   │   └── analyze_tools.py            # pareto_filter, pick_best (used by `optimize` only)
│   │
│   ├── llm/                            # LLM agents (PydanticAI)
│   │   ├── proposer.py                 # VecLang rewriter agent
│   │   └── selector.py                 # agentic final-candidate selector
│   │
│   └── workflows/
│       ├── optimize_expression.py      # original Pareto workflow (kept for compat)
│       ├── optimize_config.py          # Loop 1: compiler-param sweep
│       └── optimize_llm.py             # Loop 2: LLM propose → verify → evaluate → agentic select
│
└── tests/                              # 128 tests; 116 fast + 12 live-MCP
    ├── test_providers.py
    ├── test_settings.py
    ├── test_mcp_client_smoke.py        # live MCP stdio handshake
    ├── test_veclang_parser.py
    ├── test_dsl_parser.py
    ├── test_evaluator.py
    ├── test_random_testing.py
    ├── test_smt.py
    ├── test_objective.py
    ├── test_veclang_verify.py          # live MCP verify_veclang
    ├── test_config_grid.py             # expression-level ConfigSpec
    ├── test_compiler_config_grid.py    # benchmark-level CompilerConfig
    ├── test_pareto.py
    ├── test_verify_pipeline.py         # parse → random → SMT, mocked MCP
    ├── test_llm_proposer.py            # PydanticAI TestModel
    ├── test_llm_selector.py            # PydanticAI TestModel
    ├── test_proposer_strip.py          # markdown / backtick stripping
    ├── test_selection_coercion.py      # bounds-check selector output
    ├── test_optimize_llm_workflow.py   # Loop 2 end-to-end, mocked LLMs
    ├── test_optimize_config_workflow.py# Loop 1 end-to-end, mocked MCP
    ├── test_grammar_drift.py           # local parser ≡ MCP parse_check
    └── test_optimize_e2e.py            # real 10-min run — opt-in only
```

On the MCP side we added:

- [mcp/src/server_impl/stdio.py](../../mcp/src/server_impl/stdio.py) — dual
  NDJSON / Content-Length framing, auto-detected. NDJSON is the MCP 2024-11-05
  stdio spec; before this change the server was incompatible with PydanticAI,
  Claude Code, and every other spec-compliant MCP client.
- Three new tools (the "MCP gap list" closed):
  - `chehab.veclang_parse_check` — parse-only syntax lint (~1 ms vs ~9 s).
  - `chehab.list_optimization_options` — canonical config-space enumeration.
  - `chehab.get_benchmark_source` — raw `.cpp` / `.hpp` / `.py` reads.

---

## 3. Library choice: why PydanticAI

Full comparison is in [the plan](../../.claude/plans/tranquil-tickling-naur.md).
Short version:

- MCP's argument/output schemas are already Pydantic 2 models
  ([mcp/src/schema_models/](../../mcp/src/schema_models/)). PydanticAI
  consumes them with **zero schema duplication**.
- `MCPServerStdio` + `MCPServerStreamableHTTP` are first-class toolset types.
- `Agent(model="anthropic:claude-opus-4-6", output_type=list[str])` gives
  provider-agnostic, **typed** output in one line.
- `TestModel` lets us mock agents in unit tests without hitting a real API.
- Minimal dependency footprint vs LangGraph / LlamaIndex.

LangGraph remains a viable escape hatch if we ever need explicit state-machine
checkpointing (multi-day sweeps, human-in-the-loop interrupts). PydanticAI does
not lock us out.

---

## 4. Configuration and model routing

### `settings.py`

A frozen `dataclass` read once at construction. All fields are env-overridable:

| Field | Env var | Default |
|---|---|---|
| `workspace_root` | `CHEHAB_WORKSPACE_ROOT` | auto-discovered (walks up until it sees `mcp/` + `benchmarks/`) |
| `build_dir` | `CHEHAB_BUILD_DIR` | `build` |
| `egraphs_dir` | `CHEHAB_EGRAPHS_DIR` | `egraphs` |
| `model` | `CHEHAB_AGENT_MODEL` | `anthropic:claude-opus-4-6` |
| `mcp_server_cmd` | `CHEHAB_MCP_SERVER_CMD` | `chehab-mcp-server` |
| `default_timeout_seconds` | `CHEHAB_AGENT_TIMEOUT` | 600 |
| `max_iterations` | `CHEHAB_AGENT_MAX_ITERATIONS` | 4 |
| `execution_runs` | `CHEHAB_AGENT_EXECUTION_RUNS` | 5 |

### `providers.py`

`resolve_model(s)` normalizes a provider-prefixed model string. Accepted forms:

- `anthropic:<model-id>` — default provider.
- `openai:<model-id>`.
- `gemini:<model-id>` / `google:<model-id>` — aliased to `google-gla:<model-id>`.

Bad input (missing colon, empty model id, unknown provider) raises
`UnsupportedProviderError`. The resolved string is passed directly to
`pydantic_ai.Agent(model=...)` — PydanticAI handles provider bootstrapping.

### `mcp_client.py`

`build_chehab_mcp_server(settings)` returns a (not-yet-started) PydanticAI
`MCPServerStdio` wired to `chehab-mcp-server` with the right
`--workspace-root`, `--build-dir`, `--egraphs-dir`, and `--default-timeout`.
The caller is responsible for entering the `async with server:` context.

---

## 5. Domain models (`models.py`)

All user-facing types are Pydantic models with `extra="forbid"`. The
`_Frozen` base adds `frozen=True` so accidental mutation is caught.

| Model | Used by | Purpose |
|---|---|---|
| `ConfigSpec` | Loop 2 | Expression-level knobs `run_veclang_expression_repeated` accepts: `vector_width`, `initial_ruleset`. Other fields are informational (they don't reach the MCP call because the veclang runtime pipeline hardcodes them). |
| `CompilerConfig` | Loop 1 | Full benchmark-level 7-flag set matching the README CLI; has `as_compile_args()` that produces the exact `chehab.compile_benchmark` payload. |
| `EvalMetrics` | both | `execution_time_ms`, `remaining_noise_budget`, `multiplicative_depth` — all optional because any MCP call can fail. |
| `ObjectiveMetrics` | Loop 2 | Static analysis: `multiplicative_depth`, `total_ops`, `num_muls/adds/rotates`, `tree_depth`, `num_symbols`. |
| `Candidate` | `optimize` (original) | `(expression, config, source, metrics, error)`. |
| `BenchmarkCandidate` | Loop 1 | `(benchmark, config, source, metrics, compile_time_ms, error)`. |
| `VerifiedCandidate` | Loop 2 | Everything the selector needs: parse/random/smt flags, objective, execution, notes. |
| `LLMSelection` | Loop 2 | `(choice_index, chosen_expression, rationale)` — selector's typed output. |
| `CompilerSweepResult` | Loop 1 | `(benchmark, baseline, best, evaluated)`. |
| `LLMOptimizationResult` | Loop 2 | `(baseline_expression, baseline_{objective,execution}, verified_candidates, rejected_candidates, selection, chosen_expression, iterations)`. |
| `OptimizationResult`, `ParetoFront` | `optimize` (original) | Unchanged from prior work. |

### Semantics for missing metrics

`EvalMetrics` fields are `float | None` / `int | None`. A failed HE build
sets both to `None`; the selector sees this explicitly in the prompt and can
exclude such candidates. The Loop 1 `_pick_best_benchmark` helper already
filters out candidates with `execution_time_ms is None`.

---

## 6. VecLang subsystem

### `grammar.py`

Mirror of [egraphs/src/veclang.rs](../../egraphs/src/veclang.rs). The head
table and arities:

| Head | Arity | Rust variant |
|---|---|---|
| `+` | 2 | `Add` |
| `*` | 2 | `Mul` |
| `-` | 1 or 2 | `Neg` (unary) / `Minus` (binary) |
| `<<` | 2 | `Rot` — second arg **must** be an integer literal (shift amount) |
| `Vec` | ≥ 1 | `Vec` — packs scalars into one ciphertext |
| `VecAdd`, `VecMinus`, `VecMul` | 2 | element-wise |
| `VecNeg` | 1 | element-wise |
| `VecAddRot`, `VecMinusRot`, `VecMulRot` | 2 | **fused** with a rotation by 1 on the right operand |

### `parser.py`

Dependency-free S-expression tokenizer + recursive descent. Returns a
`VecLangNode(head, value, children)` (literals have `head=None`). Enforces:
balanced parens, known head, arity bounds, `<<` second arg is an integer
literal.

`collect_symbols(node)` returns the set of non-integer identifiers — used by
random testing to know what to sample.

The **grammar drift test** ([tests/test_grammar_drift.py](tests/test_grammar_drift.py))
runs 5 known-good + 5 known-bad expressions through both this parser and
`chehab.veclang_parse_check`. If the two disagree, one of them has drifted
and CI catches it.

### `evaluator.py`

Pure-Python interpreter over `tuple[int, ...]` (length = `slot_count`).
Scalars are broadcast to length-N. Design decisions:

- **Arithmetic is unbounded `int`**, not modular. For *equivalence* testing
  this is strictly stronger: if two expressions agree on ℤ they agree on any
  field quotient of ℤ.
- **`Vec(a, b, ...)` packs into one ciphertext** — we evaluate each child as
  a length-N vector but take `v[0]` (which is what the Rust semantics do when
  a scalar is lifted into a Vec slot). Padding with 0 if fewer children than
  `slot_count`; truncation if more.
- **`<<` is cyclic**, matching SEAL rotation semantics on a single batched
  slot vector. Shift amount is `% slot_count` so negative and out-of-range
  shifts behave.
- **`VecAddRot`, `VecMulRot`, `VecMinusRot`** are defined as
  `op(a, rotate(b, 1))`. This matches the Rust comment "fused with a
  rotation by 1 on the right operand".

### `random_testing.py`

`random_equivalence(a, b, num_trials, slot_count, value_range, seed)` samples
random input dictionaries and evaluates both expressions. Any disagreement
is a proof of non-equivalence (returns `equivalent=False` with the
`first_disagreement` payload so the LLM can self-repair). Determinism: same
inputs in → same output out, because the `random.Random(seed)` is local.

Cost: O(num_trials × |AST|). Default `num_trials=32` is fast — typically
<10ms even for large expressions.

### `smt.py`

Z3-backed equivalence. Each symbol becomes a fresh `IntVector` of length
`slot_count`; we encode both expressions as Z3 Int expressions per slot,
then ask Z3 to find a slot where they differ. `unsat` ⇒ **proved**
equivalent. `sat` ⇒ counterexample returned in the result.

`z3-solver` is a soft dependency: if the import fails, `smt_equivalence`
returns `SMTResult(status="unavailable", ...)` and the verify pipeline
tolerates it (records `smt_ok=None`, notes "z3 unavailable").

Timeout default 5s. For the expressions Loop 2 typically sees (depth-3–4
trees over 2–8 symbols), Z3 returns in well under 100 ms.

### `objective.py`

Pure-AST metrics computed in one pass:

- `multiplicative_depth`: longest root-to-leaf path counting only multiplicative ops (`*`, `VecMul`, `VecMulRot`).
- `total_ops`: every head except `Vec` and literals counts as one op.
- `num_muls`, `num_adds`, `num_rotates`: category counts. Fused-rotation heads
  (`VecAddRot`, `VecMulRot`, `VecMinusRot`) contribute **one** rotate each in
  addition to their add/mul contribution.
- `tree_depth`: raw AST height.
- `num_symbols`: distinct identifiers.

These feed the LLM selector prompt so it has static cost information for
candidates whose execution metrics are missing (compile-failed, OOM, etc.).

---

## 7. MCP-backed tools

### `tools/veclang_tools.py`

`verify_veclang(mcp, expression, *, skip_local_check=False, deep_check=False)`:

1. **Local pre-check** (fast fail): `parse_veclang(expression)`.
2. **MCP authoritative check**: `chehab.veclang_parse_check`.
3. **Deep check** (opt-in, slow): `chehab.egraph_optimize` with
   `vector_width=1, initial_ruleset=0` — catches issues the parser does not
   (e.g. rule-system-level complaints). Off by default.

Also exposes `verify_veclang_with_retry(mcp, expression, repair=…, max_attempts=3)`
so the LLM can self-repair rejected candidates.

### `tools/dsl_tools.py`

`verify_dsl_source(source)` — local balanced-brackets + required-token check
over a C++/fheco source snippet.
`verify_benchmark_builds(mcp, benchmark, …)` — authoritative: runs
`chehab.compile_benchmark` with light flags; exit 0 ⇒ source compiles.

### `tools/verify_tools.py`

The Loop 2 **verification stack**. `verify_candidate(mcp, baseline, candidate, …)`:

1. `chehab.veclang_parse_check` (local + MCP) — if either rejects, return
   early with `parse_ok=False`.
2. `compute_objective_metrics(candidate)` — always computed after parse passes.
3. `random_equivalence(baseline, candidate, num_trials=32, …)` — if disagreement, return.
4. `smt_equivalence(baseline, candidate, timeout_ms=5000)` — optional, attempted
   only when random testing passes. Counterexample ⇒ rejected even though
   random testing was clean (SMT catches corner cases like `a*a vs (a+b)*(a-b)`).

Returns a `VerifiedCandidate` with **every stage's result** recorded so the
selector can see verification depth when it picks.

### `tools/config_tools.py`

`propose_stage_a()` and `propose_stage_b(seed)` for the **expression-level**
`ConfigSpec` grid. Used by the legacy `optimize_expression` workflow and by
Loop 2 indirectly (`run_veclang_expression_repeated` only accepts a subset
of these knobs).

### `tools/compiler_config_tools.py`

The full **benchmark-level** `CompilerConfig` grid proposers:

- `propose_stage_a_compiler(slot_count)` — coarse `optimization_method × vectorize_code`.
- `propose_stage_b_compiler(seed, windows=…)` — toggle `cse / const_folding / call_quantifier` across windows.
- `propose_ofat(baseline)` — one-factor-at-a-time.
- `propose_full_grid(slot_count, windows)` — Cartesian.

Dispatcher: `propose_configs_for(strategy=..., slot_count=..., ...)`.

### `tools/benchmark_tools.py`

`run_benchmark_under_config(mcp, benchmark, config)` is the Loop 1 pipeline
driver:

1. `chehab.generate_io` (optional, on by default) — regenerates inputs for the
   new `slot_count`.
2. `chehab.compile_benchmark` with all 7 flags.
3. `chehab.build_he`.
4. `chehab.run_he`.

Any step's non-zero exit short-circuits and the `BenchmarkCandidate.error`
carries the failure reason (truncated stderr).

### `tools/optimize_tools.py`

`evaluate_candidate(mcp, expression, config, …)` wraps
`chehab.run_veclang_expression_repeated` for Loop 2 baseline / candidate
execution. Extracts `he_metrics_mean` → `EvalMetrics`.

### `tools/analyze_tools.py`

`pareto_filter`, `rank_by_time`, `pick_best` — used by the legacy
`optimize_expression` workflow. **Loop 2 does not use these** per user
direction (final pick is agentic).

---

## 8. LLM components

### `llm/proposer.py`

A PydanticAI `Agent` with:

- `output_type=list[str]` — the SDK validates the LLM's output against this.
- **Grammar-first system prompt**: the full head/arity table from
  `VECLANG_HEADS` is inlined, so the LLM can't emit unknown operators with
  plausible deniability.
- **Three worked examples** inside the system prompt: additive identity,
  distributivity, and rotation fusion. Plus explicit non-examples
  (wrong arity, not equivalent).
- **`defer_model_check=True`** so `Agent` construction does not try to connect
  to the provider until `.run()` is called. This is what makes `TestModel`
  overrides work in unit tests without an API key.
- `propose_candidates(baseline, objective, execution, notes, agent)` returns
  `list[str]`. Output strings are defensively stripped of markdown fences by
  `_strip_wrappers` (model prompt says no fences, but frontier models
  occasionally emit them anyway).

Also exposes `build_llm_proposer_callable(settings, model=...)` which adapts
the proposer to the `LLMProposer = Callable[[str, Candidate], Awaitable[list[str]]]`
signature used by the legacy `optimize_expression` workflow.

### `llm/selector.py`

A PydanticAI `Agent` with `output_type=LLMSelection`. System prompt encodes
the **hard constraints** the user specified:

- Prefer non-regressing `remaining_noise_budget`.
- A 30% execution-time win is the threshold for accepting a budget regression.
- Output format: `LLMSelection(choice_index, chosen_expression, rationale)`.
- `choice_index=0` means "return the baseline".

`render_selection_prompt(baseline, candidates, extra_notes)` formats the full
candidate list with per-candidate objective + execution metrics so the LLM
has every data point.

`select_candidate(...)` runs the agent and validates the output is an
`LLMSelection` (Pydantic enforces it).

---

## 9. Loop 1 — Compiler-parameter optimization

**File**: [workflows/optimize_config.py](chehab_agent/workflows/optimize_config.py)
**API**: `async optimize_compiler_config(mcp, benchmark, params, baseline_config)`
**Returns**: `CompilerSweepResult(benchmark, baseline, best, evaluated)`

### Step-by-step

```
baseline = run(benchmark, baseline_config)

if strategy == "ofat" or "full":
    for cfg in propose_configs_for(strategy, slot_count, …):
        if cfg == baseline_config: continue
        evaluated.append(run(benchmark, cfg))
    return (baseline, pick_best(evaluated), evaluated)

# default: staged
for cfg in propose_stage_a_compiler(slot_count):
    if cfg == baseline_config: continue
    evaluated.append(run(benchmark, cfg, source="stage_a"))
stage_a_best = pick_best(evaluated)

if params.do_stage_b and stage_a_best is usable:
    for cfg in propose_stage_b_compiler(stage_a_best.config, windows):
        if cfg already evaluated: continue
        evaluated.append(run(benchmark, cfg, source="stage_b"))

best = pick_best(evaluated)
return (baseline, best, evaluated)
```

### `_pick_best_benchmark`

Lexicographic: minimize `execution_time_ms` among configs whose
`remaining_noise_budget >= baseline`. Fall back to minimum time across the
full usable set if nothing preserves budget. Fall back to baseline if nothing
is usable.

### Strategies

| Strategy | Configs evaluated | When to use |
|---|---|---|
| `stage_a` (default) + do_stage_b | 4 + up to 12 ≈ 16 total | Balanced exploration, 1st pick |
| `stage_a` only | 4 | Quick sanity pass |
| `ofat` | ~8 | Faster than staged; misses interactions |
| `full` | up to 64 | Reserved for small benchmarks or final sweeps |

### Reliability properties

- **Deterministic**: no randomness. Rerunning with the same inputs gives
  the same best config up to HE-execution noise.
- **Partial-failure tolerant**: any single config that fails to compile or
  run is recorded with an `error` field and skipped; the sweep continues.
- **No LLM**: selection is purely data-driven. This is deliberate — compiler
  flags have well-understood effects and an LLM would just add cost + noise.

### CLI

```bash
chehab-agent optimize-config \
  --benchmark box_blur \
  --slot-count 4 \
  --strategy stage_a \
  --out /tmp/sweep.json
```

---

## 10. Loop 2 — LLM-driven expression optimization

**File**: [workflows/optimize_llm.py](chehab_agent/workflows/optimize_llm.py)
**API**: `async optimize_expression_llm(mcp, expression, *, params, proposer_agent, selector_agent, settings, model)`
**Returns**: `LLMOptimizationResult(baseline_expression, baseline_objective, baseline_execution, verified_candidates, rejected_candidates, selection, chosen_expression, iterations)`

### Step-by-step

```
baseline_objective  = compute_objective_metrics(expression)
baseline_execution  = measure via chehab.run_veclang_expression_repeated
baseline_verified   = wrap baseline as a VerifiedCandidate (smt_ok=True trivially)

for iteration in 0..max_iterations:
    raw = proposer.run(expression,
                       objective=baseline_objective,
                       execution=baseline_execution,
                       notes=iteration_notes(prior_verified))     # LLM

    for candidate in raw[:max_candidates_per_iteration]:
        verified = verify_candidate(mcp, expression, candidate)   # parse + random + SMT
        if not (parse & random & smt != False):
            rejected.append(verified); continue
        if params.measure_execution:
            verified.execution = chehab.run_veclang_expression_repeated(candidate)
        verified_candidates.append(verified)

# Agentic selection
if verified_candidates:
    selection = selector.run(baseline_verified, verified_candidates)
    chosen = _coerce_to_known_expression(selection, baseline, verified)   # bounds-check

else:
    chosen = baseline

return LLMOptimizationResult(...)
```

### Verification is layered for a reason

| Stage | Catches | Cost | Can be proved equivalent? |
|---|---|---|---|
| Local parse | arity / unknown head | µs | N/A |
| `chehab.veclang_parse_check` | drift from Rust grammar | ~1 ms | N/A |
| Random testing | coarse inequivalence | <10 ms | disproof only |
| SMT (Z3) | subtle inequivalence / proof | ~100 ms | **proof** of equivalence |

Layering lets us **fail fast** on obviously wrong rewrites (ms latency) while
still providing **mathematical certainty** on the ones that pass.

### Agentic selection

Per user direction, the final pick is the LLM's call, not Pareto. Why:

- The trade-off between `execution_time_ms` and `remaining_noise_budget`
  depends on downstream constraints (chained computations, target slot
  count, security margin) that the agent cannot see.
- A fixed scoring function can never encode "accept a budget regression **if
  and only if** the time win is big enough to justify the downstream cost."
  The selector's system prompt does encode this exact rule.
- Rationale is returned alongside the index, so the choice is auditable.

**Bounds-checking** (`_coerce_selection_to_known_expression`): the selector is
an LLM, so we validate its output. If `choice_index` is out of range OR
`chosen_expression` doesn't match any verified candidate, we fall back to
the baseline and log a warning. The returned `chosen_expression` is
**guaranteed** to be one we evaluated or the baseline — no hallucinations.

### Multi-iteration feedback

On iteration 1+, `_build_iteration_notes` summarizes the last 5 verified
candidates (truncated to 120 chars each) into the proposer prompt along with
their objective metrics. This nudges the LLM to propose
**structurally different** rewrites rather than minor variants of what it
already tried.

### Reliability properties

- **Graceful degradation at every stage**:
  - Proposer crash → break out of the iteration loop with whatever's been
    verified so far.
  - Selector crash → return baseline.
  - MCP tool failure on a candidate → record `execution_error` and let the
    selector see it.
- **Empty proposer output → stop early**: we never invent candidates.
- **Never returns an unverified expression**: even selector coercion enforces
  this.

### CLI

```bash
export ANTHROPIC_API_KEY=...
chehab-agent optimize-llm \
  --expression-file path/to/baseline.vec \
  --model anthropic:claude-opus-4-6 \
  --slot-count 4 \
  --random-trials 32 \
  --execution-runs 3 \
  --max-iterations 2 \
  --max-candidates 5 \
  --out /tmp/llm.json
```

`--no-smt` skips the Z3 stage; `--no-execution` skips
`run_veclang_expression_repeated` (useful when MCP-side HE build is broken).

---

## 11. MCP server extensions

All three are registered as `read_only=True, destructive=False, open_world=False`.

### `chehab.veclang_parse_check`

- **Module**: [mcp/src/adapter/chehab_runner_impl/veclang_parser.py](../../mcp/src/adapter/chehab_runner_impl/veclang_parser.py)
- **Args**: `expression: str`.
- **Output**: `{ok: bool, error: str | None, head: str | None, top_arity: int | None}`.
- **Impl**: pure-Python S-expression parser mirroring the agent's. Grammar
  drift is caught by [tests/test_grammar_drift.py](tests/test_grammar_drift.py).
- **Latency**: ~1 ms vs ~9 s for `chehab.egraph_optimize`. The agent's
  `verify_veclang` path used to cost 36 s for 4 tests; now 3.26 s.

### `chehab.list_optimization_options`

- **Args**: none.
- **Output**: `{optimization_methods, rulesets, vector_widths, windows, slot_counts, toggle_flags, rl_tokenizers}`.
- **Drift guard**: [mcp/tests/test_mcp_gap_tools.py:test_options_matches_schema_bounds](../../mcp/tests/test_mcp_gap_tools.py)
  reads `ge/le/default` metadata from the Pydantic schemas and asserts the
  tool's response matches. Schema change ⇒ test fails ⇒ developer updates
  the constant (or the schema).

### `chehab.get_benchmark_source`

- **Args**: `{benchmark: str, include_generator: bool=True}`.
- **Output**: `{benchmark, source_root, files: list[{relative_path, content, size_bytes}]}`.
- **Security**: reuses `validate_benchmark_name` (regex `[A-Za-z0-9_]+`), so
  path traversal is rejected. 512 KB per-file cap. Unknown benchmark ⇒
  `ValidationError`.

### Transport fix — NDJSON framing

Before this change, the stdio server used LSP-style `Content-Length` framing,
which is **not** what the MCP stdio spec (2024-11-05) mandates. Every
spec-compliant client (PydanticAI, Claude Code, Cursor) uses newline-delimited
JSON.

The fix in [mcp/src/server_impl/stdio.py](../../mcp/src/server_impl/stdio.py):

- `read_jsonrpc_message_auto(stream)` peeks at the first line: if it starts
  with `C` and contains `:`, it's a header → Content-Length path. Otherwise
  NDJSON.
- Responses echo the framing the client used (sticky per connection).
- A custom `FramedReadError` carries the observed framing so that even parse
  errors reply in the correct framing.
- New tests exercise both framings + the mid-message transition.

The Content-Length path is **kept** to avoid breaking any tooling that still
speaks the old framing.

---

## 12. Provider-agnostic model story

Three ways to tell the agent which model to use (in precedence order):

1. `--model anthropic:claude-opus-4-6` on the CLI.
2. `CHEHAB_AGENT_MODEL` env var.
3. `Settings(model=...)` constructor.
4. Fall back to `anthropic:claude-opus-4-6`.

Provider support via PydanticAI extras: `pydantic-ai-slim[mcp,anthropic,openai,google]`
in [pyproject.toml](pyproject.toml). Adding e.g. Groq is one line in the
`_SUPPORTED_PREFIXES` set + `pip install pydantic-ai-slim[groq]`.

All LLM agents use `defer_model_check=True` — **construction never touches
the provider**. This matters for two things:

- Unit tests can `agent.override(model=TestModel(...))` without API keys.
- CLI `--help` works without any provider configured.

---

## 13. Testing strategy

### Hierarchy

| Tier | Runtime | Gating |
|---|---|---|
| Unit — pure-Python | milliseconds | always run |
| Unit — PydanticAI `TestModel` | milliseconds | always run |
| Integration — live MCP stdio | 1–5 s per test | `chehab-mcp-server` on PATH (auto-skip otherwise) |
| E2E — real HE execution | ~10 min+ | explicit opt-in (`test_optimize_e2e.py` runs on demand) |

### Fast-suite coverage summary (128 tests)

| Area | Tests | File |
|---|---|---|
| Providers / settings | 9 | `test_providers.py`, `test_settings.py` |
| VecLang parser | 20 | `test_veclang_parser.py` |
| VecLang evaluator | 15 | `test_evaluator.py` |
| Random testing | 9 | `test_random_testing.py` |
| SMT (Z3) | 8 | `test_smt.py` |
| Objective metrics | 7 | `test_objective.py` |
| DSL parser | 10 | `test_dsl_parser.py` |
| Config grids (both) | 15 | `test_config_grid.py`, `test_compiler_config_grid.py` |
| Pareto / pick_best | 5 | `test_pareto.py` |
| Verify pipeline (mock) | 5 | `test_verify_pipeline.py` |
| LLM proposer / selector (TestModel) | 6 | `test_llm_proposer.py`, `test_llm_selector.py`, `test_proposer_strip.py` |
| Selector coercion | 5 | `test_selection_coercion.py` |
| Loop 1 workflow (mock MCP) | 3 | `test_optimize_config_workflow.py` |
| Loop 2 workflow (mock MCP + TestModel) | 2 | `test_optimize_llm_workflow.py` |
| MCP stdio smoke (live) | 1 | `test_mcp_client_smoke.py` |
| Verify_veclang (live MCP) | 4 | `test_veclang_verify.py` |
| Grammar drift (live MCP) | 2 | `test_grammar_drift.py` |

Plus **53 tests** on the MCP side (schema roundtrip, stdio framing, runner
impl, process spawning, HTTP transport, gap-tool coverage, and the
drift-catch test on `list_optimization_options`).

### Property-style guarantees asserted in tests

- **Evaluator**: `(+ x 0) ≡ x`, `(* x 1) ≡ x`, rotation is cyclic, broadcast
  obeys slot_count.
- **Random testing**: catches sign-flip and multiply-vs-add inequivalence.
- **SMT**: proves commutativity, distributivity, add-zero identity,
  mul-one identity, rotate-by-N on length-N is identity. Returns
  counterexamples on inequivalent pairs.
- **Objective metrics**: distributivity (factored form) has fewer muls than
  expanded; nested mul bumps depth; fused-rot heads count both an op and a rotate.
- **Config grids**: stage A has exactly 4 Loop-1 configs (2 method × 2 vectorize);
  stage B has 16 configs for a standard seed; full grid has 64 at 2 windows.
- **Selector coercion**: index-0 → baseline; out-of-range + unknown expression
  → baseline with warning; whitespace-tolerant matching.
- **Proposer stripping**: plain pass-through; backticks and code-fences
  stripped.
- **Loop 1 workflow**: picks the fastest config that preserves budget;
  runs stage B after stage A; falls back to baseline when all sweeps error.
- **Loop 2 workflow**: verified equivalents survive + get measured;
  inequivalent candidates go to `rejected`; empty-survivors ⇒ selector not
  invoked, baseline returned.
- **Grammar drift**: five good + five bad expressions agree between the
  agent's local parser and the MCP server.

---

## 14. CLI reference

```
chehab-agent <command> [flags]

optimize            Legacy expression-level Pareto + egraph + RL workflow
  --expression STR          (one of)
  --expression-file PATH    (one of)
  --vector-width INT        default 4
  --initial-ruleset INT     default 2
  --input-slot-count INT    default 1
  --default-input-value INT default 1
  --execution-runs INT      default 5
  --workspace-root PATH     override auto-discovery
  --out PATH                write JSON instead of stdout

optimize-config     Loop 1: compiler-parameter sweep on a named benchmark
  --benchmark NAME          required
  --slot-count INT          default 4
  --strategy {stage_a, stage_b, ofat, full}   default stage_a
  --no-stage-b              skip Stage B after Stage A
  --workspace-root PATH
  --out PATH

optimize-llm        Loop 2: LLM propose → verify → evaluate → agentic pick
  --expression / --expression-file          required (one of)
  --model STR              e.g. anthropic:claude-opus-4-6
  --slot-count INT         default 4
  --random-trials INT      default 32
  --no-smt                 skip Z3
  --no-execution           skip HE measurement
  --execution-runs INT     default 3
  --max-iterations INT     default 2
  --max-candidates INT     default 5
  --vector-width INT       default 4
  --workspace-root PATH
  --out PATH
```

---

## 15. Known limits and future work

1. **Loop 2 does not sweep compiler flags.** `run_veclang_expression_repeated`
   hardcodes `vectorize_code=1, window=0, call_quantifier=1, cse=1,
   const_folding=1, optimization_method=egraph` inside the `veclang_runtime`
   C++ binary. Exposing those flags at the expression level is **MCP gap #5**
   (would require either argv on the binary or a new tool with a widened
   arg set). Currently Loop 1 covers those knobs for named benchmarks, and
   Loop 2 covers expression rewrites. They are complementary — not yet
   chained.
2. **SMT scope is integers.** Z3 encodes VecLang as ℤ arithmetic, which is
   strictly stronger than BFV's ℤ/q but doesn't model SEAL-specific noise
   behavior. For rewrite equivalence this is correct; for "will this still
   fit the noise budget?" answers, execution metrics remain the authority.
3. **Proposer has no retry-on-parse-fail loop.** If the LLM emits an invalid
   S-expression, the verify step records it as `rejected` and the next
   iteration continues. A proposer-side self-repair loop (show the LLM its
   own rejected output + the parse error, ask it to fix) is a two-day
   follow-up.
4. **Selector is stateless per call.** It does not see prior iterations'
   selections. For a multi-expression campaign, consumers can thread
   selection history through `extra_notes`.
5. **Determinism across LLM calls.** Unit tests use `TestModel` for exact
   determinism. In production, `temperature=0` on the provider plus a fixed
   system prompt gives near-deterministic behavior, but not bit-identical
   across provider updates.

---

## 16. Quick-start

### Install (agent venv)

```bash
cd chehab-llm/agent
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -e ".[dev]"
VIRTUAL_ENV=$PWD/.venv uv pip install -e ../../mcp          # MCP server
VIRTUAL_ENV=$PWD/.venv uv pip install z3-solver             # optional SMT
```

### Smoke test

```bash
.venv/bin/python -m pytest --ignore=tests/test_optimize_e2e.py -q
# expected: 128 passed
```

### Run Loop 1 on a benchmark

```bash
export PATH="$PWD/.venv/bin:$PATH"
chehab-agent optimize-config --benchmark box_blur --slot-count 4 --out /tmp/loop1.json
```

### Run Loop 2 on a VecLang expression

```bash
export ANTHROPIC_API_KEY=sk-...
chehab-agent optimize-llm --expression '(+ (+ a b) 0)' --out /tmp/loop2.json
```

Swap providers by setting `--model openai:gpt-4o` or
`--model gemini:gemini-1.5-pro` (ensure the matching API key env var is set).

---

*Last updated after the hardening pass that added proposer few-shot
examples, defensive markdown stripping, selector output coercion, and the
grammar-drift live test.*
