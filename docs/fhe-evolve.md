# FHE-Evolve

LLM-driven evolutionary optimiser for **VecLang**, a vectorised S-expression DSL
that targets Fully Homomorphic Encryption (FHE) back-ends such as **CHEHAB**.
FHE-Evolve takes a correct VecLang expression and searches for *semantically
equivalent* rewrites that are cheaper to evaluate under homomorphic encryption —
lower multiplicative depth and lower weighted operation cost — while proving that
every candidate computes exactly the same result as the seed.

The project ships in two parallel trees:

| Tree | Path | Role |
|------|------|------|
| **v1** | `chehab-llm/fhe-evolve-v1/` | The maintained baseline. Preserves the algorithm that produced the 68-benchmark reference results, with dead code removed. |
| **v2** | `chehab-llm/fhe-evolve-v2/` | The method-improvement tree. Same core search, plus a long-term skill-memory subsystem, stagnation-aware steering, and a redesigned adaptive controller. |

This document describes **both versions together**: everything they share, and
where each one extends the design. For a focused side-by-side comparison of what
changed between them, see [fhe-evolve-v1-vs-v2.md](fhe-evolve-v1-vs-v2.md).

> Throughout, file paths are given relative to a version root
> (`chehab-llm/fhe-evolve-v1/` or `chehab-llm/fhe-evolve-v2/`). Modules that exist
> only in v2 are flagged **(v2 only)**.

---

## 1. What it does, in one paragraph

The controller asks a parallel worker pool for a batch of `N` mutation
candidates, where the batch size adapts to recent progress
(`N = round(1 + (1 − α) · (n_candidates_max − 1))`). Each worker draws a *parent*
program from a shared in-memory database, builds a mode-aware prompt populated
with the archive's best (`top`), most structurally distant (`diverse`), and
random `inspiration` programs, and queries an LLM ensemble to produce either a
full-expression rewrite or a crossover of two parents. Every candidate runs
through a six-phase evaluator — parse, type-check, semantic-equivalence proof,
CHEHAB compile, homomorphic execution, robust statistics — and the result is
admitted to a **multi-island MAP-Elites archive** governed by **Pareto-MOQD**
admission. Successful admissions update a per-island accumulated improvement
signal that drives a UCB1 island bandit, an adaptive exploration intensity, an
adaptive LLM temperature, and a reflection layer that names the transformation
that worked. Plateau detection on the relative MOQD delta triggers early
stopping.

---

## 2. Core concepts

### 2.1 VecLang

VecLang is a small, fully-parenthesised S-expression language for arithmetic
circuits over encrypted vectors.

```
expr ::= INT                                              ; Const  (compile-time constant)
       | IDENT                                            ; Var    (an input slot)
       | "(" OP arg* ")"                                  ; Op     (variadic operator)

OP   ::= "+" | "-" | "*"                                  ; scalar arithmetic
       | "Vec" | "VecAdd" | "VecMinus" | "VecMul" | "VecNeg"   ; pointwise vector lanes
       | "<<" | "VecAddRot" | "VecMinusRot" | "VecMulRot"      ; cyclic rotation / data movement
```

Semantics:

- All vectors in a single program share one inferred **width** (no mixed widths).
- Rotation amounts must be compile-time `Const` values.
- Two programs are **equivalent** iff they agree on every observable lane (after
  an optional projection contract that ignores padding lanes).

Example seed and an equivalent, cheaper rewrite:

```lisp
; seed: a Horner-style polynomial
(+ (* x (* x (* x c3))) (+ (* x (* x c2)) (+ (* x c1) c0)))

; rewrite: balanced multiplication tree → lower multiplicative depth
(+ (+ c0 (* x c1)) (* (* x x) (+ c2 (* x c3))))
```

### 2.2 The two objectives (quality axes)

A single scalar fitness would collapse two distinct FHE concerns, so FHE-Evolve
keeps both explicit and Pareto-compares them inside each archive cell. **Both are
minimised.**

| Objective | Meaning | Why it matters under FHE |
|-----------|---------|--------------------------|
| `raw_mul_depth` | Longest chain of ciphertext multiplications | Dominant consumer of the noise budget under BFV/SEAL; sets the encryption parameters. |
| `raw_weighted_cost` | FHE-calibrated weighted op count | Proxies wall-clock execution cost. |

The weighted cost reflects measured FHE primitive costs:

| Operation | Weight | Rationale |
|-----------|-------:|-----------|
| `+`, `−`, `VecAdd`, `VecMinus`, `VecNeg` | 1 | Polynomial add (~7 µs) |
| `*` (pt × ct), `VecMul` (plaintext operand) | 15 | `multiply_plain`, no relinearisation (~100 µs) |
| `*` (ct × ct) | 200 | Multiplication + relinearisation (~3.5 ms) |
| `<<`, `VecAddRot`, `VecMinusRot` | 150 | Rotation / key-switching (~3 ms) |
| `VecMulRot` | 350 (ct×ct) / 165 (pt×ct) | Rotation + multiply |
| `Vec` | 0 | Packaging only |

The cost model (`veclang_tools/metrics.py`) detects plaintext operands (a `Const`
or a `Vec` of constants) and applies the cheaper plaintext-ciphertext weights.

### 2.3 The two behaviour descriptors (diversity axes)

Descriptors are **not** quality axes — they decide *which MAP-Elites cell* a
solution lands in, so the search is forced to keep structurally different
solutions rather than converging to one shape.

| Descriptor | Meaning |
|------------|---------|
| `vectorization_ratio` | Fraction of operations that are vectorised |
| `rotation_share` | Fraction of operations that move data (rotations) |

### 2.4 MOQD — Multi-Objective Quality-Diversity

The archive is a grid of cells (binned by the two descriptors), replicated across
several **islands**. Each cell holds a bounded **Pareto front** of up to
`pareto_front_max_size = 15` non-dominated solutions rather than a single elite.

- **Pareto dominance** (minimisation): `a` dominates `b` iff `a[i] ≤ b[i]` for
  all objectives and `a[i] < b[i]` for at least one.
- **Cell update rule (MOME-PGX)**: reject the candidate if any incumbent
  dominates it; otherwise remove incumbents it dominates, insert it, and — if the
  front now exceeds the size cap — evict the solution with the smallest NSGA-II
  **crowding distance** (i.e. from the most crowded region).
- **MOQD score** — the single number that summarises run quality — is the sum of
  per-cell **2-D hypervolumes** measured against a configurable nadir (reference)
  point. It rewards both *coverage* (filling more cells) and *quality*
  (improving the front inside each cell).

All of this lives in pure, application-agnostic form in `utils/moqd.py`
(`pareto_dominates`, `non_dominated_sort`, `crowding_distance`, `hypervolume_2d`,
`moqd_score`, `update_pareto_front`, `relative_moqd_delta`).

---

## 3. Architecture at a glance

```
                         ┌──────────────────────────────────┐
                         │            FHEEvolve              │  controller.py
                         │  (config, logging, RNG, seeding)  │
                         └───────────────┬──────────────────┘
                                         │ delegates the loop
                         ┌───────────────▼──────────────────┐
                         │     ProcessParallelController     │  process_parallel.py
                         │  worker pool · adaptive control   │
                         └───┬───────────┬──────────────┬────┘
              select parent  │           │ build prompt │  evaluate
                  ┌──────────▼──┐   ┌─────▼──────┐   ┌───▼─────────┐
                  │AdaptiveCtrl │   │PromptSampler│  │  Evaluator   │
                  │ I_t·UCB1·   │   │ + Template  │  │ (timeout,    │
                  │ crossover   │   │  Manager    │  │  retries)    │
                  └──────┬──────┘   └─────┬──────┘   └───┬─────────┘
                         │                │ LLMEnsemble  │ user evaluate.py
                         │          ┌─────▼──────┐       │
                         │          │ OpenAILLM  │       ▼
                         │          │ (+ tools)  │   veclang_tools/
                         │          └────────────┘   parse·type·verify·run
                         │
                  ┌──────▼─────────────────────────────────┐
                  │            ProgramDatabase              │  database.py
                  │  islands · MAP-Elites cells · Pareto    │
                  │  fronts (MOME-PGX) · hash dedup         │
                  └─────────────────────────────────────────┘
```

In v2 the steering layer additionally consults the **skill-memory** and
**stagnation-diagnosis** subsystems (Section 8).

---

## 4. Package layout

Every version installs as a `fhe_evolve` Python package. The modules below are
common to both unless flagged **(v2 only)**.

### Orchestration & search core

| Module | Key type | Responsibility |
|--------|----------|----------------|
| `controller.py` | `FHEEvolve` | Top-level orchestrator: loads config, sets up logging and the RNG, seeds the islands with the initial program, runs checkpointing, writes the final summary, and delegates the main loop. Entry point for both the CLI and the Python API. |
| `process_parallel.py` | `ProcessParallelController` | Multi-process loop driver. Spawns a worker pool (one LLM + evaluator per worker), runs each iteration (select parent → gather `N` candidates → evaluate in parallel → admit to DB), and orchestrates adaptive control, migration, reflection, early stopping, and graceful shutdown. |
| `database.py` | `ProgramDatabase`, `Program` | The population. Island-based MAP-Elites with bounded per-cell Pareto fronts, per-island hash dedup, and a dual memory: `programs` keeps *everything* (including diagnostic failures) for prompting, while the island/archive structures admit only correct programs. Persists as JSON (`metadata.json` + `programs/{id}.json` + `artifacts/{id}/`). |
| `adaptive.py` | `AdaptiveController` | The steering layer (see Section 7). Per-island exploration intensity `I_t`, UCB1 island selection, crossover-mode dispatch, temperature derivation, accumulated-improvement tracking, and meta-guidance hints. |
| `evaluator.py` | `Evaluator` | Wraps the user's `evaluate(program_path)` with a timeout and retries, runs it off the event loop, and never raises — every failure becomes a diagnostic dict with `correctness = 0.0` and an `error_category`. |
| `evaluation_result.py` | `EvaluationResult` | Boundary type carrying the metrics dict plus optional diagnostic `artifacts`. |
| `expression_validator.py` | `validate(...)` | Pluggable, cheap pre-evaluation gate (balanced parens, length bounds, or a user-supplied module) that short-circuits obviously broken candidates before the expensive evaluator runs. |
| `evolution_trace.py` | `EvolutionTracer` | Records the parent→child lineage to JSONL, with configurable inclusion of code, prompts, and artifacts. |
| `reflection.py` | `ReflectionEngine` | Two-layer reflection on improvements: a deterministic metric-delta string (Layer 1) and a rate-limited LLM call that names the transformation, explains *why* it helped, and proposes what to attack next (Layer 2). |
| `reflection_stagnation.py` **(v2 only)** | `StagnationDiagnosisEngine` | Phase-2 steering: when an island stalls, fires a single metrics-only LLM diagnosis and opens a "break-basin" window that biases mutations toward escaping the local basin (Section 8.2). |
| `config.py` | `Config` (+ nested) | Dataclass tree hydrated from YAML via `dacite`, with `${ENV_VAR}` substitution for secrets and path normalisation. |
| `logging_utils.py` | — | Centralised file + console logger configuration. |
| `api.py` | `run_evolution(...)` | High-level programmatic entry point. |
| `cli.py` | `main` | Thin CLI wrapper over the controller. |

### LLM stack — `llm/`

| Module | Key type | Responsibility |
|--------|----------|----------------|
| `base.py` | `LLMInterface`, `LLMToolSpec`, `LLMToolExecutor` | Provider-agnostic contract and the (frozen, hashable) tool-call types. |
| `openai.py` | `OpenAILLM` | OpenAI-compatible client (works against the OpenAI API, OpenRouter, Google AI Studio, etc.). Three modes: plain chat completion; an agentic **tool-calling loop**; and **manual mode** (writes a task JSON, polls for a human-supplied answer file). Handles reasoning models (`o1`/`o3`/`gpt-5`) via `max_completion_tokens` + `reasoning_effort`, and optional Langfuse tracing. |
| `ensemble.py` | `LLMEnsemble` | Weighted-random sampler over several configured models, seeded for reproducibility. |
| `mutation_tools.py` | `verify_candidate` tool | Agentic verification tools (`verify_syntax`, `verify_random_semantics`) the model can call mid-generation to self-correct before submitting a child. |

### Prompting — `prompt/` and `prompts/`

| Module | Key type | Responsibility |
|--------|----------|----------------|
| `prompt/sampler.py` | `PromptSampler` | Assembles the full `{system, user}` pair for a mutation: parent program + metrics, the `top`/`diverse`/`inspiration` slots, previous attempts and failed children, optional crossover panel, plus (v2) memory context, reflection hints, and breakthrough guidance. |
| `prompt/templates.py` | `TemplateManager` | Cascading template resolution (custom dir → `prompts/veclang/` → `prompts/defaults/`) with stochastic phrase substitution for variation. |
| `prompts/defaults/` | — | Language-agnostic base templates. |
| `prompts/veclang/` | — | FHE-specific overrides, including exploration/exploitation/random mode context. |

### VecLang tooling — `veclang_tools/`

This is the **trusted base layer**: it parses, type-checks, *proves* semantic
equivalence, and bridges to the real FHE compiler.

| Module | Key API | Responsibility |
|--------|---------|----------------|
| `ast.py` | `Const`, `Var`, `Op`, `to_sexpr`, `walk` | Immutable S-expression AST nodes. |
| `parser.py` | `tokenize`, `parse_sexpr` | Hand-rolled recursive-descent S-expression parser. |
| `semantics.py` | `validate_chehab`, `evaluate_expr` | Type-checker (single ambient vector width, scalar vs `vector[w]`) and a reference interpreter used for random-valued testing. |
| `metrics.py` | `compute_metrics`, `weighted_proxy_cost`, `vectorization_ratio`, `rotation_share` | The static cost model and descriptor functions; FHE-calibrated `OP_WEIGHTS_*` tables. |
| `normal_form.py` | `encode_polynomial_expr`, `poly_is_equal` | Sound (partial) polynomial canonicalisation for symbolic equivalence. |
| `contracts.py` | `EquivalenceContract` | Specifies which output lanes are observable (ignore padding). |
| `verify.py` | `EquivalenceChecker` | The three-stage equivalence cascade (random → symbolic → SMT). |
| `smt.py` | Z3 / cvc5 wrappers | Encodes the lane-disagreement query, handles timeouts, and downgrades to *inconclusive* when the two solvers disagree. |
| `veclang_runner.py` | `run_veclang_expression_repeated`, `VecLangRunnerConfig` | Bridge to CHEHAB: code-gen → HE compile → HE execute → parse metrics, with a build-once-run-N-times mode. |
| `proof_artifacts.py`, `replay_proof.py` | `ProofArtifact` | Self-describing proof bundles and offline re-validation. |

### Utilities — `utils/`

| Module | Highlights |
|--------|------------|
| `moqd.py` | All Pareto / hypervolume / MOME-PGX math and `relative_moqd_delta` — the single source of truth for "did the run improve?". |
| `metrics_utils.py` | `get_objective_vector`, NSGA-II rank+crowding sort, structural-signature distance. |
| `code_utils.py` | `expression_hash` (normalised dedup hash) and max-min structural selection for the `diverse` slot. |
| `format_utils.py`, `async_utils.py`, `trace_export_utils.py` | Safe formatting, async helpers, trace export. |

### Skill memory — `skill_memory/` **(v2 only)**

A best-effort, filesystem-backed long-term memory; **disabled by default**. See
Section 8.1.

| Module | Key type | Responsibility |
|--------|----------|----------------|
| `curator.py` | `Curator` | Watches improvements and (via a Pydantic-AI agent) decides whether to create/update/skip an optimisation-pattern skill. Runs fire-and-forget on a daemon thread. |
| `benchmark_describer.py` | `BenchmarkDescriber` | Generates a benchmark description skill for a fresh seed. |
| `context_provider.py` | `build_context_sync` | Assembles the markdown memory block injected into mutation prompts. |
| `context_gate.py` | `decide_context_async` | A gating agent that decides whether memory is even worth injecting this iteration. |
| `skill_loader.py` / `skill_writer.py` | `SkillLoader`, `create_skill`, `append_evidence_to_skill` | Discover/load and write `SKILL.md` files (YAML frontmatter + markdown body) under `fhe_memory/skills/`. |
| `models.py` | `SkillMetadata`, `SkillType`, `CuratorDecision`, `ContextGateDecision` | Pydantic models for the structured-output agents. |
| `config.py` | `SkillMemoryConfig` | Enable flag, timeouts, model overrides, thresholds, rate limits. |

---

## 5. The evaluation pipeline

The default evaluator is `evaluate_veclang.py` at each version root. It is the
**user-side** half of the contract: the engine only requires a callable
`evaluate(program_path) -> dict`. It runs six phases and **never raises** — any
failure returns `{correctness: 0.0, error_category: <tag>, error: <msg>}`, which
becomes diagnostic context for future prompts.

| Phase | What it does | Failure tag | Effect |
|-------|--------------|-------------|--------|
| 1 — Parse | `parse_sexpr(text)` → AST | `parse` | Reject |
| 2 — Proxy metrics | `compute_metrics` + `weighted_proxy_cost` (best-effort) | — | Always recorded |
| 3 — Type-check | `validate_chehab` (single width, well-typed ops) | `type` | Reject |
| 4 — Semantic equivalence | Three-stage cascade vs the reference | `semantic` | Reject |
| 5 — Compiler execution | `run_veclang_expression_repeated` (CHEHAB code-gen → compile → execute) | `compiler` | Reject (skippable via `VECLANG_SKIP_COMPILER=1`) |
| 5b — Noise budget | Reject if `remaining_noise_budget ≤ 0` | `noise` | Reject |
| 6 — Robust statistics | 20%-trimmed mean (n ≥ 5) or median; compute `runtime_cv` | — | Diagnostic |

**Metrics emitted on success**: the two objectives (`raw_mul_depth`,
`raw_weighted_cost`), the two descriptors (`vectorization_ratio`,
`rotation_share`), plus `execution_time_ms`, `robust_execution_time_ms`,
`runtime_cv`, `remaining_noise_budget`, and operation-count histograms.

### The equivalence cascade (Phase 4)

Correctness is non-negotiable, so equivalence is checked by three stages of
increasing strength and cost:

1. **Random testing** — deterministic edge cases plus PRNG samples over a wide
   range, both sides evaluated under the contract. A single mismatch is a
   **disproof** and short-circuits. Cheap; catches the obvious bugs.
2. **Symbolic** — encode both expressions as multivariate polynomials and compare
   digests. **Sound but partial**; skips gracefully when the expression is too
   large or unsupported.
3. **SMT** — Z3 as the complete arbitrator, with optional **cvc5** corroboration.
   The query asserts *some* lane differs; `unsat` proves equivalence, `sat`
   disproves it (a counter-model is extracted), `unknown`/timeout is inconclusive.
   If the two solvers disagree, the result is **downgraded to inconclusive**
   rather than guessed.

The cascade is **fail-fast on disproof, fail-soft on inconclusive**.

---

## 6. Libraries and dependencies

Both versions declare the same minimal runtime surface in `pyproject.toml`
(`requires-python >= 3.12`):

| Dependency | Purpose |
|------------|---------|
| `dacite >= 1.8` | Hydrate the typed `Config` dataclass tree from parsed YAML. |
| `pyyaml >= 6.0` | Parse YAML configuration files. |
| `numpy >= 1.26` | Numerics for metrics, binning, diversity scoring, hypervolume. |
| `openai >= 1.30` | The LLM client (also drives OpenRouter / Google AI Studio via base-URL override). |
| `requests >= 2.31` | HTTP fallback / observability integration. |
| `flask >= 3.0` | Web visualiser and the manual-mode task queue server. |
| `pytest >= 8.0` *(dev)* | Test runner. |

**Used but resolved at runtime rather than pinned in `pyproject.toml`:**

- **`pydantic-ai`** — **(v2 only)** powers the skill-memory and diagnosis agents
  (curator, describer, context gate, stagnation diagnosis) with typed structured
  output.
- **`z3-solver`** (and optional **`cvc5`**) — SMT equivalence checking in
  `veclang_tools/smt.py`.
- **CHEHAB** + the SEAL/BFV runtime — the external FHE compiler invoked in Phase 5.
  Only needed when `VECLANG_SKIP_COMPILER != 1`; smoke runs skip it.
- **Langfuse** *(optional)* — LLM observability, enabled by setting
  `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`.

---

## 7. The adaptive controller

`AdaptiveController` turns observed progress into search behaviour. The core
mechanisms (shared by both versions) are:

- **Accumulated improvement signal** per island `k`: an exponential moving
  average of squared relative MOQD deltas, `G_t^(k)`. High when the island is
  paying off, low when it has stalled.
- **Exploration intensity** `I_t^(k) = I_min + (I_max − I_min) / (1 + √(G_t^(k) + ε))` —
  high intensity (creative, hot) when progress is scarce, low (greedy, cool) when
  an island is on a productive streak.
- **LLM temperature** derived from `I_t`: `T = T_min + (T_max − T_min)·I_t`.
- **Adaptive batch size** `N_t = round(1 + (1 − α_t)·(n_candidates_max − 1))`,
  where `α_t` is an EMA of intensities — spend more candidates when exploring.
- **UCB1 island selection**: pick the next island by
  `argmax_k [ R_k / V_k + C·√(ln N / n_k) ]`, balancing exploitation of
  productive islands against exploration of under-visited ones (`C = √2` by
  default).
- **Migration**: every `migration_interval` iterations, a fraction
  (`migration_rate`) of each island's population migrates to ring-topology
  neighbours, with migrants flagged to avoid re-migration loops.
- **Early stopping**: when the relative MOQD delta stays below
  `convergence_threshold` for `early_stopping_patience` iterations, the run
  terminates.

How parent sampling and crossover are dispatched is exactly where v1 and v2
diverge — see [fhe-evolve-v1-vs-v2.md](fhe-evolve-v1-vs-v2.md), Section "Adaptive
controller redesign".

---

## 8. v2-only mechanisms

v2 keeps the entire core above and layers on three feedback systems that turn
*qualitative* signals from the LLM back into search pressure.

### 8.1 Skill memory (long-term learning)

A filesystem store of `SKILL.md` files under `fhe_memory/skills/`, grouped into
`benchmark/`, `pattern/`, `failure_mode/`, and `custom/`. Each file is YAML
frontmatter (`SkillMetadata`) plus a lazily-loaded markdown body.

- **Describer** — on a fresh seed, `BenchmarkDescriber` writes a benchmark skill
  (*what this computes*, *structural call-outs*, *optimisation hints*).
- **Curator** — when a child beats its parent's execution time by a margin, the
  `Curator` agent decides to **create** a new optimisation pattern, **append
  evidence** to an existing one, or **skip** (timing noise / non-generalisable).
  It runs on a daemon thread, is rate-limited, and is wrapped in `try/except` so
  it can never break the run.
- **Context gate + provider** — before each mutation, `decide_context_async`
  judges whether memory is worth injecting; if so, `build_context_sync` formats a
  *Memory Context* block (relevant benchmark, top patterns ranked by best time,
  known dead ends) into the prompt.

The guiding invariant: **skill memory is best-effort**. Any failure degrades
silently to an empty context.

### 8.2 Stagnation diagnosis & break-basin (Phase 2)

When an island goes `stagnation_threshold` (default 30) iterations without an
MOQD gain, `StagnationDiagnosisEngine` fires **one** metrics-only LLM call (best
program snapshot, op-count distribution across the top-K, recent
`(parent_ops, child_ops, MOQD-delta)` triples — **no full code**). It returns a
`StagnationDiagnosis`: a one-line diagnosis, a desired `target_op_shift`
(`{op: delta}`), `forbidden_patterns`, and a `suggested_structure`. This opens a
**break-basin window** (`break_basin_window`, default 50 iterations) during which
mutations are biased toward the suggested op shifts and away from the forbidden
patterns — a deliberate attempt to escape a local basin.

### 8.3 Breakthrough guidance & specialised model pools

v2 splits the LLM roster into purpose-specific pools — `models` (mutation),
`evaluator_models`/`reflection_models` (cheap judges), `stagnation_models`, and
`guidance_models` — so reflection, diagnosis, and breakthrough guidance can run on
cheaper or different models than the main mutation ensemble.

---

## 9. Configuration

Configuration is a single YAML file hydrated into the `Config` dataclass tree.
Secrets are written as `${ENV_VAR}` and resolved at startup (a missing variable is
a hard error, never a silent `None`).

Top-level groups:

| Group | Selected keys |
|-------|---------------|
| *(root)* | `max_iterations`, `checkpoint_interval`, `random_seed`, `language` (`"veclang"`), `file_suffix` (`".vec"`), `early_stopping_patience`, `convergence_threshold`, `expression_validator_module` |
| `llm` | `api_base`, `models` (mutation pool), `evaluator_models`; per-model `weight`, `temperature`, `reasoning_effort`, `manual_mode`, and agentic-verification `tools`. **(v2 also:** `reflection_models`, `stagnation_models`, `guidance_models`**)** |
| `prompt` | `template_dir`, slot counts, stochastic variation, artifact embedding |
| `database` | `objectives`, `feature_dimensions`, `feature_bins`, `pareto_front_max_size`, `hypervolume_ref`, `num_islands`, `migration_interval`, `migration_rate` |
| `evaluator` | `timeout`, `max_retries`, `parallel_evaluations` |
| `evolution_trace` | `enabled`, `format`, `include_code`, `include_prompts` |
| `adaptive` | `i_min`, `i_max`, `n_candidates_max`, temperature bounds, UCB constant, crossover/reflection settings (see the comparison doc for the v1 vs v2 field sets) |
| `skill_memory` **(v2 only)** | enable flag, model overrides, thresholds, rate limits |

Shipped examples live in `configs/`: `default_config.yaml` (reference smoke run),
`island_config_example.yaml` (a 5-island setup), `island_examples.yaml` (five
archetypes), and `early_stopping_example.yaml`. Production configs sit in
`test_run/` (`test_config.yaml`, `test_config_hard.yaml`).

---

## 10. Running it

### CLI

```bash
fhe-evolve <initial.vec> <evaluate.py> \
    --config configs/default_config.yaml \
    --iterations 200 \
    --output runs/my_run
```

| Flag | Purpose |
|------|---------|
| `--config / -c` | YAML config file |
| `--output / -o` | Run output directory |
| `--iterations / -i` | Override `max_iterations` |
| `--log-level / -l` | `DEBUG` … `CRITICAL` |
| `--checkpoint` | Resume from a `checkpoints/checkpoint_<n>/` directory |
| `--api-base` | Override `llm.api_base` |
| `--primary-model` / `--secondary-model` | Override ensemble members |

### Python API

```python
from fhe_evolve.api import run_evolution

result = run_evolution(
    initial_program="path/to/initial.vec",   # path, source string, or callable
    evaluator="path/to/evaluate.py",          # path, source, or callable
    config="configs/default_config.yaml",     # path, Config, or None
    iterations=200,
    output_dir="runs/my_run",
)
print(result.best_code, result.metrics)       # v2 also exposes result.moqd_score
```

### A fast, dependency-free smoke run

Set `VECLANG_SKIP_COMPILER=1` to skip the CHEHAB Phase-5 execution (so no FHE
toolchain is required) and run a short iteration budget against
`default_config.yaml`. The engine still parses, type-checks, and *proves
equivalence* of every candidate; only the measured-runtime phase is skipped.

Relevant environment variables for a full run:

| Variable | Meaning |
|----------|---------|
| `REFERENCE_EXPRESSION_PATH` | The reference `.vec` defining correctness |
| `CHEHAB_WORKSPACE_ROOT` / `CHEHAB_BUILD_DIR` | CHEHAB source / pre-built dir |
| `VECLANG_VECTOR_WIDTH`, `VECLANG_INPUT_SLOT_COUNT` | Vector geometry (inferred if unset) |
| `VECLANG_EXECUTION_RUNS`, `VECLANG_TIMEOUT_SECONDS` | Repeated-run count and per-subprocess timeout |
| `VECLANG_SKIP_COMPILER` | `1` skips Phase 5 |
| `OPENAI_API_KEY` (etc.) | Resolved into `llm.models[].api_key` |

---

## 11. Outputs

A run directory contains:

- `checkpoints/checkpoint_<n>/` — serialised database + adaptive state + best
  program, resumable via `--checkpoint`.
- `evolution_trace.jsonl` — one record per accepted improvement (parent→child,
  metrics, optionally prompts/code/artifacts).
- `evolution_summary.json` — final archive, MOQD score, per-island statistics.
- `logs/` — structured run logs.
- `artifacts/<program_id>/` — diagnostics and proof bundles.
- *(v2, if enabled)* `fhe_memory/skills/` — the accumulated skill library.

---

## 12. Design invariants

These hold across both versions and are worth stating explicitly:

1. **Semantic equivalence is never traded away.** Every admitted program is
   proven (or strongly tested) equivalent to the seed. Optimisation only ever
   moves *within* the equivalence class.
2. **Two objectives stay separate.** No scalar collapse; quality is a Pareto
   front and a hypervolume, not a single number that hides trade-offs.
3. **One source of truth for "did it improve?"** — `relative_moqd_delta` in
   `utils/moqd.py`, shared by the UCB reward and the early-stopping plateau check.
4. **Failures are data, not crashes.** Broken candidates are stored as diagnostic
   context (so the LLM sees what not to do) but never trigger tracing, adaptive
   updates, or early-stopping signals — the `accepted` flag is the single gate.
5. **Auxiliary subsystems are best-effort.** Reflection, stagnation diagnosis, and
   (v2) skill memory may fail or time out without ever breaking the main loop.
