# Chapter X — `fhe-evolve-v2`: An LLM-Driven, Multi-Objective Quality-Diversity Compiler for VecLang on FHE

> *"A scalar fitness collapses what the FHE cost model insists on keeping
> apart: depth, weighted operation mix, and rotation share. v2 makes that
> trade-off first-class."*

This chapter presents `fhe-evolve-v2` as a single, complete answer to the
problem of optimising VecLang programs for Fully Homomorphic Encryption
(FHE) back-ends — specifically the CHEHAB compiler and the SEAL-BFV
runtime. The previous chapters introduced FHE, the VecLang DSL, and the
CHEHAB toolchain. The aim here is narrower and more pragmatic: to
explain, file-by-file and mechanism-by-mechanism, *how* `fhe-evolve-v2`
turns a seed VecLang expression into a Pareto front of structurally
distinct, semantically equivalent rewrites whose multiplicative depth and
weighted execution cost are both small.

By the end of the chapter the reader should be able to (i) reconstruct
the architecture from memory, (ii) name and explain every Python module
in the package, (iii) describe the Pareto-MOQD admission rule, the
α × p_cross adaptive dispatch, and the break-basin lifecycle without
consulting the source, (iv) identify which configuration knob controls
which behaviour, and (v) defend, from first principles, why the system
is structured this way — i.e., what would break if any one layer were
removed.

Numerical results are deferred to the next chapter; here we describe
*the method*, not its evaluation.

---

## X.1 Problem context

### X.1.1 What we are optimising

A VecLang program is an S-expression over a small vector algebra: scalar
addition, subtraction, multiplication and negation; their vector
counterparts (`VecAdd`, `VecMul`, `VecNeg`, `VecMinus`); a literal
vector constructor `Vec`; constants `Const`; free symbol references; and
two specialised data-movement constructs — the rotation operator
`<<` and the fused rotate-and-combine operators `VecAddRot`,
`VecMinusRot`, `VecMulRot`. The CHEHAB compiler lowers a VecLang
expression to SEAL-BFV; the SEAL-BFV runtime executes it under a
ciphertext modulus chosen so that the program's *multiplicative depth*
fits within the residual noise budget.

The optimisation goal is to rewrite a seed VecLang expression `E₀` into
a semantically equivalent expression `E*` such that

1. **`E*` evaluates to the same value as `E₀` for every input** (a hard
   constraint enforced by a layered verification pipeline), and
2. **`E*`'s end-to-end FHE execution cost is small** (the soft, search
   objective).

"End-to-end FHE execution cost" is a loaded phrase, because no single
scalar captures it. Three orthogonal drivers govern observed SEAL-BFV
latency and noise:

* **Multiplicative depth.** BFV ciphertexts accumulate noise at every
  multiplication; once noise exceeds the budget, decryption fails. A
  larger encryption modulus tolerates more depth at the cost of a much
  larger polynomial degree, which inflates *every* operation's runtime.
  Depth is therefore the single strongest predictor of latency.
* **Weighted operation mix.** Among non-multiplications and rotations,
  costs differ by orders of magnitude. Crucially, a multiplication
  whose operand is a *plaintext* (`multiply_plain`) needs no
  relinearisation and runs ten-to-fifteen times faster than a
  ciphertext-ciphertext multiplication (`multiply`). Optimising blindly
  for "fewer multiplications" therefore loses if it converts a cheap
  pt-ct multiplication into an expensive ct-ct one.
* **Rotation share.** Each rotation triggers a key-switching operation
  whose cost is comparable to relinearisation, irrespective of the
  rotation amount. Vectorised programs save scalar additions but
  typically introduce rotations; the trade-off is genuine and
  benchmark-dependent.

These three drivers *interact*. Reducing depth often costs operations or
rotations; vectorising reduces operations but adds rotations; converting
ciphertext multiplications to plaintext ones requires hoisting constants
through the algebra. There is no globally correct ordering of the three
axes; a deployment context that wants minimum latency at high modulus
will rank differently from one that wants minimum noise consumption at
low modulus.

### X.1.2 Why classical compiler passes are insufficient

A standard compiler approaches the same problem with a fixed pipeline:
algebraic simplification, common-subexpression elimination, strength
reduction, vectorisation, then peephole tidying. Each pass optimises *one*
axis in isolation under conservative locality assumptions. Three
pathologies follow.

* **Pass ordering is unsolved.** The phase-ordering problem is the
  classical demonstration that the optimal application order of even a
  small set of passes is benchmark-dependent and not known to be
  tractable. For FHE the situation is worse because the cost-impact of
  a rewrite depends on *non-local* properties — depth, share, mix —
  that no single peephole pass can see.
* **Equivalent rewrites diverge by orders of magnitude.** Two
  expressions that compute the same polynomial can differ by a factor
  of 100 in observed SEAL-BFV latency. The relevant rewrites are
  semantic (algebraic identities, hoisted constants, reassociated
  multiplications, fused rotations) rather than syntactic; they are
  exactly the rewrites a hand-written rule set struggles to discover
  without combinatorial blow-up.
* **The search space is non-convex.** Locally improving the weighted
  cost can globally hurt depth, and vice versa. There is no smooth
  fitness gradient to follow; the landscape is studded with deep
  basins where every cheap one-step rewrite makes things worse.

Classical compilers can therefore reach a *plausible* solution but not a
Pareto-optimal one. Search is necessary.

### X.1.3 Why we want a *Pareto front*, not a single point

Because depth and weighted cost trade off, "the best program" is not a
single VecLang expression. It is a **Pareto front** of programs no one
of which is dominated by another on both axes simultaneously. A
deployment with a fixed encryption parameter set picks the front member
that minimises latency under that depth budget; a deployment optimising
parameters jointly with code picks the knee. A search procedure that
collapses the trade-off into one scalar fitness — the design choice in
`fhe-evolve-v1` — *throws away* the data the deployment needs.

`fhe-evolve-v2` is, in one sentence, an LLM-driven evolutionary search
that maintains and improves a behaviourally-partitioned ensemble of
Pareto fronts over VecLang programs, certified equivalent to the seed by
a layered verification pipeline.

---

## X.2 Design stance

Six design decisions distinguish `fhe-evolve-v2` from the alternatives.
Each is justified by a property of the FHE optimisation landscape.

**An evolutionary loop, not a single-shot LLM rewriter.** A one-shot
LLM call is a sample from a trained distribution; it has no notion of
the search frontier and no mechanism for *neutral drift* — the
phenomenon, central to evolutionary computation, by which a
fitness-equivalent intermediate enables a downstream improvement that no
greedy step would have selected. Population-based search keeps neutral
intermediates alive and lineage-tracked so that improvements compound.

**An LLM as the mutation operator, not a hand-coded rule set.** The
relevant rewrites for FHE are algebraic and structural; they require
recognition of patterns ("this is a balanced reassociation",
"this constant can be hoisted into a `multiply_plain`", "these three
lanes are shifted versions of one another"). A hand-coded rewrite engine
either misses such patterns or grows combinatorially. A model trained
on code provides this recognition cheaply, with semantic flexibility no
rule set can match. The system pays for that flexibility with
verification (Section X.7).

**Multi-objective Quality-Diversity (MOQD) instead of scalar fitness.**
Scalar fitness imposes a total order, collapses the depth/cost
trade-off, and concentrates the population on whichever axis happens to
dominate the weighting. Following the MOME line of work
[Pierrot et al., GECCO 2022], v2 stores a bounded *Pareto front per
archive cell*. The MOME-PGX cell-update rule [Janmohamed et al., GECCO
2023] gives a clean, dominance-based admission rule with crowding-based
eviction. The MO-CMA-MAE thesis on hypervolume thresholds
[Zhao & Nikolaidis, GECCO 2025] motivates using hypervolume
specifically — and not, say, dominated-volume — as the admission and
reward signal.

**Behavioural descriptors orthogonal to the objectives.** A MAP-Elites
archive only diversifies if its descriptors describe *what kind of
solution* something is, not *how good* it is. v1's
`feature_dimensions = [raw_weighted_cost, raw_total_ops,
raw_expression_depth, raw_mul_depth]` were all things to *minimise*;
the archive collapsed to the "good corner" because every descriptor
correlated with the objective. v2 picks two genuinely structural
descriptors — `vectorization_ratio` (scalar vs SIMD strategy) and
`rotation_share` (data-movement intensity) — that partition the
archive into four meaningful quadrants regardless of how good the
solutions are.

**Islands and migration, not a single global archive.** A single
archive lets the strongest local strategy out-compete and erase
structurally distinct strategies (the "homogenisation" failure mode of
naïve EAs). Independent islands preserve heterogeneity; periodic ring
migration allows global progress to spread without drowning out local
strategies. We additionally allow *dynamic island spawning* under
global stagnation, capped by `max_islands`, to break out of degenerate
archive configurations.

**An adaptive controller, not a fixed mutation schedule.** The
right balance of exploration and exploitation, the right number of
candidates per iteration, and the right choice of crossover-vs.-single-
parent depend on whether the search is making progress and on
whether different islands have diverged. v2 uses a three-level adaptive
controller in the style of AdaEvolve and ShinkaEvolve to set these
quantities online: an exploration intensity `Iₜ` per island, a UCB1
bandit over islands, and a meta-guidance loop mining patterns from
recent improvements.

The chapter that follows expands every one of these choices into its
algorithmic and code-level realisation. The remainder of this chapter
is organised as follows: Section X.3 gives the architectural overview;
Section X.4 walks the codebase module by module; Section X.5 treats the
cross-cutting algorithmic mechanisms in depth; Section X.6 documents
the configuration surface; Section X.7 describes the verification
toolbox; Section X.8 covers observability and persistence; Section X.9
summarises the test invariants; Section X.10 lists the evaluation
dimensions for the next chapter.

---

## X.3 Architecture overview

`fhe-evolve-v2` is a layered system. From outside in:

```
              ┌──────────────────────────────────────────────────┐
   user ──►   │ cli.py / api.py        (entry: argparse / lib)   │
              ├──────────────────────────────────────────────────┤
              │ controller.py: FHEEvolve                          │
              │  setup, RNG, validator, ensemble, prompt sampler, │
              │  database, evaluator, evolution tracer, skill mem │
              ├──────────────────────────────────────────────────┤
              │ process_parallel.py: ProcessParallelController    │
              │  ProcessPoolExecutor, scatter / gather, IPC,      │
              │  migration, island spawn, early stop, MOQD-Δ      │
              ├──────────────────────────────────────────────────┤
   workers    │  worker(_init / _evaluate_in_worker)              │
              │   ├─ LLMEnsemble (mutation)                       │
              │   ├─ PromptSampler                                │
              │   ├─ MutationToolExecutor (verify_candidate)      │
              │   └─ Evaluator (subprocess to CHEHAB + SEAL-BFV)  │
              ├──────────────────────────────────────────────────┤
              │ ProgramDatabase  ◄──►  AdaptiveController          │
              │   islands, MAP-Elites cells,        UCB1, α, I_t,  │
              │   per-cell Pareto fronts,           p_cross,       │
              │   moqd_score, hash dedup            β_q / β_time   │
              ├──────────────────────────────────────────────────┤
              │ ReflectionEngine | StagnationDiagnosisEngine      │
              │ EvolutionTracer  | SkillMemory (optional)         │
              ├──────────────────────────────────────────────────┤
   trusted    │ veclang_tools/                                   │
              │  parser, ast, semantics, metrics, normal_form,   │
              │  smt, verify, replay_proof, veclang_runner       │
              └──────────────────────────────────────────────────┘
```

The **ownership boundary** is sharp. The main process owns the
`ProgramDatabase`, the `AdaptiveController`, the `EvolutionTracer`, the
`ReflectionEngine`, the `StagnationDiagnosisEngine`, and the optional
`SkillMemory` registry. Workers own their own `LLMEnsemble`,
`PromptSampler`, `MutationToolExecutor`, and `Evaluator` instances
(lazily initialised on first task and reused across iterations to
amortise cost). A worker never sees the live database; instead the main
process builds an immutable *snapshot dict* per iteration containing
the parent, top-N, diverse, inspirations, failed-children, skill-memory
context, adaptive parameters, and verification context for
`verify_candidate`. The snapshot is pickled into the worker; the worker
returns a `SerializableResult` (the IPC contract) summarising the
mutation outcome.

The control flow per iteration is: `AdaptiveController.select_island`
chooses an island via UCB1; `compute_alpha` and `select_mode` derive
the mode (`exploit` / `crossover_exploit` / `explore` /
`crossover_explore` / `break_basin`); the database samples the parent
(and partner, if a crossover mode); `compute_n_candidates` decides how
many children to draft; the prompt sampler builds the snapshot; workers
run in parallel; results are collected, validated, and added to the
database via `add_with_status`; the controller updates its EMAs and
counters via `update_state`; periodically migration, dynamic island
spawning, reflection, stagnation diagnosis, and checkpointing fire.

The single source of truth for the evolutionary reward signal is the
function `relative_moqd_delta(before, after, ε) = (after − before) /
(|before| + ε)` defined in `utils/moqd.py`. Both
`AdaptiveController.update_state` and the early-stopping plateau
detector in `process_parallel.py` consume this exact function — they
must not diverge.

---

## X.4 Module-by-module walkthrough

This section walks every Python module in `fhe-evolve-v2/fhe_evolve/`,
its top-level scripts, and its configs. For each module we state its
role, its public surface, the contracts it enforces, and the design
choices worth flagging.

### X.4.1 Top-level package files

#### `fhe_evolve/__init__.py`

The public façade re-exports two names: `Config` (from `config.py`) and
`FHEEvolve` (from `controller.py`). All third-party usage is intended
to flow through these. The `_version.py` companion is the single source
of truth for `__version__`.

#### `fhe_evolve/cli.py`

The argparse + asyncio entry point invoked by `python -m fhe_evolve` and
by the installed console script. Its responsibilities are:

1. Parse CLI arguments (config path, model overrides, max iterations,
   seed, evaluation file, output directory, verbosity).
2. Load the YAML config via `config.load_config`, then apply CLI
   overrides through `LLMConfig.rebuild_models` so the model ensemble
   reflects `--model` / `--secondary-model` flags.
3. Run `controller.FHEEvolve(config).run()` inside an asyncio event
   loop.
4. Print a final summary including MOQD-score, global hypervolume, and
   the best program's metrics.

The duplicate `database.load(...)` call that previously lived here was
removed in v2 because checkpoint hydration happens once inside
`FHEEvolve.run` (see commit log entry "Remove duplicate database.load
call in cli.py").

#### `fhe_evolve/api.py`

The programmatic library entry. Exposes:

* `run_evolution(seed_expression, config, evaluation_file=None,
  output_dir=None) → EvolutionResult` — the full evolutionary loop.
* `evolve_expression(seed_expression, config) → str` — convenience
  wrapper that returns just the best VecLang string.
* `EvolutionResult` — a dataclass aggregating the best program, the
  Pareto-front summary (occupied cells, total Pareto solutions, MOQD-
  score, global hypervolume), the iteration count, and the path to the
  on-disk checkpoint.

`run_evolution` accepts either a `Config` instance or a YAML path; in
both cases it ends up calling the same `FHEEvolve.run` coroutine that
the CLI uses.

#### `fhe_evolve/config.py`

The single source of truth for every tunable knob. Defines:

* `LLMRandomSemanticsToolConfig` — random-test sampling parameters for
  the agentic equivalence tool (trials, value range, max failures
  reported, default minimum pass rate).
* `LLMToolsConfig` — master switch for tool calling, max tool rounds,
  per-tool timeout, fail-open behaviour, syntax/random-semantics
  toggles, and the `max_n_for_tools` gate (default 2) that disables
  tools above the chosen N.
* `LLMModelConfig` / `LLMConfig` — per-model and ensemble-wide settings
  including `${VAR}` env-var resolution for `api_key`, primary/
  secondary alias expansion, and a `rebuild_models` helper for CLI
  overrides.
* `PromptConfig` — template directory, system messages, slot counts,
  template-stochasticity dictionary, artifact size cap, simplification-
  nudge thresholds, and the `mode_slot_counts` table that drives the
  four-mode prompt assembly (default `exploit: 2/0/0/3, explore:
  0/1/1/1` over the slots top / diverse / inspirations / failed).
* `DatabaseConfig` — `population_size`, `archive_size`, `num_islands`,
  `objectives` (default `[raw_mul_depth, raw_weighted_cost]`),
  `feature_dimensions` (default `[vectorization_ratio,
  rotation_share]`), `pareto_front_max_size = 15`, `hypervolume_ref =
  [20.0, 100000.0]` and the `hypervolume_ref_auto` rescaling option,
  `feature_bins = 10`, `migration_interval`, `migration_rate`,
  `dedup_enabled`, `log_prompts`, and the
  `inspiration_selection_mode = "structural"` / `"random"` toggle.
* `EvaluatorConfig` — `timeout`, `max_retries`, `parallel_evaluations`,
  artifact budgets.
* `EvolutionTraceConfig` — enabled flag, format (`jsonl` only),
  `include_code`, `include_prompts`, buffer size, compress flag.
* `AdaptiveEvolutionConfig` — every adaptive knob: the three layers
  (`i_min`, `i_max`, `ρ`, `ucb_c`, meta thresholds, meta window),
  `temp_min/max`, the offspring-penalty toggle, the split
  `beta_q_base` / `beta_time_base`, `n_candidates_max`, the Phase 2
  stagnation lifecycle (`stagnation_threshold`, `break_basin_window`,
  `stagnation_diagnosis_cooldown`, plus context window sizes), and the
  crossover sigmoid weights `p_crossover_w1/w2/w3` and bias.
* `SkillMemoryConfig` — the optional skill-memory subsystem.
* `Config` — the master container, plus `from_yaml`, `from_dict`,
  `to_dict`, `to_yaml`.

Two pieces of magic are worth flagging:

1. **`${VAR}` environment-variable substitution.** `_resolve_env_var`
   matches the entire string against `^\$\{NAME\}$`, looks up
   `os.environ[NAME]`, and substitutes. Missing variables raise
   `ValueError` rather than silently leaking `None` into a confusing
   401 later.
2. **Legacy-key stripping.** `Config.from_dict` silently drops
   `diff_pattern`, `max_code_length`, `metrics_module`,
   `objective_module` (top level); `embedding_model`,
   `similarity_threshold`, `novelty_llm` (database, retired with
   embedding-novelty); `cascade_evaluation`, `cascade_thresholds`,
   `cascade_stages`, `evaluation_budget`, `llm_feedback` (evaluator,
   removed when the cascade was unified into a single pass);
   `code_length_threshold` (prompt, never wired); `beta_base`
   (adaptive, replaced by `beta_q_base` / `beta_time_base`); and the
   entire `memory:` block (pattern memory removed). Each strip is
   logged as a deprecation note. This is the documented back-compat
   contract.

#### `fhe_evolve/controller.py`

`FHEEvolve` is the orchestrator. Its `__init__` performs setup:
configures root logging, seeds the global RNGs, loads the pluggable
expression validator, constructs the `LLMEnsemble` (mutation,
evaluator, reflection, guidance pools), the `PromptSampler`, the
`ProgramDatabase`, the `Evaluator`, the `EvolutionTracer`, optionally
the `SkillMemory` registry, the `ReflectionEngine`, and the
`StagnationDiagnosisEngine`. Its `run` coroutine:

1. Adds the seed program (running it once through the evaluator so the
   archive starts with a valid Pareto-rank-1 solution and the
   hypervolume reference can be auto-rescaled if so configured).
2. Hydrates from a checkpoint if one is found.
3. Constructs and starts the `ProcessParallelController`.
4. Restores adaptive state from the checkpoint *after* the parallel
   controller is started (the v1 bug being fixed in v2's commit log:
   "Adaptive state restore wired correctly: moved from dead branch in
   `_load_checkpoint` (where parallel_controller is None) to after
   parallel_controller.start() in run()").
5. Drives the iteration loop until `max_iterations` or until the early-
   stopping plateau detector signals.
6. On clean exit, snapshots the database, closes the trace, and stops
   the parallel controller. On SIGINT, finalises in the same order so
   no work is lost.

The controller never edits programs itself — it is a wiring layer.

#### `fhe_evolve/process_parallel.py`

`ProcessParallelController` is the concurrency layer between the main
event loop and the worker pool. It owns:

* `self.executor: ProcessPoolExecutor(num_workers,
  initializer=_worker_init, initargs=(config_dict,
  evaluation_file, parent_env))` — the worker pool.
* The `SerializableResult` dataclass (every field picklable;
  `child_program_dict`, `parent_id`, `crossover_partner_id`, timings,
  `prompt`, `llm_response`, `artifacts`, `iteration`, `error`,
  `target_island`, `parent_island`, `worker_pid`, `worker_name`,
  `inspiration_count`, `llm_seed`, `mutation_type`, `retries_used`,
  `model_used`, `mode_name`, `crossover_donor_island`).
* The per-iteration scatter logic that builds the snapshot dict, the
  gather logic that processes worker results into database admissions,
  the migration cadence (every `migration_interval` generations), the
  dynamic island-spawn check, and the early-stopping plateau detector
  driven by `relative_moqd_delta`.

Three subtleties matter. First, **worker bootstrap is single-shot per
worker process**: `_worker_init` runs once when each worker starts,
replays the parent environment (preserving `OPENAI_API_KEY` and similar
secrets), reconstructs `Config` from its picklable dict, ensures
console logging on Windows where `spawn` does not inherit handlers, and
sets the lazy-load globals to `None`. `_lazy_init_worker_components`
instantiates the `LLMEnsemble`, `PromptSampler`, and `Evaluator` on the
first task; subsequent tasks reuse the singletons.

Second, **per-future timeout is the evaluator timeout plus a 30-second
buffer** (`future.result(timeout=evaluator.timeout + 30)`) — the buffer
is for the worker's own retry loop, which already absorbs the inner
evaluator timeout.

Third, **SIGINT handling is cooperative**: the controller installs a
handler that requests graceful shutdown of the executor, drains
in-flight futures, finalises the database snapshot, and exits. The
controller never kills workers mid-evaluation.

The main loop owns four ancillary state tables that wire Phase-2
diagnosis to the iteration stream: `_iteration_context[iteration]`
(parent id, partner id, mode, donor, prompt info, used to correlate
results with submissions); a per-island ring buffer of recent mutation
triples `(parent_ops, child_ops, ΔMOQD)` capped at 60 entries
(`_record_mutation_for_diagnosis`); a per-island trajectory ring of
the last 30 global MOQD scores (`_record_trajectory_point`); and the
break-basin donor selector (`_select_break_basin_donor`) which runs
`max_min_structural_selection` anchored on the island's best across
the global archive so the donor sits *outside* the stuck basin. When
`adaptive.should_trigger_stagnation_diagnosis(island)` returns `True`
the loop calls `_maybe_fire_stagnation_diagnosis`, which assembles
the metrics-only payload (current best, top-K archive op statistics,
recent mutation triples, best-score trajectory), invokes
`stagnation_engine.diagnose_sync`, and on success calls
`adaptive.begin_break_basin(island, diagnosis.to_dict())`.

The pipeline's failure handling is deliberate and tabulated below.
Each scenario has a recovery path that keeps the evolutionary loop
running.

| Scenario | Handling |
|---|---|
| Reflection times out | `reflect_sync` returns `None`; `record_improvement` falls back to metric-delta only |
| Reflection empty | Lenient parser stuffs the first 200 chars into `transformation` so a hint is still produced |
| Stagnation diagnosis times out | `diagnose_sync` returns `None`; `_maybe_fire_stagnation_diagnosis` skips break-basin; next trigger retries |
| Diagnosis empty | Returns empty `StagnationDiagnosis()`; break-basin still opens (without diagnosis-driven hints) |
| Break-basin donor not found | `in_break_basin = False`; falls back to standard rewrite |
| LLM retries exhausted | Last exception captured; `correctness = 0.0`, `error = "all_retries_failed: …"`; database rejects |
| Future timeout | Cancel best-effort (running tasks complete on their own); iteration marked failed and logged |
| Worker dies | `future.result()` re-raises captured exception; iteration logged failed; pool recycles worker |
| DB-snapshot pickle fails | Exception at submit time; caught and logged; caller skips iteration |
| Early stopping triggered | Detected in per-result loop; `early_stopping_triggered = True`; main loop exits; remaining futures cancelled |

#### `fhe_evolve/database.py`

The `ProgramDatabase` is the centre of v2. Its data structures are:

```python
self.programs:                Dict[program_id, Program]
self.islands:                 List[Set[program_id]]
self.island_feature_maps:     List[Dict[cell_key, List[program_id]]]
self.island_cell_objectives:  List[Dict[cell_key, List[List[float]]]]
self.island_cell_hvs:         List[Dict[cell_key, float]]
self.moqd_score:              float                       # Σ over island_cell_hvs
self.archive:                 Set[program_id]             # global elite set
self._expression_hashes:      List[Set[str]]              # per-island hash sets
self.diversity_cache:         Dict[int, Dict]             # LRU
self.feature_stats:           Dict[dim_name, {min,max,values}]   # adaptive binning
```

The companion `Program` dataclass carries `id` (uuid hex), `code`,
`changes_description`, `language`, `parent_id`, `generation`,
`timestamp`, `iteration_found`, `metrics` (canonical keys
`correctness`, `error`, `error_category`, `raw_mul_depth`,
`raw_weighted_cost`, `vectorization_ratio`, `rotation_share`,
`operation_counts`), and `metadata` (`island`, `migrant`,
`changes_description`).

The `AddProgramResult` dataclass carries three reasons:
`accepted = True, reason = "accepted"` (passed dedup, passed correctness
gate, joined the evolutionary pool); `accepted = False, reason =
"diagnostic_only"` (failed correctness gate; stored only for prompt
context, never enters islands or cells); `accepted = False, reason =
"duplicate_hash"` (already present on the target island's hash set; not
stored at all). It also carries `moqd_before`, `moqd_after`,
`island_idx`, and `expression_hash` so the controller has a clean delta
for the adaptive reward.

The heart of the module is `add_with_status`, a 9-stage admission
pipeline:

1. **Island routing.** Explicit `target_island` overrides the parent's
   `metadata["island"]`, which in turn overrides round-robin via
   `next_island`. The chosen island is stamped into
   `program.metadata["island"]`.
2. **Hash dedup.** Compute `expr_hash = _get_expression_hash(code)`,
   snapshot `moqd_before = self.moqd_score`. If `_is_novel_hash`
   returns `False` the call short-circuits with
   `AddProgramResult(reason="duplicate_hash")`. Otherwise the hash is
   registered on the island. Crucially this happens *before* the
   correctness gate, so failed expressions block their normal form on
   the island.
3. **Universal storage.** `self.programs[id] = program` regardless of
   correctness. This is the AVO dual-layer design: failed programs are
   visible to the prompt sampler as cautionary examples but never
   become parents.
4. **Strict correctness gate.** A program is admitted iff `"error" not
   in metrics` *and* `metrics["correctness"] == 1.0` (strict equality,
   not ≥ 0.99). v2 is *Pareto-only*: a correct program with no
   2-D objective vector is demoted to diagnostic-only, with a warning,
   rather than rescued by a scalar fallback.
5. **MAP-Elites cell update (correct only).** Compute
   `feature_coords` via `_calculate_feature_coords` and the cell key
   via `_feature_coords_to_key`. Snapshot `old_hv =
   island_cell_hvs.get(key, 0.0)`. Three sub-cases follow: a brand-new
   cell is initialised with `[id]` and `[obj_vec]`; an existing cell
   is updated through the MOME-PGX `update_pareto_front` rule with
   `pareto_front_max_size = 15`; programs that the rule evicts on
   crowding are *also* discarded from the island set so they cannot be
   bred again. After the update, `new_hv = hypervolume_2d(post_objs,
   ref)` is recomputed, the cache is updated, and `self.moqd_score +=
   new_hv − old_hv`.
6. **Archive + best-program update.** The accepted program is added to
   `islands[idx]`, `_update_archive` runs NSGA-II eviction at
   `archive_size`, and `_update_best_program` /
   `_update_island_best_program` refresh the cached Pareto-rank-1
   pointers. The adaptive controller is notified via
   `mark_island_population_dirty(island_idx)`.
7. **Population cap.** `_enforce_population_limit(exclude=id)` runs
   NSGA-II worst-first eviction across all programs, protecting the
   global best and the just-added program. This may collapse cells, in
   which case `_rebuild_moqd_cache` re-derives the per-cell HVs.
8. **Persistence.** If `db_path` is set, `_save_program(p)` writes
   `programs/<id>.json`.
9. **Result bracket.** `moqd_after = self.moqd_score` is captured and
   the `AddProgramResult` is returned.

The critical invariant: `accepted = True ⇔ admitted to evolutionary
pool`. Diagnostic-only programs *must not* trigger evolution-tracing,
adaptive-state updates, or early-stopping signals — every downstream
side effect gates on `accepted`.

Two further methods deserve attention. `sample_from_island(island_id,
num_inspirations, ac, alpha)` is the single α-driven sampling path; the
v1 coin-flip between elite and random is gone. If the island is empty
the call falls back to `_sample_random_parent`; otherwise it computes a
multinomial via `_quality_diverse_weights` (see X.5.6) and draws the
parent. Inspirations are either uniform `random.sample` over the rest
of the island, or — when
`config.database.inspiration_selection_mode == "structural"` —
greedy max-min op-count distance from the union of the parent and
already-picked inspirations, forcing the LLM to see structurally
distinct examples.

`sample_crossover_partner(island_idx, parent1, alpha, basin)` branches
on α: when `α > 0.5` it samples a quality-weighted partner from the
same island (`crossover_exploit`); when `α ≤ 0.5` it asks the adaptive
controller to pick a donor island via `select_donor_island`, then runs
greedy max-min structural selection within the donor pool
(`crossover_explore`). Both parents are credited to their respective
home islands.

Persistence rounds the picture out: `save(path, iteration)` writes
`programs/<id>.json` for every program plus a `metadata.json` snapshot
of the island feature maps, cell objectives, archive, best-program
pointers, last iteration, current island, generations, last migration
generation, and feature-stats sliding windows. `load(path)` migrates
the legacy single-id-per-cell format, reconstructs `Program` objects,
re-applies the strict correctness gate so failed programs do not revive,
**replays failed-program hashes too** (keyed by
`program.metadata["island"]`) so warm-restart dedup is symmetric with
live, and rebuilds the MOQD cache from `island_cell_objectives`.

#### `fhe_evolve/adaptive.py`

`AdaptiveController` is the policy layer. It owns the per-island
`IslandState` instances (one EMA `g_t` of squared MOQD-delta, the UCB
accumulators `R_t`, `V_t`, `n_k`, the Phase-2 lifecycle counters
`iterations_since_improvement` / `break_basin_remaining` /
`diagnosis_cooldown` / `active_diagnosis`, the donor accumulators
`R_donor` / `n_donor`, and the lazy crossover-signal caches `_d_k_*`
/ `_delta_k_*`), plus the global counters `total_iterations`,
`_recent_improvements` (a bounded ring at 2× `meta_pattern_window`),
and `_offspring_count_per_island`. Its public surface is a small set of
deterministic functions — `compute_exploration_intensity`,
`compute_alpha`, `compute_adaptive_temperature`, `compute_n_candidates`,
`compute_p_crossover`, `select_mode`, `select_island`,
`select_donor_island`, `update_state`, `record_improvement`,
`get_meta_hints`, the Phase-2 lifecycle (`should_trigger_stagnation_
diagnosis`, `begin_break_basin`, `consume_break_basin_slot`,
`tick_diagnosis_cooldown`), and the dynamic-spawn gate
(`check_global_stagnation`, `check_spawn_stagnation`,
`should_spawn_island`, `spawn_island`).

Persistence is round-trippable: `to_dict` / `load_dict` save and restore
every per-island state, the global counters, the offspring counter, and
the recent-improvements ring. Legacy fields (`last_i_t`, `_meta_hints`,
`_last_meta_iteration`) are tolerated during load and discarded.

#### `fhe_evolve/evaluator.py`

`Evaluator.__init__` loads the user evaluation file via
`importlib.util.spec_from_file_location → module_from_spec →
loader.exec_module`, prepending the harness directory to `sys.path` so
the module can import sibling helpers, and binds the `evaluate` symbol.
The async `evaluate_program(program_code, program_id="")` runs a retry
loop: write the program to a `tempfile.NamedTemporaryFile(suffix=
program_suffix)`; call `_direct_evaluate(temp_path)` which dispatches
the synchronous user function via `loop.run_in_executor` wrapped in
`asyncio.wait_for(timeout=config.timeout)`; normalise the raw return
into an `EvaluationResult` via `_process_evaluation_result`. Timeouts
are *not* retried — they short-circuit to a unified failure dict
`{correctness: 0.0, timeout: True, error_category: "timeout",
execution_time_ms: 0.0}`. Generic exceptions stash the traceback in
`_pending_artifacts`, sleep one second, and retry. A `finally` block
unconditionally `os.unlink`s the temp file. Artifact emission is gated
by the env var `ENABLE_ARTIFACTS` (default `"true"`).

The `get_pending_artifacts(program_id)` method has *pop* semantics:
it retrieves and removes. The worker calls it immediately after
`evaluate_program` so pending artifacts are not duplicated across
iterations.

#### `fhe_evolve/evaluation_result.py`

`EvaluationResult(metrics, artifacts)` enforces the contract that
`metrics` are *raw continuous values, not bin indices* — the database
performs its own binning. Convenience helpers wrap legacy bare-dict
returns (`from_dict`), drop the artifact side-channel for pre-v2
consumers (`to_dict`), and inspect artifact size (`has_artifacts`,
`get_artifact_keys`, `get_artifact_size`, `get_total_artifact_size`).
Typical artifact keys are `"stderr"`, `"traceback"`, `"compile_ir"`,
`"timeout"`, `"failure_stage"`.

#### `fhe_evolve/expression_validator.py`

Defines the pluggable validator type
`ValidateExpressionFn = Callable[[str], Tuple[bool, str]]`. The bundled
`default_validate_expression` checks: non-empty / not whitespace-only;
balanced delimiters via a stack walk over `(`, `[`, `{` openers
(returning `(False, "Mismatched delimiter at position N: expected X
but got Y")` on mismatch and `(False, "Unclosed delimiter(s): ...")`
for trailing); and length ≤ 100 000 characters. The
`load_expression_validator(module_path=None)` helper either returns the
default or imports a user-supplied module and pulls the
`validate_expression` symbol; contract violations raise
`ImportError`/`AttributeError`/`TypeError`.

#### `fhe_evolve/evolution_trace.py`

`EvolutionTrace` is a single-step parent→child record with required
fields (`iteration`, `timestamp`, `parent_id`, `child_id`,
`parent_metrics`, `child_metrics`) and optional code, prompts, diff,
artifacts, lineage metadata, `improvement_delta`, `island_id`,
`generation`. Its `to_dict` omits `None` fields; its
`calculate_improvement` computes per-key child−parent (sign convention:
positive = child larger).

`EvolutionTracer(output_path, format="jsonl", include_code,
include_prompts, enabled, buffer_size=10, compress)` writes one JSONL
record per accepted improvement (or all child events, depending on the
caller) into a file whose extension is `.jsonl` or `.jsonl.gz`. The
disabled fast-path returns immediately. `log_trace` builds the record,
enriches it conditionally, computes the improvement delta, updates
running statistics (improvement counted if any minimised objective
decreased), appends to a buffer, and flushes when the buffer is full.
A `try/except` around the body ensures a malformed trace never breaks
the evolution loop.

The module also offers two offline extractors used by post-hoc
analysis: `extract_evolution_trace_from_checkpoint` walks
`<checkpoint>/programs/*.json` and emits flat parent→child records
sorted by `(iteration, timestamp)`;
`extract_full_lineage_traces` produces per-leaf-program lineage chains
by walking `parent_id` pointers from each leaf back to the seed,
recording each edge with the prompt/response pair as the action and the
per-metric improvement as the reward — an RL-ready training corpus.

#### `fhe_evolve/reflection.py`

`ReflectionEngine` performs a post-improvement *structured insight*
call. Its config exposes `enabled`, `timeout = 15.0`, `max_code_chars
= 4000`, `min_delta_for_reflection = 0.5`, `max_reflections_per_window
= 10`. The system prompt frames the LLM as an "FHE optimization
analyst" and asks for a three-line response: `TRANSFORMATION:`,
`WHY:`, `NEXT:`. Helpers
(`_format_cost_attribution`, `_truncate_code`,
`_build_reflection_user_prompt`, `_parse_reflection_response`) keep the
prompt budget bounded, label-parse out of order, and stuff the first
200 characters of any unparseable response into `transformation` so the
hint pipeline is never starved. The result is a `Reflection` dataclass
with `transformation`, `why_it_helped`, `next_opportunity`,
`raw_response`. `to_hint()` flattens it into a one-liner; `to_dict()`
serialises all four fields. `should_reflect(delta)` short-circuits on
the master switch, the minimum delta, and the per-window rate budget.

#### `fhe_evolve/reflection_stagnation.py`

`StagnationDiagnosisEngine` performs the Phase-2 *pre-recovery*
diagnosis call. Its schema has four lines: `DIAGNOSIS`,
`TARGET_OP_SHIFT`, `FORBIDDEN_PATTERNS`, `SUGGESTED_STRUCTURE`. The
prompt is metrics-only — it never includes full code, only aggregate
statistics. `_summarise_archive_ops` produces the per-op mean and
population stdev across the top-K archive members, zero-padding members
that did not use an op; `_fmt_ops` truncates to 12 ops by absolute
magnitude. The lenient parser tolerates `=` or `:`, surrounding quotes
or braces, trailing prose, and out-of-order labels.
`StagnationDiagnosis.is_empty()` distinguishes a syntactically valid
but semantically empty reply (which opens a break-basin window without
diagnosis-driven hints) from a `None` (timeout/error, which blocks
break-basin entry entirely).

#### `fhe_evolve/logging_utils.py`

Two helpers: `configure_root_logging(level, log_dir)` installs a
console handler and an optional file handler with a fixed format;
`ensure_console_logging()` is the worker-side bootstrap that adds a
console handler if none exists (Windows `spawn` workers do not inherit
handlers from the parent). The reason this is its own module rather
than scattered through the codebase is so cross-process log uniformity
can be reasoned about in one place.

### X.4.2 The LLM stack — `fhe_evolve/llm/`

#### `llm/__init__.py`

The public façade re-exports `LLMInterface`, the OpenAI-compatible
client class, the `LLMEnsemble` class, and the `MutationToolExecutor`
constructor.

#### `llm/base.py`

`LLMInterface` is the abstract contract every backend must satisfy.
Its surface: `generate(messages, **kwargs) → str` for single-shot
generation; `generate_with_context(messages, tools, **kwargs) → (text,
tool_calls)` for tool-calling generation; `generate_n(messages, n,
**kwargs) → List[str]` for batched fan-out. Implementations are free
to add per-backend kwargs (e.g. `seed`, `reasoning_effort`).

#### `llm/openai.py`

The OpenAI-compatible HTTP client. Handles the tool-calling loop
(messages → tool calls → tool results → messages, with a hard cap of
`max_tool_rounds`), retries with linear back-off on transient HTTP
errors, and per-call temperature override via the `temperature_override`
kwarg flowing through `llm_kwargs`. The v2 commit removed the
in-place `model.temperature` mutation in workers — temperature now
flows as a kwarg through `generate_with_context` /
`generate_n_with_context`, with explicit `retry_kwargs` in the
tools-fail-open retry path that strips other kwargs.

Four provider quirks are handled here:

* **Manual mode** (`cfg.llm.manual_mode = True`) routes every model
  through a file-system queue rather than HTTP, supporting
  human-in-the-loop runs and offline LLM proxies. The queue directory
  is injected by `FHEEvolve._setup_manual_mode_queue` at startup.
* **Reasoning-model branch.** Models whose name matches
  `OPENAI_REASONING_MODEL_PREFIXES` (the `o`-series) are dispatched
  through a different request path: `max_completion_tokens` instead of
  `max_tokens`, no `temperature`/`top_p`, and an optional
  `reasoning_effort` parameter.
* **Google AI Studio quirk.** When `api_base` resolves to
  `https://generativelanguage.googleapis.com/v1beta/openai/`, the
  client suppresses the `seed` parameter — AI Studio rejects requests
  that include it.
* **Langfuse instrumentation.** When both `LANGFUSE_PUBLIC_KEY` and
  `LANGFUSE_SECRET_KEY` are set in the environment, every chat
  completion is traced through Langfuse for observability.

#### `llm/ensemble.py`

`LLMEnsemble` wraps a list of `LLMInterface` instances with a weights
vector. `select()` performs a weighted-random draw and returns the
chosen client; the caller invokes `generate_*` on it directly. Four
ensembles are constructed in the controller — for mutation, evaluator,
reflection, and guidance — each potentially distinct so that, for
example, a cheaper model can be used for reflection than for mutation.

#### `llm/mutation_tools.py`

`MutationToolExecutor` is the bridge between the OpenAI tool protocol
and the trusted `veclang_tools` layer. It exposes a single merged tool,
`verify_candidate`, which composes syntax checks (parse + type +
variable safety) with random-semantics testing (substitute random
integers into both parent and child, compare evaluations). The
`OpenAI tool spec builder` produces the JSON schema the OpenAI API
requires; the executor dispatches the LLM's tool calls into the
underlying verifiers and returns their results as tool messages. The
executor enforces the per-tool timeout from `LLMToolsConfig`.

### X.4.3 The prompt subsystem — `fhe_evolve/prompt/`

#### `prompt/__init__.py`

The façade exports `PromptSampler` and `TemplateManager`.

#### `prompt/sampler.py`

The heart of prompt assembly. Given a parent program and the snapshot
dict, the sampler builds the user-facing prompt as a sequence of
sections:

* **Parent section** — full parent code with metrics, in
  single-parent modes; *suppressed* in `break_basin` mode
  (anti-anchoring) and replaced by the donor.
* **Top section** — up to `mode_slot_counts[mode]["top"]` Pareto-front
  programs from the current island, each with its objective vector,
  acting as exploitative anchors.
* **Diverse section** — up to `mode_slot_counts[mode]["diverse"]`
  programs drawn from structurally-distant cells (different
  `vectorization_ratio` × `rotation_share` quadrants) to expose the
  LLM to alternative strategies.
* **Inspirations section** — up to
  `mode_slot_counts[mode]["inspirations"]` additional programs
  selected by the database's `inspiration_selection_mode`.
* **Previous-attempts section** — recent siblings of the parent
  (same parent, different mutations) with their metric deltas.
* **Failed-children section** — up to
  `mode_slot_counts[mode]["failed"]` recent failed children of the
  parent, hard-capped at 800 chars of code and 200 chars of error,
  rendered as cautionary examples.
* **Crossover blocks** — when the mode is one of `crossover_exploit`
  / `crossover_explore`, a regime-specific provenance line ("sibling
  partner from the same island" vs "imported partner from a
  structurally distant donor"), a `## Crossover context` prelude that
  overrides the single-parent framing, and a per-regime guidance
  suffix. A `_crossover_cell_flag` (single-line cell-diff for
  exploit) or `_crossover_cell_context` (multi-line region listing
  for explore) softens the default "stay conservative" framing when
  parents straddle a structural boundary.
* **Meta-hints** — up to `max_meta_hints = 3` one-line hints from the
  meta-pattern miner (Section X.5.9).

The mode-aware slot counts give the explore/exploit dial within a hard
cap of three full code blocks per prompt (parent + 2 others). The
default `exploit: 2/0/0/3` favours two elite anchors plus three
truncated failures (refinement needs structural anchors plus avoidance
signal); the default `explore: 0/1/1/1` favours a structurally distant
pair (synthesis from divergent strategies, minimal noise). Crossover
variants share the base mode's slot table but the rendering path
clamps `inspirations` to ≤ 2 and zeros `diverse` / `failed` for
explore-crossover, since the partner already provides structural
diversity.

The single entry point `build_prompt(...)` runs eight ordered phases:

1. **Resolve mode and crossover.** `is_crossover = bool(partner_code
   and partner_metrics is not None)`; `slot_counts =
   _slot_counts_for_mode(mode)` (returns `None` on validation failure
   to trigger a soft fallback). Crossover overrides clamp the slot
   table — exploit-crossover keeps `top ≤ 1`, zeros `diverse` /
   `inspirations`; explore-crossover zeros all four slots since
   structural diversity is already provided by the partner.
2. **Crossover-time dedup.** Scrub P1 and P2 from the top and
   inspiration lists by id so neither is re-injected as an anchor.
3. **Resolve templates.** User template precedence is `template_key`
   override → `user_template_override` → `full_rewrite_user`. System
   template precedence is override → config-key-as-template-name →
   config literal.
4. **Format individual slots.** `_format_metrics`,
   `_identify_improvement_areas`, `_format_evolution_history`,
   `_render_artifacts`, `_apply_template_variations` (stochastic
   phrase substitution), `_build_comparison_pool` (used by Pareto and
   tertile labels), and `_format_metrics_block` (the parent metric
   panel with `mul_depth`, `weighted_cost`, `pareto`,
   `relative_position`, optional `execution_time`).
5. **Inject feedback.** `evaluation_feedback` is appended to
   `improvement_areas`; meta-hints are appended to `guidance_section`.
6. **Build crossover blocks.** When crossover, `_build_crossover_blocks`
   produces the partner section (metric panel, provenance line, "This
   task has TWO parents" prelude, fenced partner code) plus a regime-
   specific guidance suffix. Explore-crossover adds the structural
   diff and a multi-line cell context with the license to "synthesise
   a novel structure"; exploit-crossover adds a per-metric delta table
   and a one-line cell flag (only when descriptors disagree), with a
   bridge clause when the flag fires.
7. **Render via `str.format`.** All slots are merged into the
   resolved user template.
8. **Splice partner section.** The partner block is anchored on the
   parent's code fence and inserted after its closing fence so the
   parent and partner appear as twin code blocks in the prompt.

The downstream improvement-area reasoning (`_identify_improvement_areas`)
runs in a fixed priority order: vs-previous summary, feature-region
hint, code-too-long nudge (above
`config.suggest_simplification_after_chars = 2000`), large-expression
surgical-edit warning (above 5000 chars, hard-coded because it is
critical), and a `no_specific_guidance` fragment fallback. The
evolution-history block has three sub-sections — previous attempts
(last three reversed), top programs (full code, never just description),
and inspirations (each typed via `_determine_program_type` and
annotated with `_extract_unique_features`, including a cross-cell
descriptor when the inspiration sits in a structurally different
quadrant).

#### `prompt/templates.py`

`TemplateManager` is a thin file-backed registry. It loads
`fhe_evolve/prompts/{defaults,veclang}/` at startup, caches the
templates as strings, and exposes `get(name)` and `render(name,
**context)`. The bundled templates are:

* `system_message.txt` — the role + cost-model primer.
* `evaluator_system_message.txt` — for evaluator/judge calls.
* `full_rewrite_user.txt` — the main mutation user prompt.
* `evolution_history.txt` — the rolled-up history block.
* `top_program.txt`, `inspiration_program.txt` — section item
  templates.
* `previous_attempt.txt` — sibling-attempt rendering.
* `mode_context_exploit.txt`, `mode_context_explore.txt` — mode-
  specific framing.
* `break_basin_user.txt` — the Phase-2 anti-anchoring prompt
  ("MOQD-score progress" wording, donor as anchor, parent hidden).
* `breakthrough_guidance.txt`, `guidance_*.txt` — meta-hint
  rendering.

The fragment library lives in `prompts/fragments.json` and is sampled
at render time when `use_template_stochasticity = True` to vary the
surface form of fixed slots without changing semantics.

### X.4.4 Skill memory — `fhe_evolve/skill_memory/`

The skill-memory subsystem is *optional* and gated by
`SkillMemoryConfig.enabled` (default `False`). When enabled, it
performs *fire-and-forget pattern curation*: at startup, a benchmark
describer writes one `SKILL.md` per benchmark; at iteration time, a
context gate decides whether each skill is relevant; relevant skills
are injected as a markdown block into the mutation prompt; on every
execution-time improvement above a threshold, a curator agent decides
whether to extend an existing skill or create a new one.

* `__init__.py` — public façade.
* `config.py` — `SkillMemoryConfig` knobs (`enabled`,
  `min_improvement_pct`, `timeout`, `window`).
* `models.py` — Pydantic types `SkillMetadata`, `SkillType`,
  `SkillPriority`, `CuratorAction`, `CuratorDecision`,
  `ContextGateDecision`. Pydantic is used here (and only here) because
  the curator agent uses Pydantic-AI structured outputs.
* `benchmark_describer.py` — startup describer that reads the seed
  expression and writes one `SKILL.md` per benchmark with the
  benchmark's salient features.
* `skill_loader.py` — discovers and parses `SKILL.md` files into
  in-memory skill objects.
* `skill_writer.py` — atomic write/append helpers; `create_skill`,
  `append_evidence_to_skill`, `benchmark_skill_path`. Writes go to a
  staging file and `os.rename` into place to avoid partial reads.
* `context_gate.py` — given the current iteration's context (parent
  code, recent failures, mode), decides whether each skill is
  relevant. Implemented as an LLM call with strict timeout.
* `context_provider.py` — `build_context_async` /
  `build_context_sync` assemble the markdown block injected into
  mutation prompts.
* `curator.py` — fire-and-forget Pydantic-AI curator agent triggered
  on `execution_time_ms` improvements, rate-limited per window. The
  agent decides among `CuratorAction.{CREATE, APPEND, IGNORE}` and
  produces a `CuratorDecision`; a `CREATE` writes a new SKILL.md, an
  `APPEND` extends an existing one with the new evidence.

The hypothesis is that *some* mutation patterns are benchmark-stable
and worth pinning into the prompt across iterations (e.g. "for this
benchmark, hoisting the common factor into a `multiply_plain` halved
execution time"). Skill memory makes that pinning explicit, observable,
and editable.

### X.4.5 Utilities — `fhe_evolve/utils/`

#### `utils/__init__.py`

Re-exports the cross-cutting helpers.

#### `utils/async_utils.py`

`gather_with_concurrency(n, *coros)` is the bounded-fan-out wrapper.
`retry_async(coro, retries, delay)` is a thin async retry helper used
by the evaluator and the LLM client. `run_in_executor(func, *args)` is
the pattern used to dispatch synchronous user-evaluator calls into the
default thread pool. `run_sync_with_timeout(func, timeout, *args)`
performs a one-shot synchronous call with hard timeout.

#### `utils/code_utils.py`

`expression_hash(code)` produces a normalised hash of a VecLang
expression. `normalize_expression` strips whitespace and parenthesis
noise so semantically identical expressions hash the same way.
`parse_full_expression(code)` is the pre-evaluation parser used by the
prompt sampler and the validator. `max_min_structural_selection(
candidates, n, anchors)` is the greedy max-min op-count distance
selector used by `sample_crossover_partner` and the structural-
inspiration path.

#### `utils/format_utils.py`

`format_metrics_safe(metrics)` and `format_improvement_safe(parent,
child)` are defensive formatters that tolerate missing keys, NaNs, and
infinities. They exist because metric dicts are user-provided and the
prompt sampler must never crash on a malformed metric.

#### `utils/metrics_utils.py`

`get_objective_vector(metrics, objectives)` extracts the ordered list
of objective values from a metrics dict for Pareto operations — the
single contract surface between the database and the MOQD layer.
`pareto_crowding_sort(programs, objectives)` performs an NSGA-II sort
and is used by `get_best_program` and `get_top_programs` in Pareto mode.
`structural_signature_distance(a, b)` computes the per-op-count
distance between two programs and is used by the crossover and
inspiration selectors.

#### `utils/moqd.py`

The pure-math MOQD layer; no imports of `Program` or
`ProgramDatabase`, testable in isolation. Convention: all objectives
are minimised; `pareto_dominates(a, b)` returns `True` iff
`a[i] ≤ b[i]` for every `i` and `a[i] < b[i]` for at least one `i`
(strict, irreflexive). The reference (nadir) point
`config.hypervolume_ref = [20.0, 100000.0]` is "worse than any expected
solution" on each axis; with `hypervolume_ref_auto = True` the
controller rescales it to `[seed_depth × 1.5, seed_cost × 2.0]` so HV
numbers stay comparable across benchmarks. Top-level functions are:

| Function | Algorithm | Edge cases |
|---|---|---|
| `pareto_dominates(a, b)` | Single pass; tracks `at_least_one_strict` | `False` on equal vectors |
| `non_dominated_sort(points)` | O(n²) with transitive optimisation | Returns indices in construction order |
| `crowding_distance(objs)` | Per-axis sort, endpoints +∞, interior `(next−prev)/(max−min)`, sum across axes | n ≤ 2 → all +∞; degenerate axes skipped |
| `min_crowding_index(objs)` | `argmin` over `crowding_distance` | Two-point set returns 0 |
| `hypervolume_2d(front, ref)` | Filter strictly-dominating, sort by x, sweep rectangles | Empty / non-dominating → 0; defensive width/height ≤ 0 checks |
| `_extract_2d_front(sorted_by_x)` | Keep `y < best_y_seen` while sweeping | Output is x-sorted subset |
| `moqd_score(cell_fronts, ref)` | Sum of `hypervolume_2d` per non-empty cell | Empty cells skip; same point in two cells counts twice (intentional) |
| `relative_moqd_delta(b, a, ε)` | `(a − b) / (|b| + ε)` | Single source of truth shared by adaptive controller and early stopping |
| `global_hypervolume(cell_fronts, ref)` | Concat all cells, non-dominated sort, hypervolume of union | De-duplicated answer to "best trade-off ignoring niche" |
| `update_pareto_front(...)` | MOME-PGX 4-step (reject-dominated → prune-dominated → insert → crowd-evict) | Returns `(new_objs, new_ids, evicted_ids)`; bounded |

#### `utils/trace_export_utils.py`

The on-disk lineage walkers and exporters consumed by
`evolution_trace.py`'s offline extractors. They are split out so the
trace module can stay dependency-free at import time.

### X.4.6 The trusted base — `fhe_evolve/veclang_tools/`

This subpackage is the trusted base layer: every assertion the
evolutionary loop makes about correctness or cost is grounded here.
Mutations cannot bypass it — the prompt sampler and the verifier
require its outputs.

* `__init__.py` — package overview docstring.
* `ast.py` — the `Expr` AST node (variants for `Add`, `Sub`, `Mul`,
  `Neg`, `Const`, `Sym`, `Vec`, `VecAdd`, `VecMul`, `VecMinus`,
  `VecNeg`, `Rotate` (`<<`), `VecAddRot`, `VecMinusRot`, `VecMulRot`)
  and the `to_sexpr` printer.
* `parser.py` — `parse_sexpr(code) → Expr`, with `ParseError` for
  malformed input.
* `semantics.py` — type validation, free-variable collection, an
  env-based interpreter for concrete inputs, and a randomised input
  generator parameterised by min/max value.
* `metrics.py` — the calibrated cost model: `OP_WEIGHTS_CT_CT` and
  `OP_WEIGHTS_PT_CT` (the ciphertext-ciphertext vs plaintext-ciphertext
  multiplication weight tables), `_weighted_cost(expr)` (uses
  `_has_plaintext_operand` to choose the cheaper pt-ct weight when a
  multiplication has a `Const` or `Vec`-of-`Const` operand),
  `vectorization_ratio(expr)` and `rotation_share(expr)` (the two
  structural descriptors), and the multiplicative-depth and rotation-
  count counters. The old single `OP_WEIGHTS` dict survives as an
  alias for `OP_WEIGHTS_CT_CT` for back-compat.
* `normal_form.py` — polynomial encoding for symbolic equivalence,
  with a `SymbolicLimits` budget so adversarially large expressions do
  not blow up memory.
* `contracts.py` — shared dataclasses and protocols (Observation
  contracts, evaluator return types).
* `proof_artifacts.py` — structured artifacts attached to verification
  outcomes (random samples, polynomial encoding, SMT certificates).
* `replay_proof.py` — generates a deterministic replay/proof bundle
  that another process can re-run and check.
* `smt.py` — Z3-backed equivalence for hard cases, with multi-solver
  corroboration when available.
* `verify.py` — top-level orchestration of the proof pipeline:
  *random → symbolic → SMT* (in escalating order of cost). The first
  level that conclusively answers wins.
* `veclang_runner.py` — subprocess driver for the CHEHAB compiler and
  the SEAL-BFV runtime; produces `execution_time_ms` and
  `remaining_noise_budget` from a real end-to-end run.

The architectural point is that the LLM can lie, but `veclang_tools`
cannot: every cost number, every correctness verdict, every
`raw_mul_depth` flows from this layer.

### X.4.7 Top-level files in `fhe-evolve-v2/`

* `evaluate_veclang.py` — the canonical user-evaluator harness. Calls
  `veclang_tools.verify`, `veclang_tools.metrics` (including the
  `vectorization_ratio` and `rotation_share` descriptors), and
  optionally `veclang_tools.veclang_runner` for end-to-end
  measurement.
* `pyproject.toml`, `requirements.txt`, `uv.lock` — packaging.
* `configs/default_config.yaml` — every documented knob (Section X.6).
* `configs/early_stopping_example.yaml`,
  `configs/island_config_example.yaml`,
  `configs/island_examples.yaml` — recipes for common run shapes.
* `docs/MOQD_ARCHITECTURE.md` — the design rationale for the v2
  archive (the source of much of Section X.5).
* `examples/fhe_validator_example.py` — pluggable validator example.
* `scripts/build_unified_dataset.py`,
  `scripts/manual.py`,
  `scripts/visualizer.py` — analytics and dataset-building helpers.
* `tests/` — see Section X.9.

---

## X.5 Cross-cutting algorithmic mechanisms

This section treats the algorithmic mechanisms that span multiple
modules. Each subsection states the hypothesis behind the mechanism,
the algorithm itself, and the invariants it must preserve.

### X.5.1 Per-cell Pareto fronts and the MOME-PGX update rule

**Hypothesis.** A scalar fitness collapses the depth/cost trade-off,
which is the entire point of the FHE optimisation problem. Per-cell
Pareto fronts preserve it; cells partition by structural descriptor,
fronts partition by dominance.

**Algorithm.** Each archive cell stores up to
`pareto_front_max_size = 15` non-dominated solutions. When a candidate
arrives, the MOME-PGX rule
[Janmohamed et al., GECCO 2023] runs
`update_pareto_front(front_objs, front_ids, cand_objs, cand_id,
max_size)`:

1. **Reject-if-dominated.** If any front member dominates the
   candidate, return unchanged.
2. **Prune-dominated.** Remove every front member the candidate
   dominates. Collect the evicted ids.
3. **Insert.** Append the candidate (with a deep-copy of its objective
   vector so caller mutations do not leak into the front).
4. **Crowd-evict.** While `len(front) > max_size`, evict the member
   with the smallest NSGA-II crowding distance (the densest region).
   Boundary points (infinite crowding distance) never evict.

The rule guarantees the front remains internally non-dominated and
bounded. A critical eviction-propagation rule fires too: programs
evicted from the Pareto front by crowding are *also* removed from
`islands[island_idx]`. They remain in `self.programs` (so the prompt
sampler can still cite them as failed/old context) but they are out of
the breeding pool.

### X.5.2 Two objectives, two descriptors — and why exactly two of each

**Hypothesis.** With two objectives the Pareto front is a curve
(small, strong selection pressure). With three or more it becomes a
surface — almost everything is non-dominated, selection pressure
collapses. Conversely, with too few descriptors the archive collapses
into one cell; with too many the descriptor space becomes too sparse to
exploit.

**Choice.** Objectives:

* `raw_mul_depth` — multiplicative chain length, the strongest single
  predictor of latency.
* `raw_weighted_cost` — calibrated execution-cost proxy under the
  corrected ct-ct / pt-ct weights.

Descriptors:

* `vectorization_ratio = vec_ops / total_ops` ∈ [0, 1] — scalar vs
  SIMD strategy.
* `rotation_share = rotation_ops / total_ops` ∈ [0, 1] — data-movement
  intensity.

The descriptors together carve four meaningful quadrants — pure
scalar, scalar with explicit moves, SIMD aligned, SIMD with heavy
shuffles — each a structurally distinct strategy that can host its
own Pareto front.

### X.5.3 Hypervolume, MOQD-score, global hypervolume, and `relative_moqd_delta`

**Hypothesis.** The right scalar reward for an evolutionary step is
*how much the union of all Pareto fronts moved*. Hypervolume captures
that; sum-of-cell-hypervolumes generalises it to the MAP-Elites
setting.

**Definitions.**

* **Hypervolume (2-D)** of a Pareto front *F* with reference point
  *r* is the area dominated by *F* and bounded above by *r*. Computed
  in O(|F| log |F|) by sorting by *x*, extracting the staircase
  front, and sweeping rectangles
  `(x_{i+1} − x_i) × (r.y − y_i)`.
* **MOQD-score** is the sum of hypervolumes over non-empty cells.
  Rewards both *coverage* (filling more cells) and *quality*
  (improving fronts within cells). Cells that share a Pareto-rank-1
  point both count it (intentional — niche credit).
* **Global hypervolume** is the hypervolume of the *union* of all
  fronts after a non-dominated sort. De-duplicated answer to "best
  trade-off ignoring niche".
* **`relative_moqd_delta(before, after, ε)`** is
  `(after − before) / (|before| + ε)`. The single source of truth for
  the evolutionary reward — used identically by
  `AdaptiveController.update_state` and by the early-stopping plateau
  detector.

**Update is incremental.** `add_with_status` performs *exactly one*
`hypervolume_2d` call per insertion: it caches `old_hv =
island_cell_hvs.get(key, 0.0)`, updates the front, computes
`new_hv = hypervolume_2d(post_objs, ref)`, and increments
`moqd_score += new_hv − old_hv`. This avoids the O(cells × front × log
front) full recompute that a naïve implementation would require.
`_rebuild_moqd_cache` is called only on warm restart and on population-
cap eviction.

### X.5.4 Island MAP-Elites with hash dedup, ring migration, dynamic spawning

**Hypothesis.** Independent sub-populations preserve heterogeneous
strategies that a single archive would homogenise. Periodic ring
migration spreads global progress without erasing local strategies.
Dynamic spawning provides a last-resort escape from a globally
stagnant archive.

**Implementation.**

* **Islands.** `num_islands` (default 4) `Set[program_id]` partitions
  of the population. Each island has its own MAP-Elites archive
  (`island_feature_maps[i]`, `island_cell_objectives[i]`,
  `island_cell_hvs[i]`).
* **Hash dedup.** Per-island `_expression_hashes` set; a program is
  rejected as `duplicate_hash` if its normalised expression hash is
  already on its target island. Cross-island migration uses fresh
  UUIDs so the same expression *can* exist on multiple islands —
  a deliberate asymmetry. Failed programs' hashes are *also*
  registered, both live (in stage 2 of `add_with_status`) and on
  restart (in `database.load`'s second-pass replay), so blocked
  failures stay blocked symmetrically across restarts.
* **Migration.** Every `migration_interval` (default 10) generations,
  `migrate_programs` selects `floor(migration_rate × |island|)`
  top programs from each island and copies them to the next island in
  a ring, marking them with `metadata["migrant"] = True`.
* **Dynamic spawning.** When `check_spawn_stagnation()` reports that
  every island's `g_t` is below `stagnation_spawn_threshold = 0.02`
  *and* `num_islands < max_islands` *and* `total_iterations ≥ 5 ×
  num_islands`, `spawn_island` adds a new island with empty archive,
  empty hash set, and `n_k = 0` — the UCB1 bandit will force-visit
  it on its next call.

### X.5.5 UCB1 island selection

**Hypothesis.** Islands differ in marginal returns at any given
moment. A bandit that maximises long-run reward while occasionally
exploring under-visited islands is the principled choice; UCB1 is the
canonical low-variance instance.

**Algorithm.** Three counters per island: `R_t` (decayed cumulative
reward), `V_t` (decayed visit count), `n_k` (raw visit count for the
exploration bonus). One global counter `total_iterations`.

```python
def select_island() -> int:
    total_iterations += 1
    if any island has n_k == 0:
        return next unvisited
    return argmax_k [ R_k / max(V_k, ε) +
                      ucb_c * sqrt(ln(total_iterations) / max(n_k, 1)) ]
```

`total_iterations` increments *before* the formula so iteration 1 has
`N = 1` and the exploration bonus is zero — selection on iteration 1
is purely empirical-mean based, which only kicks in once every island
has been force-visited.

### X.5.6 Adaptive crossover — α × p_cross dispatch

**Hypothesis.** The exploration/exploitation dial and the crossover/
single-parent dial are *orthogonal* signals. The first depends on
how much progress the island has made recently; the second depends on
internal diversity, inter-island divergence, and plateau length. v2
makes them independent.

**Three knobs.**

* **Exploration intensity `Iₜ`** (per island, AdaEvolve Eq. 3):

  ```
  I_t = i_min + (i_max − i_min) / (1 + sqrt(g_t + ε))
  ```

  with `g_t` an EMA of *squared* MOQD-deltas. High `g_t` (productive)
  ⇒ small denominator ⇒ `I_t ≈ i_min` (exploit). Low `g_t` (stagnant)
  ⇒ denominator ≈ 1 ⇒ `I_t ≈ i_max` (explore).

  α is the linear remapping: `α = 1 − (I_t − i_min)/(i_max − i_min)`.
  α = 1 is full exploit (I_t at the floor), α = 0 is full explore.

* **Crossover probability `p_cross`** (sigmoid, AdaEvolve-style):

  ```
  p_cross = σ(w1·(1 − D_k) + w2·Δ_norm + w3·plateau_norm − bias)
  ```

  where `D_k` is the raw internal-island diversity (mean pairwise
  structural distance, in [0, 1]), `Δ_norm = Δ_k / (Δ_max + ε)` is
  the self-calibrated inter-island divergence, and `plateau_norm` is
  the normalised iterations-since-improvement. Defaults `w1 = w2 =
  1.0`, `w3 = 0.5`, `bias = 3.3`. The bias is calibrated so that at
  a representative neutral state (`D_k ≈ 0.3`, `Δ_norm ≈ 0.6`,
  `plateau_norm ≈ 0.5`) the unbiased argument is ≈ 1.55 and the
  sigmoid evaluates to ≈ 0.15 — *crossover is a triggered escape mode,
  not the default*.

* **Four-mode dispatch.** `select_mode` rolls a uniform draw against
  `p_cross`, then branches on α:

  | Crossover? | α > 0.5 | α ≤ 0.5 |
  |---|---|---|
  | No | `exploit` | `explore` |
  | Yes | `crossover_exploit` | `crossover_explore` |

  The boundary convention `α = 0.5` routes to `crossover_explore` /
  `explore` (documented explicitly in the code).

* **Partner sampling.** `crossover_exploit` draws the partner from
  the same island, quality-weighted; `crossover_explore` asks
  `select_donor_island` for a structurally distant donor and then
  picks the most distant member by `max_min_structural_selection`.
  If the donor selector returns `None`, the controller defensively
  *downgrades* the mode to `exploit`/`explore` and logs an error,
  rather than producing an uncrossovered crossover.

* **Caches.** `D_k`, `Δ_k`, and `Δ_max` are lazy caches with
  database-driven dirty flags (`mark_island_population_dirty`,
  `mark_island_best_dirty`); they depend only on the population, not
  on every iteration's reward, so they need not recompute every call.

* **Donor accounting.** A separate per-island `R_donor` / `n_donor`
  pair, updated *only* on `crossover_explore` wins as

  ```
  R_donor = ρ·R_donor + γ_donor·δ      (γ_donor = 0.3)
  n_donor = ρ·n_donor + 1
  ```

  Stable EMA ratio `R_donor / (n_donor + ε)` is `donor_quality`. v2
  decays `n_donor` symmetrically with `R_donor` (v1 used a lifetime
  count that collapsed to zero); the donor accounting *never* touches
  UCB's `R_t` / `V_t` / `n_k`.

* **Offspring penalty (ShinkaEvolve).** Per-island
  `offspring_count[island_idx][program_id]` increments on every birth
  in which `program_id` was either parent. Both crossover parents are
  credited to their respective home islands. The parent-selection
  weight is multiplied by `1 / (1 + offspring_count[pid])`, preventing
  any one program from dominating reproduction.

* **Independent β bases.** v1 used a single `beta_base`; v2 splits it
  into `beta_q_base` (IQR-normalised quality softmax, range
  ~[−2.5, 2.5]) and `beta_time_base` (raw log-time deviation, range
  ~[−3.5, 3.5]). With a single base the time term was ~3× more
  aggressive than the quality term. Both default to 0.5 so initial
  behaviour matches the symmetric v1 calibration.

The full per-candidate weight built by `_quality_diverse_weights` is

```
quality_scaled   = β_q    · α    · (HV_contribution(c) − q_med) / q_spread
time_penalty     = β_time · α    · (log(t_c)            − median_log)
diversity_scaled = (1 − α)       · structural_distance(c, basin)
weight           = exp(quality_scaled + time_penalty + diversity_scaled)
                 · 1 / (1 + offspring_count(c, island_idx))      # if penalty enabled
```

normalised across candidates to a multinomial. The `g_t` EMA itself
is the squared MOQD-delta, `g_t = ρ · g_t + (1 − ρ) · δ²` on
improvement and `g_t = ρ · g_t` on no-progress; squaring makes large
breakthroughs persist (their effect on `Iₜ` decays over many
iterations) and tiny micro-improvements barely budge it. With
`ρ = 0.92` the half-life under pure decay is `log(0.5) / log(0.92)
≈ 8` iterations.

### X.5.7 N-candidates schedule and the tools-by-N gate

**Hypothesis.** Exploit benefits from a single deeply-considered
candidate; explore benefits from fan-out. Tool calling is high-cost
per candidate; for high N, batched `n=N` without tools is cheaper.

**Algorithm.**

```
N = round(1 + (1 − α) · (n_candidates_max − 1)),  N ∈ [1, n_candidates_max]
```

α = 1 ⇒ N = 1 (exploit collapses); α = 0 ⇒ N = `n_candidates_max`
(explore fans out); balanced ⇒ `(1 + N_max) / 2`. Workers re-clamp to
`[1, 16]` defensively.

**Tools-by-N gate.** `LLMToolsConfig.max_n_for_tools` (default 2)
caps N for which tools are enabled. For N ≤ 2 the worker calls
`generate_with_context(..., tools=[verify_candidate])`; for N ∈ {3, 4}
the worker drops the `tools` parameter and uses the batched `n=N`
API path. Post-generation validation (parser + evaluator) still runs
on every candidate. The trade-off is per-candidate self-verification
vs one cheap LLM call.

### X.5.8 Break-basin lifecycle (Phase 2)

**Hypothesis.** A long single-parent plateau is evidence that the
local basin is exhausted. The cheapest escape is to *anti-anchor* the
LLM — hide the parent, replace it with a structurally distant donor,
and feed the LLM a metrics-only diagnosis pointing at which operations
to shift, which patterns to forbid, and what overall structure to
target.

**State.** Per-island counters
`iterations_since_improvement`, `break_basin_remaining`,
`diagnosis_cooldown`, `active_diagnosis`. Three thresholds:
`stagnation_threshold = 30` (iterations without improvement before
diagnosis fires), `break_basin_window = 20` (iterations spent in
break-basin mode after a diagnosis), `stagnation_diagnosis_cooldown
= 40` (mandatory cool-down before another diagnosis can fire).

**Lifecycle.**

1. `update_state` increments `iterations_since_improvement` on every
   non-improving iteration; clears it (and `diagnosis_cooldown`) on
   improvement; *does not* cancel `break_basin_remaining`.
2. `should_trigger_stagnation_diagnosis(island_idx)` returns `True`
   iff the master switch is on, `break_basin_remaining == 0`,
   `diagnosis_cooldown == 0`, and `iterations_since_improvement ≥
   stagnation_threshold`.
3. The controller calls `StagnationDiagnosisEngine.diagnose_async`
   with metrics-only context (top-K archive op statistics, recent
   mutation triples, best-score trajectory). On `None` (timeout/
   error) the call is a no-op. On a parseable response (possibly
   empty) `begin_break_basin(island_idx, diagnosis)` sets
   `break_basin_remaining = break_basin_window` and stores the
   diagnosis as `active_diagnosis`.
4. While `break_basin_remaining > 0` the prompt sampler routes
   through `build_break_basin_prompt`, which hides the parent, uses
   a structurally distant donor as anchor (chosen via
   `_select_break_basin_donor`), and renders with
   `break_basin_user.txt`. `consume_break_basin_slot(island_idx)`
   decrements the counter every iteration; on hitting zero it arms
   `diagnosis_cooldown` and clears `active_diagnosis`.
5. While `diagnosis_cooldown > 0` no new diagnosis fires;
   `tick_diagnosis_cooldown` decrements it.

This gives the system a bounded, observable mechanism for escaping
deep local basins without abandoning the rest of the population.

### X.5.9 Reflection vs. stagnation diagnosis — two complementary loops

The two LLM-side loops differ in trigger, payload, and consumer:

| Property | `ReflectionEngine` | `StagnationDiagnosisEngine` |
|---|---|---|
| Trigger | After an accepted improvement above `reflection_min_delta` | After `stagnation_threshold` non-improving iterations |
| Payload | Parent + child *full code* + metrics + delta | *Metrics only* — top-K archive op stats, recent mutation triples, best-score trajectory |
| Schema | `TRANSFORMATION` / `WHY` / `NEXT` | `DIAGNOSIS` / `TARGET_OP_SHIFT` / `FORBIDDEN_PATTERNS` / `SUGGESTED_STRUCTURE` |
| Consumer | Meta-hint pipeline (Section X.5.10) | Break-basin prompt (Section X.5.8) |
| Rate limit | `reflection_max_per_window` per `meta_pattern_window` | One per `stagnation_diagnosis_cooldown` per island |
| Timeout | 15 s (default) | 30 s (default) |

Both engines parse leniently (out-of-order labels, surrounding quotes,
trailing prose) and fall back to pinning the raw response into the
first field rather than raising — the evolutionary loop must never
break on a malformed reflection.

### X.5.10 Meta-hint pipeline

**Hypothesis.** Patterns in *recent improvements* — which metrics
were dropped, which trade-offs paid off — are signal the LLM can use
even without per-iteration reflection. A small ring buffer of recent
improvements supports a cheap pattern miner.

**Implementation.** `record_improvement` appends a record
`{island, delta, description, reflection, metric_deltas, …}` to
`_recent_improvements` whenever `add_with_status` returns `accepted=
True` with non-zero `relative_moqd_delta`. The ring is bounded at
`2 × meta_pattern_window`. `get_meta_hints()` produces up to
`max_meta_hints = 3` hints:

1. **Top reflections.** The three highest-delta `reflection.to_hint()`
   strings.
2. **Metric correlations.** For each minimised metric, the rate at
   which it dropped on improvements; ≥ 50 % triggers a hint
   "Reducing {metric} correlated with improvement in {rate}%".
3. **Trade-off patterns.** Rates at which a metric *increased* yet
   net MOQD increased; ≥ 40 % triggers a hint.

Fewer than three recent improvements ⇒ skip metrics 2 and 3.

### X.5.11 Evaluator failure schema unification

v2 unifies the three failure paths to a single schema
`{correctness: 0.0, error: <str>, error_category: <str>}`. The
`error_category` vocabulary is `timeout / compiler / parse` from the
evaluator layer plus `type / semantic / noise` from the user
evaluator. Strict-Pareto admission gates on `"error" not in metrics
AND correctness == 1.0`, so a unified schema is enough — no scalar
fallback survives.

### X.5.12 Warm-restart hash symmetry

Live and warm-restart paths both register failed-program hashes.
Without this symmetry, restarting a run would unblock failures that
the live run had explicitly suppressed, leading to ping-pong on the
same dead expressions. `database.load` therefore performs a two-stage
hash rebuild: stage 1 rebuilds live members' hashes from
`_reconstruct_islands`; stage 2 walks `self.programs` and registers
any failed program's hash on `program.metadata["island"]`. Cross-
island migration uses fresh UUIDs so the same expression can exist on
multiple islands — the asymmetry is deliberate.

### X.5.12a Database ↔ adaptive controller interaction

The database and the adaptive controller talk through a small
back-reference and three lazy caches. The interaction surface is:

| Direction | Call site | Effect |
|---|---|---|
| DB → AC | `add_with_status` after island change | `mark_island_population_dirty(island_idx)` invalidates the `D_k` cache |
| DB → AC | `_quality_diverse_weights` | `offspring_count(pid, island_idx)` discounts heavily-used parents |
| DB → AC | `sample_crossover_partner` | `select_donor_island(...)` for the `crossover_explore` partner-2 branch |
| AC → DB | `sample_from_island` | `α = compute_alpha(island_id)` parameterises sampling |
| AC ← DB | `_update_island_best_program` | sets `_delta_max_dirty = True` so the inter-island-divergence cache is recomputed |

The reward signal `relative_moqd_delta` is the *only* shared scalar:
both the adaptive controller's reward update and the early-stopping
plateau detector read it from `utils/moqd.py` directly. The two paths
must not diverge.

### X.5.13 Skill memory — fire-and-forget pattern curation

When `SkillMemoryConfig.enabled = True`, the controller spawns the
benchmark describer at startup (one `SKILL.md` per benchmark). At
iteration time, `context_provider.build_context_async` runs the
context gate against each candidate skill and assembles the surviving
skills as a markdown block injected into the mutation prompt. On every
accepted improvement whose `execution_time_ms` delta exceeds
`min_improvement_pct`, the curator agent (Pydantic-AI) is fired in
the background; its `CuratorDecision` either creates a new
`SKILL.md`, appends evidence to an existing one, or ignores the event.
Rate-limiting is per `window`. The agent's failure is non-blocking —
the evolutionary loop never waits on it.

---

## X.6 Configuration surface

`configs/default_config.yaml` is the canonical reference. Every knob
hydrates a dataclass field via `Config.from_dict`, with `dacite` doing
the type-cast. The walk below mirrors the YAML's section ordering.

**Top-level (`Config`).**

| Key | Default | Purpose |
|---|---|---|
| `max_iterations` | 100 | Total generations before clean exit |
| `checkpoint_interval` | 10 | Iterations between database snapshots |
| `log_level` | "INFO" | Standard `logging` level |
| `language` | "veclang" | Selects prompt templates and validator |
| `file_suffix` | ".vec" | Serialised-program extension |
| `max_expression_length` | 100000 | Pre-evaluation length cap |
| `expression_validator_module` | `null` | Pluggable validator path |
| `random_seed` | 42 | Global RNG seed |
| `early_stopping_patience` | `null` | Iterations of MOQD plateau before halt |
| `convergence_threshold` | 0.001 | Relative MOQD-delta below which an iteration counts toward patience |
| `max_tasks_per_child` | `null` | Worker recycle threshold |

**`llm:` (`LLMConfig` + nested `LLMModelConfig`, `LLMToolsConfig`).**
The `models:` and `evaluator_models:` lists each contain one or more
model dicts with `name`, `weight`, optional per-model overrides.
`${OPENAI_API_KEY}`-style placeholders in `api_key` are resolved at
load time. `tools:` exposes the tool master switch, the per-tool
timeout, the `max_n_for_tools` gate (default 2), and the random-
semantics sub-config (`trials = 24`, `min_value = -16`, `max_value =
16`, `max_failures_reported = 3`, `default_min_pass_rate = 1.0`).

**`prompt:` (`PromptConfig`).** `template_dir` (relative to the YAML
file's directory by `from_yaml`'s normalisation step), `system_message`,
`num_top_programs` (3), `num_diverse_programs` (2),
`use_template_stochasticity` (true), `template_variations` (the
`optimization_focus` slot pool of six phrasings),
`max_artifact_bytes` (32 KiB), `artifact_security_filter` (true),
`suggest_simplification_after_chars` (10 000),
`include_changes_under_chars` (500),
`concise_implementation_max_lines` (10),
`comprehensive_implementation_min_lines` (50). The
`mode_slot_counts` table (default `exploit: 2/0/0/3, explore:
0/1/1/1`) is the single key behind the four-mode prompt assembly.

**`database:` (`DatabaseConfig`).** `population_size` (200),
`archive_size` (50), `num_islands` (4), `feature_dimensions` (default
`[vectorization_ratio, rotation_share]` per the MOQD design;
default_config.yaml ships the four-axis legacy form for back-compat
with old benchmarks), `feature_bins` (10), `elite_selection_ratio`
(0.3), `migration_interval` (10), `migration_rate` (0.1),
`dedup_enabled` (true), `db_path` (null = in-memory),
`log_prompts` (true), `cleanup_old_artifacts` (true),
`artifact_retention_days` (7), `hypervolume_ref_auto` (true),
`hypervolume_ref_auto_factors` ([1.5, 2.0]).

**`evaluator:` (`EvaluatorConfig`).** `parallel_evaluations` (4),
`timeout` (300 s), `max_retries` (3), `enable_artifacts` (true),
`max_artifact_storage` (100 MiB).

**`adaptive:` (`AdaptiveEvolutionConfig`).** Every adaptive knob
documented in Section X.5: `i_min` (0.10), `i_max` (0.70), `rho` (0.92),
`epsilon` (1e-8), `ucb_c` (`sqrt(2)`), `stagnation_spawn_threshold`
(0.02), `max_islands` (8), `meta_stagnation_threshold` (0.12),
`meta_pattern_window` (50), `max_meta_hints` (3),
`max_retries_on_parse_fail` (2), `temp_min` (0.4), `temp_max` (1.0),
`offspring_penalty_enabled` (true), `beta_q_base` (0.5),
`beta_time_base` (0.5), `n_candidates_max` (4),
`reflection_enabled` (true), `reflection_timeout` (15.0),
`reflection_min_delta` (0.5), `reflection_max_per_window` (10),
`stagnation_diagnosis_enabled` (true in default,
`AdaptiveEvolutionConfig` default `False` — the YAML ships it on),
`stagnation_threshold` (30), `break_basin_window` (20),
`stagnation_diagnosis_cooldown` (40),
`stagnation_diagnosis_timeout` (30.0),
`stagnation_diagnosis_max_tokens` (600),
`stagnation_top_archive_window` (20),
`stagnation_mutation_window` (20),
`stagnation_trajectory_window` (30), `plateau_threshold` (30),
`p_crossover_w1/w2/w3` (1.0/1.0/0.5), `p_crossover_bias` (3.3),
`gamma_donor` (0.3).

**`evolution_trace:` (`EvolutionTraceConfig`).** `enabled` (true,
on by default in v2), `format` (`"jsonl"`), `output_path` (null →
derive), `include_code` (true), `include_prompts` (false),
`buffer_size` (100), `compress` (false).

**Legacy keys silently stripped.** Top-level: `diff_pattern`,
`max_code_length`, `metrics_module`, `objective_module`. `database.*`:
`embedding_model`, `similarity_threshold`, `novelty_llm`. `evaluator.*`:
`cascade_evaluation`, `cascade_thresholds`, `cascade_stages`,
`evaluation_budget`, `llm_feedback`. `prompt.*`:
`code_length_threshold`. `adaptive.*`: `beta_base`. Top-level entire
block: `memory:` (pattern memory, removed). Each strip is logged as
a deprecation note but does not fail loading.

The recipe configs in `configs/`
(`early_stopping_example.yaml`, `island_config_example.yaml`,
`island_examples.yaml`) override the defaults for a few representative
deployment scenarios; the README in the same directory documents which
recipe targets which workload.

---

## X.7 Verification and the trusted base layer

The LLM is, in `fhe-evolve-v2`, a *mutation operator with strong
priors*; every assertion the system makes about correctness or cost is
ultimately grounded in `veclang_tools/`. Verification runs in a
*random → symbolic → SMT* pipeline ordered by cost.

1. **Random equivalence (mutation-time, optional).** When the LLM
   tool subsystem is enabled, the `verify_candidate` tool generates
   `trials = 24` random integer environments via
   `semantics.py`'s randomised input generator; values are drawn from
   `[min_value, max_value]` (default `[-16, 16]`); both parent and
   child are evaluated; outputs must agree on every trial
   (`default_min_pass_rate = 1.0`). Failures are echoed back to the
   LLM (cap `max_failures_reported = 3`) so it can reason about the
   counterexample. This is fast but not sound — a random pass means
   the candidate is *probably* equivalent.

2. **Symbolic equivalence (post-evaluation).**
   `normal_form.py` encodes both expressions as polynomials in their
   free symbols and checks term-by-term equality with a
   `SymbolicLimits` budget so adversarially large inputs cannot blow
   up memory. Sound for polynomial expressions; the FHE algebra is
   polynomial, so this typically suffices.

3. **SMT equivalence (hard cases).** When the polynomial encoding is
   inconclusive (e.g. divisions disguised inside `Const` terms), the
   pipeline escalates to `smt.py`'s Z3 backend, optionally with
   multi-solver corroboration. Sound and complete on the decidable
   fragment; potentially slow.

4. **End-to-end measurement.** Once equivalence is established,
   `veclang_runner.py` drives the CHEHAB compiler and the SEAL-BFV
   runtime in a subprocess to obtain `execution_time_ms` and
   `remaining_noise_budget`. These are the *real* numbers the
   evaluator emits alongside the static metrics from `metrics.py`.

5. **Replay-proof bundle.** `replay_proof.py` produces a
   tamper-evident bundle (parent code, child code, the full trace of
   random tests passed, the polynomial certificate, the SMT
   certificate when invoked, the runner output) keyed by an
   expression hash. Another process can re-run the bundle and verify
   bit-identical results, supporting reproducibility audits and
   third-party scrutiny.

Two architectural points follow. First, the LLM never reaches the
correctness verdict directly — it can call `verify_candidate` for
pre-emission feedback, but the *post-evaluation* verifier is the
authority that admits a candidate to the database. Second, the
`metrics.py` cost model is the single, calibrated source of
`raw_weighted_cost`, `raw_mul_depth`, `vectorization_ratio`, and
`rotation_share`; the database never recomputes these — it only
*reads* them. The corrected ct-ct vs pt-ct weights, the removed
rotation-amount surcharge, and the matching rotation costs (`<<: 150`,
`VecAddRot: 151`, `VecMulRot: 350` ct-ct / 165 pt-ct) all live here.

---

## X.8 Observability and persistence

### X.8.1 Evolution trace

The `EvolutionTracer` records (state, action, reward) transitions at
the granularity of one record per accepted child. Each record is
either a JSONL row, a single JSON document at run end, or a Parquet
row group, depending on `format`. With `include_code = True` the
record contains both VecLang strings; with `include_prompts = True`
it also contains the system + user messages and the LLM raw response.
The result is an RL-ready training corpus: every record is one (s, a,
r) tuple where s = parent + sampled context, a = LLM response, r =
metric improvement.

Two offline extractors produce derived datasets without re-running:

* `extract_evolution_trace_from_checkpoint(<checkpoint>)` walks
  `programs/*.json`, builds the flat parent→child trace records, and
  sorts by `(iteration, timestamp)`.
* `extract_full_lineage_traces(<checkpoint>)` walks `parent_id`
  pointers from each leaf back to the seed, then walks down recording
  each edge with the prompt/response pair as the action and the
  per-metric improvement as the reward, filtering lineages with zero
  improvements and sorting descending by depth.

### X.8.2 Database persistence

`db_path/` holds:

```
db_path/
  metadata.json                         # archive snapshot
  programs/
    <program_id>.json                   # one per program ever seen
  artifacts/
    <program_id>/...                    # spilled artifacts
```

`metadata.json` snapshots the island feature maps (cell → list of
program ids), the parallel cell objective vectors, the per-island
sets, the global archive, the best-program pointers, the last
iteration, the round-robin pointer, the per-island generations, the
last migration generation, and the feature-stats sliding windows.
Per-program JSON carries `id`, `code`, `parent_id`, `generation`,
`metrics`, `metadata` (including the program's island), and optionally
`prompts` (system + user + response) and `artifacts` (paths or
inline blobs). The format is JSON-only; v2 dropped SQLite to keep
the on-disk artefact human-readable and grep-friendly.

### X.8.3 Checkpoint resume semantics

`database.load(path)` is the single source of truth for warm restart.
It migrates the legacy `Dict[str, str]` per-cell format to the new
`Dict[str, List[str]]`, reconstructs `Program` objects, re-applies
the strict correctness gate (`_reconstruct_islands`), rebuilds hash
sets in two stages so warm-restart dedup is symmetric with live
(stage 1: live members' hashes; stage 2: failed programs' hashes
keyed by `program.metadata["island"]`), and rebuilds the MOQD cache
from `island_cell_objectives`. The controller separately restores
adaptive state via `AdaptiveController.load_dict` *after* the
parallel controller has started — a v2 fix for a v1 bug where the
restore lived in a dead branch.

---

## X.9 Test invariants

The test suite in `tests/` (over fifty files) is best read as a
collection of *invariants pinned in place*. The clusters below name
the invariant rather than the file.

* **Pareto admission and dominance** —
  `test_database.py`, `test_database_cleanup.py`,
  `test_grid_stability.py`. Pin: a candidate enters a cell iff it is
  not dominated; the front size never exceeds
  `pareto_front_max_size`; crowding-evicted programs leave the island
  set; MOQD-score equals the sum of per-cell hypervolumes after every
  add.
* **Island isolation and round-robin** —
  `test_island_isolation.py`, `test_island_tracking.py`,
  `test_island_child_placement.py`,
  `test_island_parent_consistency.py`,
  `test_iteration_counting.py`. Pin: a program's `metadata["island"]`
  never crosses an island boundary outside migration; round-robin
  selection respects per-island generations; iteration counting is
  monotonic.
* **Migration without duplicates** —
  `test_island_migration.py`, `test_migration_no_duplicates.py`. Pin:
  ring migration emits exactly `floor(rate × |island|)` migrants per
  cycle; migrants get fresh UUIDs and the `migrant=True` metadata; no
  migrant lands on the same island twice in one cycle.
* **MAP-Elites features** —
  `test_map_elites_features.py`,
  `test_feature_stats_persistence.py`. Pin: feature coordinates round-
  trip through `_calculate_feature_coords` /
  `_feature_coords_to_key`; sliding-window feature stats survive a
  save/load cycle.
* **Checkpoint resume** —
  `test_checkpoint_resume.py`. Pin: a run interrupted at iteration N
  and resumed produces the same MOQD-score and the same set of
  failed-hash blocks as if it had run continuously.
* **Prompt sampling** —
  `test_prompt_sampler.py`,
  `test_prompt_sampler_comprehensive.py`,
  `test_mode_aware_slots.py`,
  `test_structural_inspirations.py`,
  `test_structural_distance.py`,
  `test_failed_children_slot.py`. Pin: per-mode slot counts are
  honoured; structural inspirations are deduplicated against parent
  and previously-picked; failed children honour the per-failure
  800/200 char caps.
* **Crossover redesign** —
  `test_crossover_redesign.py`. Pin: `α > 0.5` ⇒ same-island
  partner, `α ≤ 0.5` ⇒ donor-island partner; partner-`None` falls
  back to the singleton mode; both parents credited to their home
  islands' offspring counters.
* **Evaluator timeout and failure schema** —
  `test_evaluator_timeout.py`, `test_artifacts.py`,
  `test_artifacts_integration.py`,
  `test_snapshot_artifacts_limit.py`. Pin: timeouts produce the
  unified failure dict; pending artifacts have pop semantics; snapshot
  artifact storage respects the configured cap.
* **LLM ensemble and tools** —
  `test_llm_ensemble.py`, `test_llm_config_optional_params.py`,
  `test_cli_model_override.py`, `test_model_parameter_demo.py`,
  `test_openai_model_detection.py`,
  `test_reasoning_effort_config.py`, `test_regional_endpoint.py`. Pin:
  weighted-random selection, optional-parameter passthrough, regional
  endpoint resolution.
* **Configuration validity** —
  `test_valid_configs.py`, `test_template_dir_resolution.py`,
  `test_early_stopping_config.py`, `test_api_key_from_env.py`,
  `test_file_extension_preservation.py`. Pin: the bundled YAMLs all
  load; `${VAR}` resolves; legacy keys are stripped.
* **Process-parallel and worker** —
  `test_process_parallel.py`, `test_process_parallel_fix.py`,
  `test_novelty_asyncio_issue.py`. Pin: scatter/gather is loss-free;
  worker bootstrap is single-shot; SIGINT shuts down cleanly.
* **Evolution trace** —
  `test_evolution_trace.py`. Pin: traces are append-only, JSONL is
  parseable, `include_code`/`include_prompts` flags work
  independently.
* **Stagnation diagnosis** —
  `test_stagnation_diagnosis.py`. Pin: the four-line schema parses,
  empty diagnoses still open a break-basin window, `None` blocks
  entry, the cool-down arms correctly.
* **Skill memory** —
  `test_skill_memory.py`. Pin: the curator is fire-and-forget,
  rate-limiting is per window, atomic writes do not corrupt under
  concurrent failure.
* **Visualization sanitisation** —
  `test_visualization_sanitization.py`. Pin: visualiser output never
  contains absolute paths or secrets.
* **Audit end-to-end** —
  `_audit_e2e.py`. Pin: a full mini-run exercises every Phase-2
  lifecycle path and confirms that the system runs without the
  removed pattern-memory subsystem.

---

## X.10 Evaluation dimensions

The next chapter reports numbers along the dimensions named here. We
list them in advance so that the design rationale of `fhe-evolve-v2`
can be read against the metrics that test it.

* **Quality.** MOQD-score, global hypervolume, and end-to-end
  SEAL-BFV `execution_time_ms` and `remaining_noise_budget` of the
  best program — separately and as a Pareto front. The hypothesis of
  Section X.5 is that the per-cell-Pareto-front + island
  decomposition discovers points the v1 scalar fitness missed.
* **Diversity.** Cell coverage (occupied / total cells), Pareto-
  front breadth (mean size of non-empty fronts), inter-island
  structural distance (`Δ_max` over time). The hypothesis is that
  `vectorization_ratio` × `rotation_share` carves a meaningful
  partition that islands fill non-redundantly.
* **Robustness.** Recovery from stagnation (improvement count after
  break-basin entry vs. pre-entry), behaviour under crash and
  checkpoint resume (post-resume MOQD-score continuity), handling of
  LLM rate-limit / timeout (per-call retry success rate, fail-open
  fall-back rate). The hypothesis is that the Phase-2 lifecycle plus
  warm-restart hash symmetry give a recoverable, monotone-progressing
  search.
* **Throughput.** Iterations per second under the default
  `parallel_evaluations`, scaling vs. number of workers, scaling vs.
  `n_candidates_max`. The hypothesis is that the scatter/gather
  pipeline is bounded by the evaluator (CHEHAB + SEAL-BFV) rather
  than by the orchestration.
* **Reproducibility.** Seeded RNG (`random_seed`), deterministic
  JSON persistence, replay-proof bundle round-trip. The hypothesis is
  that two runs with the same seed and the same model produce
  identical traces up to LLM-side non-determinism, which the
  replay-proof bundle isolates.
* **Cost.** LLM calls per accepted improvement, mean and 95th-
  percentile token spend per call, tool-call overhead, reflection
  / diagnosis call rates. The hypothesis is that the
  `max_n_for_tools` gate and the `reflection_min_delta` /
  `reflection_max_per_window` rate limits keep cost bounded without
  starving the meta-hint pipeline.

---

## X.11 Transition

`fhe-evolve-v2` is the architecture; the next chapter is the
empirical evaluation. The evaluation chapter reports MOQD-score and
global hypervolume trajectories; per-island heat maps of the
`vectorization_ratio` × `rotation_share` archive; before/after
end-to-end SEAL-BFV latency and noise budget on a benchmark suite;
ablations over the Phase-2 break-basin lifecycle, the four-mode
crossover dispatch, and the skill-memory subsystem; and a cost
analysis broken down by mutation, reflection, diagnosis, and tool
calls.

We close this chapter by stating, in one sentence, why each layer
must exist for the others to work.

> Removing the **per-cell Pareto fronts** collapses the depth/cost
> trade-off; removing the **structural descriptors** turns the
> archive into the "good corner"; removing **islands** homogenises
> strategies; removing **UCB1** and the **α × p_cross** dispatch
> turns the controller into a fixed schedule that cannot adapt;
> removing the **break-basin lifecycle** strands the search in deep
> local basins; removing the **trusted `veclang_tools` layer**
> trusts the LLM about correctness; removing **warm-restart hash
> symmetry** lets failures ping-pong across restarts; removing the
> **evolution trace** eliminates the post-hoc analysis surface that
> makes the rest of the system observable. Each layer is load-
> bearing — and that is the chapter's central claim.

---

### References cited inline

* T. Pierrot, G. Richard, K. Beguir, A. Cully.
  *Multi-Objective Quality Diversity Optimization*. GECCO 2022.
* H. Janmohamed, M. Macfarlane, K. Beguir, A. Cully.
  *MOME-PGX: Improving Multi-Objective Quality Diversity via
  Crowding-Distance Eviction*. GECCO 2023.
* Y. Zhao, S. Nikolaidis.
  *MO-CMA-MAE: Hypervolume-Threshold Quality Diversity for
  Multi-Objective Optimisation*. GECCO 2025.
* AdaEvolve — adaptive evolutionary control with EMA-driven
  exploration intensity and UCB island selection.
* ShinkaEvolve — offspring penalty and ensemble portfolio for
  LLM-driven evolutionary search.
* K. Deb, A. Pratap, S. Agarwal, T. Meyarivan.
  *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II*.
  IEEE TEC 6(2), 2002.
