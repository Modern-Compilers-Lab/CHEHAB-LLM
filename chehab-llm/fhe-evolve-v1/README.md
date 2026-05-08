# FHE-Evolve (v1, cleaned)

LLM-driven evolutionary optimiser for [VecLang](#veclang-at-a-glance), a vectorised
S-expression DSL targeting Fully Homomorphic Encryption (FHE) back-ends such as
CHEHAB.

This is the **maintained baseline** of FHE-Evolve. It preserves the algorithmic
mechanisms that produced the 68-benchmark reference results in
`results/fhe-evolve/fhe_evolve_optimizer_results.json`, with dead code, unused
fields, and inactive feature flags removed. Behaviour is identical to the frozen
`chehab-llm/fhe-evolve/` tree on every shipped configuration.

The companion `chehab-llm/fhe-evolve-v2/` tree is the method-improvement
workspace where new mechanisms are explored.

---

## What v1 does in one paragraph

The controller asks a parallel worker pool for `N = round(1 + (1 - alpha) * (n_candidates_max - 1))`
mutation candidates. Each worker draws a parent program from a shared in-memory
database (with one of three sampling modes), builds a mode-aware prompt with
`top` / `diverse` / `inspirations` slots, and queries an LLM ensemble to produce
either a full-expression rewrite or a crossover of two parents. The candidate is
sent through a six-phase evaluator (parse, type-check, semantic equivalence,
CHEHAB compile, HE execution, robust statistics) and the result is admitted to a
multi-island MAP-Elites archive that uses Pareto-MOQD admission. Successful
admissions update an AdaEvolve-style accumulated improvement signal `G_t` per
island, which drives a UCB1 island bandit, an adaptive exploration intensity
`I_t`, an adaptive LLM temperature, and a meta-guidance reflection layer.
Plateau detection on the relative MOQD delta triggers early stopping.

---

## Why MOQD?

A single scalar fitness collapses two distinct FHE concerns. v1 keeps both
explicit:

- **Objectives** (minimised, Pareto-compared inside each archive cell):
  - `raw_mul_depth`: multiplicative chain length, the dominant noise-budget
    driver under BFV/SEAL.
  - `raw_weighted_cost`: FHE-calibrated execution-cost proxy
    (rotation = 150, ct x ct mul = 200, pt x ct mul = 15, add = 1).
- **Behaviour descriptors** (define which MAP-Elites cell a solution
  belongs to, not quality axes):
  - `vectorization_ratio`: fraction of operations that are vectorised.
  - `rotation_share`: fraction involving data movement.

Each cell stores a bounded Pareto front of up to `pareto_front_max_size = 15`
non-dominated solutions, maintained by the MOME-PGX update rule (reject if
dominated, prune dominated, insert, then crowding-distance evict if over limit).
The single scalar that summarises run quality is the **MOQD score**, the sum of
per-cell hypervolumes against a configurable nadir point.

See [docs/MOQD_ARCHITECTURE.md](docs/MOQD_ARCHITECTURE.md) for the full design.

---

## Architecture at a glance

```
                YAML / CLI / API
                       |
                load_config()  ->  Config dataclass tree
                       |
              FHEEvolve (controller.py)
              /         |          \
   ProgramDatabase  Evaluator   EvolutionTracer
   (islands +       (process     (JSONL of every
    Pareto fronts +  pool +      iteration with
    MOQD)            user        parent->child
                     evaluate.py) deltas)
                       |
              ProcessParallelController
                       |
       /               |               \
  AdaptiveCtrl    LLMEnsemble      PromptSampler
  (UCB1 +         (OpenAI-         (mode-aware
   I_t / G_t +    compatible,      slot tables)
   crossover +    weighted random
   reflection)    sampling)
                       |
              veclang_tools/*
              (parser, semantics, metrics,
               normal_form, smt, verify,
               veclang_runner -> CHEHAB build/exec)
```

**One iteration**: controller -> AdaptiveController.select_island (UCB1) ->
worker pool draws `N` candidates, where each worker samples a parent, builds a
mode-aware prompt, calls the LLM ensemble, evaluates the child, and reports back
-> ProgramDatabase.add_with_status routes the result through hash-dedup, the
correctness gate, the MAP-Elites cell, the per-cell Pareto front, and an
incremental MOQD-score update -> AdaptiveController.update_state updates `G_t`,
`R_t`, `V_t`, `n_k` per island and the global best. The relative MOQD delta
drives early stopping.

---

## Install

Requires Python >= 3.12.

```bash
pip install -e .
```

Optional dev extras:

```bash
pip install -e ".[dev]"
```

Hard runtime dependencies (see [pyproject.toml](pyproject.toml)): `dacite`,
`pyyaml`, `numpy`, `openai>=1.30`, `requests`, `flask`.

CHEHAB is needed only when the evaluator actually compiles and runs HE
programs. Set `VECLANG_SKIP_COMPILER=1` to short-circuit compilation and rely on
the static metric proxies (useful during smoke tests and offline analysis).

---

## Quick start

### CLI

```bash
fhe-evolve <initial.vec> <evaluate.py> \
    --config configs/default_config.yaml \
    --iterations 200 \
    --output-dir runs/my_run
```

CLI flags (see [fhe_evolve/cli.py](fhe_evolve/cli.py)):

| Flag | Purpose |
|---|---|
| `--config / -c` | YAML config (see `configs/`) |
| `--output / -o` | Run output directory |
| `--iterations / -i` | Override `Config.max_iterations` |
| `--log-level / -l` | DEBUG / INFO / WARNING / ERROR / CRITICAL |
| `--checkpoint` | Resume from a previous run's `checkpoints/checkpoint_<n>` directory |
| `--api-base` | Override `llm.api_base` |
| `--primary-model` / `--secondary-model` | Override the ensemble at the command line |

### Python API

```python
from fhe_evolve.api import run_evolution

result = run_evolution(
    initial_program="path/to/initial.vec",
    evaluator="path/to/evaluate.py",          # or a callable, or raw source
    config="configs/default_config.yaml",     # or a Config instance, or None
    iterations=200,
    output_dir="runs/my_run",
)

print(result.moqd_score, result.metrics)
print(result.best_code)
```

`evaluator` can be a path, a Python source string (must contain `def evaluate`),
or a callable (the API materialises it into a tempfile module that workers can
import).

---

## Configuration

YAML configs load into a tree of dataclasses defined in
[`fhe_evolve/config.py`](fhe_evolve/config.py).

| Group | Highlights |
|---|---|
| top-level | `max_iterations`, `checkpoint_interval`, `random_seed`, `language="veclang"`, `file_suffix=".vec"`, `early_stopping_patience`, `convergence_threshold`, `expression_validator_module` |
| `llm` | OpenAI-compatible. Mutation pool (`models`) + reflection pool (`evaluator_models`), per-model `weight`, `temperature`, `reasoning_effort`, `manual_mode` |
| `prompt` | `template_dir`, stochastic phrase substitution, artifact embedding, security filter |
| `database` | `objectives`, `feature_dimensions`, `feature_bins`, `pareto_front_max_size=15`, `hypervolume_ref`, `population_size`, `archive_size`, `num_islands`, `migration_interval`, `migration_rate`, `dedup_enabled`, `exploration_ratio`, `exploitation_ratio`, `elite_selection_ratio` |
| `evaluator` | `timeout`, `max_retries`, `parallel_evaluations`, `cascade_evaluation`, `cascade_thresholds`, artifact storage |
| `evolution_trace` | `enabled`, `format="jsonl"`, `include_code`, `include_prompts`, `compress` |
| `adaptive` | Three-level adaptation: per-island `I_t` from `G_t` (Level 1), UCB1 island bandit with globally-normalised rewards (Level 2), reflection meta-hints (Level 3). Crossover via sigmoid-weighted parent selection. Adaptive temperature tied to `I_t`. |

Reference configs in [`configs/`](configs/):

| File | Use case |
|---|---|
| `default_config.yaml` | Reference 100-iteration smoke run |
| `island_config_example.yaml` | Practical 5-island Gemini setup |
| `island_examples.yaml` | Five archetypes: `max_diversity`, `focused_exploration`, `balanced`, `quick_exploration`, `large_scale` |
| `early_stopping_example.yaml` | MOQD-plateau early stopping |

Production configs under [`test_run/`](test_run):

| File | Use case |
|---|---|
| `test_config.yaml` | 200-iteration run, three-model OpenRouter ensemble, early stopping at patience 40 |
| `test_config_hard.yaml` | Escape-hatch config: bumps the breakthrough model to 25%, patience to 80, max_iterations to 300, `i_max` to 0.85 |

API keys are kept out of YAML via env-var indirection: write
`api_key: "${OPENAI_API_KEY}"` and the loader resolves it at startup.

---

## Repository layout

```
fhe-evolve-v1/
|-- fhe_evolve/                         # The package
|   |-- __init__.py                     # Re-exports Config, FHEEvolve, __version__
|   |-- _version.py
|   |-- api.py                          # run_evolution(); programmatic entry point
|   |-- cli.py                          # `fhe-evolve` CLI
|   |-- config.py                       # Dataclass tree + YAML loader (dacite)
|   |-- controller.py                   # FHEEvolve orchestrator
|   |-- database.py                     # ProgramDatabase: islands + Pareto fronts + MOQD
|   |-- adaptive.py                     # AdaptiveController: I_t / G_t / UCB1 / reflection record
|   |-- process_parallel.py             # Multi-process evolutionary loop
|   |-- evaluator.py                    # Wraps user evaluate.py with timeout + retries
|   |-- evaluation_result.py            # EvaluationResult boundary type
|   |-- expression_validator.py         # Pluggable pre-evaluation gate
|   |-- evolution_trace.py              # JSONL/JSON trace recorder
|   |-- reflection.py                   # Layer-2 LLM reflection on improvements
|   |-- logging_utils.py                # Centralised logger config
|   |-- llm/                            # Provider-agnostic LLM stack
|   |   |-- base.py                     # LLMInterface / tool specs
|   |   |-- openai.py                   # OpenAI-compatible client + manual mode
|   |   |-- ensemble.py                 # Weighted-random LLMEnsemble
|   |   `-- mutation_tools.py           # Agentic-verification tool definitions
|   |-- prompt/
|   |   |-- templates.py                # TemplateManager (cascading defaults -> veclang)
|   |   `-- sampler.py                  # PromptSampler (mode-aware slot tables)
|   |-- prompts/
|   |   |-- defaults/                   # Language-agnostic baseline templates
|   |   `-- veclang/                    # VecLang-specific overrides
|   |-- veclang_tools/                  # Trusted base layer
|   |   |-- ast.py                      # Const / Var / Op + walk + to_sexpr
|   |   |-- parser.py                   # Hand-rolled S-expression parser
|   |   |-- semantics.py                # Type-checker + reference interpreter
|   |   |-- metrics.py                  # Cost model + MAP-Elites descriptors
|   |   |-- normal_form.py              # Polynomial canonicalisation
|   |   |-- smt.py                      # Z3 + cvc5 corroboration
|   |   |-- contracts.py                # Equivalence contracts
|   |   |-- verify.py                   # 3-stage cascade (random -> symbolic -> SMT)
|   |   |-- proof_artifacts.py          # Self-describing proof bundles
|   |   |-- replay_proof.py             # Offline proof re-validation
|   |   `-- veclang_runner.py           # CHEHAB build + HE execution bridge
|   `-- utils/                          # Async, code, format, metrics, MOQD, trace export
|-- configs/                            # Reference YAMLs
|-- docs/
|   `-- MOQD_ARCHITECTURE.md
|-- examples/
|   `-- fhe_validator_example.py        # Custom validator plug-in template
|-- scripts/
|   |-- build_unified_dataset.py        # Pool multi-method results -> CSV
|   |-- manual.py                       # Flask Blueprint for manual LLM UI
|   `-- visualizer.py                   # Web app for evolution graph + static export
|-- test_run/                           # Production configs + standalone test harnesses
|-- tests/                              # Unit + integration tests
|-- evaluate_veclang.py                 # Default user-side evaluator
|-- pyproject.toml
|-- requirements.txt
`-- README.md                           # this file
```

---

## How a candidate is evaluated

The default evaluator [`evaluate_veclang.py`](evaluate_veclang.py) is a six-phase
pipeline that **never raises**. Every failure returns a uniform
`{"correctness": 0.0, "error_category": <category>, ...}` dict so the controller
can keep going.

| Phase | Action | Failure tag |
|---|---|---|
| 1 - Parse | `parse_sexpr(text)` | `parse` |
| 2 - Proxy metrics | `compute_metrics()` + `weighted_proxy_cost()` (best-effort) | (none) |
| 3 - Type-check | `validate_chehab()` | `type` |
| 4 - Semantic equivalence | Symbolic polynomial form, fall back to 20 deterministic random-valued evaluations | `semantic` |
| 5 - Compiler execution | `run_veclang_expression_repeated` (skipped when `VECLANG_SKIP_COMPILER=1`) | `compiler` |
| 5b - Noise budget | Reject `remaining_noise_budget <= 0` | `noise` |
| 6 - Robust statistics | 20%-trimmed mean (n >= 5) or median; `runtime_cv` | (none) |

A successful run returns objectives (`raw_mul_depth`, `raw_weighted_cost`),
descriptors (`vectorization_ratio`, `rotation_share`), op-count histograms, and
runtime metrics (`execution_time_ms`, `robust_execution_time_ms`, `runtime_cv`,
`remaining_noise_budget`).

Environment variables: `REFERENCE_EXPRESSION_PATH` (set by the controller),
`CHEHAB_WORKSPACE_ROOT`, `CHEHAB_BUILD_DIR`, `VECLANG_VECTOR_WIDTH`,
`VECLANG_INPUT_SLOT_COUNT`, `VECLANG_EXECUTION_RUNS=3`,
`VECLANG_TIMEOUT_SECONDS=180`, `VECLANG_SKIP_COMPILER`.

You can also write your own evaluator. The contract is a single function:

```python
def evaluate(program_path: str) -> dict | EvaluationResult:
    ...
```

with raw continuous metrics (NOT bin indices, the database does its own
binning). Returning `EvaluationResult` lets you also attach diagnostic artifacts
(stderr, IR dumps, etc.).

---

## VecLang at a glance

```
expr   ::= INT                                          ; Const
         | IDENT                                        ; Var
         | "(" OP arg* ")"                              ; Op
OP     ::= "+" | "-" | "*"                              ; scalar arithmetic
         | "Vec" | "VecAdd" | "VecMinus" | "VecMul" | "VecNeg"  ; vector lanes
         | "<<" | "VecAddRot" | "VecMinusRot" | "VecMulRot"     ; rotations
```

All vectors in a program share a single inferred width. Rotation amounts must
be `Const`. Two programs are equivalent iff they agree on every observable lane
(after applying an optional [`EquivalenceContract`](fhe_evolve/veclang_tools/contracts.py),
useful when an optimised candidate produces extra padding lanes).

---

## Key v1 mechanisms

The mechanisms below define v1's algorithmic identity. The cleanup retained all
of them; see [docs/MOQD_ARCHITECTURE.md](docs/MOQD_ARCHITECTURE.md) for the
archive design and [docs/METHOD.md](docs/METHOD.md) for the manuscript-style
formalisation.

### 1. Three-mode parent sampling
[`database._sample_parent`](fhe_evolve/database.py) draws a uniform random
number and dispatches to one of three modes by configurable ratios:

- **Exploration** (`exploration_ratio`): uniform random parent from the current
  island.
- **Exploitation** (`exploitation_ratio`): uniform random parent from the
  global archive (preferring the current island when possible).
- **Random** (residual): uniform random parent across the union of all
  populated islands.

This stochastic mix preserves diversity across runs and is one of the reasons
v1 outperforms purely fitness-greedy baselines.

### 2. Hash-only deduplication
[`database._is_novel_hash`](fhe_evolve/database.py) rejects candidates whose
normalised expression hash already exists on the target island. No
embedding-based novelty, no LLM novelty judge.

### 3. Two-layer memory
- **Committed lineage** (islands + archive + MAP-Elites): only correct programs
  are eligible as parents.
- **Diagnostic context** (`programs` dict): every candidate, correct or not, is
  stored so prompts can show recent failures to the LLM. Failed evaluations
  never trigger evolution-trace updates, adaptive-state updates, or
  early-stopping signals.

### 4. AdaEvolve Level 1: exploration intensity
Per-island accumulated improvement signal `G_t` (a squared-relative-delta
exponential moving average) drives the exploration intensity

```
I_t = I_min + (I_max - I_min) / (1 + sqrt(G_{t-1} + epsilon))
```

High `G_t` (productive island) lowers `I_t` toward exploitation. Low `G_t`
(stagnant) raises `I_t` toward exploration. `I_t` is then linearly mapped to
LLM temperature in `[temp_min, temp_max]`.

### 5. AdaEvolve Level 2: UCB1 island selection
The controller selects the next island via UCB1 over decayed reward statistics:

```
k* = argmax_k [ R_k / V_k + C * sqrt(ln(N) / n_k) ]
```

with `R_t = rho * R_{t-1} + reward` and `V_t = rho * V_{t-1} + 1`. Rewards are
globally normalised by the current best so that islands compete on the same
scale.

### 6. Sigmoid-weighted crossover (ShinkaEvolve)
With probability `crossover_probability` the worker requests a crossover prompt
that combines two parents drawn by sigmoid-of-fitness times offspring penalty:

```
w_i = sigmoid(lambda * (f_i - f_median)) * 1 / (1 + n_offspring(i))
```

This pushes selection toward above-median performers while preventing a single
high-fitness program from monopolising the breeding pool.

### 7. Two-layer reflection
On every accepted improvement:

- **Layer 1** (always, deterministic): metric-delta analysis produces a textual
  hint such as "mul_depth 5 -> 3 (-2), weighted_cost 1240 -> 870". No LLM call.
- **Layer 2** (when configured, asynchronous): a reflection LLM names the
  transformation pattern and suggests next targets. Hints are injected into
  prompts when global stagnation is detected (`G_t` below
  `meta_stagnation_threshold` for all islands).

See [`reflection.py`](fhe_evolve/reflection.py) and
[`adaptive.AdaptiveController.record_improvement`](fhe_evolve/adaptive.py).

### 8. Pareto-MOQD admission
[`database.add_with_status`](fhe_evolve/database.py) performs hash-dedup,
correctness gating, then per-cell Pareto admission. The MOME-PGX rule:

1. Extract objective vector `(raw_mul_depth, raw_weighted_cost)`.
2. Locate the MAP-Elites cell from the descriptor coordinates.
3. If the candidate is dominated by any incumbent, reject.
4. Otherwise, prune all incumbents the candidate dominates.
5. Insert the candidate.
6. If the cell exceeds `pareto_front_max_size`, evict the smallest-NSGA-II-crowding-distance solution.

The MOQD score is updated incrementally per cell.

### 9. Migration
Every `migration_interval` generations a fraction `migration_rate` of each
island's population migrates to a neighbour in a ring topology. Migrants are
flagged in metadata so the migration logic does not loop on them.

### 10. Adaptive batch size
The controller asks workers for `N = round(1 + (1 - alpha) * (n_candidates_max - 1))`
candidates per iteration, where `alpha` is the EMA blend of the per-island
exploration intensities. More exploration -> larger batches.

---

## Visualizer and manual mode

```bash
python scripts/visualizer.py --path runs/my_run/ --port 8080
```

Opens a web UI at `http://127.0.0.1:8080`. Routes:

- `/`: interactive evolution graph (nodes coloured by island, edges parent ->
  child).
- `/api/data`: re-resolves the latest checkpoint on each call (poll-friendly
  for live runs).
- `/program/<id>`: per-program detail page (source, prompts, artifacts).
- `/manual/...`: manual mode UI ([`scripts/manual.py`](scripts/manual.py)
  Blueprint).

`--static-output <dir>` exports a self-contained HTML + static bundle that can
be served without Flask.

Manual mode (`llm.manual_mode: true`) routes every LLM call through a file
queue under `<output_dir>/manual_tasks_queue/<uuid>.json`; a human writes
`<uuid>.answer.json` and the runner picks it up. Useful for offline runs and as
a debugging hatch.

---

## Tests

```bash
pytest                                # unit + light integration
pytest tests/integration              # end-to-end (LLM-driven, slower)
```

The unit suite covers MOQD admission, island migration, adaptive crossover
dispatch, prompt rendering and stochasticity, checkpoint round-trips,
file-extension preservation, and provider-specific LLM quirks (reasoning
models, regional endpoints, manual mode).

Two pre-existing import errors (`tests/test_api.py`, `tests/test_code_utils.py`)
exist in v1 and reference symbols that were never present in `api.py` or
`utils/code_utils.py`. They are not caused by the cleanup. Run with
`--ignore tests/test_api.py --ignore tests/test_code_utils.py` for a clean
collection. Pytest baseline parity against the frozen `chehab-llm/fhe-evolve/`
tree is identical: same 30 pre-existing failures pass through both runs.

---

## What was removed during the cleanup

The cleanup preserved every load-bearing v1 mechanism (random sampling, scalar
fitness, MOQD, AdaEvolve UCB and `I_t`, reflection, migration, hash dedup) and
removed the following dead weight:

| Category | Items |
|---|---|
| Dead module | `iteration.py` (203 LOC, zero imports) |
| Dead `Program` fields | `complexity`, `diversity` (declared, never written) |
| Dead config fields | `DatabaseConfig.post_filters`, `DatabaseConfig.diversity_reference_size`, `EvaluatorConfig.distributed`, `EvaluatorConfig.use_llm_feedback`, `EvaluatorConfig.llm_feedback_weight`, `PromptConfig.evaluator_system_message` |
| LLM-as-judge subsystem | `Evaluator._llm_evaluate()` and its 70/30 blend into `combined_score`, the `llm_ensemble` and `prompt_sampler` constructor parameters, the worker-init wiring, and the `evaluation` / `evaluator_system_message` prompt templates. Never enabled by any shipped config. |
| Diversity-as-feature-dim machinery | The `elif dim == "diversity"` and `elif dim == "complexity"` branches in `_calculate_feature_coords`, plus their helpers `_get_cached_diversity`, `_update_diversity_reference_set`, `_cache_diversity_value`, `_calculate_diversity_bin`, `_calculate_complexity_bin`. The Layer A helpers `_calculate_island_diversity` and `_fast_code_diversity`, used by `get_island_stats()` for logging, are kept. |
| Dead YAML lines | `llm_feedback: false`, `diversity_reference_size: 20` |
| Obsolete tests | 11 tests in `test_database.py` and `test_map_elites_features.py` that exercised the removed APIs |

---

## Development guidelines

- **Pareto-only admission for correct programs.** Every correct program produces
  a 2-D objective vector. Missing objectives demote the program to
  diagnostic-only (kept for prompt context, not breedable).
- **Diagnostic-only programs do not move adaptive state.** Failed evaluations
  are stored in `database.programs` so prompts can show the LLM what broke,
  but they MUST NOT trigger evolution-tracing, adaptive-state updates, or
  early-stopping signals. The `accepted` boolean on `AddProgramResult` is the
  single gate.
- **MOQD delta is the single source of truth.**
  [`fhe_evolve/utils/moqd.py:relative_moqd_delta`](fhe_evolve/utils/moqd.py)
  is shared by `AdaptiveController.update_state` (UCB reward) and
  `ProcessParallelController` (early-stopping plateau). They must never compute
  it independently.
- **Verification cascade is fail-fast on disprove, fail-soft on inconclusive.**
  Random catches obvious bugs cheaply, symbolic is sound but partial, SMT
  (Z3 + cvc5) is the complete arbitrator. A corroborator disagreement
  downgrades to inconclusive rather than picking a winner.
- **Workspace rule.** Method-improvement work goes in
  `chehab-llm/fhe-evolve-v2/`. Dead-code or hygiene fixes that must not change
  v1 behaviour go here in `chehab-llm/fhe-evolve-v1/`. The frozen
  `chehab-llm/fhe-evolve/` tree is never modified.

---

## Provenance

This is the cleaned baseline of FHE-Evolve. Compared to the frozen
`chehab-llm/fhe-evolve/` tree, no algorithmic mechanism was changed, only dead
code and unused feature flags were removed. Compared to v2, this baseline
keeps:

- Three-mode random parent sampling (v2 reduces to Pareto-greedy + UCB).
- Scalar `combined_score` alongside MOQD (v2 is strictly Pareto-MOQD).
- Diff-mutation prompts available alongside full-rewrite (v2 is full-rewrite
  only).
- The current AdaEvolve + ShinkaEvolve + reflection control surface as
  baselined in the published 68-benchmark experiments.

---

## License

See repository root.
