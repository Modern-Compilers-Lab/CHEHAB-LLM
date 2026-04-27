# FHE-Evolve

LLM-driven evolutionary optimiser for [VecLang](#veclang) — a vectorised S-expression DSL targeting Fully Homomorphic Encryption (FHE) back-ends such as CHEHAB.

FHE-Evolve mutates VecLang programs with an ensemble of LLMs, scores each child against FHE-relevant cost objectives (multiplicative depth and weighted op cost), and admits survivors into a multi-island MAP-Elites archive that uses a Pareto-MOQD admission rule. It is designed for long-running campaigns: it checkpoints, traces every parent → child mutation, supports manual human-in-the-loop mode, and exposes a web visualizer.

---

## Why MOQD?

Traditional EAs collapse fitness to a scalar. FHE-Evolve instead tracks two things simultaneously:

- **Objectives** (minimised, Pareto-compared inside each cell):
  - `raw_mul_depth` — multiplicative chain length (the dominant noise-budget driver under BFV/SEAL).
  - `raw_weighted_cost` — FHE-calibrated execution-cost proxy (rotation = 150, ct×ct mul = 200, pt×ct mul = 15, add = 1).
- **Behaviour descriptors** (define which MAP-Elites cell a solution belongs to):
  - `vectorization_ratio` — fraction of operations that are vectorised.
  - `rotation_share` — fraction involving data movement.

Each cell stores a bounded Pareto front (default `pareto_front_max_size = 15`) maintained by the MOME-PGX update rule (reject if dominated → prune dominated → insert → crowding-distance evict). The single scalar that summarises run quality is the **MOQD score** — the sum of per-cell hypervolumes against a configurable nadir.

See [docs/MOQD_ARCHITECTURE.md](docs/MOQD_ARCHITECTURE.md) for the full design.

---

## Architecture at a glance

```
              YAML / CLI / API
                    |
              load_config()  ──>  Config dataclass tree
                    |
            FHEEvolve (controller.py)
            /         |         \
   ProgramDatabase  Evaluator  EvolutionTracer
   (islands +       (process    (JSONL of every
    Pareto fronts +  pool +     iteration)
    MOQD)            user
                     evaluate.py)
                    |
            ProcessParallelController
                    |
       /            |              \
  AdaptiveCtrl  LLMEnsemble    PromptSampler
  (UCB1 / α /   (OpenAI-       (mode-aware
   crossover)   compatible,    slot tables,
                tools, manual  break-basin)
                mode, n=N)
                    |
              veclang_tools/*
              (parser, semantics, metrics,
               normal_form, smt, verify,
               veclang_runner -> CHEHAB build/exec)
```

One iteration in one paragraph: the controller asks the parallel pool for `N` candidates, where `N = round(1 + (1 - α) * (n_candidates_max - 1))`. Each worker draws a parent (and optionally a crossover partner) from the database, the prompt sampler builds a mode-aware prompt with `top` / `diverse` / `inspirations` / `failed` slots, the LLM ensemble produces text — optionally calling the `verify_candidate` tool inline for in-loop syntax + random-semantics checks. The candidate is run through the user `evaluate.py` (parse → type-check → semantic equivalence → CHEHAB compile + HE execution → robust statistics). The result feeds `database.add_with_status`, which routes it through hash-dedup, the strict correctness gate, the MAP-Elites cell, the per-cell Pareto front, and an incremental MOQD-score update. The relative MOQD delta drives the AdaptiveController's α / UCB / donor accounting and is what early stopping watches for plateaus.

---

## Install

Requires Python ≥ 3.12.

```bash
pip install -e .
```

Optional dev extras:

```bash
pip install -e ".[dev]"
```

Hard runtime dependencies (see [pyproject.toml](pyproject.toml)): `dacite`, `pyyaml`, `numpy`, `openai>=1.30`, `requests`, `flask`.

CHEHAB is needed only when the evaluator actually compiles + runs HE programs. Set `VECLANG_SKIP_COMPILER=1` to short-circuit compilation and rely on the static metric proxies (useful during smoke tests and for offline analysis).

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
    config="configs/default_config.yaml",      # or a Config instance, or None
    iterations=200,
    output_dir="runs/my_run",
)

print(result.moqd_score, result.metrics)
print(result.best_code)
```

`evaluator` can be a path, a Python source string (must contain `def evaluate`), or a callable (the API materialises it into a tempfile module that workers can import).

---

## Configuration

Configurations are YAML and load into a tree of dataclasses defined in [`fhe_evolve/config.py`](fhe_evolve/config.py). Top-level groups:

| Group | Highlights |
|---|---|
| top-level | `max_iterations`, `checkpoint_interval`, `random_seed`, `language="veclang"`, `file_suffix=".vec"`, `early_stopping_patience`, `convergence_threshold`, `expression_validator_module` |
| `llm` | OpenAI-compatible. Mutation pool (`models`) + judge pool (`evaluator_models`), per-model `weight`, `temperature`, `reasoning_effort`, `manual_mode`, agentic-verification `tools` (syntax + random-semantics) |
| `prompt` | `template_dir`, `mode_slot_counts` per regime, stochastic phrase substitution, artifact embedding + security filter |
| `database` | `objectives`, `feature_dimensions`, `feature_bins`, `pareto_front_max_size=15`, `hypervolume_ref`, `hypervolume_ref_auto`, `population_size`, `archive_size`, `num_islands`, `migration_interval`, `migration_rate`, `inspiration_selection_mode` |
| `evaluator` | `timeout`, `max_retries`, `parallel_evaluations`, artifact storage |
| `evolution_trace` | `enabled`, `format="jsonl"`, `include_code`, `include_prompts`, `compress` |
| `adaptive` | Three-level adaptation (per-island α EMA, UCB1 island bandit, meta-guidance), Phase-2 stagnation diagnosis + break-basin window, crossover sigmoid (`p_crossover_w1/w2/w3`, `p_crossover_bias=3.3`), independent `beta_q_base` / `beta_time_base` |
| `skill_memory` | Optional filesystem-based long-term memory; disabled by default |

Five reference configs ship in [`configs/`](configs/):

| File | Use case |
|---|---|
| `default_config.yaml` | Reference; ~100-iteration smoke run with conservative defaults |
| `island_config_example.yaml` | Practical 5-island Gemini setup |
| `island_examples.yaml` | Five archetypes: `max_diversity`, `focused_exploration`, `balanced`, `quick_exploration`, `large_scale` |
| `early_stopping_example.yaml` | MOQD-plateau early stopping (patience 30, threshold 0.01) |

Two production-grade configs sit under [`test_run/`](test_run):

| File | Use case |
|---|---|
| `test_config.yaml` | 200-iter run, three-model OpenRouter ensemble, early stopping at patience 40 |
| `test_config_hard.yaml` | Escape hatch when stuck in local optima — bumps the breakthrough model to 25%, patience to 80, max_iterations to 300, `i_max` to 0.85 |

API keys are kept out of YAML via env-var indirection: write `api_key: "${OPENAI_API_KEY}"` and the loader resolves it at startup. Missing env vars hard-fail rather than silently leaking `None` to the LLM client.

---

## Repository layout

```
fhe-evolve-v2/
├── fhe_evolve/                         # The package
│   ├── __init__.py                     # Re-exports Config, FHEEvolve, __version__
│   ├── _version.py
│   ├── api.py                          # run_evolution(); programmatic entry point
│   ├── cli.py                          # `fhe-evolve` CLI
│   ├── config.py                       # Dataclass tree + YAML loader (dacite)
│   ├── controller.py                   # FHEEvolve orchestrator (setup, run, persist)
│   ├── database.py                     # ProgramDatabase: islands + Pareto fronts + MOQD
│   ├── adaptive.py                     # AdaptiveController: α / UCB / break-basin
│   ├── process_parallel.py             # Multi-process evolutionary loop
│   ├── evaluator.py                    # Wraps user evaluate.py with timeout + retries
│   ├── evaluation_result.py            # EvaluationResult boundary type
│   ├── expression_validator.py         # Pluggable pre-evaluation gate
│   ├── evolution_trace.py              # JSONL/JSON/HDF5 trace recorder
│   ├── reflection.py                   # Layer-2 LLM reflection on improvements
│   ├── reflection_stagnation.py        # Phase-2 stagnation diagnosis engine
│   ├── logging_utils.py                # Centralised logger config
│   ├── llm/                            # Provider-agnostic LLM stack
│   │   ├── base.py                     # LLMInterface / LLMToolSpec / LLMToolCallContext
│   │   ├── openai.py                   # OpenAI-compatible client + tool-call loop + manual mode
│   │   ├── ensemble.py                 # Weighted-random LLMEnsemble
│   │   └── mutation_tools.py           # `verify_candidate` agentic-verification tool
│   ├── prompt/
│   │   ├── templates.py                # TemplateManager (cascading defaults -> veclang)
│   │   └── sampler.py                  # PromptSampler (mode-aware slot tables)
│   ├── prompts/
│   │   ├── defaults/                   # Language-agnostic baseline templates + fragments
│   │   └── veclang/                    # VecLang-specific overrides
│   ├── veclang_tools/                  # Trusted base layer
│   │   ├── ast.py                      # Const / Var / Op + walk + to_sexpr
│   │   ├── parser.py                   # Hand-rolled S-expression parser
│   │   ├── semantics.py                # Type-checker + reference interpreter
│   │   ├── metrics.py                  # Cost model + MAP-Elites descriptors
│   │   ├── normal_form.py              # Polynomial canonicalisation (sound, partial)
│   │   ├── smt.py                      # Z3 + cvc5 corroboration
│   │   ├── contracts.py                # Equivalence contracts (identity / input_projection)
│   │   ├── verify.py                   # 3-stage cascade (random -> symbolic -> SMT)
│   │   ├── proof_artifacts.py          # Self-describing proof bundles
│   │   ├── replay_proof.py             # Offline proof re-validation
│   │   └── veclang_runner.py           # CHEHAB build + HE execution bridge
│   ├── skill_memory/                   # Optional filesystem-based long-term memory
│   │   ├── benchmark_describer.py
│   │   ├── context_gate.py
│   │   ├── context_provider.py
│   │   ├── curator.py
│   │   ├── skill_loader.py
│   │   └── skill_writer.py
│   └── utils/                          # Async, code, format, metrics, MOQD, trace export
├── configs/                            # Reference YAMLs
├── docs/
│   └── MOQD_ARCHITECTURE.md
├── examples/
│   └── fhe_validator_example.py        # Custom validator plug-in template
├── scripts/
│   ├── build_unified_dataset.py        # Pool multi-method results -> CSV
│   ├── manual.py                       # Flask Blueprint for manual LLM UI
│   └── visualizer.py                   # Web app for evolution graph + static export
├── test_run/                           # Production configs + standalone test harnesses
├── tests/                              # ~50 unit + integration tests
├── evaluate_veclang.py                 # Default user-side evaluator (parse -> compile -> stats)
├── pyproject.toml
├── requirements.txt
└── README.md                           # this file
```

---

## How a candidate is evaluated

The default evaluator [`evaluate_veclang.py`](evaluate_veclang.py) is a six-phase pipeline that **never raises** — every failure returns a uniform `{"correctness": 0.0, "error_category": <category>, ...}` dict so the controller can keep going.

| Phase | Action | Failure tag |
|---|---|---|
| 1 — Parse | `parse_sexpr(text)` | `parse` |
| 2 — Proxy metrics | `compute_metrics()` + `weighted_proxy_cost()` (best-effort, never blocks) | — |
| 3 — Type-check | `validate_chehab()` | `type` |
| 4 — Semantic equivalence | Try symbolic polynomial form; fall back to 20 deterministic random-valued evaluations | `semantic` |
| 5 — Compiler execution | `run_veclang_expression_repeated` via `VecLangRunnerConfig` from env vars (skipped when `VECLANG_SKIP_COMPILER=1`) | `compiler` |
| 5b — Noise budget | Reject `remaining_noise_budget <= 0` | `noise` |
| 6 — Robust statistics | 20%-trimmed mean (n ≥ 5) or median; `runtime_cv` | — |

A successful run returns objectives (`raw_mul_depth`, `raw_weighted_cost`), descriptors (`vectorization_ratio`, `rotation_share`), op-count histograms, and runtime metrics (`execution_time_ms`, `robust_execution_time_ms`, `runtime_cv`, `remaining_noise_budget`).

Environment variables: `REFERENCE_EXPRESSION_PATH` (set by the controller), `CHEHAB_WORKSPACE_ROOT`, `CHEHAB_BUILD_DIR`, `VECLANG_VECTOR_WIDTH`, `VECLANG_INPUT_SLOT_COUNT`, `VECLANG_EXECUTION_RUNS=3`, `VECLANG_TIMEOUT_SECONDS=180`, `VECLANG_SKIP_COMPILER`.

You can also write your own evaluator. The contract is one function:

```python
def evaluate(program_path: str) -> dict | EvaluationResult:
    ...
```

with raw continuous metrics (NOT bin indices — the database does its own binning). Returning `EvaluationResult` lets you also attach diagnostic artifacts (`stderr`, IR dumps, etc.).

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

All vectors in a program share a single inferred width. Rotation amounts must be `Const`. Two programs are equivalent iff they agree on every observable lane (after applying an optional [`EquivalenceContract`](fhe_evolve/veclang_tools/contracts.py) — useful when an optimised candidate produces extra padding lanes).

---

## Key knobs you'll actually tune

| Knob | What it does |
|---|---|
| `database.num_islands` | More islands = more diversity, slower convergence |
| `database.migration_interval`, `migration_rate` | Lower interval / higher rate = more cross-pollination |
| `database.feature_bins` | Bin count per descriptor (finer = more cells, harder to fill) |
| `database.pareto_front_max_size` | Bounded Pareto front per cell |
| `database.hypervolume_ref` / `hypervolume_ref_auto` | Nadir point for HV; the `auto` variant rescales it from the seed program's metrics so HV numbers stay comparable across benchmarks |
| `adaptive.i_min`, `i_max` | Bounds on the per-island exploration intensity |
| `adaptive.n_candidates_max` | Max children per prompt under full exploration |
| `adaptive.beta_q_base`, `beta_time_base` | Sharpness of the IQR-normalised quality softmax and the log-time penalty (tune independently — operands have different magnitudes) |
| `adaptive.p_crossover_bias` | Sigmoid offset for crossover probability; default 3.3 calibrates ~15% baseline |
| `adaptive.stagnation_diagnosis_enabled` | Turn on Phase-2 break-basin mode |
| `llm.tools.max_n_for_tools` | Above this, batched `n=N` is used instead of the agentic verification loop |
| `early_stopping_patience`, `convergence_threshold` | Plateau-based termination |

---

## Visualizer and manual mode

```bash
python scripts/visualizer.py --path runs/my_run/ --port 8080
```

Opens a web UI at `http://127.0.0.1:8080`. Routes:

- `/` — interactive evolution graph (nodes = programs coloured by island, edges = parent → child).
- `/api/data` — re-resolves the latest checkpoint on each call (poll-friendly for live runs).
- `/program/<id>` — per-program detail page (source, prompts, artifacts).
- `/manual/...` — manual mode UI ([`scripts/manual.py`](scripts/manual.py) Blueprint).

`--static-output <dir>` exports a self-contained HTML + static bundle that can be served without Flask.

Manual mode (`llm.manual_mode: true`) routes every LLM call through a file queue under `<output_dir>/manual_tasks_queue/<uuid>.json`; a human writes `<uuid>.answer.json`, and the runner picks it up. Useful for offline runs and as a debugging hatch.

---

## Tests

```bash
pytest                                # unit + light integration
pytest tests/integration              # end-to-end (LLM-driven, slower)
```

The test suite covers MOQD admission, island migration, adaptive crossover dispatch, stagnation diagnosis, prompt rendering and stochasticity, checkpoint round-trips, file-extension preservation, and provider-specific LLM quirks (reasoning models, regional endpoints, manual mode).

---

## Development guidelines

- **Pareto-only admission.** Every correct program must produce a 2-D objective vector. Missing objectives → demoted to diagnostic-only (kept for prompt context but not breedable). No scalar fitness fallback.
- **Diagnostic-only programs.** Failed evaluations are stored in `database.programs` so prompts can show the LLM what broke, but they MUST NOT trigger evolution-tracing, adaptive-state updates, or early-stopping signals. The `accepted` boolean on `AddProgramResult` is the single gate.
- **MOQD delta single source of truth.** [`fhe_evolve/utils/moqd.py:relative_moqd_delta`](fhe_evolve/utils/moqd.py) is shared by `AdaptiveController.update_state` (UCB reward) and `ProcessParallelController` (early-stopping plateau). They must never compute it independently.
- **Verification cascade is fail-fast on disprove, fail-soft on inconclusive.** Random catches obvious bugs cheaply, symbolic is sound but partial, SMT (Z3 + cvc5) is the complete arbitrator. A corroborator disagreement downgrades to inconclusive rather than picking a winner.
- **Skill memory is best-effort.** Every entry point wraps in `try/except` so subsystem failures never break the main run.
- **Workspace rule.** Modify only `chehab-llm/fhe-evolve-v2/`; the older `chehab-llm/fhe-evolve/` tree is frozen.

---

## Provenance

This is the v2 rewrite of FHE-Evolve. The major shifts from v1:

- Diff-based mutations removed in favour of full-expression rewrites.
- Embedding-based novelty replaced with hash-only deduplication.
- Scalar fitness replaced with strict Pareto-MOQD admission.
- Pattern-memory subsystem removed in favour of optional [`skill_memory`](fhe_evolve/skill_memory/).
- Adaptive crossover redesigned (four-mode dispatch, donor accumulator independent of UCB).
- Stagnation-diagnosis (Phase-2) and break-basin window added.
- Independent `beta_q_base` / `beta_time_base` (operands have different magnitudes; a single `beta_base` made the time penalty ~3× more aggressive than quality).

See [COMMIT_MSG.txt](COMMIT_MSG.txt) for the detailed migration notes.

---

## License

See repository root.
