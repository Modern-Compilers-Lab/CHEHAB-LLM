# FHE-Evolve

**LLM-Guided Evolutionary Optimisation for Fully Homomorphic Encryption Expressions**

FHE-Evolve is an evolutionary program-synthesis framework that uses Large Language Models (LLMs) to iteratively optimise [veclang](../docs/) S-expressions for Fully Homomorphic Encryption (FHE) circuits. It combines **island-model MAP-Elites**, **LLM-ensemble generation**, **cascade evaluation**, and **process-based parallelism** into a single, extensible pipeline.

> **Version:** 0.1.0 — Python ≥ 3.10

---

## Table of Contents

1. [Overview](#overview)
2. [Theoretical Foundations](#theoretical-foundations)
3. [Architecture](#architecture)
4. [Directory Layout](#directory-layout)
5. [Module-by-Module Reference](#module-by-module-reference)
   - [Core Modules](#core-modules)
   - [LLM Subsystem](#llm-subsystem)
   - [Prompt Subsystem](#prompt-subsystem)
   - [Utilities](#utilities)
6. [Module Interaction Diagram](#module-interaction-diagram)
7. [Data Flow at Inference Time](#data-flow-at-inference-time)
8. [Configuration](#configuration)
9. [Plugin System](#plugin-system)
10. [Prompt Templates](#prompt-templates)
11. [Examples](#examples)
12. [Testing](#testing)
13. [Key Design Decisions](#key-design-decisions)

---

## Overview

The core loop of FHE-Evolve is:

```
         ┌─────────────┐
         │  Database    │ ◄── MAP-Elites Archive + Islands
         │  (parents)   │
         └──────┬───────┘
                │ sample parent + inspirations
                ▼
         ┌─────────────┐
         │ Prompt       │ ◄── Templates, metrics, artifacts
         │ Sampler      │
         └──────┬───────┘
                │ system + user message
                ▼
         ┌─────────────┐
         │  LLM         │ ◄── Ensemble (weighted model selection)
         │  Ensemble    │
         └──────┬───────┘
                │ raw response
                ▼
         ┌─────────────┐
         │  Parse &     │ ◄── Code block extraction + validation
         │  Validate    │
         └──────┬───────┘
                │ valid expression
                ▼
         ┌─────────────┐
         │  Evaluator   │ ◄── Direct/cascade/LLM-feedback scoring
         └──────┬───────┘
                │ metrics + artifacts
                ▼
         ┌─────────────┐
         │  Database    │ ◄── MAP-Elites insert, dedup, migration
         │  (children)  │
         └─────────────┘
```

Each iteration produces a **child expression** from a **parent expression** via LLM rewriting, evaluates it with the configured evaluator, and inserts it into the population using quality-diversity (MAP-Elites) principles.

---

## Theoretical Foundations

### 1. MAP-Elites (Multi-dimensional Archive of Phenotypic Elites)

*Reference: Mouret & Clune, "Illuminating search spaces by mapping elites", 2015*

MAP-Elites maintains a discretised **feature map** (also called behaviour space) where each cell stores the best-performing individual projecting to that region. This yields a **quality-diversity** algorithm: it simultaneously maximises fitness and explores the full behaviour space.

In FHE-Evolve the feature space is configurable via `database.feature_dimensions`. Built-in dimensions:

| Dimension      | Semantics                                        |
| -------------- | ------------------------------------------------ |
| `score`      | Fitness score (average of evaluation metrics)    |
| `complexity` | Normalised expression length (characters)        |
| `diversity`  | Edit distance to nearest neighbour (Levenshtein) |
| *custom*     | Any metric key returned by the evaluator         |

Feature values are **min-max scaled** to `[0, feature_bins)` bin indices, producing a multi-dimensional grid key `(bin_0, bin_1, …)`. A new individual replaces the current occupant of its cell only if it has higher fitness.

### 2. Island-Model Genetic Algorithm

*Reference: Whitley et al., "Island model genetic algorithms", 1999*

The population is partitioned into `N` independent **islands**, each maintaining its own MAP-Elites feature map and hash-based deduplication set. Islands evolve independently, with periodic **migration** (ring topology) where the top `migration_rate` fraction of programs from each island are copied to the neighbouring island. This:

- Prevents premature convergence (islands explore different niches)
- Enables knowledge transfer via migration events
- Provides implicit speciation through isolated sub-populations

Migration is triggered every `migration_interval` generations and uses **ring topology** (island $i$ donates to island $(i+1) \bmod N$).

### 3. LLM-Guided Program Synthesis

Unlike traditional evolutionary operators (crossover, mutation), FHE-Evolve uses LLMs as **semantic mutation operators**. The LLM receives:

- The parent expression and its metrics
- Evolution history (previous attempts, outcomes)
- Top-performing expressions from the population
- Diverse "inspiration" expressions from other islands
- Structured improvement guidance (identified improvement areas)

This allows the LLM to make **semantically meaningful** transformations that a random mutation could never achieve — e.g., replacing a sequence of homomorphic multiplications with a lower-depth Karatsuba-style decomposition.

### 4. Cascade Evaluation

Evaluation can run in **cascade stages** (`evaluate_stage1`, `evaluate_stage2`, `evaluate_stage3`) where each stage must pass a configurable threshold before the next stage runs. This implements a **coarse-to-fine evaluation** strategy:

$$
\text{proceed to stage}_{k+1} \iff \text{score}_{k} \geq \theta_k
$$

This dramatically reduces evaluation costs by filtering out poor expressions early, before running expensive full evaluations.

### 5. Ensemble LLM Selection

Multiple LLMs are configured with **weights** forming a probability distribution:

$$
P(\text{model}_i) = \frac{w_i}{\sum_j w_j}
$$

Each iteration samples one model from this distribution. This enables:

- **Diversity of generation strategies** (different models have different biases)
- **Cost-performance trade-offs** (mix expensive/cheap models)
- **Robustness** (no single point of failure)

### 6. Exploration–Exploitation Balance

Parent selection uses a configurable mixture of three strategies:

| Strategy     | Ratio (default) | Behaviour                                 |
| ------------ | --------------- | ----------------------------------------- |
| Exploration  | 0.3             | Random selection from the population      |
| Exploitation | 0.4             | Roulette-wheel on top-performing programs |
| Elite        | 0.3             | Sample from the elite archive             |

This implements a **multi-armed bandit** style trade-off between exploring new regions and exploiting known good solutions.

---

## Architecture

```
fhe-evolve/
├── fhe_evolve/               # Core library (27 source files, ~5,600 unique LoC)
│   ├── __init__.py            # Package entry point & public API exports
│   ├── _version.py            # Version string
│   ├── config.py              # Dataclass configuration hierarchy + YAML loader
│   ├── controller.py          # FHEEvolve orchestrator (main entry)
│   ├── iteration.py           # Single-iteration logic (sample → prompt → LLM → eval)
│   ├── database.py            # ProgramDatabase: MAP-Elites, islands, migration
│   ├── evaluator.py           # Evaluator: direct, cascade, LLM-as-judge
│   ├── evolution_trace.py     # JSONL/JSON/HDF5 trace logging (state-action-reward)
│   ├── process_parallel.py    # Process-based parallel controller
│   ├── expression_validator.py# Expression validation (balanced delimiters, etc.)
│   ├── evaluation_result.py   # EvaluationResult dataclass with artifacts
│   ├── cli.py                 # Command-line interface
│   ├── api.py                 # High-level Python API
│   ├── llm/                   # LLM abstraction layer
│   │   ├── base.py            #   LLMInterface ABC
│   │   ├── ensemble.py        #   LLMEnsemble (weighted model selection)
│   │   └── openai.py          #   OpenAI-compatible client + manual mode
│   ├── prompt/                # Prompt construction
│   │   ├── sampler.py         #   PromptSampler (context-aware prompt building)
│   │   └── templates.py       #   TemplateManager (cascading override system)
│   ├── prompts/defaults/      # Default prompt templates
│   │   ├── system_message.txt
│   │   ├── full_rewrite_user.txt
│   │   ├── evaluation.txt
│   │   ├── fragments.json     # 40+ reusable text fragments
│   │   └── ...
│   └── utils/                 # Shared utilities
│       ├── async_utils.py     #   TaskPool, retry_async, gather_with_concurrency
│       ├── code_utils.py      #   Expression parsing, normalisation, hashing
│       ├── format_utils.py    #   Safe metric formatting
│       ├── metrics_utils.py   #   Fitness score computation, feature formatting
│       └── trace_export_utils.py  # Multi-format trace export
├── configs/                   # Example YAML configurations
│   ├── default_config.yaml
│   ├── island_config_example.yaml
│   ├── island_examples.yaml
│   ├── early_stopping_example.yaml
│   └── README.md
├── examples/                  # Plugin examples
│   └── fhe_validator_example.py # Custom expression validator
└── tests/                     # 285+ test files (unit + integration)
    ├── test_database.py
    ├── test_api.py
    ├── test_island_migration.py
    ├── test_map_elites_features.py
    ├── ...
    └── integration/
```

---

## Directory Layout

```
fhe-evolve/
├── fhe_evolve/                  # Main Python package
│   ├── __init__.py              # Re-exports: Config, FHEEvolve, __version__
│   ├── _version.py              # __version__ = "0.1.0"
│   ├── config.py                # 332 lines — All configuration dataclasses
│   ├── controller.py            # 424 lines — FHEEvolve main orchestrator
│   ├── iteration.py             # 165 lines — Single iteration logic
│   ├── database.py              # 954 lines — ProgramDatabase (MAP-Elites + islands)
│   ├── evaluator.py             # 727 lines — Multi-mode evaluation engine
│   ├── evolution_trace.py       # 601 lines — RL-style trace logging
│   ├── process_parallel.py      # 752 lines — ProcessPoolExecutor-based parallelism
│   ├── expression_validator.py  # 107 lines — Pluggable expression validation
│   ├── evaluation_result.py     #  63 lines — EvaluationResult with artifacts
│   ├── cli.py                   # 132 lines — CLI entry point
│   ├── api.py                   # 218 lines — High-level Python API
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py              #  27 lines — LLMInterface ABC
│   │   ├── ensemble.py          #  96 lines — Weighted ensemble
│   │   └── openai.py            # 286 lines — OpenAI client + manual mode
│   ├── prompt/
│   │   ├── __init__.py
│   │   ├── sampler.py           # 484 lines — Context-aware prompt builder
│   │   └── templates.py         # 192 lines — Template manager with fragments
│   ├── prompts/
│   │   └── defaults/            # Default .txt templates + fragments.json
│   └── utils/
│       ├── __init__.py
│       ├── async_utils.py       # 228 lines — TaskPool, timeouts, retries
│       ├── code_utils.py        #  98 lines — Expression parse/hash/distance
│       ├── format_utils.py      #  67 lines — Safe metric formatting
│       ├── metrics_utils.py     # 148 lines — Fitness computation
│       └── trace_export_utils.py# 375 lines — JSONL/JSON/HDF5 export
├── configs/                     # 4 YAML configs + README
├── examples/                    # 2 plugin examples
└── tests/                       # 285+ test files
```

---

## Module-by-Module Reference

### Core Modules

#### `config.py` — Configuration Hierarchy

Defines a hierarchy of `@dataclass` configuration objects:

| Dataclass                | Responsibility                                                                         |
| ------------------------ | -------------------------------------------------------------------------------------- |
| `LLMModelConfig`       | Per-model settings: name, weight, temperature, top_p, API base, reasoning_effort       |
| `LLMConfig`            | Model lists (generation + evaluator), shared API parameters,**manual_mode** flag |
| `PromptConfig`         | Template directory, system message key, artifact settings, stochasticity               |
| `DatabaseConfig`       | Population size, islands, MAP-Elites bins, migration, dedup, selection ratios          |
| `EvaluatorConfig`      | Parallelism, timeout, cascade stages/thresholds, LLM feedback                          |
| `EvolutionTraceConfig` | Format, output path, buffer size, compression                                          |
| `Config`               | Master config aggregating all above + global settings                                  |

`load_config(path)` reads YAML, resolves `${ENV_VAR}` references, and uses [`dacite`](https://github.com/konradhalas/dacite) for strict type conversion. It also strips legacy fields (`diff_based_evolution`, `metrics_module`, `objective_module`, `embedding_model`) for backward compatibility.

#### `controller.py` — `FHEEvolve` Orchestrator (424 lines)

The **main entry point** for running evolution. Responsibilities:

1. **Initialisation**: loads `ExpressionValidator`, creates `LLMEnsemble` (generation + evaluator ensembles), `PromptSampler`, `ProgramDatabase`, `Evaluator`, `EvolutionTracer`
2. **`run(initial_program, evaluation_file, output_dir, …)`**:
   - Evaluates the initial program to seed the database
   - Creates a `ProcessParallelController` (file suffix `.vec`)
   - Runs `_run_evolution_with_checkpoints()` with signal handling (SIGINT/SIGTERM)
   - Saves best program + checkpoint at end
3. **Checkpointing**: periodic saves (`checkpoint_interval`) of the full `ProgramDatabase` state. Supports resume from checkpoint.
4. **Signal handling**: catches SIGINT/SIGTERM for graceful shutdown mid-evolution.

#### `iteration.py` — Single Iteration Logic (165 lines)

`run_iteration_with_shared_db()` is an `async` function that executes one evolution step:

1. **Sample parent** from `ProgramDatabase` (respecting island assignment)
2. **Sample inspirations** (best from island + elite archive + random)
3. **Get island top programs** for context
4. **Build prompt** via `PromptSampler.build_prompt()`
5. **LLM generate** via `LLMEnsemble.generate_with_context()`
6. **Parse response** → `parse_full_expression()` extracts code blocks
7. **Validate** via expression validator (balanced delimiters, length)
8. **Evaluate** via `Evaluator.evaluate_program()` → metrics + artifacts
9. **Create child `Program`** with parent linkage, metrics, generation counter
10. Return `Result` dataclass

#### `database.py` — `ProgramDatabase` (954 lines)

The largest module, implementing the evolutionary population store:

**Data structures:**

- `Program` dataclass: `id`, `code`, `language`, `parent_id`, `generation`, `timestamp`, `metrics`, `complexity`, `diversity`, `metadata`, `artifacts_json`, `artifact_dir`
- `programs: Dict[str, Program]` — all known individuals
- `islands: List[Set[str]]` — per-island program ID sets
- `island_feature_maps: List[Dict[str, str]]` — per-island MAP-Elites grids (`feature_key → program_id`)
- `_expression_hashes: List[Set[str]]` — per-island SHA-256 dedup sets
- `archive: Set[str]` — global elite archive

**Key methods:**

| Method                                        | Description                                                                                      |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `add(program, iteration, target_island)`    | Insert a new program: island assignment, hash dedup, MAP-Elites cell replacement, archive update |
| `_calculate_feature_coords()`               | Map metrics to bin indices via min-max scaling                                                   |
| `_sample_parent()`                          | Select parent using exploration/exploitation/elite ratios                                        |
| `_sample_inspirations()`                    | Best from island + top elite + random same-island programs                                       |
| `migrate_programs()`                        | Ring-topology migration: top N% from island$i$ → island $(i+1 \bmod N)$                     |
| `save_checkpoint()` / `load_checkpoint()` | JSON serialisation of full database state                                                        |

**Hash-based deduplication:**
Expressions are normalised (whitespace collapse, delimiter normalisation, lowercasing) then SHA-256 hashed. Duplicate expressions within the same island are rejected before evaluation, saving LLM and evaluation costs.

#### `evaluator.py` — Multi-Mode Evaluation (727 lines)

Supports three evaluation modes:

1. **Direct evaluation** (`_direct_evaluate`): loads the user's evaluation file as a Python module, calls `evaluate(program_path)`, and wraps the result in `EvaluationResult`.
2. **Cascade evaluation** (`_cascade_evaluate`): calls `evaluate_stage1()`, checks against `cascade_thresholds[0]`; if passed, calls `evaluate_stage2()`, checks against `cascade_thresholds[1]`; if passed, calls `evaluate_stage3()`. Each stage runs with the configured `timeout`. Failed stages preserve partial results.
3. **LLM-as-judge** (`_llm_evaluate`): sends the expression to the evaluator LLM ensemble with the `evaluation.txt` template, parses a JSON response with metric scores. Used as a supplementary signal.

The evaluator also manages **artifacts** — binary or text side-channel outputs from evaluation (e.g., compiler output, execution logs) that are passed back to the prompt system for contextual feedback.

#### `evolution_trace.py` — Trace Logging (601 lines)

Captures **state-action-reward transitions** suitable for Reinforcement Learning:

```python
@dataclass
class EvolutionTrace:
    iteration: int
    parent_id: str / child_id: str
    parent_metrics / child_metrics: Dict
    parent_code / child_code: Optional[str]
    prompt: Optional[Dict[str, str]]
    llm_response: Optional[str]
    improvement_delta: Dict[str, float]  # child_metric - parent_metric
    island_id / generation: Optional[int]
    artifacts / metadata: Optional[Dict]
```

The `EvolutionTracer` class buffers traces and writes them in JSONL, JSON, or HDF5 format. It also tracks running statistics (improvement rate, best improvement, worst decline per metric).

A standalone utility `extract_evolution_trace_from_checkpoint()` can reconstruct traces from a checkpoint directory post-hoc.

#### `process_parallel.py` — Parallel Controller (752 lines)

Uses `concurrent.futures.ProcessPoolExecutor` for CPU/IO-parallel evolution:

- Each worker process has its own `LLMEnsemble`, `Evaluator`, `PromptSampler` (initialised via `_worker_init()`)
- The controller creates **database snapshots** sent to workers (serialised `programs`, `islands`, `artifacts`)
- Workers execute `run_iteration_with_shared_db()` independently
- Results are collected asynchronously; child programs are inserted into the main database
- **Island-aware scheduling**: iterations are distributed round-robin across islands
- **Early stopping**: configurable patience (iterations without improvement) or event-based (metric reaches threshold)
- Supports `max_tasks_per_child` (Python 3.11+) for worker recycling

#### `expression_validator.py` — Expression Validation (107 lines)

`default_validate_expression(expression)` checks:

1. Non-empty
2. Balanced delimiters: `()`, `[]`, `{}`
3. Length ≤ 100,000 characters

`load_expression_validator(module_path)` dynamically loads a custom validator from a Python module (expects a function matching `Callable[[str], Tuple[bool, str]]`).

#### `evaluation_result.py` — `EvaluationResult` (63 lines)

```python
@dataclass
class EvaluationResult:
    metrics: Dict[str, float]
    artifacts: Dict[str, Union[str, bytes]] = field(default_factory=dict)
```

Artifacts are a **side-channel** for passing evaluation context (stdout, stderr, compiler output) back to the prompt system. The `from_dict()` factory method provides backward compatibility with plain `dict` returns from evaluation functions.

#### `cli.py` — Command-Line Interface (132 lines)

```bash
fhe-evolve <initial_program> <evaluation_file> [options]
```

| Argument              | Description                         |
| --------------------- | ----------------------------------- |
| `initial_program`   | Path to initial `.vec` expression |
| `evaluation_file`   | Path to Python evaluation script    |
| `--config`          | YAML configuration file             |
| `--output`          | Output directory                    |
| `--iterations`      | Max iterations                      |
| `--target-score`    | Stop when this score is reached     |
| `--checkpoint`      | Resume from checkpoint directory    |
| `--api-base`        | Override LLM API base URL           |
| `--primary-model`   | Override primary LLM model          |
| `--secondary-model` | Override secondary LLM model        |

#### `api.py` — High-Level Python API (218 lines)

Provides convenience functions for programmatic usage:

```python
from fhe_evolve import run_evolution, evolve_expression

# From files
result = await run_evolution(
    initial_program="path/to/expr.vec",
    evaluation_file="path/to/eval.py",
    config="path/to/config.yaml",
)

# From inline expression
result = await evolve_expression(
    expression="(VecAdd (Vec 1 2 3) (Vec 4 5 6))",
    evaluation_fn=my_eval_function,
    max_iterations=50,
)
```

`EvolutionResult` contains: `best_program`, `best_score`, `best_code`, `metrics`, `output_dir`.

---

### LLM Subsystem

#### `llm/base.py` — `LLMInterface` ABC (27 lines)

```python
class LLMInterface(ABC):
    async def generate(self, prompt: str, **kwargs) -> str: ...
    async def generate_with_context(self, system_message, messages, **kwargs) -> str: ...
```

All LLM backends must implement this interface.

#### `llm/ensemble.py` — `LLMEnsemble` (96 lines)

Manages a **weighted ensemble** of LLM models:

- **Initialisation**: normalises weights to a probability distribution, creates model clients
- **`_sample_model()`**: weighted random selection using `random.choices()`
- **`generate()`** / **`generate_with_context()`**: samples one model, delegates to it
- **`generate_multiple()`**: parallel generation of `n` responses
- **`generate_all_with_context()`**: queries **all** models (used for evaluator ensemble averaging)

#### `llm/openai.py` — `OpenAILLM` (286 lines)

OpenAI-compatible API client with rich features:

- **Reasoning model detection**: automatically detects OpenAI o-series (o1, o3, o4), GPT-5, and GPT-OSS models to use `max_completion_tokens` instead of `max_tokens`, and skips `temperature`/`top_p` parameters
- **`reasoning_effort`** parameter support for reasoning models
- **Retry with exponential backoff**: configurable retries with delay
- **Seed parameter**: for reproducibility (skipped for Google AI Studio endpoint)
- **Manual mode** (human-in-the-loop): writes task JSON to a queue directory, polls for `*.answer.json` files. Enables human review of LLM suggestions before application:
  ```
  {task_id}.json        ← prompt written by system
  {task_id}.answer.json ← response written by human
  ```

---

### Prompt Subsystem

#### `prompt/sampler.py` — `PromptSampler` (484 lines)

The **context-aware prompt builder**. Constructs rich, structured prompts containing:

1. **Current expression metrics** (formatted as bullet list)
2. **Fitness score** (computed excluding MAP-Elites feature dimensions)
3. **Feature coordinates** in the MAP-Elites behaviour space
4. **Improvement areas** (auto-detected):
   - Fitness trend (improved/declined/stable vs. previous)
   - Feature space exploration guidance
   - Code simplification suggestions (if expression exceeds length threshold)
5. **Evolution history**:
   - Last 3 previous attempts with performance and outcome
   - Top-performing expressions (configurable count)
   - Diverse programs (randomly sampled from non-top pool)
6. **Inspiration programs** from other islands/archive:
   - Classified by type: High-Performer, Alternative, Experimental, Exploratory, Diverse, Migrant, Random
   - Unique features extracted (rotation usage, arithmetic mix, conciseness)
7. **Artifacts** from previous evaluation (stdout, stderr, compiler output)
   - Security filtered (ANSI escape removal, API key redaction)
   - Truncated to configurable max bytes

**Template stochasticity**: when enabled, template placeholders are randomly substituted with variation alternatives, adding controlled noise to prompts for diversity.

#### `prompt/templates.py` — `TemplateManager` (192 lines)

Implements a **cascading template override system**:

1. Load hardcoded Python defaults → 2. Load from `prompts/defaults/*.txt` + `fragments.json` → 3. Override with user's custom `template_dir`

Templates are Python `str.format()`-based with named placeholders. Fragments are short reusable text snippets loaded from `fragments.json`.

**Default templates:**

| Template Key                 | Purpose                                      |
| ---------------------------- | -------------------------------------------- |
| `system_message`           | System prompt: FHE expert identity           |
| `full_rewrite_user`        | Main user prompt with metrics, history, task |
| `evaluation`               | LLM-as-judge evaluation prompt               |
| `evolution_history`        | Evolution history section                    |
| `previous_attempt`         | Per-attempt formatting                       |
| `top_program`              | Top program display                          |
| `inspirations_section`     | Inspiration programs section                 |
| `inspiration_program`      | Per-inspiration program display              |
| `evaluator_system_message` | Evaluator LLM system prompt                  |

---

### Utilities

#### `utils/async_utils.py` (228 lines)

- **`TaskPool`**: semaphore-based concurrency limiter for async tasks
- **`run_with_timeout()`** / **`run_sync_with_timeout()`**: timeout wrappers for async/sync functions
- **`gather_with_concurrency(n, *tasks)`**: run tasks with concurrency limit `n`
- **`retry_async()`**: exponential backoff retry for async functions
- **`run_in_executor()`**: decorator to run sync functions in thread pool

#### `utils/code_utils.py` (98 lines)

- **`parse_full_expression(llm_response)`**: extracts expression from LLM output. Tries: language-tagged code block → any code block → raw text.
- **`normalize_expression(expr)`**: whitespace collapse, delimiter normalisation, lowercasing for canonical form.
- **`expression_hash(expr)`**: SHA-256 of normalised expression for deduplication.
- **`calculate_edit_distance(a, b)`**: Levenshtein distance using two-row DP (O(min(m,n)) memory).

#### `utils/format_utils.py` (67 lines)

- **`format_metrics_safe(metrics)`**: formats mixed-type metrics dicts without crashes.
- **`format_improvement_safe(parent, child)`**: computes and formats per-metric deltas.

#### `utils/metrics_utils.py` (148 lines)

- **`get_fitness_score(metrics, feature_dimensions)`**: computes fitness as `combined_score` if available, else average of non-feature metrics. Critical for separating MAP-Elites feature dimensions from the fitness signal.
- **`format_feature_coordinates(metrics, dims)`**: formats feature values for prompt display.
- **`safe_numeric_average()`** / **`safe_numeric_sum()`**: NaN-safe aggregation.

#### `utils/trace_export_utils.py` (375 lines)

Multi-format trace export:

- **JSONL**: append-mode, streaming, optional gzip compression
- **JSON**: full dump with metadata header
- **HDF5**: hierarchical binary format (requires `h5py` + `numpy`)
- **`load_traces_jsonl()`**: reader for analysis

---

## Module Interaction Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                          cli.py / api.py                             │
│                     (Entry points: CLI or Python API)                │
└──────────┬───────────────────────────────────────────────────────────┘
           │ Creates
           ▼
┌──────────────────────────┐
│      controller.py       │ ◄─── config.py (Config)
│      FHEEvolve           │
│                          │ ◄─── expression_validator.py
│  Orchestrates everything │
└──┬──────┬──────┬────┬────┘
   │      │      │    │
   │      │      │    └────────────────────────────────────┐
   │      │      │                                         │
   │      │      ▼                                         ▼
   │      │   ┌─────────────────────┐    ┌──────────────────────────┐
   │      │   │ process_parallel.py │    │  evolution_trace.py      │
   │      │   │ ProcessParallel-    │    │  EvolutionTracer         │
   │      │   │   Controller        │    │  (JSONL/JSON/HDF5 logs)  │
   │      │   └─────────┬───────────┘    └──────────────────────────┘
   │      │             │ Spawns workers, each running:
   │      │             ▼
   │      │   ┌─────────────────────┐
   │      │   │   iteration.py      │
   │      │   │ run_iteration_with_ │
   │      │   │   shared_db()       │
   │      │   └──┬───┬───┬──────────┘
   │      │      │   │   │
   │      ▼      │   │   │
   │   ┌─────────┘   │   │
   │   │              │   │
   ▼   ▼              ▼   ▼
┌───────────┐  ┌──────────────┐  ┌─────────────┐
│database.py│  │prompt/       │  │evaluator.py │
│Program-   │  │ sampler.py   │  │Evaluator    │
│Database   │  │ templates.py │  │(direct/     │
│(MAP-Elites│  │              │  │ cascade/    │
│+ Islands) │  │Builds rich   │  │ LLM-judge)  │
└─────┬─────┘  │prompts with  │  └──────┬──────┘
      │        │history &     │         │
      │        │inspirations  │         │
      │        └──────┬───────┘         │
      │               ▼                 │
      │        ┌─────────────┐         │
      │        │llm/         │◄────────┘
      │        │ ensemble.py │
      │        │ openai.py   │
      │        │(Weighted    │
      │        │ model       │
      │        │ selection)  │
      │        └─────────────┘
      │
      ▼
┌────────────────┐
│utils/          │
│ code_utils.py  │ ◄── parse_full_expression, expression_hash, edit_distance
│ async_utils.py │ ◄── TaskPool, retry_async, timeouts
│ metrics_utils.py│◄── get_fitness_score, format_feature_coordinates
│ format_utils.py│ ◄── format_metrics_safe
│ trace_export_  │
│   utils.py     │ ◄── JSONL/JSON/HDF5 export
└────────────────┘
```

**Key interaction flows:**

1. `controller` → `process_parallel` → spawns N workers
2. Each worker runs `iteration` which: `database.sample_parent()` → `prompt.sampler.build_prompt()` → `llm.ensemble.generate_with_context()` → `code_utils.parse_full_expression()` → `expression_validator()` → `evaluator.evaluate_program()` → returns `Result`
3. `process_parallel` collects results → `database.add()` (MAP-Elites insert)
4. Periodically: `database.migrate_programs()` (ring topology)
5. Each trace: `evolution_trace.log_trace()` → buffered JSONL write

---

## Data Flow at Inference Time

A single iteration proceeds as follows (in detail):

### Phase 1: Parent Selection

```
ProgramDatabase._sample_parent(island_id)
  ├── Roll dice: exploration (0.3) / exploitation (0.4) / elite (0.3)
  ├── Exploration: random.choice(island_programs)
  ├── Exploitation: roulette_wheel(top_programs, weights=fitness)
  └── Elite: random.choice(archive_programs)
```

### Phase 2: Context Assembly

```
ProgramDatabase._sample_inspirations(parent, island_id)
  ├── Island best program
  ├── Top N from elite archive
  └── Random from same island

ProgramDatabase.get_top_programs(island_id, limit)
  └── Top K programs by fitness from island
```

### Phase 3: Prompt Construction

```
PromptSampler.build_prompt(parent, inspirations, top_programs, ...)
  ├── Format metrics (bullet list)
  ├── Compute fitness score (excluding feature dims)
  ├── Identify improvement areas (trend analysis)
  ├── Format evolution history:
  │   ├── Last 3 attempts (changes + performance + outcome)
  │   ├── Top programs (full expressions + scores)
  │   ├── Diverse programs (random sample)
  │   └── Inspiration programs (typed + unique features)
  ├── Render artifacts (security filtered, truncated)
  └── Apply template stochasticity (if enabled)
```

### Phase 4: LLM Generation

```
LLMEnsemble.generate_with_context(system_msg, user_msg)
  ├── _sample_model() → weighted random choice
  └── OpenAILLM.generate_with_context()
      ├── Detect reasoning model → adjust params
      ├── Call OpenAI API (or manual mode → write JSON + poll)
      └── Retry with exponential backoff on failure
```

### Phase 5: Response Parsing

```
parse_full_expression(llm_response, "veclang")
  ├── Try: ```veclang ... ``` block
  ├── Try: any ``` ... ``` block
  └── Fallback: raw text
```

### Phase 6: Validation

```
expression_validator(expression)
  ├── Non-empty check
  ├── Balanced delimiters: (), [], {}
  └── Length ≤ max_expression_length
```

### Phase 7: Evaluation

```
Evaluator.evaluate_program(expression_path)
  ├── Direct mode: evaluation_module.evaluate(path) → dict/EvaluationResult
  ├── Cascade mode:
  │   ├── Stage 1: evaluate_stage1(path) → check threshold[0]
  │   ├── Stage 2: evaluate_stage2(path) → check threshold[1]
  │   └── Stage 3: evaluate_stage3(path) → final result
  └── LLM feedback (optional): evaluator_ensemble → JSON scores
```

### Phase 8: Population Update

```
ProgramDatabase.add(child_program, iteration, target_island)
  ├── Hash dedup: SHA-256(normalize(expression)) → reject if seen
  ├── Calculate feature coordinates: metrics → bin indices
  ├── MAP-Elites cell lookup: feature_key in island_map
  │   ├── Cell empty → insert
  │   └── Cell occupied → replace if child.fitness > occupant.fitness
  ├── Update archive (bounded elite set)
  ├── Update best_program tracking
  └── Enforce population limit (remove worst by fitness)
```

---

## Configuration

Configuration is loaded from YAML files. See [configs/default_config.yaml](configs/default_config.yaml) for all available options.

### Minimal Configuration

```yaml
max_iterations: 100
language: "veclang"

llm:
  api_base: "https://api.openai.com/v1"
  models:
    - name: "gpt-4o"
      weight: 1.0

database:
  num_islands: 4
  feature_dimensions: ["score", "complexity"]

evaluator:
  parallel_evaluations: 4
  timeout: 300
```

### Environment Variables

API keys and base URLs can be set via environment variables:

```yaml
llm:
  api_key: "${OPENAI_API_KEY}"
  api_base: "${OPENAI_API_BASE}"
```

The `${VAR}` syntax is resolved at config load time.

### Key Configuration Sections

| Section                   | Key Parameters                                                                                                                                                                                       |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **llm**             | `models` (list), `evaluator_models`, `temperature`, `api_base`, `manual_mode`                                                                                                              |
| **database**        | `num_islands`, `population_size`, `feature_dimensions`, `feature_bins`, `migration_interval`, `migration_rate`, `exploration_ratio`, `exploitation_ratio`, `elite_selection_ratio` |
| **evaluator**       | `parallel_evaluations`, `timeout`, `cascade_stages`, `cascade_thresholds`, `llm_feedback`                                                                                                  |
| **prompt**          | `template_dir`, `num_top_programs`, `num_diverse_programs`, `include_artifacts`, `max_artifact_bytes`                                                                                      |
| **evolution_trace** | `enabled`, `format` (jsonl/json/hdf5), `include_code`, `include_prompts`                                                                                                                     |
| Global                    | `max_iterations`, `checkpoint_interval`, `expression_validator_module`, `early_stopping_patience`, `convergence_threshold`                                                              |

---

## Plugin System

FHE-Evolve supports one plugin point loaded dynamically from Python modules:

### Custom Expression Validator

```python
# my_validator.py
def validate_expression(expression: str) -> tuple[bool, str]:
    if "forbidden_op" in expression:
        return False, "Forbidden operation detected"
    return True, ""
```

Configure in YAML:

```yaml
expression_validator_module: "path/to/my_validator.py:validate_expression"
```

See [examples/fhe_validator_example.py](examples/fhe_validator_example.py) for a complete example.

---

## Prompt Templates

Default templates live in `fhe_evolve/prompts/defaults/`. To override, set `prompt.template_dir` in config to a directory containing your custom `.txt` files and/or `fragments.json`.

### Template Override Precedence

1. Hardcoded Python defaults (in `templates.py`)
2. Files in `prompts/defaults/` (override Python defaults)
3. Files in custom `template_dir` (override everything)

### Fragment System

`fragments.json` contains 40+ reusable text fragments referenced by key:

```json
{
  "fitness_improved": "Fitness improved: {prev:.4f} → {current:.4f}",
  "fitness_declined": "Fitness declined: {prev:.4f} → {current:.4f}. Consider revising recent changes.",
  "code_too_long": "Consider simplifying - code length exceeds {threshold} characters",
  "inspiration_type_diverse": "Diverse",
  "inspiration_type_migrant": "Migrant",
  ...
}
```

Fragments use Python `str.format()` syntax and are formatted with runtime values by the `PromptSampler`.

---

## Examples

### Running from CLI

```bash
# Basic evolution
fhe-evolve initial_expr.vec eval_fhe.py --config configs/default_config.yaml --output results/

# With custom model and iterations
fhe-evolve initial_expr.vec eval_fhe.py \
  --primary-model "gpt-4o" \
  --iterations 500 \
  --target-score 0.95

# Resume from checkpoint
fhe-evolve initial_expr.vec eval_fhe.py --checkpoint results/checkpoint/
```

### Running from Python

```python
import asyncio
from fhe_evolve import FHEEvolve, Config

async def main():
    config = Config.load("configs/default_config.yaml")
    engine = FHEEvolve(config)
    result = await engine.run(
        initial_program="initial_expr.vec",
        evaluation_file="eval_fhe.py",
        output_dir="results/",
    )
    print(f"Best score: {result['best_score']}")
    print(f"Best expression: {result['best_code']}")

asyncio.run(main())
```

### Using the High-Level API

```python
from fhe_evolve.api import evolve_expression

result = await evolve_expression(
    expression="(VecAdd (Vec 1 2 3) (Vec 4 5 6))",
    evaluation_fn=lambda path: {"correctness": 1.0, "efficiency": 0.5},
    max_iterations=100,
)
```

---

## Testing

The test suite contains **285+ test files** covering unit and integration tests:

```bash
# Run all tests
cd fhe-evolve
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/test_database.py -v           # MAP-Elites + islands
python -m pytest tests/test_island_migration.py -v   # Migration logic
python -m pytest tests/test_map_elites_features.py -v # Feature dimensions
python -m pytest tests/test_prompt_sampler.py -v      # Prompt construction
python -m pytest tests/test_api.py -v                 # Python API
```

Key test areas:

- **Database**: MAP-Elites grid operations, island isolation, migration, dedup, sampling
- **LLM**: ensemble selection, OpenAI reasoning model detection, config parsing
- **Prompt**: template loading, fragment formatting, artifact rendering
- **Evaluator**: cascade evaluation, timeout handling, artifact collection
- **Process parallel**: snapshot creation, worker initialisation, result collection
- **Config**: YAML loading, env var resolution, backward compatibility

---

## Key Design Decisions

1. **Veclang-only**: the system is purpose-built for veclang S-expressions (FHE circuit representation), not general-purpose code evolution. This allows domain-specific validation, prompting, and evaluation.
2. **Full expression mode only**: no diff/patch-based evolution. Each iteration generates a complete replacement expression. This simplifies the pipeline and avoids diff application failures.
3. **MAP-Elites over simple GA**: quality-diversity ensures the population covers the entire behaviour space, not just the fitness peak. This is critical for FHE where different expressions may be optimal for different parameter sets.
4. **Island model**: independent sub-populations with periodic migration prevent premature convergence, a common failure mode when using a single LLM for mutations.
5. **Evaluator-defined fitness**: ranking is driven by evaluator output metrics (typically `combined_score`), so optimization policy stays close to real execution signals.
6. **Process-based parallelism** (not threading): avoids Python GIL issues. Each worker is a separate process with its own LLM client, evaluator, and prompt sampler.
7. **Cascade evaluation**: coarse-to-fine filtering dramatically reduces API costs by not fully evaluating obviously poor expressions.
8. **Manual mode**: human-in-the-loop capability for expert-guided evolution, where a human can review and modify LLM suggestions before they enter the population.
9. **Artifact side-channel**: evaluation artifacts (compiler output, execution logs) flow back into prompts, giving the LLM concrete feedback about why an expression failed or succeeded.
10. **Template override system**: three-level cascading (code defaults → file defaults → user overrides) allows full prompt customisation without modifying source code.
