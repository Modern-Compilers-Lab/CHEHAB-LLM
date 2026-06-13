# CHEHAB SLURM Jobs System

The CHEHAB SLURM jobs system (under [`../slurm_jobs/`](../slurm_jobs/)) is a structured harness for submitting, monitoring, and cancelling CHEHAB batch jobs on the HPC cluster. It pairs three lightweight management utilities with a layered set of shell scripts: small per-job SBATCH wrappers in `jobs/`, optional per-job `.conf` configuration files in `configs/`, reusable common modules in `scripts/common/` (logging, environment setup, cleanup), and job-specific logic in `scripts/job_specific/`. Every job writes structured, leveled logs into an organized `logs/` tree. The jobs themselves cover the full CHEHAB research pipeline: e-graph dataset generation, SFT and GRPO training/preparation/optimization loops, vLLM inference servers, and agentic/LLM benchmark runners (Codex, OpenCode, run_all comparisons).

This document is a code-level companion to the in-tree guide [../slurm_jobs/README.md](../slurm_jobs/README.md). Where the README covers day-to-day usage, this file documents what the scripts actually do, the module functions they expose, and the config/SBATCH schema.

---

## 1. Architecture: how a job runs

A job submission flows through four cooperating layers. The user names a single job (for example `egraphs_dataset`); that name selects a matching `.sbatch`, which (optionally) sources a matching `.conf`, which feeds a matching job-specific script, which sources the shared common modules and writes logs.

```
                         user
                          │
                          ▼
        utils/submit_job.sh egraphs_dataset [--dry-run|--list]
                          │  reads jobs/<name>.sbatch, echoes #SBATCH lines
                          │  sbatch --chdir <repo_root>
                          │         --output logs/slurm-%j.out
                          │         --error  logs/slurm-%j.err
                          ▼
        jobs/<name>.sbatch              (the SBATCH wrapper)
          • #SBATCH headers (partition, qos, gres, time, mem, mail)
          • resolve PROJECT_ROOT / REPO_ROOT from SLURM_SUBMIT_DIR
          • export LOG_BASE_DIR / DATA_ROOT / CHECKPOINT_ROOT
          • set -a; source configs/<name>.conf; set +a   (if present)
          • bash scripts/job_specific/<name>.sh
                          │
                          ▼
        scripts/job_specific/<name>.sh  (the real work)
          • resolve SCRIPT_DIR/common, SLURM_JOBS_ROOT, REPO_ROOT
          • source common/logging.sh, env_setup.sh, cleanup.sh
          • : ${VAR:=default}     (config can override every default)
          • setup_job_logging "<name>"   → logs/jobs/<name>/job_<id>_<ts>.log/.err
          • log_job_header / setup_cleanup_trap
          • main()  → load_modules, setup_conda_env/setup_python_env,
                      verify_file/verify_directory, run cargo/python ...
          • log_job_footer $exit_code
                          │
                          ▼
        scripts/common/{logging,env_setup,cleanup}.sh   (shared helpers)
```

### The job <-> config <-> sbatch <-> script relationship

The four artifacts for a job share a stem (the job name):

| Artifact | Path | Required? | Role |
| --- | --- | --- | --- |
| SBATCH wrapper | `jobs/<name>.sbatch` | Yes (drives `submit_job.sh`) | SLURM resource headers + bootstrap that sources the conf and runs the job script |
| Config | `configs/<name>.conf` | No (sourced only if it exists) | Overrides the `: ${VAR:=...}` defaults baked into the job script |
| Job script | `scripts/job_specific/<name>.sh` | Yes | Sources common modules, sets defaults, runs the actual command |
| Common modules | `scripts/common/*.sh` | Yes (sourced by job scripts) | `logging.sh`, `env_setup.sh`, `cleanup.sh` |

The stems do not always line up one-to-one. For example, the `jobs/` directory has 62 `.sbatch` files but `scripts/job_specific/` has only 37 scripts, because many SBATCH wrappers point at the same shared job script and differ only via their `.conf`. A train and its opt-loop variant frequently reuse one base script with different `RUN_*` flags or `MODEL_DIR` paths set in the conf (see Section 6).

---

## 2. Directory / file map

| Path | Responsibility |
| --- | --- |
| [`../slurm_jobs/README.md`](../slurm_jobs/README.md) | Primary usage guide (quick start, creating jobs, troubleshooting) |
| [`../slurm_jobs/.gitignore`](../slurm_jobs/.gitignore) | Ignores logs, data artifacts (`*.json`, `*.jsonl`, `*.csv`, `*.pkl`, ...), `.env*`, scratch dirs; keeps `logs/.gitkeep` |
| [`../slurm_jobs/jobs/`](../slurm_jobs/jobs/) | SLURM batch definitions (`*.sbatch`) - the entry point each `submit_job.sh` resolves |
| [`../slurm_jobs/configs/`](../slurm_jobs/configs/) | Per-job `*.conf` files; sourced with `set -a` so all assigned vars become environment overrides |
| [`../slurm_jobs/scripts/common/`](../slurm_jobs/scripts/common/) | Reusable modules: `logging.sh`, `env_setup.sh`, `cleanup.sh` |
| [`../slurm_jobs/scripts/job_specific/`](../slurm_jobs/scripts/job_specific/) | One script per job family with the actual command logic |
| [`../slurm_jobs/utils/`](../slurm_jobs/utils/) | Management CLIs: `submit_job.sh`, `monitor_jobs.sh`, `cancel_job.sh`, `vllm_info.sh` |
| `slurm_jobs/logs/` (created at runtime, gitignored) | Structured output: `logs/jobs/<name>/` and `logs/scripts/<name>/`, plus `slurm-%j.out/.err` |
| [`../slurm_jobs/docs/`](../slurm_jobs/docs/) | In-tree docs: `VLLM_SERVER.md` |

---

## 3. Management utilities (`utils/`)

All four utilities resolve `PROJECT_ROOT` as the parent of their own directory and source [`scripts/common/logging.sh`](../slurm_jobs/scripts/common/logging.sh) for leveled output. Each runs `set -e` and dispatches via a `main "$@"` argument parser.

### `submit_job.sh` - [source](../slurm_jobs/utils/submit_job.sh)

```
submit_job.sh <job_name> [-d|--dry-run] [-l|--list] [-h|--help]
```

- Resolves `job_file="$PROJECT_ROOT/jobs/<job_name>.sbatch"` and errors if it does not exist.
- Before submitting, it echoes the job's resource request by `grep`-ing the `^#SBATCH` lines out of the `.sbatch`.
- Submits with a fixed wrapper command:
  ```bash
  sbatch --chdir "$PROJECT_ROOT/.."                 # repo root, so REPO_ROOT-relative paths resolve
         --output "$PROJECT_ROOT/logs/slurm-%j.out"
         --error  "$PROJECT_ROOT/logs/slurm-%j.err"
         "$job_file"
  ```
  `--chdir` to the repo root (one level above `slurm_jobs/`) is what lets the job scripts reach sibling trees such as `egraphs/`, `RL/`, `chehab-llm/`, and `scripts/`.
- `--dry-run` prints that exact command instead of running it.
- `--list` enumerates every `jobs/*.sbatch` stem and prints a total count.

### `monitor_jobs.sh` - [source](../slurm_jobs/utils/monitor_jobs.sh)

```
monitor_jobs.sh [-u|--user USER] [-j|--job ID] [-l|--logs ID] [-w|--watch] [-a|--all]
```

- Default (no args): `squeue -u $USER -t RUNNING,PENDING` with a fixed column format (`%.18i %.9P %.30j %.8u %.8T %.10M %.9l %.6D %R`).
- `--all`: same `squeue` without the `-t` state filter.
- `--watch`: `clear` + `show_jobs` in a `while true; sleep 5` loop.
- `--job ID`: `scontrol show job ID`.
- `--logs ID`: `find "$PROJECT_ROOT/logs" -name "*<ID>*"` and `tail -n 50` each match.
- Prints a state legend (`PD=Pending, R=Running, CG=Completing, CD=Completed`).

### `cancel_job.sh` - [source](../slurm_jobs/utils/cancel_job.sh)

```
cancel_job.sh <job_id> [job_id ...] [-a|--all] [-n|--name NAME] [-f|--force] [-h|--help]
```

- Checks `scancel` is available first.
- By ID: prompts `Cancel job <id>? [y/N]` per job unless `--force`, then runs `scancel <id>`.
- `--name NAME`: resolves IDs via `squeue -u $USER -n NAME -h -o "%i"`, lists them, confirms once, then cancels each with force.
- `--all`: warns, confirms (unless `--force`), then `scancel -u $USER`.

### `vllm_info.sh` - [source](../slurm_jobs/utils/vllm_info.sh)

```
vllm_info.sh [job_id] [-t|--test] [-p|--port PORT] [-h|--help]
```

- With no `job_id`, `find_vllm_job` runs `squeue -u $USER -n "vllm-server" -t RUNNING -h -o "%i %N"` and returns the first running job's ID.
- `get_job_info` extracts `NodeList`, `JobState`, `Partition` from `scontrol show job` via `grep -oP`, and looks for a recent `vllm_server.pid` under `logs/jobs/vllm_server`.
- `--test`: derives the node from the job, then `curl -s -m 5 http://<node>:<port>/health` (default port `8000`), and on success prints the OpenAI-compatible base URL `http://<node>:<port>/v1`.

---

## 4. Common modules (`scripts/common/`)

Job scripts source these three files (typically as the first thing in `main`'s prologue). Each module guards against double-sourcing and `export -f`s its functions so they survive into subshells and `log_duration` wrappers.

### `logging.sh` - [source](../slurm_jobs/scripts/common/logging.sh)

Guarded by `_LOGGING_SH_SOURCED`. Defines four levels (`LOG_LEVEL_DEBUG=0` ... `LOG_LEVEL_ERROR=3`) gated by the `LOG_LEVEL` env var (default INFO=1).

| Function | What it does |
| --- | --- |
| `setup_job_logging <name> [base_dir]` | Creates `logs/jobs/<name>/`, sets `JOB_LOG_DIR`, `JOB_LOG_FILE`, `JOB_ERROR_FILE` (named `job_${SLURM_JOB_ID:-local}_<ts>.log/.err`), and redirects stdout/stderr through `tee -a` to those files |
| `setup_script_logging <name> [base_dir]` | Same for `logs/scripts/<name>/script_<ts>.log` (sets `SCRIPT_LOG_FILE`) |
| `log_debug / log_info / log_warn / log_error` | Leveled, color-coded `[ts] [LEVEL] msg`; errors go to stderr |
| `log_separator [char] [len]` | Prints a separator line (default `=` x 80) |
| `log_job_header <name>` | Banner with job name, `SLURM_JOB_ID`, node, user, cwd, start time |
| `log_job_footer <exit_code>` | Banner reporting success/failure and end time |
| `log_command "$*"` / `log_file_op <op> <file>` | Convenience log lines |
| `log_duration "desc" cmd args...` | Runs the command, times it, logs completion/failure with elapsed seconds, returns the command's exit code |

### `env_setup.sh` - [source](../slurm_jobs/scripts/common/env_setup.sh)

Sources `logging.sh` from its own directory.

| Function | What it does |
| --- | --- |
| `load_modules <mod...>` | `module load` each, logging success/failure (returns non-zero on first failure) |
| `setup_rust_env` | Sources `~/.cargo/env` if present, verifies `cargo` is on PATH |
| `setup_python_env [venv]` | Activates `<venv>/bin/activate` if given, verifies `python` |
| `setup_conda_env <name>` | Finds `conda.sh` (checks `~/miniconda3`, `~/anaconda3`, `/share/apps/NYUAD5/miniconda/3-4.11.0/...`, `$CONDA_PREFIX/..`), sources it or falls back to `conda shell.bash hook`, then `conda activate <name>` |
| `verify_command <cmd>` | Confirms a command is on PATH |
| `verify_file <path> [desc]` / `verify_directory <path> [desc]` | Existence checks with logging (file check also reports size) |
| `ensure_directory <path>` | `mkdir -p` if missing |
| `setup_scratch_dir <project>` | Creates `/scratch/$USER/<project>`, exports `PROJECT_SCRATCH_DIR` |
| `setup_temp_dir` | Creates `${TMPDIR:-/tmp}/slurm_job_<id>`, exports `JOB_TEMP_DIR` |
| `print_env_summary` | Logs hostname, user, pwd, shell, and SLURM env (`SLURM_JOB_ID`, `SLURM_NODELIST`, `SLURM_CPUS_PER_TASK`, `SLURM_MEM_PER_NODE`) |

### `cleanup.sh` - [source](../slurm_jobs/scripts/common/cleanup.sh)

Sources `logging.sh`. Maintains a `CLEANUP_TASKS` array.

| Function | What it does |
| --- | --- |
| `register_cleanup "cmd"` | Queues a command string to run at cleanup |
| `execute_cleanup [exit_code]` | `eval`s each queued task, counts failures, clears the array |
| `setup_cleanup_trap` | Installs traps: `EXIT -> execute_cleanup $?`, `INT -> exit 130`, `TERM -> exit 143` |
| `cleanup_files <paths...>` | `rm -rf` each existing path |
| `cleanup_temp_dir` | Removes `$JOB_TEMP_DIR` |
| `archive_logs <dir> [dest]` | `tar -czf` the log dir into a timestamped archive |
| `cleanup_old_logs <dir> [days=30]` | `find -mtime +N -delete` |
| `save_job_metadata <out>` | Writes a small JSON blob (job id/name, node, user, times, cwd, exit code) |

---

## 5. Job-specific scripts (`scripts/job_specific/`)

There are 37 scripts in [`scripts/job_specific/`](../slurm_jobs/scripts/job_specific/). They follow a uniform skeleton:

```bash
#!/bin/bash
set -e
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$SLURM_JOBS_ROOT/.." && pwd)"
source "$SCRIPT_DIR/logging.sh"; source "$SCRIPT_DIR/env_setup.sh"; source "$SCRIPT_DIR/cleanup.sh"
JOB_NAME="..."
: ${VAR:=default}            # every tunable has a default that the .conf can override
setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"
setup_cleanup_trap
main() { ... load modules, activate env, verify inputs, run the command ... }
if main; then log_job_footer 0; exit 0; else ec=$?; log_job_footer $ec; exit $ec; fi
```

Two structural patterns recur:

- **Full scripts** define their own `main` and run a cargo/python command (for example `egraphs_benchmarks_dataset.sh`, `vllm_server.sh`, `run_all_rl_egraph.sh`).
- **Thin wrappers** set a few control env vars and `exec bash` a shared base script. For example [`egraphs_benchmarks_sft_cod_train.sh`](../slurm_jobs/scripts/job_specific/egraphs_benchmarks_sft_cod_train.sh) is just `export RUN_PREPARE=0; export RUN_TRAIN=1; exec bash egraphs_benchmarks_sft.sh`. This is why many SBATCH/conf pairs share one job script.

### Families

| Family | Representative scripts | Purpose |
| --- | --- | --- |
| Dataset generation | `egraphs_dataset.sh`, `egraphs_benchmarks_dataset.sh`, `egraphs_dataset_thinking.sh`, `egraphs_benchmarks_dataset_thinking_{vllm,openrouter}.sh` | Build e-graph trace / "thinking" datasets via cargo or an LLM backend |
| SFT prepare/train | `egraphs_benchmarks_sft.sh` (base), `egraphs_benchmarks_sft_{cod,nocod}_{prepare,train}.sh`, `egraphs_benchmarks_sft_merge_adapter.sh` | Prepare SFT data and fine-tune (Unsloth/Qwen), with/without chain-of-thought (cod/nocod) |
| GRPO prepare/train | `egraphs_benchmarks_grpo.sh` (base), `egraphs_benchmarks_grpo_{cod,nocod,indexed}_{prepare,train}.sh`, `..._constrained_*_train.sh`, `..._lagrangian_*_train.sh` | GRPO RL training across reward variants (cod/nocod, constrained, lagrangian) |
| GRPO opt-loop / eval | `egraphs_benchmarks_grpo_opt_loop.sh`, `egraphs_benchmarks_grpo_opt_loop_multi.sh`, `egraphs_benchmarks_grpo_test_model.sh` | Run the iterative optimization loop (`test_grpo_opt_loop.py`) against trained models |
| Ablation | `egraphs_benchmarks_grpo_ablation_table.sh` | Build the GRPO ablation results table |
| vLLM / backend servers | `vllm_server.sh`, `grpo_backend_server.sh` | Launch long-running GPU inference servers |
| Comparison / benchmark runners | `run_all_rl_egraph.sh`, `run_opencode_fhe_benchmarks.sh`, `run_grpo_execute_outputs.sh`, `run_fhe_evolve_v2_execute_outputs.sh` | Drive `scripts/run_*.py` over the full benchmark suite (egraph vs RL vs agentic vs evolve vs grpo) |
| Tooling | `jupyter_notebook.sh`, `flash_attn_install_sft.sh` | Interactive notebook server; flash-attn install for the SFT env |

### Detailed walkthroughs

**`egraphs_benchmarks_dataset.sh`** ([source](../slurm_jobs/scripts/job_specific/egraphs_benchmarks_dataset.sh)) - a cargo dataset job. Defaults `PROJECT_DIR="$REPO_ROOT/egraphs"`, `INPUT_FILE="$REPO_ROOT/RL/fhe_rl/datasets/benchmarks.txt"`, plus `DATASET_LIMIT`, `SEQUENCE_LENGTHS`, `WIDTHS`, `TIMEOUT`, `NODE_LIMIT`. `main` calls `setup_temp_dir`, registers cleanup of the temp input copy, `load_modules gcc/9.2.0`, `setup_rust_env`, `verify_directory`/`verify_file`, copies the input to local `/tmp` for faster I/O, then runs `cargo run --release --bin generate_dataset -- --input ... --output ... --limit ... --sequence ... --widths ... --timeout ... --node-limit ...` inside `log_duration`, and verifies/`jq`-counts the output.

**`vllm_server.sh`** ([source](../slurm_jobs/scripts/job_specific/vllm_server.sh)) - the inference server. Defaults `MODEL_PATH`, `DTYPE`, `MAX_MODEL_LEN=131072`, `GPU_MEMORY_UTILIZATION=0.92`, `TENSOR_PARALLEL_SIZE`, `HOST/PORT`, `CONDA_ENV="/scratch/$USER/conda_envs/vllm"`. `setup_cache_environment` points every cache (`HF_HOME`, `TORCH_HOME`, `VLLM_CACHE_DIR`, `TORCH_COMPILE_CACHE_DIR`, `XDG_CACHE_HOME`) at `/scratch/$USER/cache/*` to avoid home-quota issues, and sets `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. `main` loads `cuda/12.2.0` and `miniconda/3-4.11.0`, activates the conda env, builds a `vllm serve` command (with `--async-scheduling`, `--tensor-parallel-size`, `--dtype`, `--max-model-len`, etc.), launches it in the background, writes the PID to `$JOB_LOG_DIR/vllm_server.pid`, registers a kill-on-exit cleanup, and monitors the process in a `sleep 60` loop until it dies.

**`egraphs_benchmarks_sft.sh`** ([source](../slurm_jobs/scripts/job_specific/egraphs_benchmarks_sft.sh)) - the shared SFT base. Carries the full hyperparameter surface as `: ${VAR:=...}` defaults: script paths (`PREPARE_SCRIPT`, `TRAIN_SCRIPT` under `chehab-llm/sft-grpo/training/sft`), data (`INPUT_JSONL`, `DATASET_OUT`, `DATASET_SPLIT`, `SFT_ACTION_MODE`, `SFT_INCLUDE_COT`), training hyperparams (`MODEL_NAME="unsloth/Qwen2.5-7B-Instruct-bnb-4bit"`, `MAX_SEQ_LENGTH`, `BATCH_SIZE`, `GRAD_ACCUM`, `EPOCHS`, `LEARNING_RATE`, ...), env (`CONDA_ENV_NAME="/scratch/$USER/conda_envs/sft"`, `CUDA_MODULE`, `MINICONDA_MODULE`), and control flags `RUN_PREPARE`/`RUN_TRAIN`. The cod/nocod/prepare/train wrappers simply set those flags and exec this script.

**`egraphs_benchmarks_grpo_opt_loop_multi.sh`** ([source](../slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_opt_loop_multi.sh)) - GRPO optimization loop over many benchmarks. Defaults point `GRPO_TEST_SCRIPT` at `chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py` and `MODEL_DIR` at the trained `final_model`. It loads CUDA + miniconda, activates `CONDA_ENV_NAME`, sets `PYTHONPATH` to the sft-grpo tree, then assembles a Python argv array (`--model_dir`, `--benchmarks_file`, `--max_iters`, `--max_new_tokens`, `--temperature`, `--top_p`, `--load_in_4bit`, and an extensive `indexed`-prompt block: `--max_actions`, `--shuffle_actions`, `--include_target_preview`, `--omit_expression`, ...). Demonstrates the array-based command pattern (`cmd+=(...)`) used across the runner scripts.

**`run_all_rl_egraph.sh`** ([source](../slurm_jobs/scripts/job_specific/run_all_rl_egraph.sh)) - the master comparison runner. Drives `scripts/run_all_vs_egraph_rl_benchmarks.py` across a long `VARIANTS` list (`egraph`, `rl`, agentic claude/codex/haiku/opencode, `fhe_evolve_v1`, `fhe_evolve_v2_c{3..7}`, `grpo_v1_*`, `grpo_v2_cod_structural`). Notable code-level behavior: it loads `gcc/9.2.0 cmake ninja python/3.10` independently (so one missing module name does not abort the rest), resolves a Python env (`RL_CONDA_ENV` -> `.venv_rl` -> system), and runs a **SEAL 4.1 pre-flight** (`_seal_findable_check` builds a throwaway `find_package(SEAL 4.1 REQUIRED)` cmake project) that fails fast if SEAL is unfindable, since otherwise every variant x iteration would silently record `he_build_failed`. It honors `SEAL_DIR` / `SEAL_CMAKE_PREFIX_PATH` / `CONDA_ENV_FOR_SEAL` and optionally `git lfs pull`s agentic JSONs.

**`run_opencode_fhe_benchmarks.sh`** ([source](../slurm_jobs/scripts/job_specific/run_opencode_fhe_benchmarks.sh)) - drives the `opencode` CLI over the benchmark list. Slug-ifies `MODEL` into the output paths so different models do not clobber each other, has the same SEAL pre-flight, and adds a **strict API-key check**: it maps the model prefix (`openrouter/*`, `anthropic/*`, `openai/*`) to the required key (`OPENROUTER_API_KEY`, etc.), aborting before launch if the key is missing or looks truncated (under 40 chars). It also requires an `opencode.json` in `WORKDIR` when `AGENT` is set, then runs `scripts/run_opencode_fhe_benchmarks.py` with retries/backoff and `--skip-existing`.

---

## 6. Configuration files (`configs/`)

There are 68 `.conf` files in [`configs/`](../slurm_jobs/configs/). A config is plain bash, sourced by the SBATCH wrapper inside `set -a` / `set +a` so **every assignment becomes an exported environment variable** that overrides the job script's `: ${VAR:=default}` line. There are no section markers; the "schema" is simply the set of variable names a given job script reads.

### Annotated example - `configs/egraphs_dataset.conf`

```bash
# Configuration file for egraphs_dataset job
# Override default values by uncommenting and modifying the lines below

# Project configuration                 # paths into sibling repo trees
# PROJECT_DIR="/scratch/$USER/chehab/egraphs"
# INPUT_FILE="/scratch/$USER/chehab/RL/fhe_rl/datasets/final_llm_dataset.txt"
# OUTPUT_FILE="traces.json"

# Dataset generation parameters         # forwarded to the cargo binary flags
# DATASET_LIMIT=10000
# SEQUENCE_LENGTHS="2,3,4"
# WIDTHS="4,8,16"
# TIMEOUT=600
# NODE_LIMIT=500000

# LOG_LEVEL=1                            # 0=DEBUG 1=INFO 2=WARN 3=ERROR (read by logging.sh)
```

Everything is commented out, so the job runs entirely on the job script's defaults. Uncommenting a line overrides that one default.

### Common key groups (across configs)

- **Paths / inputs**: `PROJECT_DIR`, `INPUT_FILE`, `OUTPUT_FILE`, `BENCHMARKS_FILE`, `MODEL_DIR`, `OUTPUT_JSON`, `RAW_DIR`, `WORKDIR`.
- **Module / env selection**: `CUDA_MODULE`, `MINICONDA_MODULE`, `CONDA_ENV_NAME` / `CONDA_ENV`, `PYTHON_VENV`, `RL_CONDA_ENV`.
- **Resources / runtime**: `GPU_MEMORY_UTILIZATION`, `TENSOR_PARALLEL_SIZE`, `MAX_MODEL_LEN`, `MAX_ITERS`, `MAX_NEW_TOKENS`, `TIMEOUT_SECONDS`, `RETRIES`.
- **SEAL discovery**: `SEAL_DIR`, `SEAL_CMAKE_PREFIX_PATH`, `CONDA_ENV_FOR_SEAL` (for cmake-based HE builds).
- **Control flags**: `RUN_PREPARE`, `RUN_TRAIN`, `DRY_RUN`, `SKIP_EXISTING`, `STOP_ON_ERROR`, `REPARSE_ONLY`.
- **Logging**: `LOG_LEVEL`.

### Config inheritance

Configs commonly `source` a sibling config to inherit a base and then tweak it. Two patterns observed:

```bash
# configs/egraphs_benchmarks_sft_cod.conf  - inherit the SFT base, switch to indexed+CoT
source "$PROJECT_ROOT/configs/egraphs_benchmarks_sft.conf"
DATASET_OUT="$PROJECT_ROOT/data/benchmarks_sft_dataset_cod"
SFT_ACTION_MODE="indexed"
SFT_INCLUDE_COT=1
```

```bash
# configs/egraphs_benchmarks_sft_cod_train.conf  - inherit the variant, force train-only
source "$PROJECT_ROOT/configs/egraphs_benchmarks_sft_cod.conf"
RUN_PREPARE=0
RUN_TRAIN=1
```

This `train.conf -> variant.conf -> base.conf` chain (and the analogous `opt_loop_multi.conf -> train.conf` chain on the GRPO side) is how one base job script services dozens of SBATCH entries. `$PROJECT_ROOT` and `$REPO_ROOT` are already exported by the SBATCH wrapper, so the `source` lines resolve correctly.

### Naming convention

A config stem matches the SBATCH stem that sources it, which matches the `CONFIG_FILE="$PROJECT_ROOT/configs/<name>.conf"` line in `jobs/<name>.sbatch`. Variant suffixes are meaningful and composable: `cod` / `nocod` (chain-of-thought on/off), `indexed`, `constrained`, `lagrangian`, `v1`/`v2`, `stable`, `prepare` / `train` / `opt_loop` / `opt_loop_multi` / `test_model`.

---

## 7. SBATCH job definitions (`jobs/`)

There are 62 `.sbatch` files in [`jobs/`](../slurm_jobs/jobs/). Each is a thin wrapper: SLURM headers, a `PROJECT_ROOT`/`REPO_ROOT` resolver, three exported roots, conf sourcing, and a `bash <job script>` call.

### Annotated example - `jobs/vllm_server.sbatch`

```bash
#!/bin/bash
#SBATCH --job-name=vllm-server      # name squeue/cancel-by-name/vllm_info match on
#SBATCH --partition=nvidia          # GPU partition (compute = CPU-only)
#SBATCH --qos=c2                    # QOS - uniformly c2 across the repo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --constraint=80g           # request the 80GB A100 SKU
#SBATCH --gres=gpu:a100:1          # 1x A100 (some jobs use gpu:a100:2)
#SBATCH --time=2-00:00:00          # D-HH:MM:SS walltime
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu,kb5253@nyu.edu

# Resolve PROJECT_ROOT from SLURM_SUBMIT_DIR (submit_job.sh sets --chdir to repo root).
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    if [[ "$(basename "$SLURM_SUBMIT_DIR")" == "slurm_jobs" ]]; then
        PROJECT_ROOT="$SLURM_SUBMIT_DIR"; REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
    else
        PROJECT_ROOT="$SLURM_SUBMIT_DIR/slurm_jobs"; REPO_ROOT="$SLURM_SUBMIT_DIR"
    fi
else                                # fallback: resolve from the file's own location
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"; REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
fi
export LOG_BASE_DIR="$PROJECT_ROOT/logs"
export DATA_ROOT="$PROJECT_ROOT/data"
export CHECKPOINT_ROOT="$PROJECT_ROOT/checkpoints"

JOB_SCRIPT="$PROJECT_ROOT/scripts/job_specific/vllm_server.sh"   # ... existence-checked
CONFIG_FILE="$PROJECT_ROOT/configs/vllm_server.conf"
if [[ -f "$CONFIG_FILE" ]]; then set -a; source "$CONFIG_FILE"; set +a; fi   # exports overrides
bash "$JOB_SCRIPT"
```

### Header conventions observed across all 62 jobs

| Header | Values seen | Notes |
| --- | --- | --- |
| `--partition` | `compute` (25), `nvidia` (37) | `nvidia` for GPU jobs; `compute` for CPU-only (dataset, run_all, opencode/codex runners) |
| `--qos` | `c2` (all 62) | Uniform |
| `--constraint` | `80g` (37) | Always present on GPU jobs, requests the 80GB A100 SKU |
| `--gres` | `gpu:a100:1` (34), `gpu:a100:2` (3) | Tensor-parallel jobs request 2 GPUs |
| `--cpus-per-task` | 4 / 8 / 16 | 16 for heavy training/dataset, 4 for the lightweight opencode runner |
| `--mem` | 16G / 64G / 128GB | Up to 128GB for training and run_all |
| `--time` | `04:00:00` ... `7-00:00:00` | Notebook 4h; servers/training up to 7 days |
| `--mail-type` / `--mail-user` | `END,FAIL` to NYU addresses | Notifications |
| `--export=ALL` | present on `run_opencode_fhe_benchmarks*` | Forwards the login-shell env (API keys) into the job |

### Cluster-specific details (from the files)

- **CUDA**: GPU job scripts load `cuda/12.2.0` and `miniconda/3-4.11.0` (NYUAD module names). The vLLM script note says loading `cuda/12.2.0` also pulls `gcc/9.2.0` as a dependency.
- **Scratch paths**: conda envs and caches live under `/scratch/$USER/` (e.g. `CONDA_ENV_NAME="/scratch/$USER/conda_envs/sft"`, `vllm` caches under `/scratch/$USER/cache/*`). `env_setup.sh`'s `setup_conda_env` also probes `/share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh`.

---

## 8. Logging

The logging system is split between SLURM's own redirect and the in-script structured logs.

- **SLURM-level**: `submit_job.sh` passes `--output logs/slurm-%j.out` and `--error logs/slurm-%j.err`, so the raw job stdout/stderr land in `slurm_jobs/logs/slurm-<jobid>.out/.err`.
- **Script-level**: inside the job, `setup_job_logging "<name>"` (from `logging.sh`) creates `logs/jobs/<name>/` and tees stdout/stderr into:
  ```
  logs/jobs/<name>/job_<SLURM_JOB_ID|local>_<YYYYMMDD_HHMMSS>.log
  logs/jobs/<name>/job_<SLURM_JOB_ID|local>_<YYYYMMDD_HHMMSS>.err
  ```
  `setup_script_logging` mirrors this under `logs/scripts/<name>/script_<ts>.log` for non-job helper scripts. The vLLM job additionally writes `logs/jobs/vllm_server/vllm_server.pid` (consumed by `vllm_info.sh` and `monitor_jobs.sh --logs`).
- Every log line is `[<timestamp>] [<LEVEL>] <message>`, colorized by level, gated by `LOG_LEVEL` (default INFO). `monitor_jobs.sh --logs <id>` finds these by globbing the job id and tails the last 50 lines.
- The [`.gitignore`](../slurm_jobs/.gitignore) ignores `logs/**/*.{log,err,out}` and `slurm-*.out/.err` (keeping only `logs/.gitkeep`), so logs are never committed.

---

## 9. The vLLM server workflow

Summarized from [`docs/VLLM_SERVER.md`](../slurm_jobs/docs/VLLM_SERVER.md), [`vllm_server.sh`](../slurm_jobs/scripts/job_specific/vllm_server.sh), and [`vllm_info.sh`](../slurm_jobs/utils/vllm_info.sh):

1. **Launch**: `./utils/submit_job.sh vllm_server` submits `jobs/vllm_server.sbatch` (partition `nvidia`, qos `c2`, `--constraint=80g`, `--gres=gpu:a100:1`, 2-day walltime). The job script loads CUDA + miniconda, activates the `vllm` conda env, redirects all caches to `/scratch/$USER/cache/*`, and runs `vllm serve <MODEL_PATH> --async-scheduling ...` in the background, binding to `0.0.0.0:8000`.
2. **PID tracking**: the server PID is written to `logs/jobs/vllm_server/vllm_server.pid`, and a kill-on-exit cleanup is registered so cancelling the job stops the server.
3. **Discovery by clients**: `./utils/vllm_info.sh` finds the running `vllm-server` job via `squeue`, extracts its node from `scontrol`, and (with `--test`) curls `http://<node>:8000/health`. The compute node hostname is the address - there is no proxy - so clients on the same cluster point an OpenAI-compatible client at `http://<node>:8000/v1` (`api_key="dummy"`, no auth by default).
4. **Tuning**: `configs/vllm_server.conf` overrides `MODEL_PATH`, `MAX_MODEL_LEN`, `GPU_MEMORY_UTILIZATION`, `TENSOR_PARALLEL_SIZE`, `PORT`, and RoPE scaling. OOM is addressed by lowering `MAX_MODEL_LEN` / `GPU_MEMORY_UTILIZATION`.
5. **Stop**: `./utils/cancel_job.sh <JOB_ID>` (the EXIT trap kills the vLLM child).

A second long-running GPU server, `grpo_backend_server` (7-day walltime), follows the same launch pattern for GRPO inference.

---

## 10. Job catalog

Submit any of these with `./utils/submit_job.sh <name>` (run `./utils/submit_job.sh --list` for the live list). Names are the `jobs/*.sbatch` stems, grouped by family.

### Dataset generation
- `egraphs_dataset`
- `egraphs_dataset_thinking`
- `egraphs_benchmarks_dataset`
- `egraphs_benchmarks_dataset_thinking_vllm`
- `egraphs_benchmarks_dataset_thinking_openrouter`

### SFT (supervised fine-tuning)
- `egraphs_benchmarks_sft`
- `egraphs_benchmarks_sft_cod_prepare`, `egraphs_benchmarks_sft_cod_train`
- `egraphs_benchmarks_sft_nocod_prepare`, `egraphs_benchmarks_sft_nocod_train`
- `egraphs_benchmarks_sft_merge_adapter`
- `flash_attn_install_sft` (env setup helper)

### GRPO - prepare / train
- `egraphs_benchmarks_grpo`, `egraphs_benchmarks_grpo_prepare`, `egraphs_benchmarks_grpo_train`
- `egraphs_benchmarks_grpo_cod_prepare`, `egraphs_benchmarks_grpo_cod_train`
- `egraphs_benchmarks_grpo_nocod_prepare`, `egraphs_benchmarks_grpo_nocod_train`
- `egraphs_benchmarks_grpo_indexed_prepare`, `egraphs_benchmarks_grpo_indexed_train`
- `egraphs_benchmarks_grpo_constrained_train`, `egraphs_benchmarks_grpo_constrained_cod_train`
- `egraphs_benchmarks_grpo_constrained_cod_v1_stable_train`, `egraphs_benchmarks_grpo_constrained_cod_v2_train`
- `egraphs_benchmarks_grpo_constrained_nocod_v1_stable_train`, `egraphs_benchmarks_grpo_constrained_v2_train`, `egraphs_benchmarks_grpo_constrained_v2_stable_train`
- `egraphs_benchmarks_grpo_lagrangian_cod_train`, `egraphs_benchmarks_grpo_lagrangian_nocod_train`

### GRPO - opt-loop / eval
- `egraphs_benchmarks_grpo_cod_opt_loop`, `egraphs_benchmarks_grpo_cod_opt_loop_multi`, `egraphs_benchmarks_grpo_nocod_opt_loop`, `egraphs_benchmarks_grpo_nocod_opt_loop_multi`
- `egraphs_benchmarks_grpo_indexed_opt_loop_multi`
- `egraphs_benchmarks_grpo_constrained_opt_loop_multi`, `egraphs_benchmarks_grpo_constrained_cod_opt_loop_multi`, `egraphs_benchmarks_grpo_constrained_cod_v1_stable_opt_loop_multi`, `egraphs_benchmarks_grpo_constrained_cod_v2_opt_loop_multi`
- `egraphs_benchmarks_grpo_constrained_nocod_v1_stable_opt_loop_multi`, `egraphs_benchmarks_grpo_constrained_v2_opt_loop_multi`, `egraphs_benchmarks_grpo_constrained_v2_stable_opt_loop_multi`
- `egraphs_benchmarks_grpo_lagrangian_cod_opt_loop_multi`, `egraphs_benchmarks_grpo_lagrangian_nocod_opt_loop_multi`
- `egraphs_benchmarks_grpo_cod_test_model`, `egraphs_benchmarks_grpo_nocod_test_model`

### Servers / interactive
- `vllm_server`
- `grpo_backend_server`
- `jupyter_notebook`

### Comparison / benchmark runners
- `run_all_rl_egraph`, `run_all_rl_egraph_haiku`
- `run_all_rl_egraph_missing`, `run_all_rl_egraph_missing_a`, `run_all_rl_egraph_missing_b`, `run_all_rl_egraph_missing_c`
- `run_codex_fhe_benchmarks_v3`
- `run_opencode_fhe_benchmarks`, `run_opencode_fhe_benchmarks_seed_b`
- `run_fhe_evolve_v2_execute_outputs`, `run_grpo_execute_outputs`
- `run_tree_50505_rerun`, `optimize_benchmarks`

> Note: `optimize_benchmarks.sbatch` and `run_tree_50505_rerun.sbatch` exist in `jobs/` without a same-named `scripts/job_specific/` script - they reuse a shared job script via their conf, consistent with the wrapper pattern in Section 5.
