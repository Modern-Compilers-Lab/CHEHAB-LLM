#!/bin/bash
#SBATCH --job-name=tree-50505-rerun
#SBATCH --partition=compute
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --time=4:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu,kb5253@nyu.edu

#
# SLURM job: run_tree_50505_rerun
#
# Re-runs tree_50-50-5_poly through the full veclang_runtime + HE evaluation
# pipeline for all four approaches.  Two passes are required because
# agentic_real_execution can only point to one JSON at a time:
#
#   Pass 1 — standard variants:
#     egraph, fhe_evolve_raw, agentic_without_execution (Claude),
#     agentic_real_execution (Claude)
#     → results/tree_50505_rerun_standard.csv
#
#   Pass 2 — opencode Kimi-K2-Thinking seed_b:
#     egraph (to set reference_vector_width) +
#     agentic_real_execution backed by the opencode seed_b JSON
#     → results/tree_50505_rerun_opencode.csv
#
# Both passes use COMPILE_TIMEOUT_SECONDS=3600 (1 h) — tree_50-50-5_poly
# produces short expressions (71–84 chars) so fheco is fast here.
#

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    if [[ "$(basename "$SLURM_SUBMIT_DIR")" == "slurm_jobs" ]]; then
        PROJECT_ROOT="$SLURM_SUBMIT_DIR"
        REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
    else
        PROJECT_ROOT="$SLURM_SUBMIT_DIR/slurm_jobs"
        REPO_ROOT="$SLURM_SUBMIT_DIR"
    fi
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
fi

export LOG_BASE_DIR="$PROJECT_ROOT/logs"
export REPO_ROOT

if [[ ! -d "$PROJECT_ROOT" ]]; then
    echo "ERROR: Project root not found: $PROJECT_ROOT"
    exit 1
fi

JOB_SCRIPT="$PROJECT_ROOT/scripts/job_specific/run_all_rl_egraph.sh"
if [[ ! -f "$JOB_SCRIPT" ]]; then
    echo "ERROR: Job script not found: $JOB_SCRIPT"
    exit 1
fi

pass1_rc=0
pass2_rc=0

# ── Pass 1: standard variants ──────────────────────────────────────────────
echo "========================================"
echo "Pass 1: egraph + fhe_evolve + Claude agentic variants"
echo "========================================"
(
    export BENCHMARK_FILTERS="tree_50-50-5_poly"
    export VARIANTS="egraph fhe_evolve_raw agentic_without_execution agentic_real_execution"
    export COMPILE_TIMEOUT_SECONDS=3600
    export OUTPUT_CSV="$REPO_ROOT/results/tree_50505_rerun_standard.csv"
    export RL_CONDA_ENV="/scratch/kb5253/conda_envs/chehab_rl"
    export SEAL_CMAKE_PREFIX_PATH="${SCRATCH}/conda_envs/chehab"
    bash "$JOB_SCRIPT"
)
pass1_rc=$?
echo "Pass 1 finished (exit ${pass1_rc})"

# ── Pass 2: opencode Kimi-K2-Thinking seed_b ──────────────────────────────
echo "========================================"
echo "Pass 2: opencode Kimi-K2-Thinking seed_b"
echo "========================================"
(
    export BENCHMARK_FILTERS="tree_50-50-5_poly"
    export VARIANTS="egraph agentic_real_execution"
    export COMPILE_TIMEOUT_SECONDS=3600
    export OUTPUT_CSV="$REPO_ROOT/results/tree_50505_rerun_opencode.csv"
    export AGENTIC_REAL_EXECUTION_JSON="$REPO_ROOT/results/fhe-agentic-opencode/opencode_fhe_optimizer_tools_only_results__openrouter_moonshotai_kimi-k2-thinking_seed_b.json"
    export RL_CONDA_ENV="/scratch/kb5253/conda_envs/chehab_rl"
    export SEAL_CMAKE_PREFIX_PATH="${SCRATCH}/conda_envs/chehab"
    bash "$JOB_SCRIPT"
)
pass2_rc=$?
echo "Pass 2 finished (exit ${pass2_rc})"

# ── Final status ───────────────────────────────────────────────────────────
if [[ $pass1_rc -ne 0 || $pass2_rc -ne 0 ]]; then
    echo "ERROR: one or both passes failed (pass1=${pass1_rc} pass2=${pass2_rc})"
    exit 1
fi
echo "Both passes completed successfully."
echo "  Standard: $REPO_ROOT/results/tree_50505_rerun_standard.csv"
echo "  Opencode: $REPO_ROOT/results/tree_50505_rerun_opencode.csv"
