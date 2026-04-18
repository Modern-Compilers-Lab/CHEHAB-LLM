#!/bin/bash
#SBATCH --job-name=run_codex_fhe_benchmarks_v3_sort_4
#SBATCH --partition=compute
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --time=12:00:00
#SBATCH --export=ALL
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu,kb5253@nyu.edu

#
# SLURM job: run_codex_fhe_benchmarks_v3_sort_4
#
# Runs scripts/run_all_vs_egraph_rl_benchmarks.py against the codex
# (raw v3) results JSON so the CHEHAB veclang_runtime + he_template
# pipeline measures compile_time / execution_time / noise_budget for
# the codex-optimized expressions — exactly the same pipeline used for
# the egraph / rl / agentic / fhe_evolve / opencode variants.
#
# The codex JSON is plugged into the "agentic_real_execution" variant
# slot (schema is identical) and that is the only variant enabled
# alongside the egraph baseline, so the run produces codex-only timings
# without touching the main variants CSV.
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

mkdir -p "$PROJECT_ROOT/logs/jobs/run_codex_fhe_benchmarks_v3_sort_4"

if [[ ! -d "$PROJECT_ROOT" ]]; then
    echo "ERROR: Project root not found: $PROJECT_ROOT"
    exit 1
fi

# Reuse the run_all_rl_egraph job script — it's the one that drives
# scripts/run_all_vs_egraph_rl_benchmarks.py (SEAL pre-flight, module load,
# conda/venv activation, argv assembly). The config below narrows it to a
# single variant sourced from the codex raw v3 JSON.
JOB_SCRIPT="$PROJECT_ROOT/scripts/job_specific/run_all_rl_egraph.sh"
if [[ ! -f "$JOB_SCRIPT" ]]; then
    echo "ERROR: Job script not found: $JOB_SCRIPT"
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/run_codex_fhe_benchmarks_v3.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
