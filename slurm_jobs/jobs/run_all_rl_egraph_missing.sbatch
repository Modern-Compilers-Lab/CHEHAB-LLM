#!/bin/bash
#SBATCH --job-name=run-all-rl-egraph-missing
#SBATCH --partition=compute
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --time=4-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu,kb5253@nyu.edu

#
# SLURM job: run_all_rl_egraph_missing
#
# Re-runs scripts/run_all_vs_egraph_rl_benchmarks.py for the small subset of
# benchmarks that were dropped from the previous CSV because their entries in
# results/fhe-agentic-claude/*.json were missing at runtime. The JSONs have
# since been backfilled; this job fills in the missing rows without redoing
# the ~70 benchmarks already in results/all_vs_egraph_rl_benchmarks.csv.
#
# Reuses the run_all_rl_egraph job script (same SEAL pre-flight, module load,
# conda/venv activation, argv assembly). The narrowing happens purely via the
# companion config file: BENCHMARK_FILTERS + OUTPUT_CSV.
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

CONFIG_FILE="$PROJECT_ROOT/configs/run_all_rl_egraph_missing.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
