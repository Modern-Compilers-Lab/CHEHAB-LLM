#!/bin/bash
#SBATCH --job-name=run-fhe-evolve-v2-execute
#SBATCH --partition=compute
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --time=4-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu

#
# SLURM job: run_fhe_evolve_v2_execute_outputs
#
# Takes per-cell best_program.vec files from an fhe-evolve-v2 results dir
# (e.g. mutation_crossover_reflection/, v1_validation_2axis/c3/, results
# from a future Phase 7 run), converts them to the lite-1.0 schema, and
# runs them through the shared veclang_runtime + he_template pipeline
# (the same one used by run_all_vs_egraph_rl_benchmarks.py for egraph /
# rl / agentic / fhe-evolve / GRPO variants). Produces a CSV with the
# same columns as all_vs_egraph_rl, tagged source=$V2_VARIANT.
#
# CPU-only. Sized like run_grpo_execute_outputs.sbatch (8 cores, 128GB)
# because the heavy lifting is the CHEHAB compile + SEAL HE build, not
# GPU work.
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

JOB_SCRIPT="$PROJECT_ROOT/scripts/job_specific/run_fhe_evolve_v2_execute_outputs.sh"
if [[ ! -f "$JOB_SCRIPT" ]]; then
    echo "ERROR: Job script not found: $JOB_SCRIPT"
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/run_fhe_evolve_v2_execute_outputs.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
