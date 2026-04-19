#!/bin/bash
#SBATCH --job-name=run-all-rl-egraph-missing-a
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
# SLURM job: run_all_rl_egraph_missing_a
#
# Fix-A re-run: egraph timed out / silently dropped its row for these three
# benchmarks in the previous missing run, which then cascaded the agentic
# variants via missing_reference_vector_width (the runner reuses the egraph
# slot count as the reference width for expression-based variants).
#
# Targets: box_blur_32, matrix_mul_16, matrix_mul_32
#   - box_blur_32:  egraph compile_timeout (cascaded both agentic variants)
#   - matrix_mul_16: egraph row missing entirely (CSV write race; both agentic
#                    rows are valid, this re-run is just to repopulate egraph)
#   - matrix_mul_32: egraph runtime_codegen_timeout after 371s (agentic ran)
#
# Knob: COMPILE_TIMEOUT_SECONDS bumped to 14400 (4h) for the egraph compile
# + runtime-codegen steps. All three agentic variants re-run alongside so the
# reference_vector_width path is exercised end-to-end.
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

CONFIG_FILE="$PROJECT_ROOT/configs/run_all_rl_egraph_missing_a.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
