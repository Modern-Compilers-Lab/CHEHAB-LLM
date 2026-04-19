#!/bin/bash
#SBATCH --job-name=run-all-rl-egraph-missing-c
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
# SLURM job: run_all_rl_egraph_missing_c
#
# Fix-C re-run: gx_kernel_32 and gy_kernel_32 had their agentic_without_execution
# variant fail at runtime codegen with:
#   veclang_runtime_error: basic_string::_M_construct null not valid
# This is a null-string crash inside the veclang code generator, triggered by
# something in the optimized_expression field of the agentic_without_execution
# JSON for these two benchmarks. The egraph and agentic_real_execution rows
# for the same benchmarks are valid in the previous CSV.
#
# PREREQUISITE BEFORE SUBMITTING:
#   The agentic_without_execution JSON entries for gx_kernel_32 and
#   gy_kernel_32 must be repaired so their optimized_expression no longer
#   feeds a null string into veclang. Confirm a fix is in place by reading
#   the relevant entries in the agentic-claude JSON pointed to by
#   AGENTIC_WITHOUT_EXECUTION_JSON (or the default path the runner uses)
#   before submitting.
#
# Note: VARIANTS includes egraph as the first entry purely so the runner has
# a BUILTIN_COMPILE_VARIANT to source the reference_vector_width from. The
# python runner has no CLI flag to inject this width directly, so dropping
# egraph would re-trigger missing_reference_vector_width.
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

CONFIG_FILE="$PROJECT_ROOT/configs/run_all_rl_egraph_missing_c.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
