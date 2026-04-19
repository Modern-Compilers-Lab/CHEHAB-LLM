#!/bin/bash
#SBATCH --job-name=run-all-rl-egraph-haiku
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
# SLURM job: run_all_rl_egraph_haiku
#
# Benchmarks the Claude Haiku agentic FHE optimizer's outputs through the
# real FHE compile + execution pipeline, the same way run_all_rl_egraph
# already does for the Claude (Sonnet/Opus) and FHE-Evolve agentic JSONs.
#
# The Haiku run produced one optimized_expression per benchmark (71 total)
# without ever executing the FHE pipeline itself - so it's wired into the
# agentic_without_execution slot. The output CSV's
# variant=agentic_without_execution rows therefore represent Haiku's
# optimized expressions, NOT the original Claude-without-execution ones.
#
# Distinct OUTPUT_CSV (..._haiku.csv) so the main all_vs_egraph_rl_benchmarks.csv
# is untouched. Merge selectively via scripts/merge_missing_into_main_csv.py
# if/when desired.
#
# Timeout: bumped to 28800s (8h) per compile/runtime-codegen step. fix-A used
# 14400s and that was enough for matrix_mul_32; doubling here gives headroom
# in case Haiku produced expressions that compile slower than the equivalent
# Claude ones (e.g. less common-subexpression sharing -> larger DAGs).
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

# Hard pre-flight: bail loudly if the Haiku JSON isn't on disk where the
# conf says it is, instead of letting the runner record N/A for every row.
HAIKU_JSON="$REPO_ROOT/results/agentic_fhe_optimizer_rawhaiku/agentic_fhe_optimizer_results_haiku.json"
if [[ ! -f "$HAIKU_JSON" ]]; then
    echo "ERROR: Haiku results JSON not found: $HAIKU_JSON"
    echo "       Confirm the path or update AGENTIC_WITHOUT_EXECUTION_JSON in"
    echo "       configs/run_all_rl_egraph_haiku.conf before submitting."
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/run_all_rl_egraph_haiku.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
