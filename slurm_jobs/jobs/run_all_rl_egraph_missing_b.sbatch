#!/bin/bash
#SBATCH --job-name=run-all-rl-egraph-missing-b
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
# SLURM job: run_all_rl_egraph_missing_b
#
# Fix-B re-run: tree_50-50-5_poly failed because the egraph compile step
# could not open benchmarks/polynomials_coyote/polynomial_trees/tree_50-50_5_1.txt
# (only tree_50-50_5_2.txt is on disk). The egraph failure cascaded to both
# agentic variants via missing_reference_vector_width.
#
# PREREQUISITE BEFORE SUBMITTING:
#   The missing input file must exist on disk. Either:
#     - regenerate tree_50-50_5_1.txt with the same generator that produced
#       the other tree_50-50_*_*.txt files, OR
#     - copy/symlink tree_50-50_5_2.txt to tree_50-50_5_1.txt if the _1/_2
#       split is just a pair of equivalent samples.
#   Confirm with:
#     ls benchmarks/polynomials_coyote/polynomial_trees/tree_50-50_5_*.txt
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

# Hard pre-flight: bail loudly if the missing tree file still isn't on disk.
TREE_FILE="$REPO_ROOT/benchmarks/polynomials_coyote/polynomial_trees/tree_50-50_5_1.txt"
if [[ ! -f "$TREE_FILE" ]]; then
    echo "ERROR: Required input still missing: $TREE_FILE"
    echo "       Restore it before submitting this job (see header comment)."
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/run_all_rl_egraph_missing_b.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
