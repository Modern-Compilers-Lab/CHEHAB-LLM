#!/bin/bash
#SBATCH --job-name=run-all-rl-egraph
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
# SLURM job: run_all_rl_egraph
#
# Runs scripts/run_all_vs_egraph_rl_benchmarks.py across all variants:
#   egraph, rl,
#   agentic_{real,without}_execution                      (claude-sonnet)
#   agentic_codex_{real,without}_execution
#   agentic_haiku_without_execution
#   agentic_opencode_real_execution
#   fhe_evolve_v1, fhe_evolve_v2_c{3,4,45,5,6,7}
#   grpo_v1_nocod, grpo_v1_cod_stable, grpo_v2_cod_structural
#
# All JSON inputs read from the by_variant/ snapshot under
# results/comparaisons_v2/2026-05-10/raw_inputs/by_variant/.
#
# CPU-only (no GPU): the heavy lifting is the CHEHAB egraph/RL search plus
# the SEAL HE build and execution loop. Sized for CPU-high / RAM-high
# (8 cores, 128GB) so egraph search at large tree depths won't OOM.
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

CONFIG_FILE="$PROJECT_ROOT/configs/run_all_rl_egraph.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
