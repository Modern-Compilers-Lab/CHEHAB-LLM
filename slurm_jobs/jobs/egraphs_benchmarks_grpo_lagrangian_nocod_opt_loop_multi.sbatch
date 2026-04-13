#!/bin/bash
#SBATCH --job-name=egraphs_benchmarks_grpo_lagrangian_nocod_opt_loop_multi
#SBATCH --partition=nvidia
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --constraint=80g
#SBATCH --gres=gpu:a100:1
#SBATCH --time=7-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu,kb5253@nyu.edu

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

JOB_SCRIPT="$PROJECT_ROOT/scripts/job_specific/egraphs_benchmarks_grpo_opt_loop_multi.sh"
CONFIG_FILE="$PROJECT_ROOT/configs/egraphs_benchmarks_grpo_lagrangian_nocod_opt_loop_multi.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi
bash "$JOB_SCRIPT"
