#!/bin/bash
#SBATCH --job-name=egraphs_benchmarks_grpo_constrained_nocod_v1_stable_train
#SBATCH --partition=nvidia
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --constraint=80g
#SBATCH --gres=gpu:a100:1
#SBATCH --time=7-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu,kb5253@nyu.edu

#
# Stabilized constrained-nocod GRPO retrain (v1 cost reward).
# Mirrors the structure of egraphs_benchmarks_grpo_nocod_train.sbatch but
# points at the constrained-nocod_v1_stable train config.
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
export DATA_ROOT="$PROJECT_ROOT/data"
export CHECKPOINT_ROOT="$PROJECT_ROOT/checkpoints"

if [[ ! -d "$PROJECT_ROOT" ]]; then
    echo "ERROR: Project root not found: $PROJECT_ROOT"
    exit 1
fi

# Reuse the existing nocod thin wrapper. It just exports RUN_TRAIN=1 and
# delegates to scripts/job_specific/egraphs_benchmarks_grpo.sh, which reads
# all settings from the env populated by the config below.
JOB_SCRIPT="$PROJECT_ROOT/scripts/job_specific/egraphs_benchmarks_grpo_nocod_train.sh"

if [[ ! -f "$JOB_SCRIPT" ]]; then
    echo "ERROR: Job script not found: $JOB_SCRIPT"
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/egraphs_benchmarks_grpo_constrained_nocod_v1_stable_train.conf"
if [[ -f "$CONFIG_FILE" ]]; then
    set -a
    source "$CONFIG_FILE"
    set +a
fi

bash "$JOB_SCRIPT"
