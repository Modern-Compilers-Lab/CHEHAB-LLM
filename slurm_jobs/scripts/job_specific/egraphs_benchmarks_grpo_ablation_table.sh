#!/bin/bash
set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export JOB_NAME="egraphs_benchmarks_grpo_ablation_table"
export GRPO_STUDY_MODULE="training.grpo.studies.build_ablation_table"
exec bash "$SCRIPT_DIR/egraphs_benchmarks_grpo_study.sh"
