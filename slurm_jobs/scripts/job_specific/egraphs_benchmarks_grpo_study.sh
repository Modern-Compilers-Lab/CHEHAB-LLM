#!/bin/bash
#
# Generic runner for GRPO study modules (step0-step4, ablation table).
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$SLURM_JOBS_ROOT/.." && pwd)"

source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

JOB_NAME="${JOB_NAME:-egraphs_benchmarks_grpo_study}"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

: ${GRPO_STUDY_MODULE:="training.grpo.studies.step1_action_sanity"}
: ${MODEL_PATH:="$REPO_ROOT/chehab-llm/sft-grpo/training/sft/artifacts/final_model"}
: ${DATASET_PATH:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/data/fully_random_1000_exprs.txt"}
: ${OUTPUT_JSON:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs/study_output.json"}
: ${STEP2_METRICS:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs/step2_reward_architecture.json"}

: ${MAX_EXPRESSIONS:=50}
: ${MAX_NEW_TOKENS:=64}
: ${MAX_GROUPS:=20}
: ${GROUP_SIZE:=4}
: ${TEMPERATURE:=0.7}
: ${VALID_THRESHOLD:=0.8}
: ${LAMBDA_R:=0.7}
: ${LAMBDA_VALIDITY:=0.2}
: ${LAMBDA_FORMAT:=0.1}
: ${SEED:=3407}
: ${LAGRANGIAN_STEPS:=50}
: ${LAGRANGIAN_LR:=0.01}
: ${VALIDITY_THRESHOLD:=0.05}
: ${FORMAT_THRESHOLD:=0.01}

: ${ABLT_A_JSON:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs/A.json"}
: ${ABLT_B_JSON:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs/B.json"}
: ${ABLT_C_JSON:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs/C.json"}
: ${ABLT_D_JSON:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs/D.json"}
: ${ABLT_E_JSON:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs/E.json"}

: ${CONDA_ENV_NAME:="/scratch/$USER/conda_envs/sft"}
: ${CUDA_MODULE:="cuda/12.2.0"}
: ${MINICONDA_MODULE:="miniconda/3-4.11.0"}
: ${UNSLOTH_VLLM_STANDBY:=1}

setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"
setup_cleanup_trap

main() {
    if [[ -n "$CUDA_MODULE" ]]; then
        load_modules "$CUDA_MODULE" || log_warn "Failed to load CUDA module: $CUDA_MODULE"
    fi
    if [[ -n "$MINICONDA_MODULE" ]]; then
        load_modules "$MINICONDA_MODULE" || {
            log_error "Failed to load Miniconda module: $MINICONDA_MODULE"
            return 1
        }
    fi

    setup_conda_env "$CONDA_ENV_NAME" || {
        log_error "Failed to activate conda env: $CONDA_ENV_NAME"
        return 1
    }

    export PATH="$CONDA_ENV_NAME/bin:$PATH"
    export PYTHONPATH="$REPO_ROOT/chehab-llm/sft-grpo:$PYTHONPATH"
    export UNSLOTH_VLLM_STANDBY="${UNSLOTH_VLLM_STANDBY}"
    if [[ "$UNSLOTH_VLLM_STANDBY" == "1" ]]; then
        log_info "Enabled Unsloth vLLM standby mode (UNSLOTH_VLLM_STANDBY=1)."
    fi

    mkdir -p "$(dirname "$OUTPUT_JSON")"

    local cmd=(python -m "$GRPO_STUDY_MODULE")

    case "$GRPO_STUDY_MODULE" in
        training.grpo.studies.step0_cot_ablation|training.grpo.studies.step1_action_sanity|training.grpo.studies.step2_reward_architecture|training.grpo.studies.step4_full_evaluation)
            cmd+=(--model_path "$MODEL_PATH" --dataset "$DATASET_PATH" --output "$OUTPUT_JSON")
            cmd+=(--max_expressions "$MAX_EXPRESSIONS" --max_new_tokens "$MAX_NEW_TOKENS")
            ;;
    esac

    if [[ "$GRPO_STUDY_MODULE" == "training.grpo.studies.step1_action_sanity" ]]; then
        cmd+=(--valid_threshold "$VALID_THRESHOLD")
    fi

    if [[ "$GRPO_STUDY_MODULE" == "training.grpo.studies.step2_reward_architecture" ]]; then
        cmd+=(--max_groups "$MAX_GROUPS" --group_size "$GROUP_SIZE" --temperature "$TEMPERATURE")
        cmd+=(--lambda_r "$LAMBDA_R" --lambda_validity "$LAMBDA_VALIDITY" --lambda_format "$LAMBDA_FORMAT")
    fi

    if [[ "$GRPO_STUDY_MODULE" == "training.grpo.studies.step3_lagrangian_refinement" ]]; then
        cmd+=(--step2_metrics "$STEP2_METRICS" --output "$OUTPUT_JSON")
        cmd+=(--steps "$LAGRANGIAN_STEPS" --lr "$LAGRANGIAN_LR")
        cmd+=(--validity_threshold "$VALIDITY_THRESHOLD" --format_threshold "$FORMAT_THRESHOLD")
        cmd+=(--lambda_r "$LAMBDA_R" --lambda_validity "$LAMBDA_VALIDITY" --lambda_format "$LAMBDA_FORMAT")
    fi

    if [[ "$GRPO_STUDY_MODULE" == "training.grpo.studies.step4_full_evaluation" ]]; then
        cmd+=(--seed "$SEED")
    fi

    if [[ "$GRPO_STUDY_MODULE" == "training.grpo.studies.build_ablation_table" ]]; then
        cmd=(python -m "$GRPO_STUDY_MODULE" \
            --a "$ABLT_A_JSON" --b "$ABLT_B_JSON" --c "$ABLT_C_JSON" --d "$ABLT_D_JSON" --e "$ABLT_E_JSON" \
            --output "$OUTPUT_JSON")
    fi

    log_info "Running study module: $GRPO_STUDY_MODULE"
    log_command "${cmd[*]}"
    "${cmd[@]}"

    log_info "Study output saved to: $OUTPUT_JSON"
    return 0
}

if main; then
    exit_code=0
    log_job_footer $exit_code
    exit $exit_code
else
    exit_code=$?
    log_job_footer $exit_code
    exit $exit_code
fi
