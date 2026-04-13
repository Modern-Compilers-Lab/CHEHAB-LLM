#!/bin/bash
#
# Job-specific script for GRPO test_grpo_opt_loop.py (multi-benchmark mode)
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$SLURM_JOBS_ROOT/.." && pwd)"

source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

JOB_NAME="${JOB_NAME:-egraphs_benchmarks_grpo_opt_loop_multi}"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

: ${GRPO_TEST_SCRIPT:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py"}
: ${MODEL_DIR:="${GRPO_ARTIFACT_DIR:-$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/artifacts}/final_model"}
: ${BASE_MODEL:=}
: ${TOKENIZER:=}
: ${BENCHMARKS_FILE:="$REPO_ROOT/RL/fhe_rl/datasets/benchmarks.txt"}
: ${MAX_ITERS:=5}
: ${MAX_NEW_TOKENS:=2048}
: ${TEMPERATURE:=0.2}
: ${TOP_P:=0.9}
: ${DEVICE_MAP:="auto"}
: ${TORCH_DTYPE:=}
: ${LOAD_IN_4BIT:=1}
: ${LOG_FILE:=}
: ${OUTPUT_FILE:=}
: ${VERBOSE:=0}
: ${UNSLOTH_VLLM_STANDBY:=1}

: ${GRPO_PROMPT_ACTION_MODE:=}
: ${GRPO_PROMPT_INCLUDE_COT:=}

# Context enhancement for indexed prompts (action candidate capping / previews)
: ${GRPO_MAX_ACTIONS:=64}
: ${GRPO_ACTIONS_SEED:=0}
: ${GRPO_SHUFFLE_ACTIONS:=1}
: ${GRPO_NO_UNCONDITIONAL_IDENTITY_RULES:=1}
: ${GRPO_INCLUDE_TARGET_PREVIEW:=1}
: ${GRPO_TARGET_PREVIEW_DEPTH:=1}
: ${GRPO_TARGET_PREVIEW_MAX_NODES:=48}
: ${GRPO_OMIT_EXPRESSION:=1}

: ${CONDA_ENV_NAME:="/scratch/$USER/conda_envs/sft"}
: ${CUDA_MODULE:="cuda/12.2.0"}
: ${MINICONDA_MODULE:="miniconda/3-4.11.0"}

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

    verify_file "$GRPO_TEST_SCRIPT" "GRPO opt loop script" || return 1
    verify_directory "$MODEL_DIR" "Model directory" || return 1
    verify_file "$BENCHMARKS_FILE" "Benchmarks file" || return 1

    local cmd=(python "$GRPO_TEST_SCRIPT" --model_dir "$MODEL_DIR")
    cmd+=(--benchmarks_file "$BENCHMARKS_FILE")
    cmd+=(--max_iters "$MAX_ITERS" --max_new_tokens "$MAX_NEW_TOKENS")
    cmd+=(--temperature "$TEMPERATURE" --top_p "$TOP_P" --device_map "$DEVICE_MAP")

    if [[ -n "$BASE_MODEL" ]]; then
        cmd+=(--base_model "$BASE_MODEL")
    fi
    if [[ -n "$TOKENIZER" ]]; then
        cmd+=(--tokenizer "$TOKENIZER")
    fi
    if [[ -n "$TORCH_DTYPE" ]]; then
        cmd+=(--torch_dtype "$TORCH_DTYPE")
    fi
    if [[ -n "$LOG_FILE" ]]; then
        cmd+=(--log_file "$LOG_FILE")
    fi
    if [[ -n "$OUTPUT_FILE" ]]; then
        cmd+=(--output_file "$OUTPUT_FILE")
    fi
    if [[ "$LOAD_IN_4BIT" -eq 1 ]]; then
        cmd+=(--load_in_4bit)
    else
        cmd+=(--no_load_in_4bit)
    fi
    if [[ "$VERBOSE" -eq 1 ]]; then
        cmd+=(--verbose)
    fi
    if [[ -n "$GRPO_PROMPT_ACTION_MODE" ]]; then
        cmd+=(--prompt_action_mode "$GRPO_PROMPT_ACTION_MODE")
    fi
    if [[ -n "$GRPO_PROMPT_INCLUDE_COT" ]]; then
        if [[ "$GRPO_PROMPT_INCLUDE_COT" -eq 1 ]]; then
            cmd+=(--prompt_include_cot)
        else
            cmd+=(--prompt_no_include_cot)
        fi
    fi

    if [[ "${GRPO_PROMPT_ACTION_MODE:-}" == "indexed" ]]; then
        cmd+=(--max_actions "$GRPO_MAX_ACTIONS" --actions_seed "$GRPO_ACTIONS_SEED")
        if [[ "$GRPO_SHUFFLE_ACTIONS" -eq 1 ]]; then
            cmd+=(--shuffle_actions)
        fi
        if [[ "$GRPO_NO_UNCONDITIONAL_IDENTITY_RULES" -eq 1 ]]; then
            cmd+=(--no_unconditional_identity_rules)
        fi
        if [[ "$GRPO_INCLUDE_TARGET_PREVIEW" -eq 1 ]]; then
            cmd+=(--include_target_preview)
        fi
        cmd+=(--target_preview_depth "$GRPO_TARGET_PREVIEW_DEPTH" --target_preview_max_nodes "$GRPO_TARGET_PREVIEW_MAX_NODES")
        if [[ "$GRPO_OMIT_EXPRESSION" -eq 1 ]]; then
            cmd+=(--omit_expression)
        fi
    fi

    log_info "Running GRPO opt loop (multi-benchmark)"
    log_command "${cmd[*]}"
    "${cmd[@]}"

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
