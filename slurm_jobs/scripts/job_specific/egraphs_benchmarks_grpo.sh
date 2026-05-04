#!/bin/bash
#
# Job-specific script for GRPO training on the egraphs benchmarks dataset
#

set -e
set -o pipefail

# Get the absolute path to the scripts directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$SLURM_JOBS_ROOT/.." && pwd)"

# Source common utilities
source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

# Job configuration
JOB_NAME="egraphs_benchmarks_grpo"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"
DATA_ROOT="${DATA_ROOT:-$SLURM_JOBS_ROOT/data}"

# Default configuration (can be overridden by config file or environment variables)
## Script locations
: ${GRPO_SCRIPT_DIR:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo"}
: ${PREPARE_SCRIPT:="$GRPO_SCRIPT_DIR/prepare_data.py"}
: ${TRAIN_SCRIPT:="$GRPO_SCRIPT_DIR/train.py"}
: ${TRAIN_MODULE:="training.grpo.train"}

## Data preparation inputs/outputs
: ${INPUT_JSONL:="$DATA_ROOT/thinking_benchmarks_dataset_openrouter.jsonl"}
: ${DATASET_OUT:="$GRPO_SCRIPT_DIR/data/hf_dataset"}
: ${GRPO_OUTPUT_DIR:="$GRPO_SCRIPT_DIR/outputs"}
: ${GRPO_ARTIFACT_DIR:="$GRPO_SCRIPT_DIR/artifacts"}
: ${DATASET_OVERWRITE:=1}
: ${GRPO_PREP_ACTION_MODE:="json"}
: ${GRPO_PREP_INCLUDE_COT:=1}
: ${MAX_PROMPT_TOKENS:=}
: ${MAX_TOTAL_TOKENS:=}

## Context enhancement for indexed prompts (action candidate capping / previews)
# These only take effect when GRPO_PREP_ACTION_MODE="indexed".
: ${GRPO_MAX_ACTIONS:=64}
: ${GRPO_ACTIONS_SEED:=0}
: ${GRPO_SHUFFLE_ACTIONS:=1}
: ${GRPO_NO_UNCONDITIONAL_IDENTITY_RULES:=1}
: ${GRPO_INCLUDE_TARGET_PREVIEW:=1}
: ${GRPO_TARGET_PREVIEW_DEPTH:=1}
: ${GRPO_TARGET_PREVIEW_MAX_NODES:=48}
: ${GRPO_OMIT_EXPRESSION:=1}

## Policy / tokenizer
: ${POLICY_MODEL:="$REPO_ROOT/chehab-llm/sft-grpo/training/sft/artifacts/final_model"}
: ${POLICY_IS_ADAPTER:=0}

## Environment
: ${PYTHON_VENV_PATH:="$SCRATCH/.uv_envs/unsloth_env"}
: ${CUDA_MODULE:="cuda/12.2.0"}

## vLLM Optimization
: ${VLLM_GPU_MEMORY_UTILIZATION:=0.50}
: ${UNSLOTH_VLLM_STANDBY:=1}

## GPU utilization logger (informational)
: ${GPU_UTIL_LOG_INTERVAL:=60}
## Training CUDA visibility (use server mode to dedicate GPU1 to vLLM)
: ${TRAIN_CUDA_VISIBLE_DEVICES:=}
## Training memory controls (keep context sizes; reduce VRAM via precision/checkpointing)
: ${LOAD_IN_4BIT:=1}
: ${GRADIENT_CHECKPOINTING:=1}

## LoRA/QLoRA
: ${GRPO_BASE_MODEL:=}
: ${LORA_R:=32}
: ${LORA_ALPHA:=64}
: ${LORA_DROPOUT:=0.05}
: ${LORA_TARGET_MODULES:="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"}

## Control flags
: ${RUN_PREPARE:=0}
: ${RUN_TRAIN:=0}

## Training hyperparameters
: ${BATCH_SIZE:=8}
: ${EVAL_BATCH_SIZE:="$BATCH_SIZE"}
: ${NUM_GENERATIONS:=8}
: ${NUM_PROCESSES:=1}
: ${BETA:=0.01}
: ${LOGGING_STEPS:=1}
: ${EVAL_STEPS:=0}
: ${EPOCHS:=1}
: ${LEARNING_RATE:=2e-6}
: ${WARMUP_STEPS:=100}
: ${TEMPERATURE:=0.9}
: ${TOP_P:=0.95}
: ${SEED:=3407}
## 8k context profile (prompt + new tokens should be <= VLLM_MAX_MODEL_LEN)
# Override via env if a specific run needs a different split.
: ${MAX_SEQ_LENGTH:=8192}
: ${MAX_PROMPT_LENGTH:=8064}
: ${MAX_NEW_TOKENS:=128}
## Accumulation to keep effective batch reasonable with tiny per-step batches
: ${GRAD_ACCUM:=4}
## Optimizer (memory-friendly default for full-weight training)
: ${OPTIM:="paged_adamw_8bit"}
## Model dtype / attention implementation
: ${TORCH_DTYPE:="bfloat16"}
: ${ATTN_IMPLEMENTATION:="flash_attention_2"}
## Logging (Weights & Biases)
: ${REPORT_TO:="wandb"}
: ${WANDB_PROJECT:=}
: ${WANDB_ENTITY:=}
: ${WANDB_RUN_NAME:=}
: ${WANDB_API_KEY:=}
: ${POLICY_LOCAL_FILES_ONLY:=0}

## Reward shaping (passed through to train.py)
: ${REWARD_VALID_JSON:=0.0}
: ${REWARD_APPLICABLE:=0.05}
: ${REWARD_IMPROVEMENT:=20.0}

## Constrained GRPO (Lagrangian scalarized advantages)
: ${USE_LAGRANGIAN_CONSTRAINTS:=0}
: ${LAMBDA_R:=1.0}
: ${LAMBDA_VALIDITY:=0.2}
: ${LAMBDA_FORMAT:=0.1}
: ${LAGRANGIAN_LR:=0.01}
: ${LAGRANGIAN_VALIDITY_THRESHOLD:=0.05}
: ${LAGRANGIAN_FORMAT_THRESHOLD:=0.01}

# Initialize logging
setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"

# Setup cleanup trap
setup_cleanup_trap

# Function to setup cache environments (HF, PyTorch, etc.)
setup_cache_environment() {
    log_info "Setting up cache environments..."

    local BASE_CACHE_DIR="/scratch/$USER/cache"
    local cache_dirs=("hf" "torch" "torch_compile")
    for dir in "${cache_dirs[@]}"; do
        ensure_directory "$BASE_CACHE_DIR/$dir"
    done

    export XDG_CACHE_HOME="/scratch/$USER/cache"
    export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/hf}"
    export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$XDG_CACHE_HOME/hf}"
    export TORCH_HOME="$XDG_CACHE_HOME/torch"
    export TORCH_COMPILE_CACHE_DIR="$XDG_CACHE_HOME/torch_compile"
    export TORCHDYNAMO_CACHE_DIR="$XDG_CACHE_HOME/torch_compile"
    # Fix Quota Exceeded on /home/kb5253 for vLLM and FlashInfer
    export VLLM_NO_USAGE_STATS=1
    export VLLM_DO_NOT_TRACK=1
    export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
    export FLASHINFER_CUBIN_DIR="$XDG_CACHE_HOME/flashinfer_cubin"
    export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"

    mkdir -p "$HF_HOME" "$TORCH_HOME" "$TORCH_COMPILE_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$FLASHINFER_CUBIN_DIR" "$TRITON_CACHE_DIR"
    export TOKENIZERS_PARALLELISM="false"

    log_info "Cache directories configured:"
    log_info "  HF_HOME: $HF_HOME"
    log_info "  TORCH_HOME: $TORCH_HOME"
    log_info "  TORCH_COMPILE_CACHE_DIR: $TORCH_COMPILE_CACHE_DIR"
    log_info "  XDG_CACHE_HOME: $XDG_CACHE_HOME"
}

# Function to check GPU availability
check_gpu() {
    log_info "Checking GPU availability..."
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
    else
        log_warn "nvidia-smi not found, cannot verify GPU"
    fi
}

resolve_policy_model_for_local_use() {
    local configured_model="$POLICY_MODEL"

    if [[ -d "$configured_model" && -f "$configured_model/adapter_config.json" ]]; then
        local parent_dir
        local base_name
        parent_dir="$(dirname "$configured_model")"
        base_name="$(basename "$configured_model")"

        local merged_candidate="$parent_dir/${base_name}_merged_16bit"
        if [[ -d "$merged_candidate" && -f "$merged_candidate/config.json" ]]; then
            POLICY_MODEL="$merged_candidate"
            log_info "Found merged local SFT model for GRPO: $POLICY_MODEL"
        fi
    fi

    if [[ -d "$POLICY_MODEL" ]]; then
        POLICY_LOCAL_FILES_ONLY=1
        log_info "Policy model resolves to a local directory; enabling local-only model resolution."
    fi
}

# Function to start a background logger for GPU utilization
function start_gpu_util_logger() {
    local interval="${GPU_UTIL_LOG_INTERVAL:-60}"
    local log_target="${JOB_LOG_FILE:-$JOB_LOG_DIR/job_${SLURM_JOB_ID:-local}_gpu.log}"
    log_info "Starting GPU utilization logger (interval=${interval}s)..."
    {
        while true; do
            nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used --format=csv 2>/dev/null | \
            awk -v date="$(date +"%Y-%m-%d %H:%M:%S")" 'NR==1{print "[GPU_UTIL]", date, $0} NR>1 && $0!=""{print "[GPU_UTIL]", date, $0}' >> "$log_target"
            sleep $interval
        done
    } &
    GPU_LOGGER_PID=$!
    # Update trap to stop this background process without leaving a noisy job-control message.
    register_cleanup "kill $GPU_LOGGER_PID 2>/dev/null || true; wait $GPU_LOGGER_PID 2>/dev/null || true"
}

# Main job function
main() {
    log_info "Starting GRPO training pipeline for benchmarks dataset..."

    # Load CUDA module if available
    if [[ -n "$CUDA_MODULE" ]]; then
        log_info "Loading CUDA module: $CUDA_MODULE"
        if ! load_modules "$CUDA_MODULE"; then
            log_warn "Could not load module $CUDA_MODULE; continuing"
        fi
    fi

    # Activate Python virtual environment
    log_info "Activating Python virtual environment: $PYTHON_VENV_PATH"
    if [[ ! -d "$PYTHON_VENV_PATH" ]]; then
        log_error "Python virtual environment directory does not exist: $PYTHON_VENV_PATH"
        return 1
    fi
    if [[ ! -f "$PYTHON_VENV_PATH/bin/activate" ]]; then
        log_error "Virtual environment activation script not found: $PYTHON_VENV_PATH/bin/activate"
        return 1
    fi
    # shellcheck source=/dev/null
    source "$PYTHON_VENV_PATH/bin/activate"
    # Ensure we use the virtual environment's python/pip explicitly
    export PATH="$PYTHON_VENV_PATH/bin:$PATH"
    export PYTHONNOUSERSITE=1
    local PYTHON_BIN="$PYTHON_VENV_PATH/bin/python"
    if [[ ! -x "$PYTHON_BIN" ]]; then
        log_error "Expected Python binary is missing or not executable: $PYTHON_BIN"
        return 1
    fi
    log_info "Python resolved to: $PYTHON_BIN"
    log_info "Python version: $($PYTHON_BIN --version 2>&1)"

    # Setup cache environments
    setup_cache_environment

    # Add repo root and script dir to PYTHONPATH so 'training' package is importable
    export PYTHONPATH="$REPO_ROOT/chehab-llm/sft-grpo:${GRPO_SCRIPT_DIR}:${PYTHONPATH}"

    # Verify required Python packages are available in this env
    if ! "$PYTHON_BIN" -c "import datasets" > /dev/null 2>&1; then
        log_error "Python package 'datasets' not available in this environment."
        log_error "Resolved python: $PYTHON_BIN"
        log_error "Try: $PYTHON_VENV_PATH/bin/python -m pip install datasets"
        return 1
    fi

    # GPU checks only needed for training (prepare runs on CPU-only compute nodes)
    if [[ "$RUN_TRAIN" -eq 1 ]]; then
        check_gpu

        if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
            export CUDA_VISIBLE_DEVICES="0,1"
            log_info "CUDA_VISIBLE_DEVICES not set; defaulting to $CUDA_VISIBLE_DEVICES"
        else
            log_info "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
        fi

        start_gpu_util_logger

        if ! "$PYTHON_BIN" -c "from trl import GRPOTrainer" > /dev/null 2>&1; then
            log_error "Python package 'trl' with GRPOTrainer not available in this environment."
            log_error "Resolved python: $PYTHON_BIN"
            log_error "Try: $PYTHON_VENV_PATH/bin/python -m pip install trl"
            return 1
        fi
        if ! "$PYTHON_BIN" - <<'PY' > /dev/null 2>&1
import os
import torch

if not torch.cuda.is_available():
    raise SystemExit(1)

device_count = torch.cuda.device_count()
if device_count < 1:
    raise SystemExit(1)

first_name = torch.cuda.get_device_name(0)
print(f"torch={torch.__version__} cuda={torch.version.cuda} devices={device_count} first={first_name}")
PY
        then
            log_error "Torch CUDA preflight failed. PyTorch cannot see a CUDA device from this Python environment."
            log_error "Resolved python: $PYTHON_BIN"
            log_error "Diagnostic output:"
            "$PYTHON_BIN" - <<'PY' || true
import os
import sys

try:
    import torch
except Exception as exc:
    print(f"import_torch_failed={exc}")
    sys.exit(0)

print(f"torch.__version__={torch.__version__}")
print(f"torch.version.cuda={torch.version.cuda}")
print(f"torch.cuda.is_available={torch.cuda.is_available()}")
print(f"torch.cuda.device_count={torch.cuda.device_count()}")
print(f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
try:
    torch.cuda.init()
    print("torch.cuda.init=ok")
except Exception as exc:
    print(f"torch.cuda.init_error={exc}")
if torch.cuda.is_available() and torch.cuda.device_count() > 0:
    print(f"torch.cuda.get_device_name(0)={torch.cuda.get_device_name(0)}")
PY
            log_error "Install a CUDA-enabled PyTorch build in this env (CPU-only torch will fail with Unsloth)."
            return 1
        fi
        log_info "Torch CUDA preflight passed."
    else
        log_info "Skipping GPU checks (prepare-only mode)"
    fi

    # Data preparation
    if [[ "$RUN_PREPARE" -eq 1 ]]; then
        if [[ -e "$DATASET_OUT" && "$DATASET_OVERWRITE" -ne 1 ]]; then
            log_info "Dataset already exists and overwrite is disabled; skipping preparation."
            log_info "  Dataset path: $DATASET_OUT"
        else
            verify_file "$PREPARE_SCRIPT" "Prepare data script" || return 1
            verify_file "$INPUT_JSONL" "Input JSONL dataset" || return 1
            ensure_directory "$(dirname "$DATASET_OUT")"

            log_separator "="
            log_info "Preparing GRPO dataset..."
            log_info "  Input JSONL: $INPUT_JSONL"
            log_info "  Output dataset: $DATASET_OUT"
            log_separator "="

            PREP_CMD="$PYTHON_BIN $PREPARE_SCRIPT \
                --input $INPUT_JSONL \
                --output $DATASET_OUT \
                --action_mode $GRPO_PREP_ACTION_MODE"
            if [[ -n "$MAX_PROMPT_TOKENS" ]]; then
                PREP_CMD="$PREP_CMD --max_prompt_tokens $MAX_PROMPT_TOKENS"
            fi
            if [[ -n "$MAX_TOTAL_TOKENS" ]]; then
                PREP_CMD="$PREP_CMD --max_total_tokens $MAX_TOTAL_TOKENS"
            fi
            if [[ "$GRPO_PREP_INCLUDE_COT" -eq 1 ]]; then
                PREP_CMD="$PREP_CMD --include_cot"
            else
                PREP_CMD="$PREP_CMD --no_include_cot"
            fi
            if [[ "$GRPO_PREP_ACTION_MODE" == "indexed" ]]; then
                PREP_CMD="$PREP_CMD --max_actions $GRPO_MAX_ACTIONS --actions_seed $GRPO_ACTIONS_SEED"
                if [[ "$GRPO_SHUFFLE_ACTIONS" -eq 1 ]]; then
                    PREP_CMD="$PREP_CMD --shuffle_actions"
                fi
                if [[ "$GRPO_NO_UNCONDITIONAL_IDENTITY_RULES" -eq 1 ]]; then
                    PREP_CMD="$PREP_CMD --no_unconditional_identity_rules"
                fi
                if [[ "$GRPO_INCLUDE_TARGET_PREVIEW" -eq 1 ]]; then
                    PREP_CMD="$PREP_CMD --include_target_preview"
                fi
                PREP_CMD="$PREP_CMD --target_preview_depth $GRPO_TARGET_PREVIEW_DEPTH --target_preview_max_nodes $GRPO_TARGET_PREVIEW_MAX_NODES"
                if [[ "$GRPO_OMIT_EXPRESSION" -eq 1 ]]; then
                    PREP_CMD="$PREP_CMD --omit_expression"
                fi
            fi
            if [[ "$DATASET_OVERWRITE" -eq 1 ]]; then
                PREP_CMD="$PREP_CMD --overwrite"
            fi
            log_command "$PREP_CMD"
            local prep_status=0
            log_duration "Dataset preparation" eval "$PREP_CMD" || prep_status=$?
            if [[ $prep_status -ne 0 ]]; then
                return $prep_status
            fi
        fi
    else
        log_info "Skipping dataset preparation (RUN_PREPARE=$RUN_PREPARE)"
    fi

    # Training
    if [[ "$RUN_TRAIN" -eq 1 ]]; then
        verify_file "$TRAIN_SCRIPT" "Training script" || return 1
        verify_directory "$DATASET_OUT" "Prepared dataset directory" || return 1
        resolve_policy_model_for_local_use

        # Validate that the resolved policy model directory exists and contains config.json.
        if [[ -d "$POLICY_MODEL" ]]; then
            if [[ ! -f "$POLICY_MODEL/config.json" ]]; then
                log_error "Policy model directory exists but is missing config.json: $POLICY_MODEL"
                log_error "The SFT merge step may have failed. Re-run SFT training with EXPORT_MERGED_16BIT=1."
                log_error "Directory contents: $(ls -1 "$POLICY_MODEL" 2>/dev/null | head -20)"
                return 1
            fi
        elif [[ "$POLICY_MODEL" == /* ]]; then
            # Absolute path that is not a directory — model is simply missing.
            log_error "Policy model directory does not exist: $POLICY_MODEL"
            log_error "Run the SFT training job first to produce the merged model."
            return 1
        fi

        if [[ "$LOAD_IN_4BIT" -eq 0 ]]; then
            log_info "LoRA enabled; enabling 4-bit loading to reduce memory."
            LOAD_IN_4BIT=1
        fi
        if [[ -d "$POLICY_MODEL" && -f "$POLICY_MODEL/adapter_config.json" ]]; then
            POLICY_IS_ADAPTER=1
            log_info "Using PEFT adapter for GRPO training: $POLICY_MODEL"
        else
            POLICY_IS_ADAPTER=0
            log_info "LoRA enabled; training will wrap the full policy model."
        fi

        local train_gpus
        if [[ -n "$TRAIN_CUDA_VISIBLE_DEVICES" ]]; then
            train_gpus="$TRAIN_CUDA_VISIBLE_DEVICES"
        elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
            train_gpus="$CUDA_VISIBLE_DEVICES"
        else
            train_gpus="all"
        fi
        log_info "TRAIN GPU(S)=${train_gpus}"

        log_separator "="
        
        local alloc_conf="${PYTORCH_CUDA_ALLOC_CONF:-${PYTORCH_ALLOC_CONF:-}}"
        export UNSLOTH_VLLM_STANDBY="${UNSLOTH_VLLM_STANDBY}"
        if [[ "$UNSLOTH_VLLM_STANDBY" == "1" ]]; then
            log_info "Enabled Unsloth vLLM standby mode (UNSLOTH_VLLM_STANDBY=1)."
            if [[ -n "$alloc_conf" && "$alloc_conf" == *expandable_segments* ]]; then
                unset PYTORCH_CUDA_ALLOC_CONF
                unset PYTORCH_ALLOC_CONF
                log_info "Removed PyTorch expandable_segments allocator config because standby mode is enabled."
            elif [[ -n "$alloc_conf" ]]; then
                export PYTORCH_CUDA_ALLOC_CONF="$alloc_conf"
                export PYTORCH_ALLOC_CONF="$alloc_conf"
            fi
        else
            alloc_conf="${alloc_conf:-expandable_segments:True}"
            export PYTORCH_CUDA_ALLOC_CONF="$alloc_conf"
            export PYTORCH_ALLOC_CONF="$alloc_conf"
        fi

        if [[ "$REPORT_TO" == "wandb" ]]; then
            [[ -n "$WANDB_PROJECT" ]] && export WANDB_PROJECT="$WANDB_PROJECT"
            [[ -n "$WANDB_ENTITY" ]] && export WANDB_ENTITY="$WANDB_ENTITY"
            [[ -n "$WANDB_RUN_NAME" ]] && export WANDB_RUN_NAME="$WANDB_RUN_NAME"
            [[ -n "$WANDB_API_KEY" ]] && export WANDB_API_KEY="$WANDB_API_KEY"
            if [[ -z "${WANDB_API_KEY:-}" ]]; then
                log_warn "WANDB_API_KEY is not set; wandb may fail to log. Set WANDB_API_KEY or run 'wandb login' in the env."
            fi
        fi

        TRAIN_PREFIX=""
        if [[ -n "$TRAIN_CUDA_VISIBLE_DEVICES" ]]; then
            TRAIN_PREFIX="CUDA_VISIBLE_DEVICES=${TRAIN_CUDA_VISIBLE_DEVICES} "
        fi

        TRAIN_ENTRY="${TRAIN_PREFIX}$PYTHON_BIN -m $TRAIN_MODULE"

        TRAIN_CMD="${TRAIN_ENTRY} \
            --dataset_path $DATASET_OUT \
            --output_dir $GRPO_OUTPUT_DIR \
            --artifact_dir $GRPO_ARTIFACT_DIR \
            --policy_model $POLICY_MODEL \
            --batch_size $BATCH_SIZE \
            --eval_batch_size $EVAL_BATCH_SIZE \
            --eval_steps $EVAL_STEPS \
            --num_generations $NUM_GENERATIONS \
            --num_processes $NUM_PROCESSES \
            ${MAX_SEQ_LENGTH:+--max_seq_length $MAX_SEQ_LENGTH} \
            --max_prompt_length $MAX_PROMPT_LENGTH \
            --max_new_tokens $MAX_NEW_TOKENS \
            --epochs $EPOCHS \
            --learning_rate $LEARNING_RATE \
            --warmup_steps $WARMUP_STEPS \
            --max_grad_norm $MAX_GRAD_NORM \
            --weight_decay $WEIGHT_DECAY \
            --lr_scheduler_type $LR_SCHEDULER_TYPE \
            --beta $BETA \
            --temperature $TEMPERATURE \
            --top_p $TOP_P \
            --seed $SEED \
            --reward_valid_json $REWARD_VALID_JSON \
            --reward_applicable $REWARD_APPLICABLE \
            --reward_improvement $REWARD_IMPROVEMENT \
            --report_to $REPORT_TO \
            --logging_steps $LOGGING_STEPS \
            --grad_accum $GRAD_ACCUM"

        if [[ -n "$WANDB_RUN_NAME" ]]; then
            TRAIN_CMD="$TRAIN_CMD --run_name $WANDB_RUN_NAME"
        fi
        if [[ -n "$OPTIM" ]]; then
            TRAIN_CMD="$TRAIN_CMD --optim $OPTIM"
        fi
        if [[ "$GRADIENT_CHECKPOINTING" -eq 1 ]]; then
            TRAIN_CMD="$TRAIN_CMD --gradient_checkpointing"
        fi
        if [[ "$LOAD_IN_4BIT" -eq 1 ]]; then
            TRAIN_CMD="$TRAIN_CMD --load_in_4bit"
        fi
        if [[ "$POLICY_LOCAL_FILES_ONLY" -eq 1 ]]; then
            TRAIN_CMD="$TRAIN_CMD --local_files_only"
        fi

        if [[ "$USE_LAGRANGIAN_CONSTRAINTS" -eq 1 ]]; then
            TRAIN_CMD="$TRAIN_CMD --use_lagrangian_constraints"
            TRAIN_CMD="$TRAIN_CMD --lambda_r $LAMBDA_R --lambda_validity $LAMBDA_VALIDITY --lambda_format $LAMBDA_FORMAT"
            TRAIN_CMD="$TRAIN_CMD --lagrangian_lr $LAGRANGIAN_LR"
            TRAIN_CMD="$TRAIN_CMD --lagrangian_validity_threshold $LAGRANGIAN_VALIDITY_THRESHOLD --lagrangian_format_threshold $LAGRANGIAN_FORMAT_THRESHOLD"
            # v2 structural reward selector (default v1 = cost only).
            # Only passes the flag when REWARD_VERSION is explicitly set,
            # so existing v1 configs that don't set it behave unchanged.
            if [[ -n "${REWARD_VERSION:-}" ]]; then
                TRAIN_CMD="$TRAIN_CMD --reward_version $REWARD_VERSION"
            fi
            if [[ "${REWARD_VERSION:-v1}" == "v2_structural" ]]; then
                TRAIN_CMD="$TRAIN_CMD --structural_w_cost ${STRUCTURAL_W_COST:-0.3}"
                TRAIN_CMD="$TRAIN_CMD --structural_w_mul_depth ${STRUCTURAL_W_MUL_DEPTH:-0.4}"
                TRAIN_CMD="$TRAIN_CMD --structural_w_rotations ${STRUCTURAL_W_ROTATIONS:-0.2}"
                TRAIN_CMD="$TRAIN_CMD --structural_w_vec_ratio ${STRUCTURAL_W_VEC_RATIO:-0.1}"
                TRAIN_CMD="$TRAIN_CMD --structural_noop_penalty ${STRUCTURAL_NOOP_PENALTY:--0.05}"
            fi
        fi

        # LoRA settings (now unconditionally included for Unsloth fast GRPO)
        TRAIN_CMD="$TRAIN_CMD --lora_r $LORA_R --lora_alpha $LORA_ALPHA --lora_dropout $LORA_DROPOUT"
        if [[ -n "$LORA_TARGET_MODULES" ]]; then
            TRAIN_CMD="$TRAIN_CMD --lora_target_modules \"$LORA_TARGET_MODULES\""
        fi

        # vLLM settings (always enabled)
        TRAIN_CMD="$TRAIN_CMD --vllm_gpu_memory_utilization $VLLM_GPU_MEMORY_UTILIZATION"
        if [[ -n "$TORCH_DTYPE" ]]; then
            TRAIN_CMD="$TRAIN_CMD --torch_dtype $TORCH_DTYPE"
        fi

        log_command "$TRAIN_CMD"
        local train_status=0
        log_duration "GRPO training" eval "$TRAIN_CMD" || train_status=$?
        if [[ $train_status -ne 0 ]]; then
            return $train_status
        fi
    else
        log_info "Skipping training (RUN_TRAIN=$RUN_TRAIN)"
    fi

    return 0
}

# Execute main function
if main; then
    exit_code=0
    log_job_footer $exit_code
    exit $exit_code
else
    exit_code=$?
    log_job_footer $exit_code
    exit $exit_code
fi
