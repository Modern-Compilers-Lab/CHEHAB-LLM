#!/bin/bash
#
# Job-specific script for SFT training on the egraphs benchmarks dataset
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
JOB_NAME="egraphs_benchmarks_sft"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"
DATA_ROOT="${DATA_ROOT:-$SLURM_JOBS_ROOT/data}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$SLURM_JOBS_ROOT/checkpoints}"

# Default configuration (can be overridden by config file or environment variables)
## Script locations
: ${SFT_SCRIPT_DIR:="$REPO_ROOT/chehab-llm/sft-grpo/training/sft"}
: ${PREPARE_SCRIPT:="$SFT_SCRIPT_DIR/prepare_data.py"}
: ${TRAIN_SCRIPT:="$SFT_SCRIPT_DIR/train.py"}

## Data preparation inputs/outputs
: ${INPUT_JSONL:="$DATA_ROOT/thinking_benchmarks_dataset_openrouter.jsonl"}
: ${DATASET_OUT:="$DATA_ROOT/benchmarks_sft_dataset_$(date +%Y%m%d_%H%M%S)"}
: ${DATASET_SPLIT:=0.1}
: ${DATASET_SEED:=3407}
: ${DATASET_OVERWRITE:=false}
: ${SFT_ACTION_MODE:="json"}
: ${SFT_INCLUDE_COT:=1}
: ${MAX_PROMPT_TOKENS:=}
: ${MAX_TOTAL_TOKENS:=}

## Training outputs and hyperparameters
: ${OUTPUT_DIR:="$CHECKPOINT_ROOT/benchmarks_sft_$(date +%Y%m%d_%H%M%S)"}
: ${ARTIFACT_DIR:="$SFT_SCRIPT_DIR/artifacts"}
: ${MODEL_NAME:="unsloth/Qwen2.5-7B-Instruct-bnb-4bit"}
: ${MAX_SEQ_LENGTH:=8192}
: ${BATCH_SIZE:=4}
: ${GRAD_ACCUM:=4}
: ${EPOCHS:=1}
: ${LEARNING_RATE:=5e-5}
: ${WARMUP_STEPS:=50}
: ${LOGGING_STEPS:=10}
: ${EVAL_STEPS:=200}
: ${SAVE_STEPS:=200}
: ${EVAL_SAMPLES:=100}
: ${EVAL_MAX_NEW_TOKENS:=512}
: ${SEED:=3407}
: ${REPORT_TO:="wandb"}
: ${EXPORT_MERGED_16BIT:=1}
: ${MERGED_ARTIFACT_NAME:="final_model_merged_16bit"}
: ${MODEL_LOCAL_FILES_ONLY:=0}

## Environment
: ${CONDA_ENV_NAME:="/scratch/$USER/conda_envs/sft"}
: ${CUDA_MODULE:="cuda/12.2.0"}
: ${MINICONDA_MODULE:="miniconda/3-4.11.0"}

## Control flags
: ${RUN_PREPARE:=1}
: ${RUN_TRAIN:=1}

# Initialize logging
setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"

# Setup cleanup trap
setup_cleanup_trap

# Function to setup cache environments (HF, PyTorch, etc.)
setup_cache_environment() {
    log_info "Setting up cache environments..."
    
    local BASE_CACHE_DIR="/scratch/$USER/cache"
    local cache_dirs=("hf" "torch" "torch_compile" "triton")
    for dir in "${cache_dirs[@]}"; do
        ensure_directory "$BASE_CACHE_DIR/$dir"
    done
    
    export HF_HOME="${HF_HOME:-$BASE_CACHE_DIR/hf}"
    export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$BASE_CACHE_DIR/hf}"
    export TORCH_HOME="$BASE_CACHE_DIR/torch"
    export TORCH_COMPILE_CACHE_DIR="$BASE_CACHE_DIR/torch_compile"
    export TORCHDYNAMO_CACHE_DIR="$BASE_CACHE_DIR/torch_compile"
    export XDG_CACHE_HOME="$BASE_CACHE_DIR"
    export TRITON_CACHE_DIR="$BASE_CACHE_DIR/triton"
    export TOKENIZERS_PARALLELISM="false"
    
    log_info "Cache directories configured:"
    log_info "  HF_HOME: $HF_HOME"
    log_info "  TORCH_HOME: $TORCH_HOME"
    log_info "  TORCH_COMPILE_CACHE_DIR: $TORCH_COMPILE_CACHE_DIR"
    log_info "  XDG_CACHE_HOME: $XDG_CACHE_HOME"
    log_info "  TRITON_CACHE_DIR: $TRITON_CACHE_DIR"
}

# Configure Unsloth compile behavior early to avoid stale trainer caches.
setup_unsloth_environment() {
    export UNSLOTH_COMPILE_DISABLE="${UNSLOTH_COMPILE_DISABLE:-1}"
    export UNSLOTH_DISABLE_FAST_GENERATION="${UNSLOTH_DISABLE_FAST_GENERATION:-1}"
    export UNSLOTH_COMPILE_IGNORE_ERRORS="${UNSLOTH_COMPILE_IGNORE_ERRORS:-1}"
    export UNSLOTH_DISABLE_AUTO_UPDATES="${UNSLOTH_DISABLE_AUTO_UPDATES:-1}"
    export UNSLOTH_COMPILE_CACHE_DIR="${UNSLOTH_COMPILE_CACHE_DIR:-/scratch/$USER/unsloth_compiled_cache}"
    ensure_directory "$UNSLOTH_COMPILE_CACHE_DIR"
    log_info "Unsloth settings:"
    log_info "  UNSLOTH_COMPILE_DISABLE=$UNSLOTH_COMPILE_DISABLE"
    log_info "  UNSLOTH_DISABLE_FAST_GENERATION=$UNSLOTH_DISABLE_FAST_GENERATION"
    log_info "  UNSLOTH_COMPILE_IGNORE_ERRORS=$UNSLOTH_COMPILE_IGNORE_ERRORS"
    log_info "  UNSLOTH_DISABLE_AUTO_UPDATES=$UNSLOTH_DISABLE_AUTO_UPDATES"
    log_info "  UNSLOTH_COMPILE_CACHE_DIR=$UNSLOTH_COMPILE_CACHE_DIR"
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

resolve_model_for_local_use() {
    local configured_model="$MODEL_NAME"

    if [[ -d "$configured_model" && -f "$configured_model/config.json" ]]; then
        MODEL_LOCAL_FILES_ONLY=1
        log_info "Base model resolves to a local directory; enabling local-only model resolution."
        return 0
    fi

    if [[ "$configured_model" == */* ]]; then
        local repo_cache_dir="$HF_HOME/hub/models--${configured_model//\//--}"
        local snapshot_dir=""

        snapshot_dir="$(ls -dt "$repo_cache_dir"/snapshots/* 2>/dev/null | head -n 1 || true)"
        if [[ -n "$snapshot_dir" && -f "$snapshot_dir/config.json" ]]; then
            MODEL_NAME="$snapshot_dir"
            MODEL_LOCAL_FILES_ONLY=1
            log_info "Found cached local snapshot for base model: $MODEL_NAME"
        fi
    fi
}

# Resolve a usable prepared dataset directory for train-only runs.
resolve_dataset_out_for_train() {
    local preferred="$DATASET_OUT"
    local fallback=""

    # Keep the configured path when it exists.
    if [[ -d "$preferred" ]]; then
        return 0
    fi

    # Try variant-specific stable directory names first.
    if [[ "$SFT_ACTION_MODE" == "indexed" && "$SFT_INCLUDE_COT" -eq 1 ]]; then
        [[ -d "$DATA_ROOT/benchmarks_sft_dataset_cod" ]] && fallback="$DATA_ROOT/benchmarks_sft_dataset_cod"
    elif [[ "$SFT_ACTION_MODE" == "indexed" && "$SFT_INCLUDE_COT" -eq 0 ]]; then
        [[ -d "$DATA_ROOT/benchmarks_sft_dataset_nocod" ]] && fallback="$DATA_ROOT/benchmarks_sft_dataset_nocod"
    fi

    # Fall back to the most recent timestamped dataset directory.
    if [[ -z "$fallback" ]]; then
        fallback="$(ls -dt "$DATA_ROOT"/benchmarks_sft_dataset_* 2>/dev/null | head -n 1 || true)"
    fi

    if [[ -n "$fallback" && -d "$fallback" ]]; then
        log_warn "Configured DATASET_OUT not found: $preferred"
        log_warn "Falling back to prepared dataset directory: $fallback"
        DATASET_OUT="$fallback"
    fi
}

# Main job function
main() {
    log_info "Starting SFT training pipeline for benchmarks dataset..."

    # Load CUDA module if available
    if [[ -n "$CUDA_MODULE" ]]; then
        log_info "Loading CUDA module: $CUDA_MODULE"
        if ! load_modules "$CUDA_MODULE"; then
            log_warn "Could not load module $CUDA_MODULE; continuing"
        fi
    fi

    # Load miniconda module to make conda command available
    if [[ -n "$MINICONDA_MODULE" ]]; then
        log_info "Loading Miniconda module: $MINICONDA_MODULE"
        if ! load_modules "$MINICONDA_MODULE"; then
            log_error "Failed to load module $MINICONDA_MODULE"
            return 1
        fi
    fi

    # Activate conda environment
    log_info "Activating Conda environment: $CONDA_ENV_NAME"
    if ! setup_conda_env "$CONDA_ENV_NAME"; then
        log_error "Failed to activate conda env: $CONDA_ENV_NAME"
        return 1
    fi
    # Ensure we use the conda environment's python/pip explicitly
    export PATH="$CONDA_ENV_NAME/bin:$PATH"
    export PYTHONNOUSERSITE=1
    if [[ -d "$CONDA_ENV_NAME/lib" ]]; then
        export PYTHONPATH="$CONDA_ENV_NAME/lib/python3.10/site-packages:$PYTHONPATH"
        export PYTHONPATH="$CONDA_ENV_NAME/lib/python3.9/site-packages:$PYTHONPATH"
    fi
    log_info "Python resolved to: $(which python)"
    log_info "Python version: $(python --version 2>&1)"

    # Setup cache environments
    setup_cache_environment
    setup_unsloth_environment
    
    # Disable wandb to avoid protobuf import errors
    export WANDB_DISABLED=true
    log_info "Weights & Biases disabled via WANDB_DISABLED=true"
    
    check_gpu
    resolve_model_for_local_use
    if [[ "$MODEL_LOCAL_FILES_ONLY" -eq 1 ]]; then
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        log_info "Enabled offline Hugging Face model resolution for SFT."
    fi

    # Add repo root and script dir to PYTHONPATH so 'training' package is importable
    export PYTHONPATH="$REPO_ROOT/chehab-llm/sft-grpo:${SFT_SCRIPT_DIR}:${PYTHONPATH}"

    # Verify required Python packages are available in this env
    if ! python -c "import datasets" > /dev/null 2>&1; then
        log_error "Python package 'datasets' not available in this environment."
        log_error "Resolved python: $(which python)"
        log_error "Try: $CONDA_ENV_NAME/bin/python -m pip install datasets"
        return 1
    fi

    # Data preparation
    if [[ "$RUN_PREPARE" -eq 1 ]]; then
        verify_file "$PREPARE_SCRIPT" "Prepare data script" || return 1
        verify_file "$INPUT_JSONL" "Input JSONL dataset" || return 1
        ensure_directory "$(dirname "$DATASET_OUT")"

        log_separator "="
        log_info "Preparing SFT dataset..."
        log_info "  Input JSONL: $INPUT_JSONL"
        log_info "  Output dataset: $DATASET_OUT"
        log_info "  Split ratio: $DATASET_SPLIT"
        log_info "  Seed: $DATASET_SEED"
        log_separator "="

        PREP_CMD="python $PREPARE_SCRIPT \
            --input $INPUT_JSONL \
            --output $DATASET_OUT \
            --split $DATASET_SPLIT \
            --seed $DATASET_SEED \
            --action_mode $SFT_ACTION_MODE"
        if [[ -n "$MAX_PROMPT_TOKENS" ]]; then
            PREP_CMD="$PREP_CMD --max_prompt_tokens $MAX_PROMPT_TOKENS"
        fi
        if [[ -n "$MAX_TOTAL_TOKENS" ]]; then
            PREP_CMD="$PREP_CMD --max_total_tokens $MAX_TOTAL_TOKENS"
        fi

        if [[ "$SFT_INCLUDE_COT" -eq 1 ]]; then
            PREP_CMD="$PREP_CMD --include_cot"
        else
            PREP_CMD="$PREP_CMD --no_include_cot"
        fi

        if [[ "$DATASET_OVERWRITE" == "true" ]]; then
            PREP_CMD="$PREP_CMD --overwrite"
        fi

        log_command "$PREP_CMD"
        log_duration "Dataset preparation" eval "$PREP_CMD" || return $?
    else
        log_info "Skipping dataset preparation (RUN_PREPARE=$RUN_PREPARE)"
    fi

    # Training
    if [[ "$RUN_TRAIN" -eq 1 ]]; then
        verify_file "$TRAIN_SCRIPT" "Training script" || return 1
        if [[ "$RUN_PREPARE" -eq 0 ]]; then
            resolve_dataset_out_for_train
        fi
        verify_directory "$DATASET_OUT" "Prepared dataset directory" || return 1
        ensure_directory "$(dirname "$OUTPUT_DIR")"

        # Unsloth can cache compiled trainers; clear stale cache to avoid syntax errors
        UNSLOTH_CACHE_DIR="$UNSLOTH_COMPILE_CACHE_DIR"
        log_info "Clearing Unsloth compile cache (if any)..."
        rm -rf "$REPO_ROOT/unsloth_compiled_cache" "$UNSLOTH_CACHE_DIR" "/tmpdata/unsloth_compiled_cache" 2>/dev/null || true
        
        # Clear HuggingFace tokenizer cache to avoid corrupted config issues
        log_info "Clearing HuggingFace tokenizer cache..."
        find "$HF_HOME" -name "*.cache" -type f -delete 2>/dev/null || true
        find "$HF_HOME/modules" -type d -name "*tokenizer*" | xargs rm -rf 2>/dev/null || true

        log_separator "="
        log_info "Starting SFT training..."
        log_info "  Dataset path: $DATASET_OUT"
        log_info "  Output dir: $OUTPUT_DIR"
        log_info "  Model: $MODEL_NAME"
        log_info "  Max seq length: $MAX_SEQ_LENGTH"
        log_info "  Batch size: $BATCH_SIZE"
        log_info "  Grad accum: $GRAD_ACCUM"
        log_info "  Epochs: $EPOCHS"
        log_info "  LR: $LEARNING_RATE"
        log_info "  Warmup steps: $WARMUP_STEPS"
        log_info "  Logging steps: $LOGGING_STEPS"
        log_info "  Eval samples: $EVAL_SAMPLES"
        log_info "  Eval max new tokens: $EVAL_MAX_NEW_TOKENS"
        log_info "  Seed: $SEED"
        log_info "  Report to: $REPORT_TO"
        log_info "  Export merged 16-bit: $EXPORT_MERGED_16BIT"
        log_info "  Local-only model resolution: $MODEL_LOCAL_FILES_ONLY"
        log_separator "="

        TRAIN_CMD="python $TRAIN_SCRIPT \
            --dataset_path $DATASET_OUT \
            --output_dir $OUTPUT_DIR \
            --artifact_dir $ARTIFACT_DIR \
            --model_name $MODEL_NAME \
            --max_seq_length $MAX_SEQ_LENGTH \
            --batch_size $BATCH_SIZE \
            --grad_accum $GRAD_ACCUM \
            --epochs $EPOCHS \
            --learning_rate $LEARNING_RATE \
            --warmup_steps $WARMUP_STEPS \
            --logging_steps $LOGGING_STEPS \
            --eval_samples $EVAL_SAMPLES \
            --eval_max_new_tokens $EVAL_MAX_NEW_TOKENS \
            --seed $SEED \
            --report_to $REPORT_TO"

        if [[ -n "$EVAL_STEPS" ]]; then
            TRAIN_CMD="$TRAIN_CMD --eval_steps $EVAL_STEPS"
        fi
        if [[ -n "$SAVE_STEPS" ]]; then
            TRAIN_CMD="$TRAIN_CMD --save_steps $SAVE_STEPS"
        fi
        if [[ "$EXPORT_MERGED_16BIT" -eq 1 ]]; then
            TRAIN_CMD="$TRAIN_CMD --export_merged_16bit --merged_artifact_name $MERGED_ARTIFACT_NAME"
        fi
        if [[ "$MODEL_LOCAL_FILES_ONLY" -eq 1 ]]; then
            TRAIN_CMD="$TRAIN_CMD --local_files_only"
        fi

        log_command "$TRAIN_CMD"
        log_duration "SFT training" eval "$TRAIN_CMD" || return $?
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
