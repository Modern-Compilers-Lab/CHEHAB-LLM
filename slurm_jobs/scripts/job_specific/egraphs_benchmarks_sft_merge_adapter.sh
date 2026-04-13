#!/bin/bash
#
# Job-specific script for merging LoRA adapter into full 16-bit model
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
JOB_NAME="egraphs_benchmarks_sft_merge_adapter"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

# Default configuration (can be overridden by environment variables)
## Script locations
: ${SFT_SCRIPT_DIR:="$REPO_ROOT/chehab-llm/sft-grpo/training/sft"}
: ${MERGE_SCRIPT:="$SFT_SCRIPT_DIR/merge_adapter.py"}

## Merge inputs/outputs
: ${ADAPTER_PATH:="$SFT_SCRIPT_DIR/artifacts/final_model"}
: ${OUTPUT_PATH:="$SFT_SCRIPT_DIR/artifacts/final_model_merged_16bit"}
: ${MAX_SEQ_LENGTH:=8192}

## Environment
: ${CONDA_ENV_NAME:="/scratch/$USER/conda_envs/sft"}
: ${CUDA_MODULE:="cuda/12.2.0"}
: ${MINICONDA_MODULE:="miniconda/3-4.11.0"}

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
    
    export HF_HOME="$BASE_CACHE_DIR/hf"
    export HF_DATASETS_CACHE="$BASE_CACHE_DIR/hf"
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

# Main job function
main() {
    log_info "Starting LoRA adapter merge pipeline..."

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

    # Setup cache environments and Unsloth
    setup_cache_environment
    setup_unsloth_environment
    
    # Key for merge: use offline mode to prevent Unsloth from attempting online resolution
    export TRANSFORMERS_OFFLINE=1
    export HF_HUB_OFFLINE=1
    log_info "Enabled offline mode: TRANSFORMERS_OFFLINE=1, HF_HUB_OFFLINE=1"
    
    check_gpu

    # Add repo root and script dir to PYTHONPATH so 'training' package is importable
    export PYTHONPATH="$REPO_ROOT/chehab-llm/sft-grpo:${SFT_SCRIPT_DIR}:${PYTHONPATH}"

    # Verify merge script exists
    verify_file "$MERGE_SCRIPT" "Merge adapter script" || return 1
    
    # Verify adapter directory exists
    verify_directory "$ADAPTER_PATH" "Adapter directory" || return 1
    
    # Ensure output directory parent exists
    ensure_directory "$(dirname "$OUTPUT_PATH")"

    log_separator "="
    log_info "Merging LoRA adapter into full-weight 16-bit model..."
    log_info "  Adapter path: $ADAPTER_PATH"
    log_info "  Output path: $OUTPUT_PATH"
    log_info "  Max seq length: $MAX_SEQ_LENGTH"
    log_info "  Offline mode: ENABLED"
    log_separator "="

    MERGE_CMD="python $MERGE_SCRIPT \
        --adapter_path $ADAPTER_PATH \
        --output_path $OUTPUT_PATH \
        --max_seq_length $MAX_SEQ_LENGTH"

    log_command "$MERGE_CMD"
    log_duration "Adapter merge" eval "$MERGE_CMD" || return $?

    # Verify output
    if [[ -f "$OUTPUT_PATH/config.json" ]]; then
        log_info "✓ SUCCESS: Merged model verified at $OUTPUT_PATH"
    else
        log_error "Merge completed but verification failed: config.json not found"
        return 1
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
