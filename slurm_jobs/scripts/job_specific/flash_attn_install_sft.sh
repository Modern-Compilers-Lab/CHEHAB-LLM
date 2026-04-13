#!/bin/bash
#
# Job-specific script for installing flash-attn in the SFT conda environment
#

set -e
set -o pipefail

# Get scripts directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$SLURM_JOBS_ROOT/.." && pwd)"

# Source common utilities
source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

# Job configuration
JOB_NAME="flash_attn_install_sft"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

# Default configuration (can be overridden by config file or environment variables)
: ${CONDA_ENV_NAME:="/scratch/$USER/conda_envs/sft"}
: ${CUDA_MODULE:="cuda/12.2.0"}
: ${MINICONDA_MODULE:="miniconda/3-4.11.0"}
: ${MAX_JOBS:=1}
: ${FLASH_ATTN_PACKAGE:="flash-attn"}
: ${PIP_EXTRA_ARGS:="--no-build-isolation -v"}
: ${TORCH_CUDA_ARCH_LIST:="8.0"}

# Initialize logging
setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"

# Setup cleanup trap
setup_cleanup_trap

# Main job function
main() {
    log_info "Starting flash-attn install job..."
    log_info "Target conda env: $CONDA_ENV_NAME"

    # GPU is optional; warn if none is visible (compile can still succeed on CPU nodes)
    if [[ -z "${SLURM_JOB_GPUS:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        if ! command -v nvidia-smi >/dev/null 2>&1; then
            log_warn "No GPU allocated (SLURM_JOB_GPUS/CUDA_VISIBLE_DEVICES unset and nvidia-smi missing); continuing on CPU"
        fi
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        log_info "Detected GPUs:"
        nvidia-smi -L 2>/dev/null | sed 's/^/  /' || true
    fi

    # Load CUDA module
    if [[ -n "$CUDA_MODULE" ]]; then
        log_info "Loading CUDA module: $CUDA_MODULE"
        if ! load_modules "$CUDA_MODULE"; then
            log_error "Failed to load CUDA module: $CUDA_MODULE"
            return 1
        fi
    fi

    # Load miniconda module (if available)
    if [[ -n "$MINICONDA_MODULE" ]]; then
        log_info "Loading Miniconda module: $MINICONDA_MODULE"
        if ! load_modules "$MINICONDA_MODULE"; then
            log_warn "Failed to load Miniconda module: $MINICONDA_MODULE"
        fi
    fi

    # Activate conda environment
    if ! setup_conda_env "$CONDA_ENV_NAME"; then
        log_error "Failed to activate conda environment: $CONDA_ENV_NAME"
        return 1
    fi
    export PATH="$CONDA_ENV_NAME/bin:$PATH"
    log_info "Python resolved to: $(which python)"
    log_info "Python version: $(python --version 2>&1)"

    # Set build parallelism before install
    export MAX_JOBS="$MAX_JOBS"
    log_info "MAX_JOBS set to: $MAX_JOBS"
    if [[ -n "$TORCH_CUDA_ARCH_LIST" ]]; then
        export TORCH_CUDA_ARCH_LIST
        log_info "TORCH_CUDA_ARCH_LIST set to: $TORCH_CUDA_ARCH_LIST"
    fi

    # Install flash-attn
    local install_cmd="python -m pip install $FLASH_ATTN_PACKAGE $PIP_EXTRA_ARGS"
    log_command "$install_cmd"
    if ! eval "$install_cmd"; then
        log_error "flash-attn installation failed"
        return 1
    fi

    log_info "flash-attn installation completed"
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
