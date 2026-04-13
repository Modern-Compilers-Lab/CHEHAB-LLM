#!/bin/bash

# Exit on error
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
JOB_NAME="egraphs_benchmarks_dataset_thinking_openrouter"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"
DATA_ROOT="${DATA_ROOT:-$SLURM_JOBS_ROOT/data}"

# Initialize logging
setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"

# Setup cleanup trap
setup_cleanup_trap

# Main execution
main() {
    log_info "Starting CoT (Thinking) Benchmarks Dataset Generation Job with OpenRouter..."

    PYTHON_SCRIPT_DIR="$REPO_ROOT/chehab-llm/sft-grpo/data_generation"
    PYTHON_SCRIPT="$PYTHON_SCRIPT_DIR/main.py"

    if [[ ! -f "$PYTHON_SCRIPT" ]]; then
        log_error "Python script not found at: $PYTHON_SCRIPT"
        return 1
    fi
    log_info "Found python script: $PYTHON_SCRIPT"

    # Add script dir to PYTHONPATH
    export PYTHONPATH="${PYTHONPATH}:${PYTHON_SCRIPT_DIR}"

    # 3. Configure Arguments
    INPUT_FILE="${BENCHMARKS_INPUT_FILE:-$REPO_ROOT/egraphs/benchmarks_traces.json}"
    OUTPUT_FILE="${BENCHMARKS_OUTPUT_FILE:-$DATA_ROOT/thinking_benchmarks_dataset_openrouter.jsonl}"
    GENERATION_METHOD="${GENERATION_METHOD:-rationalization}"
    STATS_FILE="${STATS_FILE:-$DATA_ROOT/thinking_benchmarks_dataset_openrouter_stats.json}"
    
    # Ensure output directory exists
    mkdir -p "$(dirname "$OUTPUT_FILE")"

    # OpenRouter Configuration
    PROVIDER="openrouter"
    # Using DeepSeek v3.2 model
    MODEL="${OPENROUTER_MODEL:-deepseek/deepseek-v3.2}"
    
    # Verify OpenRouter API key is set
    if [[ -z "$OPENROUTER_API_KEY" ]]; then
        log_error "OPENROUTER_API_KEY environment variable is not set"
        log_error "Please set your OpenRouter API key before running this job"
        return 1
    fi
    log_info "OpenRouter API key found"
    
    # Command construction
    CMD="python $PYTHON_SCRIPT \
        --input $INPUT_FILE \
        --output $OUTPUT_FILE \
        --provider $PROVIDER \
        --model $MODEL \
        --use-langfuse \
        --max-trace-steps 600 \
        --generation-method $GENERATION_METHOD"

    if [[ -n "$STATS_FILE" ]]; then
        CMD="$CMD --stats-file $STATS_FILE"
    fi

    log_info "Executing command:"
    log_info "$CMD"

    # 4. Run Execution
    eval "$CMD"
    
    local exit_code=$?
    if [[ $exit_code -eq 0 ]]; then
        log_info "Benchmarks generation completed successfully."
        log_info "Output saved to: $OUTPUT_FILE"
    else
        log_error "Benchmarks generation failed with exit code: $exit_code"
        return $exit_code
    fi
}

# Execute main
if main; then
    exit 0
else
    exit 1
fi
