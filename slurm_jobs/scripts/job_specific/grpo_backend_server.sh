#!/bin/bash
#
# Job-specific script for the grpo_backend_server job.
#
# Starts the FastAPI inference server (grpo-backend/grpo_backend/main.py) on
# the allocated A100 node and holds the allocation open. A background GPU
# heartbeat inside the FastAPI app prevents the Jubail idle-killer from
# terminating the job between requests.
#
# Port exposure:
#   The server listens on ${GRPO_PORT} on ALL interfaces of the compute node.
#   Two common ways to reach it from outside:
#
#     (a) From the login node:
#         curl http://${SLURM_NODE}:${GRPO_PORT}/health
#
#     (b) From a laptop (SSH tunnel through the login node):
#         ssh -N -L 8100:${SLURM_NODE}:8100 <user>@jubail.nyu.edu
#         curl http://localhost:8100/health
#
# The job writes ${REPO_ROOT}/grpo-backend/.server_info with the current
# node + port so the web service's /api/grpo/* proxy can auto-discover it.
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
: "${REPO_ROOT:=$(cd "$SLURM_JOBS_ROOT/.." && pwd)}"
export REPO_ROOT

source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

JOB_NAME="${JOB_NAME:-grpo_backend_server}"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

# ---------------------------------------------------------------------------
# Defaults (overridable by configs/grpo_backend_server.conf)
# ---------------------------------------------------------------------------
: "${UV_ENV_ROOT:=/scratch/$USER/.uv_envs/unsloth_env}"
: "${CUDA_MODULE:=cuda/12.2.0}"
: "${MINICONDA_MODULE:=}"

: "${GRPO_ENABLE_COT:=true}"
: "${GRPO_ENABLE_NO_COT:=true}"
: "${GRPO_ENABLE_COT_V2:=true}"
: "${GRPO_MODEL_DIR_COT:=xx}"
: "${GRPO_MODEL_DIR_NO_COT:=xx}"
: "${GRPO_MODEL_DIR_COT_V2:=xx}"
: "${GRPO_DEFAULT_VARIANT:=cot}"
: "${GRPO_HOST:=0.0.0.0}"
: "${GRPO_PORT:=8100}"
: "${GRPO_API_PREFIX:=/v1}"
: "${GRPO_LOG_LEVEL:=INFO}"
: "${GRPO_LOAD_IN_4BIT:=true}"
: "${GRPO_DEVICE_MAP:=auto}"
: "${GRPO_PRELOAD_ON_STARTUP:=true}"
: "${GRPO_PROMPT_ACTION_MODE:=indexed}"
: "${GRPO_PROMPT_INCLUDE_COT:=yes}"
: "${GRPO_MAX_ITERS:=5}"
: "${GRPO_MAX_NEW_TOKENS:=2048}"
: "${GRPO_TEMPERATURE:=0.2}"
: "${GRPO_TOP_P:=0.9}"
: "${GRPO_KEEPALIVE_ENABLED:=true}"
: "${GRPO_KEEPALIVE_INTERVAL_SECONDS:=20}"
: "${GRPO_KEEPALIVE_MATMUL_SIZE:=1024}"
: "${GRPO_NVIDIA_SMI_LOG_ENABLED:=true}"
: "${GRPO_NVIDIA_SMI_LOG_INTERVAL_SECONDS:=30}"
: "${UNSLOTH_VLLM_STANDBY:=1}"

setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"
setup_cleanup_trap

main() {
    # -------- modules -------- #
    if [[ -n "$CUDA_MODULE" ]]; then
        load_modules "$CUDA_MODULE" || log_warn "Failed to load CUDA module: $CUDA_MODULE"
    fi
    if [[ -n "$MINICONDA_MODULE" ]]; then
        load_modules "$MINICONDA_MODULE" || log_warn "Failed to load miniconda: $MINICONDA_MODULE"
    fi

    # -------- env activation (uv venv built once on login node) -------- #
    if [[ -d "$UV_ENV_ROOT" && -f "$UV_ENV_ROOT/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source "$UV_ENV_ROOT/bin/activate"
        log_info "Activated uv env: $UV_ENV_ROOT"
    elif [[ -d "$UV_ENV_ROOT" ]]; then
        export PATH="$UV_ENV_ROOT/bin:$PATH"
        log_info "Prepended to PATH: $UV_ENV_ROOT/bin"
    else
        log_error "UV_ENV_ROOT not found: $UV_ENV_ROOT"
        log_error "Build it once on the login node with:"
        log_error "  uv venv \$UV_ENV_ROOT --python 3.10"
        log_error "  uv pip install -r \$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/requirements.txt"
        log_error "  uv pip install -r \$REPO_ROOT/grpo-backend/requirements.txt"
        return 1
    fi

    # Make training.grpo importable as-is (matches existing pattern).
    export PYTHONPATH="$REPO_ROOT/chehab-llm/sft-grpo:${PYTHONPATH:-}"
    export UNSLOTH_VLLM_STANDBY
    export CHEHAB_ROOT="$REPO_ROOT"

    # Export every GRPO_* var so the FastAPI process inherits the config.
    export GRPO_ENABLE_COT GRPO_ENABLE_NO_COT GRPO_ENABLE_COT_V2
    export GRPO_MODEL_DIR_COT GRPO_MODEL_DIR_NO_COT GRPO_MODEL_DIR_COT_V2
    export GRPO_DEFAULT_VARIANT
    export GRPO_HOST GRPO_PORT GRPO_API_PREFIX GRPO_LOG_LEVEL
    export GRPO_LOAD_IN_4BIT GRPO_DEVICE_MAP GRPO_PRELOAD_ON_STARTUP
    export GRPO_BASE_MODEL GRPO_TOKENIZER_PATH GRPO_TORCH_DTYPE
    export GRPO_PROMPT_ACTION_MODE GRPO_PROMPT_INCLUDE_COT
    export GRPO_MAX_ITERS GRPO_MAX_NEW_TOKENS GRPO_TEMPERATURE GRPO_TOP_P
    export GRPO_KEEPALIVE_ENABLED GRPO_KEEPALIVE_INTERVAL_SECONDS GRPO_KEEPALIVE_MATMUL_SIZE
    export GRPO_NVIDIA_SMI_LOG_ENABLED GRPO_NVIDIA_SMI_LOG_INTERVAL_SECONDS
    export GRPO_API_TOKEN

    # -------- sanity -------- #
    verify_directory "$REPO_ROOT/grpo-backend" "grpo-backend directory" || return 1
    verify_directory "$REPO_ROOT/chehab-llm/sft-grpo/training/grpo" "training.grpo package" || return 1

    # Per-variant validation: only check the model_dir of ENABLED variants.
    # A variant that is disabled is skipped entirely regardless of path.
    local any_model=0
    local enabled_cot_lc="${GRPO_ENABLE_COT,,}"
    local enabled_no_cot_lc="${GRPO_ENABLE_NO_COT,,}"
    local enabled_cot_v2_lc="${GRPO_ENABLE_COT_V2,,}"

    if [[ "$enabled_cot_lc" == "true" || "$enabled_cot_lc" == "1" || "$enabled_cot_lc" == "yes" ]]; then
        log_info "variant cot: ENABLED"
        if [[ -n "$GRPO_MODEL_DIR_COT" && "$GRPO_MODEL_DIR_COT" != "xx" && "$GRPO_MODEL_DIR_COT" != "auto" ]]; then
            verify_directory "$GRPO_MODEL_DIR_COT" "GRPO_MODEL_DIR_COT" || return 1
            any_model=1
        elif [[ "$GRPO_MODEL_DIR_COT" == "auto" ]]; then
            any_model=1
        else
            log_warn "variant cot enabled but GRPO_MODEL_DIR_COT='xx'. Requests will 503 until POST /v1/models/load."
        fi
    else
        log_info "variant cot: DISABLED (GRPO_ENABLE_COT=$GRPO_ENABLE_COT)"
    fi

    if [[ "$enabled_no_cot_lc" == "true" || "$enabled_no_cot_lc" == "1" || "$enabled_no_cot_lc" == "yes" ]]; then
        log_info "variant no_cot: ENABLED"
        if [[ -n "$GRPO_MODEL_DIR_NO_COT" && "$GRPO_MODEL_DIR_NO_COT" != "xx" && "$GRPO_MODEL_DIR_NO_COT" != "auto" ]]; then
            verify_directory "$GRPO_MODEL_DIR_NO_COT" "GRPO_MODEL_DIR_NO_COT" || return 1
            any_model=1
        elif [[ "$GRPO_MODEL_DIR_NO_COT" == "auto" ]]; then
            any_model=1
        else
            log_warn "variant no_cot enabled but GRPO_MODEL_DIR_NO_COT='xx'. Requests will 503 until POST /v1/models/load."
        fi
    else
        log_info "variant no_cot: DISABLED (GRPO_ENABLE_NO_COT=$GRPO_ENABLE_NO_COT)"
    fi

    if [[ "$enabled_cot_v2_lc" == "true" || "$enabled_cot_v2_lc" == "1" || "$enabled_cot_v2_lc" == "yes" ]]; then
        log_info "variant cot_v2: ENABLED"
        if [[ -n "$GRPO_MODEL_DIR_COT_V2" && "$GRPO_MODEL_DIR_COT_V2" != "xx" && "$GRPO_MODEL_DIR_COT_V2" != "auto" ]]; then
            verify_directory "$GRPO_MODEL_DIR_COT_V2" "GRPO_MODEL_DIR_COT_V2" || return 1
            any_model=1
        elif [[ "$GRPO_MODEL_DIR_COT_V2" == "auto" ]]; then
            any_model=1
        else
            log_warn "variant cot_v2 enabled but GRPO_MODEL_DIR_COT_V2='xx'. Requests will 503 until POST /v1/models/load."
        fi
    else
        log_info "variant cot_v2: DISABLED (GRPO_ENABLE_COT_V2=$GRPO_ENABLE_COT_V2)"
    fi

    if [[ "$any_model" -eq 0 ]]; then
        log_warn "No enabled variant has a model_dir set."
        log_warn "Server will start but /v1/{predict,optimize} will return 503."
    fi
    verify_command python || return 1
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || log_warn "nvidia-smi unavailable"

    # -------- publish .server_info so the web proxy can auto-discover -------- #
    local node
    node="$(hostname -s)"
    local info_file="$REPO_ROOT/grpo-backend/.server_info"
    cat > "$info_file" <<EOF
job_id=${SLURM_JOB_ID:-local}
node=${node}
host=${GRPO_HOST}
port=${GRPO_PORT}
url=http://${node}:${GRPO_PORT}
started_at=$(date -Is)
EOF
    log_info "server info → $info_file"
    cat "$info_file"

    # -------- cleanup hook: drop .server_info on exit -------- #
    _grpo_cleanup() {
        log_info "shutting down grpo-backend..."
        rm -f "$info_file"
    }
    trap _grpo_cleanup EXIT TERM INT

    # -------- launch FastAPI via uvicorn -------- #
    cd "$REPO_ROOT/grpo-backend"
    local cmd=(python -m uvicorn grpo_backend.main:app
        --host "$GRPO_HOST"
        --port "$GRPO_PORT"
        --log-level "${GRPO_LOG_LEVEL,,}")

    log_info "Launching GRPO backend server"
    log_info "  node=${node} host=${GRPO_HOST} port=${GRPO_PORT}"
    log_info "  enable_cot=${GRPO_ENABLE_COT} enable_no_cot=${GRPO_ENABLE_NO_COT}"
    log_info "  model_dir_cot=${GRPO_MODEL_DIR_COT}"
    log_info "  model_dir_no_cot=${GRPO_MODEL_DIR_NO_COT}"
    log_info "  default_variant=${GRPO_DEFAULT_VARIANT} prompt_mode=${GRPO_PROMPT_ACTION_MODE}"
    log_command "${cmd[*]}"

    # exec so SIGTERM from SLURM reaches uvicorn directly and FastAPI's
    # lifespan `finally:` runs → keepalive threads stop cleanly.
    exec "${cmd[@]}"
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
