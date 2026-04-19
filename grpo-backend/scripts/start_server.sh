#!/usr/bin/env bash
# Start the GRPO FastAPI backend. Used by both the SLURM launcher
# (grpo_backend_server.sbatch) and for local HPC-login testing.
#
# Required env vars (set by the caller or in .env):
#   CHEHAB_ROOT         absolute path to the chehab repo root
#   UV_ENV_ROOT         path to the pre-built `unsloth_env` (uv-style .venv)
#                       default: /scratch/$USER/.uv_envs/unsloth_env
#   GRPO_HOST           bind host (default 0.0.0.0)
#   GRPO_PORT           bind port (default 8100)
#
# Optional:
#   GRPO_MODEL_DIR      'auto' or explicit path (default auto)
#   GRPO_LOG_LEVEL      INFO / DEBUG / ...
#
# The script is idempotent — re-running it will *not* restart an already-bound
# port; that's intentional so a stale SLURM job doesn't stomp its successor.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
: "${CHEHAB_ROOT:=$(cd "$BACKEND_ROOT/.." && pwd)}"
export CHEHAB_ROOT

: "${UV_ENV_ROOT:=/scratch/$USER/.uv_envs/unsloth_env}"
: "${GRPO_HOST:=0.0.0.0}"
: "${GRPO_PORT:=8100}"
: "${GRPO_LOG_LEVEL:=INFO}"

export GRPO_HOST GRPO_PORT GRPO_LOG_LEVEL

# --- sanity checks --- #
if [[ ! -d "$CHEHAB_ROOT/chehab-llm/sft-grpo/training/grpo" ]]; then
    echo "ERROR: CHEHAB_ROOT=$CHEHAB_ROOT does not contain chehab-llm/sft-grpo/training/grpo" >&2
    exit 1
fi

# --- activate env --- #
if [[ -d "$UV_ENV_ROOT" && -f "$UV_ENV_ROOT/bin/activate" ]]; then
    # uv creates .venv-style envs with a standard activate script.
    # shellcheck disable=SC1091
    source "$UV_ENV_ROOT/bin/activate"
    echo "[start_server] activated uv env: $UV_ENV_ROOT"
elif [[ -d "$UV_ENV_ROOT" ]]; then
    export PATH="$UV_ENV_ROOT/bin:$PATH"
    echo "[start_server] prepended to PATH: $UV_ENV_ROOT/bin"
else
    echo "WARNING: UV_ENV_ROOT=$UV_ENV_ROOT not found; assuming deps are on PATH." >&2
fi

# Training code is importable via sys.path in _sys_path.py; we also set
# PYTHONPATH for consistency with the conda-based scripts.
export PYTHONPATH="$CHEHAB_ROOT/chehab-llm/sft-grpo:${PYTHONPATH:-}"

# Unsloth vLLM standby improves first-token latency on mixed workloads.
: "${UNSLOTH_VLLM_STANDBY:=1}"
export UNSLOTH_VLLM_STANDBY

# Make sure CUDA is addressable.
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || echo "[start_server] nvidia-smi unavailable"

echo "[start_server] launching: host=$GRPO_HOST port=$GRPO_PORT"
cd "$BACKEND_ROOT"
exec python -m uvicorn grpo_backend.main:app \
    --host "$GRPO_HOST" \
    --port "$GRPO_PORT" \
    --log-level "${GRPO_LOG_LEVEL,,}"
