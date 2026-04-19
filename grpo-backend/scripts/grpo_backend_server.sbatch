#!/bin/bash
#SBATCH --job-name=grpo-backend
#SBATCH --partition=nvidia
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --constraint=80g
#SBATCH --gres=gpu:a100:1
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=ylm5958@nyu.edu,kb5253@nyu.edu
#
# Run the GRPO FastAPI inference server as a long-lived SLURM job.
#
# The server loads the model at startup and keeps it resident in VRAM, and
# runs a small "heartbeat" matmul every GRPO_KEEPALIVE_INTERVAL_SECONDS to
# prevent Jubail's idle-GPU killer from terminating the allocation between
# web requests.
#
# After submitting, note the node name and expose the port to the login
# node with an SSH tunnel so the web service can reach it:
#
#   # on login node:
#   ssh -N -L 8100:cn123:8100 <jubail-host>
#
# or register the compute-node URL (http://cn123:8100) with the web service
# if it runs on a node that can reach the compute fabric directly.

set -euo pipefail

# -------- path resolution -------- #
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    # Typical: sbatch from inside grpo-backend/scripts/
    if [[ "$(basename "$SLURM_SUBMIT_DIR")" == "scripts" ]]; then
        BACKEND_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
    # Alt: sbatch from repo root
    elif [[ -d "$SLURM_SUBMIT_DIR/grpo-backend" ]]; then
        BACKEND_ROOT="$SLURM_SUBMIT_DIR/grpo-backend"
    else
        BACKEND_ROOT="$SLURM_SUBMIT_DIR"
    fi
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    BACKEND_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi

CHEHAB_ROOT="$(cd "$BACKEND_ROOT/.." && pwd)"
export CHEHAB_ROOT

# -------- modules (Jubail style) -------- #
# Safe to `|| true` if already loaded or the module isn't needed on the node.
if command -v module >/dev/null 2>&1; then
    module load cuda/12.2.0 || true
    module load miniconda/3-4.11.0 || true
fi

# -------- config (with sensible defaults) -------- #
: "${UV_ENV_ROOT:=/scratch/$USER/.uv_envs/unsloth_env}"
: "${GRPO_HOST:=0.0.0.0}"
: "${GRPO_PORT:=8100}"
: "${GRPO_LOG_LEVEL:=INFO}"
: "${GRPO_MODEL_DIR:=auto}"
: "${GRPO_PRELOAD_ON_STARTUP:=true}"
: "${GRPO_KEEPALIVE_ENABLED:=true}"
: "${GRPO_KEEPALIVE_INTERVAL_SECONDS:=20}"
: "${GRPO_NVIDIA_SMI_LOG_ENABLED:=true}"
: "${GRPO_NVIDIA_SMI_LOG_INTERVAL_SECONDS:=30}"

export UV_ENV_ROOT
export GRPO_HOST GRPO_PORT GRPO_LOG_LEVEL GRPO_MODEL_DIR GRPO_PRELOAD_ON_STARTUP
export GRPO_KEEPALIVE_ENABLED GRPO_KEEPALIVE_INTERVAL_SECONDS
export GRPO_NVIDIA_SMI_LOG_ENABLED GRPO_NVIDIA_SMI_LOG_INTERVAL_SECONDS

# Announce the bind address for downstream tooling (e.g. web service uses
# this file to discover the server).
HOSTINFO_FILE="$BACKEND_ROOT/.server_info"
cat > "$HOSTINFO_FILE" <<EOF
job_id=${SLURM_JOB_ID:-unknown}
node=$(hostname)
port=$GRPO_PORT
started_at=$(date -Is)
EOF
echo "[sbatch] server info written to $HOSTINFO_FILE"
cat "$HOSTINFO_FILE"

# -------- graceful shutdown -------- #
cleanup() {
    echo "[sbatch] received termination signal; shutting down..."
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -f "$HOSTINFO_FILE"
}
trap cleanup EXIT TERM INT

# -------- launch -------- #
cd "$BACKEND_ROOT"
bash "$BACKEND_ROOT/scripts/start_server.sh" &
SERVER_PID=$!
echo "[sbatch] server pid=$SERVER_PID on $(hostname):$GRPO_PORT"
wait "$SERVER_PID"
