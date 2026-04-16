#!/usr/bin/env bash
# Starts the CHEHAB web backend from WSL with nvm-managed node, cargo, and the
# Python venv all on PATH so the subprocess agent workflows can find claude,
# chehab-agent, and the Linux build binaries.
set -e
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
[ -s "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
cd /mnt/d/chehab
source .venv-wsl/bin/activate
cd web
exec python -m uvicorn server.main:app --host 0.0.0.0 --port 8765
