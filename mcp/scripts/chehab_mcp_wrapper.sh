#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="/home/khaled/dev/PFE/extracting-paths-egraph-chehab"
SERVER_BIN="$WORKSPACE_ROOT/mcp/.venv/bin/chehab-mcp-server"
DEFAULT_TIMEOUT_SECONDS="${CHEHAB_MCP_DEFAULT_TIMEOUT_SECONDS:-200}"

if [[ -x "$SERVER_BIN" ]]; then
  exec "$SERVER_BIN" \
    --workspace-root "$WORKSPACE_ROOT" \
    --build-dir "$WORKSPACE_ROOT/build" \
    --egraphs-dir "$WORKSPACE_ROOT/egraphs" \
    --default-timeout "$DEFAULT_TIMEOUT_SECONDS"
fi
