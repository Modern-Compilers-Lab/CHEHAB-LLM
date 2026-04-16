#!/usr/bin/env bash
# Installs Node via nvm and @anthropic-ai/claude-code in the current WSL user env.
set -e
export NVM_DIR="$HOME/.nvm"
if [ ! -s "$NVM_DIR/nvm.sh" ]; then
  curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
fi
. "$NVM_DIR/nvm.sh"
nvm install --lts
nvm use --lts
echo "node: $(node --version)"
echo "npm:  $(npm --version)"
npm install -g @anthropic-ai/claude-code
echo "claude: $(claude --version 2>&1 || echo 'installed but needs login')"
