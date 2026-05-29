#!/usr/bin/env bash
set -euo pipefail

# Install uv if needed.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Create the Python 3.11 environment from pyproject.toml + uv.lock.
uv python install 3.11
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
source .venv/bin/activate

# Install Claude CLI
curl -fsSL https://claude.ai/install.sh | bash

# Install Codex
curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
source "$NVM_DIR/nvm.sh"
nvm install --lts
nvm use --lts
npm install -g @openai/codex
sudo apt install -y bubblewrap
codex login --device-auth

cat <<'EOF'

Deep Agents runtime packages are installed through uv.

After adding provider credentials to .env, verify the live agent runtime with:
  uv run python scripts/smoke_deep_agents.py --env-file .env
  uv run python scripts/run_live_deep_agents_candidate_harness_smoke.py --env-file .env

EOF

# configure git
sudo apt install -y gh
git config --global user.email "jcoupe@nvidia.com"
git config --global user.name "Jeremy Coupe"
git config core.hooksPath .githooks

# install nvtop
sudo apt install -y nvtop


# add API keys to .env then run
set -a
source .env
set +a


# Agent attribution for git commits is selected by INVENTORY_LAB_AGENT.
# Set one of these in your shell before committing:
#   export INVENTORY_LAB_AGENT=codex
#   export INVENTORY_LAB_AGENT=claude
# To persist it, add the chosen export line to ~/.bashrc.
