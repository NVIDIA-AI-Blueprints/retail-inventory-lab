#!/usr/bin/env bash
set -euo pipefail

# Download Anaconda installer
wget https://repo.anaconda.com/archive/Anaconda3-2024.06-1-Linux-x86_64.sh

# Run installer in batch mode to avoid prompts
bash Anaconda3-2024.06-1-Linux-x86_64.sh -b -p "$HOME/anaconda3"

# Initialize Conda for this shell session
source "$HOME/anaconda3/bin/activate"

# Create the environment from YAML
conda env create -f environment.yaml

# Activate the environment
conda activate inventory-lab

# Install package in editable mode with dev extras
pip install -e ".[dev]"

# Install Claude CLI
curl -fsSL https://claude.ai/install.sh | bash

# Install Codex
curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
source ~/.bashrc

npm install -g @openai/codex

# configure git
sudo apt install gh
git config --global user.email "jcoupe@nvidia.com"
git config --global user.name "Jeremy Coupe"
git config core.hooksPath .githooks

# Agent attribution for git commits is selected by INVENTORY_LAB_AGENT.
# Set one of these in your shell before committing:
#   export INVENTORY_LAB_AGENT=codex
#   export INVENTORY_LAB_AGENT=claude
# To persist it, add the chosen export line to ~/.bashrc.
