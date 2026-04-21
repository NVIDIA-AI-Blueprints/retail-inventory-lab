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

# Reinstall pinned setuptools and tensorboard
python -m pip install --force-reinstall "setuptools<70" tensorboard

# Install Claude CLI
curl -fsSL https://claude.ai/install.sh | bash