#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Arena appends the absolute experiment run directory. The final policy lives
# in its policy-bundle/ folder; results go under policy-bundle/eval/<attempt-id>/.
# Customize this entry point for SSH, transfers, or Slurm; wait and collect all
# artifacts before returning zero. Remote runners also own cancellation cleanup.
set -euo pipefail

# Historical benchmark: 180 warmup days plus 365 measured days, using the
# reserved 1,000 episodes in groups of 32 (the final group has eight). Keep these
# settings shared across experiments; Arena freezes this folder per attempt.
readonly SCENARIO='constrained_economic_sku_classes'
readonly HORIZON=545
readonly DEVICE=cuda
readonly NUM_ENVS=32
# Match the research helper's fixed seed for policy-side randomness.
readonly POLICY_SEED=42
readonly PROTOCOL='evaluation/protocol.yaml'

exec uv run python evaluation/evaluate_inventory_lab.py \
    --scenario "$SCENARIO" \
    --horizon "$HORIZON" \
    --device "$DEVICE" \
    --num-envs "$NUM_ENVS" \
    --policy-seed "$POLICY_SEED" \
    --protocol "$PROTOCOL" \
    "$@"
