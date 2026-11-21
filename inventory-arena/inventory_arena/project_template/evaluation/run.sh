#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Arena appends the absolute experiment run directory. The final policy lives
# in its policy-bundle/ folder; results go under policy-bundle/eval/<attempt-id>/.
# Customize this entry point for SSH, transfers, or Slurm; wait and collect all
# artifacts before returning zero. Remote runners also own cancellation cleanup.
set -euo pipefail

# Keep the project's final evaluation settings here. Arena hashes the evaluator
# folder for each attempt; the adapter records effective settings with results.
readonly SCENARIO='constrained_economic_sku_classes'
readonly HORIZON=455
readonly DEVICE=cpu
readonly NUM_ENVS=1
readonly POLICY_SEED=0
readonly PROTOCOL='evaluation/protocol.yaml'

exec uv run python evaluation/evaluate_inventory_lab.py \
    --scenario "$SCENARIO" \
    --horizon "$HORIZON" \
    --device "$DEVICE" \
    --num-envs "$NUM_ENVS" \
    --policy-seed "$POLICY_SEED" \
    --protocol "$PROTOCOL" \
    "$@"
