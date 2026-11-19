#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Arena appends absolute request JSON and output-directory paths. Customize this
# entry point for SSH, input transfers, or Slurm; wait and collect every artifact
# before returning zero. A remote runner also owns remote cancellation cleanup.
set -euo pipefail

# Keep the project's final evaluation settings here. These values and the
# protocol are frozen with the evaluator folder for every dispatched attempt.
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
