#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Invocation (working directory is the project root):
#   bash evaluation/run.sh ABSOLUTE_RUN_DIRECTORY ABSOLUTE_SRC_DIRECTORY
# Environment:
#   ARENA_RUN_DIR: the same absolute run directory as $1.
#   ARENA_SRC_DIR: the same absolute source directory as $2.
#   ARENA_EVALUATION_REQUEST_ID: unique ID for this attempt.
# Output:
#   stdout: one final JSON object with status="complete", request_id, and metrics.
#   stderr: progress, diagnostics, and errors. Exit nonzero on failure.
# The adapter owns candidate validation, input hashes, settings, and result files.
# Customize this launcher for SSH, transfers, or Slurm. Map both directories,
# preserve the attempt ID, collect results, and forward only final JSON to stdout.
# Wait for remote work to finish and handle its cancellation before exiting.
set -euo pipefail

# Keep the project's final evaluation settings here. The adapter validates and
# hashes the inputs and records effective settings with results.
readonly SCENARIO='constrained_economic_sku_classes'
readonly HORIZON=455
readonly DEVICE=cpu
readonly NUM_ENVS=1
readonly POLICY_SEED=0
readonly PROTOCOL="${PROTOCOL:-evaluation/secrets/protocol.yaml}"

exec uv run python evaluation/evaluate_inventory_lab.py \
    --scenario "$SCENARIO" \
    --horizon "$HORIZON" \
    --device "$DEVICE" \
    --num-envs "$NUM_ENVS" \
    --policy-seed "$POLICY_SEED" \
    --protocol "$PROTOCOL" \
    "$@"
