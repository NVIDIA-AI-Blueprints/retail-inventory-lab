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

# Historical benchmark: 180 warmup days plus 365 measured days, using the
# reserved 1,000 episodes in groups of 32 (the final group has eight). Keep these
# settings shared across experiments; the adapter hashes this folder per attempt.
readonly SCENARIO='constrained_economic_sku_classes'
readonly HORIZON=545
readonly DEVICE=cuda
readonly NUM_ENVS=32
# Match the research helper's fixed seed for policy-side randomness.
readonly POLICY_SEED=42
readonly PROTOCOL="${PROTOCOL:-evaluation/secrets/protocol.yaml}"

exec uv run python evaluation/evaluate_inventory_lab.py \
    --scenario "$SCENARIO" \
    --horizon "$HORIZON" \
    --device "$DEVICE" \
    --num-envs "$NUM_ENVS" \
    --policy-seed "$POLICY_SEED" \
    --protocol "$PROTOCOL" \
    "$@"
