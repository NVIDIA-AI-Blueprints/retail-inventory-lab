#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Arena appends absolute request JSON and local output-directory paths. Add SSH,
# file transfers, or scheduler commands here if this project's evaluator needs
# them. Wait for completion, collect artifacts, and own remote cleanup on stop.
set -euo pipefail
exec uv run python evaluation/evaluate_custom.py "$@"
