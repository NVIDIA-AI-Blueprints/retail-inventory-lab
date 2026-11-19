#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Arena appends absolute request JSON and output-directory paths. Customize this
# entry point for SSH, input transfers, or Slurm; wait and collect every artifact
# before returning zero. A remote runner also owns remote cancellation cleanup.
set -euo pipefail
exec uv run python scripts/evaluate_inventory_lab.py "$@"
