# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run agents through ACP with isolated subprocess management."""

from .backend import ACPSubagentBackend

__all__ = ["ACPSubagentBackend"]
