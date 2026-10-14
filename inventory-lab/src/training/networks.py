# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neural-network construction helpers for training examples."""

from __future__ import annotations

from collections.abc import Sequence


def resolve_hidden_sizes(hidden_sizes: Sequence[int]) -> tuple[int, ...]:
    """Validate and convert hidden-layer sizes to positive integers."""
    resolved = tuple(int(size) for size in hidden_sizes)
    if not resolved or any(size <= 0 for size in resolved):
        raise ValueError(f"hidden_sizes must be positive, got {resolved}.")
    return resolved


__all__ = ["resolve_hidden_sizes"]
