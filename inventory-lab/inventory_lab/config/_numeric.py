# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private numeric validation shared by executable configuration models."""

from __future__ import annotations

import math
import struct


def validate_finite_float32(
    value: float,
    field_name: str,
    *,
    must_remain_positive: bool = False,
) -> float:
    """Validate float32 execution without changing authored config precision."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite float32 value, got {value}")
    try:
        narrowed = float(struct.unpack("f", struct.pack("f", value))[0])
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be a finite float32 value, got {value}") from exc
    if not math.isfinite(narrowed):
        raise ValueError(f"{field_name} must be a finite float32 value, got {value}")
    if must_remain_positive and value > 0.0 and narrowed <= 0.0:
        raise ValueError(f"{field_name} must remain positive when represented as float32, got {value}")
    return value


__all__ = ["validate_finite_float32"]
