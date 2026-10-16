# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy-visible forecast value objects."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ForecastMoments:
    """Policy-visible moments: Normal parameters or actual new-family moments."""

    mu: Tensor
    sigma: Tensor


__all__ = ["ForecastMoments"]
