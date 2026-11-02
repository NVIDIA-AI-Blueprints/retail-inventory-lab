# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parent economic surrogates used by the child; no solver settings live here."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class LPConfig(BaseModel):
    """Preserve parent economics while isolating the child's numerical contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    horizon: int = Field(default=28, ge=2, le=448)
    negative_tolerance: float = Field(default=1e-4, gt=0)
    retailer_safety_z: float = Field(default=0, ge=0, le=6)
    upstream_safety_z: float = Field(default=0, ge=0, le=6)
    safety_penalty: float = Field(default=5, gt=0, le=50)
    safety_window: Literal["daily", "review"] = "daily"
    review_period: int = Field(default=1, ge=1, le=28)
    review_strength: float = Field(default=0, ge=0, le=10)
    review_throughput_floor: float = Field(default=1, gt=0)
    review_alignment: Literal["synchronous", "lead_time"] = "synchronous"
    review_rule: Literal["fixed", "eoq"] = "fixed"
    eoq_scale: float = Field(default=1, gt=0, le=4)

    @classmethod
    def read(cls, path: Path) -> "LPConfig":
        return cls.model_validate(yaml.safe_load(path.read_text()))
