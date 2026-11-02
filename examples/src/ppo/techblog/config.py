# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated fixed reproduction recipe and explicit bounded execution settings."""

from pathlib import Path
from typing import Literal

import yaml
from inventory_lab.config import RuntimeConfig
from pydantic import BaseModel, ConfigDict, Field


class Recipe(BaseModel):
    """Keep algorithm constants fixed; permit smaller execution-only smoke shapes."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    scenario: str = "retail_10n_2000sku_v1"
    runtime: RuntimeConfig = RuntimeConfig(device="cpu", num_envs=32, world_size=1)
    horizon: Literal[545] = 545
    rollout_steps: int = Field(default=128, ge=1, le=128)
    iterations: int = Field(default=404, ge=1, le=404)
    minibatch: Literal[8192] = 8192
    epochs: Literal[4] = 4
    actor_lr: Literal[0.00003] = 0.00003
    critic_lr: Literal[0.0003] = 0.0003
    clip: Literal[0.1] = 0.1
    gamma: Literal[0.999] = 0.999
    gae_lambda: Literal[0.95] = 0.95
    critic_warmup_iterations: Literal[2] = 2
    seed_base: Literal[2000000] = 2000000
    actor_seed: Literal[81001] = 81001
    critic_seed: Literal[81002] = 81002
    sampling_seed: Literal[81003] = 81003
    shuffle_seed: Literal[81004] = 81004
    validation_iterations: tuple[int, ...] = (
        3,
        19,
        36,
        53,
        71,
        87,
        105,
        123,
        141,
        158,
        174,
        191,
        208,
        225,
        241,
        258,
        274,
        291,
        307,
        324,
        340,
        356,
        374,
        390,
        404,
    )

    @classmethod
    def read(cls, path: Path) -> "Recipe":
        """Validate YAML through native runtime configuration and the fixed recipe."""
        value = cls.model_validate(yaml.safe_load(path.read_text()))
        if value.runtime.world_size != 1:
            raise ValueError("This reference reproduction uses one learner GPU")
        return value
