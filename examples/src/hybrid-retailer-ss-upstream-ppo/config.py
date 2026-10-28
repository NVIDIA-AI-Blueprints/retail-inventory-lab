# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native training/runtime schema for the approved finite-horizon hybrid recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from inventory_lab.config import OptimizerConfig, RuntimeConfig, TrainingProtocol
from pydantic import BaseModel, ConfigDict, model_validator


class Recipe(BaseModel):
    """Validate native protocol objects and reject objective or budget drift."""

    model_config = ConfigDict(extra="forbid")
    scenario: str = "retail_10n_2000sku_v1"
    horizon: Literal[425] = 425
    warmup: Literal[60] = 60
    reward_scale: Literal[100] = 100
    runtime: RuntimeConfig
    protocol: TrainingProtocol
    critic_optimizer: OptimizerConfig

    @model_validator(mode="after")
    def approved_contract(self) -> Recipe:
        """Fail closed when a config would silently alter the preregistered objective."""
        p = self.protocol.training
        repair = p.total_steps == 5440000
        expected = {
            "gamma": 1.0,
            "gae_lambda": 1.0 if repair else 0.95,
            "rollout_length": 425 if repair else 128,
            "minibatch_size": 8192,
            "update_epochs": 4,
            "value_loss_coef": 0.5,
            "entropy_coef": 0.0 if repair else 0.001,
            "max_grad_norm": 0.5,
            "target_kl": 0.02,
        }
        for name, value in expected.items():
            if getattr(p, name) != value:
                raise ValueError(f"Approved recipe requires {name}={value}")
        if p.total_steps not in (1654784, 2457600, 5440000):
            raise ValueError(
                "Require declared 404-update or cumulative 600-update recipe"
            )
        if p.normalize_rewards or p.normalize_advantages or p.reward_clip is not None:
            raise ValueError(
                "Only fixed reward scaling and pooled advantage RMS are approved"
            )
        if self.runtime.num_envs != 32 or self.runtime.world_size != 1:
            raise ValueError(
                "Each learner requires 32 environments and one GPU process"
            )
        if (
            self.protocol.optimizer.name != "adam"
            or self.critic_optimizer.name != "adam"
            or self.critic_optimizer.lr != 0.0003
        ):
            raise ValueError("Declared Adam optimizers required")
        return self

    @classmethod
    def read(cls, path: Path) -> Recipe:
        """Read ordinary YAML using native composed configuration schemas."""
        return cls.model_validate(yaml.safe_load(path.read_text()))
