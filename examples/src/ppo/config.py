# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native runtime/PPO protocols plus the gated policy's training choices."""

from pathlib import Path

import yaml
from inventory_lab.config import (
    DEFAULT_SCENARIO_ID,
    OptimizerConfig,
    RuntimeConfig,
    TrainingProtocol,
)
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class ImitationAnchorConfig(BaseModel):
    """Training-only KL penalty toward the frozen imitation parent."""

    model_config = ConfigDict(extra="forbid")
    coefficient: float = Field(ge=0, allow_inf_nan=False)
    max_retailer_demand: float = Field(default=1.25, gt=0, allow_inf_nan=False)


class PPOConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: str = DEFAULT_SCENARIO_ID
    seed: int = 42
    horizon: PositiveInt
    runtime: RuntimeConfig
    protocol: TrainingProtocol
    critic_optimizer: OptimizerConfig
    critic_warmup_rollouts: int = Field(default=2, ge=0)
    reward_scale: float = Field(default=100, gt=0, allow_inf_nan=False)
    kl_check_interval: PositiveInt = 1
    imitation_anchor: ImitationAnchorConfig | None = None

    @property
    def updates(self) -> int:
        return self.protocol.training.total_steps // (
            self.runtime.num_envs * self.protocol.training.rollout_length
        )

    @model_validator(mode="after")
    def supported_recipe(self) -> "PPOConfig":
        training = self.protocol.training
        if training.total_steps % (self.runtime.num_envs * training.rollout_length):
            raise ValueError(
                "total_steps must contain complete global rollouts (excluding critic warmup)"
            )
        if self.protocol.checkpoint_every_updates is None:
            raise ValueError("checkpoint_every_updates is required")
        if training.max_grad_norm is None or training.target_kl is None:
            raise ValueError("max_grad_norm and target_kl are required for this recipe")
        if (
            training.normalize_advantages
            or training.normalize_rewards
            or training.reward_clip is not None
        ):
            raise ValueError(
                "This recipe uses pooled advantage RMS and fixed reward_scale"
            )
        for optimizer in (self.protocol.optimizer, self.critic_optimizer):
            if optimizer.name != "adam" or optimizer.lr_schedule not in (
                None,
                "constant",
            ):
                raise ValueError("This recipe uses constant-rate Adam optimizers")
        if self.protocol.log_every_updates not in (None, 1):
            raise ValueError("This recipe logs every update")
        return self

    @classmethod
    def read(cls, path: Path) -> "PPOConfig":
        return cls.model_validate(yaml.safe_load(path.read_text()))
