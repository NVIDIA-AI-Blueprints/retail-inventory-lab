"""RL training configuration.

Defines the neural-control training path: algorithm, architecture,
optimizer, rollout settings, and discount parameters.
Training config must not redefine transition or reward semantics
(those are owned by the simulator config and cost config).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class PolicyArchConfig(BaseModel):
    """Neural policy architecture specification."""

    model_config = ConfigDict(extra="forbid")

    family: Literal["mlp"]
    hidden_sizes: list[int]
    activation: Literal["relu", "tanh", "elu", "leaky_relu"]

    @field_validator("hidden_sizes")
    @classmethod
    def hidden_sizes_positive(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("hidden_sizes must not be empty")
        for size in v:
            if size <= 0:
                raise ValueError(f"All hidden_sizes must be positive, got {size}")
        return v


class OptimizerConfig(BaseModel):
    """Optimizer settings."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["adam", "sgd"]
    lr: float
    lr_schedule: Literal["linear", "constant"] | None = None
    eps: float | None = None

    @field_validator("lr")
    @classmethod
    def lr_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"lr must be positive, got {v}")
        return v


class TrainingParams(BaseModel):
    """PPO rollout and update hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    total_steps: int
    rollout_length: int
    minibatch_size: int
    update_epochs: int
    gamma: float
    gae_lambda: float
    clip_ratio: float
    value_loss_coef: float
    entropy_coef: float
    max_grad_norm: float | None = None
    normalize_advantages: bool | None = None
    normalize_rewards: bool | None = None
    normalize_observations: bool | None = None
    observation_clip: float | None = None
    reward_clip: float | None = None
    log_std_min: float | None = None
    log_std_max: float | None = None
    target_kl: float | None = None

    @field_validator("observation_clip")
    @classmethod
    def observation_clip_positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError(f"observation_clip must be positive when set, got {v}")
        return v

    @field_validator("reward_clip")
    @classmethod
    def reward_clip_positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError(f"reward_clip must be positive when set, got {v}")
        return v

    @model_validator(mode="after")
    def reward_clip_requires_normalization(self) -> TrainingParams:
        if self.reward_clip is not None and not self.normalize_rewards:
            raise ValueError("reward_clip requires normalize_rewards=true")
        return self

    @field_validator("target_kl")
    @classmethod
    def target_kl_positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError(f"target_kl must be positive when set, got {v}")
        return v

    @field_validator("total_steps", "rollout_length", "minibatch_size", "update_epochs")
    @classmethod
    def must_be_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Value must be positive, got {v}")
        return v

    @field_validator("gamma", "gae_lambda")
    @classmethod
    def discount_in_unit_interval(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Must be in [0, 1], got {v}")
        return v

    @field_validator("clip_ratio")
    @classmethod
    def clip_ratio_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"clip_ratio must be positive, got {v}")
        return v


class ActionConfig(BaseModel):
    """Action decoding settings for the RL policy."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["clamp", "softplus", "relu"] = "softplus"
    scale: float = 30.0
    round_to_int: bool = True

    @field_validator("scale")
    @classmethod
    def scale_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"scale must be positive, got {v}")
        return v


class RuntimeConfig(BaseModel):
    """Training runtime and logging settings.

    Device placement is owned by the experiment compute config
    (``configs/runtime/compute.yaml``) and flows through ``simulator.device``;
    the training runtime does not carry its own device knob.
    """

    model_config = ConfigDict(extra="forbid")

    mixed_precision: bool = False
    checkpoint_every_updates: int | None = None
    log_every_updates: int | None = None
    eval_every_updates: int | None = None
    eval_episodes: int | None = None
    early_stop_patience: int | None = None


class TrainingConfig(BaseModel):
    """Full RL training configuration.

    Training config may not redefine environment transition or reward semantics.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    algorithm: Literal["ppo"]
    policy: PolicyArchConfig
    optimizer: OptimizerConfig
    training: TrainingParams
    action: ActionConfig = ActionConfig()
    runtime: RuntimeConfig | None = None
    notes: Any | None = None


__all__ = [
    "ActionConfig",
    "OptimizerConfig",
    "PolicyArchConfig",
    "RuntimeConfig",
    "TrainingConfig",
    "TrainingParams",
]
