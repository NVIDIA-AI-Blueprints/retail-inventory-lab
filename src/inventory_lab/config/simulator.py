"""Simulator execution configuration.

Defines batched GPU execution settings: device, dtype, parallelism,
episode horizon, reset mode, and performance flags.
Maps to the transition function infrastructure (not the semantics).
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

_DEVICE_RE = re.compile(r"^(cpu|cuda(:\d+)?)$")
_VALID_DTYPES = frozenset({"float32"})


class InitialInventoryConfig(BaseModel):
    """Per-node initial inventory levels at episode start.

    Arbitrary node ID keys are allowed alongside sku_broadcast.
    """

    model_config = ConfigDict(extra="allow")

    sku_broadcast: Literal["uniform", "per_sku"] | None = None


class SupplierModelConfig(BaseModel):
    """Supplier production model settings."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["uncapacitated", "capacitated"]
    infinite_stock: bool
    capacity_per_period: float | None = None

    @model_validator(mode="after")
    def validate_capacity(self) -> SupplierModelConfig:
        if self.mode == "capacitated":
            if self.capacity_per_period is None:
                raise ValueError(
                    "capacity_per_period is required when mode='capacitated'"
                )
            if self.capacity_per_period <= 0:
                raise ValueError(
                    f"capacity_per_period must be positive, got {self.capacity_per_period}"
                )
        return self


class SimulatorConfig(BaseModel):
    """Full simulator execution configuration.

    Controls device placement, dtype, parallelism, episode length,
    and GPU performance settings.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    device: str
    dtype: str
    num_envs: int
    episode_horizon: int
    reset_mode: Literal["masked_batched_reset"]
    on_device_metrics: bool
    profile_step_timing: bool
    strict_determinism: bool
    initial_inventory: InitialInventoryConfig | None = None
    initial_inventory_source: Literal["explicit", "policy_S"] = "explicit"
    supplier_model: SupplierModelConfig | None = None
    notes: Any | None = None

    @field_validator("device")
    @classmethod
    def valid_device_string(cls, v: str) -> str:
        if not _DEVICE_RE.match(v):
            raise ValueError(
                f"Invalid device string '{v}'. "
                f"Must be 'cpu', 'cuda', or 'cuda:<N>' (e.g. 'cuda:0')."
            )
        return v

    @field_validator("dtype")
    @classmethod
    def valid_dtype_string(cls, v: str) -> str:
        if v not in _VALID_DTYPES:
            raise ValueError(
                f"Invalid dtype '{v}'. Only 'float32' is currently supported. "
                f"Reduced-precision simulation (float16, bfloat16) is planned "
                f"for a future phase."
            )
        return v

    @field_validator("num_envs")
    @classmethod
    def num_envs_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"num_envs must be positive, got {v}")
        return v

    @field_validator("episode_horizon")
    @classmethod
    def episode_horizon_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"episode_horizon must be positive, got {v}")
        return v

    @field_validator("strict_determinism")
    @classmethod
    def strict_determinism_not_yet_supported(cls, v: bool) -> bool:
        if v:
            raise ValueError(
                "strict_determinism=true is not yet implemented. "
                "Set to false or omit the field."
            )
        return v

    @model_validator(mode="after")
    def warn_unimplemented_fields(self) -> SimulatorConfig:
        """Warn about config fields that are declared but not yet wired to runtime."""
        if self.on_device_metrics:
            warnings.warn(
                "on_device_metrics is reserved for future use and has no "
                "runtime effect. Metrics are always computed on-device.",
                stacklevel=2,
            )
        if self.profile_step_timing:
            warnings.warn(
                "profile_step_timing is reserved for future use and has no "
                "runtime effect. Step timing profiling is not yet implemented.",
                stacklevel=2,
            )
        return self


def resolve_device(device: str) -> str:
    """Validate a device string against available hardware and return it.

    Call this at simulator init time (not config parse time) so that
    format-only validation in the Pydantic model stays portable across
    machines, while runtime usage gets an early, clear failure.

    Raises
    ------
    RuntimeError
        If the requested CUDA ordinal exceeds available devices.
    """
    if not device.startswith("cuda"):
        return device

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Device '{device}' requested but CUDA is not available. "
            f"Use 'cpu' or ensure CUDA drivers are installed."
        )
    if ":" in device:
        ordinal = int(device.split(":")[1])
        count = torch.cuda.device_count()
        if ordinal >= count:
            raise RuntimeError(
                f"Device '{device}' requested but only {count} CUDA "
                f"device(s) visible (indices 0..{count - 1}). "
                f"Check CUDA_VISIBLE_DEVICES or use 'cuda:0'."
            )
    return device


__all__ = [
    "InitialInventoryConfig",
    "SimulatorConfig",
    "SupplierModelConfig",
    "resolve_device",
]
