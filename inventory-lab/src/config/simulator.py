"""Simulator execution configuration.

Defines batched GPU execution settings: device, dtype, parallelism,
episode horizon, reset mode, and performance flags.
Maps to the transition function infrastructure (not the semantics).
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

logger = logging.getLogger(__name__)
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
                raise ValueError("capacity_per_period is required when mode='capacitated'")
            if self.capacity_per_period <= 0:
                raise ValueError(
                    f"capacity_per_period must be positive, got {self.capacity_per_period}"
                )
        return self


class InitialStateConfig(BaseModel):
    """Strict initial on-hand inventory owned by a scenario bundle."""

    model_config = ConfigDict(extra="forbid")

    inventory: dict[str, float | dict[int, float]]

    @field_validator("inventory")
    @classmethod
    def inventory_values_must_be_finite_and_nonnegative(
        cls, value: dict[str, float | dict[int, float]]
    ) -> dict[str, float | dict[int, float]]:
        for node_name, node_value in value.items():
            quantities = node_value.values() if isinstance(node_value, dict) else (node_value,)
            for quantity in quantities:
                if not math.isfinite(quantity) or quantity < 0:
                    raise ValueError(
                        f"initial inventory for node '{node_name}' must be finite "
                        f"and non-negative, got {quantity}"
                    )
        return value


class SimulatorConfig(BaseModel):
    """Full simulator execution configuration.

    Controls device placement, dtype, parallelism, episode length,
    and GPU performance settings.

    Device selection is normally inherited from the experiment-level compute
    config via ``device_source: experiment_compute``. Standalone uses (tests,
    ad-hoc scripts) may pass an explicit ``device`` literal instead. Exactly
    one of ``device`` or ``device_source`` must be set.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    device: str | None = None
    device_source: Literal["experiment_compute"] | None = None
    dtype: str
    num_envs: int
    episode_horizon: int
    reset_mode: Literal["masked_batched_reset"]
    on_device_metrics: bool
    profile_step_timing: bool
    strict_determinism: bool
    initial_inventory: InitialInventoryConfig | None = None
    supplier_model: SupplierModelConfig | None = None
    notes: Any | None = None

    @field_validator("device")
    @classmethod
    def valid_device_string(cls, v: str | None) -> str | None:
        if v is None:
            return v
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
                "strict_determinism=true is not yet implemented. Set to false or omit the field."
            )
        return v

    @model_validator(mode="after")
    def exactly_one_device_source(self) -> SimulatorConfig:
        """Exactly one of ``device`` or ``device_source`` must be set."""
        if self.device is None and self.device_source is None:
            raise ValueError(
                "SimulatorConfig requires exactly one of 'device' (literal "
                "like 'cpu' or 'cuda:0') or 'device_source' (e.g. "
                "'experiment_compute' to inherit from configs/runtime/compute.yaml)."
            )
        if self.device is not None and self.device_source is not None:
            raise ValueError(
                "SimulatorConfig must not set both 'device' and 'device_source'. "
                "Use a literal device for standalone fixtures or 'device_source: "
                "experiment_compute' when loaded as part of an experiment."
            )
        return self

    @model_validator(mode="after")
    def warn_unimplemented_fields(self) -> SimulatorConfig:
        """Warn about config fields that are declared but not yet wired to runtime."""
        if self.on_device_metrics:
            logger.debug(
                "on_device_metrics is reserved for future use and has no "
                "runtime effect. Metrics are always computed on-device.",
            )
        if self.profile_step_timing:
            logger.debug(
                "profile_step_timing is reserved for future use and has no "
                "runtime effect. Step timing profiling is not yet implemented.",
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
    if device == "cuda":
        return f"cuda:{torch.cuda.current_device()}"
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
    "InitialStateConfig",
    "SimulatorConfig",
    "SupplierModelConfig",
    "resolve_device",
]
