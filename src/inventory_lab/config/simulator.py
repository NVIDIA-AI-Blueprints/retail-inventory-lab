"""Simulator execution configuration.

Defines batched GPU execution settings: device, dtype, parallelism,
episode horizon, reset mode, and performance flags.
Maps to the transition function infrastructure (not the semantics).
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

_DEVICE_RE = re.compile(r"^(cpu|cuda(:\d+)?)$")
_VALID_DTYPES = frozenset({"float32", "float16", "bfloat16"})


class InitialInventoryConfig(BaseModel):
    """Per-node initial inventory levels at episode start.

    Arbitrary node ID keys are allowed alongside sku_broadcast.
    """

    model_config = ConfigDict(extra="allow")

    sku_broadcast: Literal["uniform", "per_sku"] | None = None


class SupplierModelConfig(BaseModel):
    """Supplier production model settings."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["uncapacitated"]
    infinite_stock: bool


class ExecutionFlags(BaseModel):
    """Hot-path execution flags for GPU placement and host-sync avoidance."""

    model_config = ConfigDict(extra="forbid")

    compile_graph_to_indexed_tensors: bool = True
    keep_state_on_device: bool = True
    keep_observations_on_device: bool = True
    keep_rewards_on_device: bool = True
    avoid_host_sync_in_hot_path: bool = True


class BatchingConfig(BaseModel):
    """Static-shape batching settings."""

    model_config = ConfigDict(extra="forbid")

    pad_to_static_shapes: bool = True
    use_masks_for_invalid_nodes_and_edges: bool = True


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
    supplier_model: SupplierModelConfig | None = None
    execution: ExecutionFlags | None = None
    batching: BatchingConfig | None = None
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
                f"Invalid dtype '{v}'. Must be one of {sorted(_VALID_DTYPES)}."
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
    "BatchingConfig",
    "ExecutionFlags",
    "InitialInventoryConfig",
    "SimulatorConfig",
    "SupplierModelConfig",
    "resolve_device",
]
