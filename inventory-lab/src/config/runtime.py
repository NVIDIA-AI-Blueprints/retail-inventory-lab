"""Caller-owned runtime shape and pure launcher resolution."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator

_DEVICE_RE = re.compile(r"^(cpu|cuda(?::\d+)?)$")


class RuntimeConfig(BaseModel):
    """Execution resources supplied by a caller, never by a scenario."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: str
    num_envs: PositiveInt
    world_size: PositiveInt = 1

    @model_validator(mode="after")
    def validate_shape(self) -> RuntimeConfig:
        if not _DEVICE_RE.fullmatch(self.device):
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:<ordinal>'")
        if self.num_envs % self.world_size:
            raise ValueError("num_envs must be divisible by world_size")
        if self.world_size > 1 and self.device != "cuda":
            raise ValueError(
                "world_size > 1 requires device='cuda'; launcher rank selects the ordinal"
            )
        return self

    @property
    def local_num_envs(self) -> int:
        """Per-rank environment batch derived from the global batch."""
        return self.num_envs // self.world_size


@dataclass(frozen=True)
class ResolvedRuntime:
    """Purely resolved process-local execution values."""

    runtime: RuntimeConfig
    rank: int
    local_rank: int
    device: str
    local_num_envs: int
    local_minibatch_size: int | None

    @property
    def world_size(self) -> int:
        return self.runtime.world_size

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_rank_zero(self) -> bool:
        return self.rank == 0

    @property
    def owns_filesystem_writes(self) -> bool:
        return self.is_rank_zero

    @property
    def owns_tracker_writes(self) -> bool:
        return self.is_rank_zero

    @property
    def owns_checkpoint_writes(self) -> bool:
        return self.is_rank_zero

    @property
    def owns_bundle_writes(self) -> bool:
        return self.is_rank_zero

    @property
    def owns_receipt_writes(self) -> bool:
        return self.is_rank_zero


def resolve_launcher_runtime(
    runtime: RuntimeConfig,
    *,
    launcher_environment: Mapping[str, str] | None = None,
    global_minibatch_size: int | None = None,
) -> ResolvedRuntime:
    """Validate launcher variables and derive local values without hardware access."""
    environment = os.environ if launcher_environment is None else launcher_environment
    if global_minibatch_size is not None:
        if global_minibatch_size <= 0:
            raise ValueError("global_minibatch_size must be positive")
        if global_minibatch_size % runtime.world_size:
            raise ValueError("global minibatch size must be divisible by world_size")

    if runtime.world_size == 1:
        for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            raw = environment.get(name)
            if raw not in (None, "", "0" if name != "WORLD_SIZE" else "1"):
                raise ValueError(
                    f"{name}={raw!r} conflicts with configured world_size=1"
                )
        rank = local_rank = 0
        device = runtime.device
    else:
        missing = [
            name
            for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
            if environment.get(name) in (None, "")
        ]
        if missing:
            raise ValueError(f"distributed runtime requires launcher variables: {missing}")
        try:
            rank = int(environment["RANK"])
            local_rank = int(environment["LOCAL_RANK"])
            launcher_world_size = int(environment["WORLD_SIZE"])
        except ValueError as exc:
            raise ValueError("launcher rank variables must be integers") from exc
        if launcher_world_size != runtime.world_size:
            raise ValueError(
                f"WORLD_SIZE={launcher_world_size} does not match configured "
                f"world_size={runtime.world_size}"
            )
        if not 0 <= rank < runtime.world_size:
            raise ValueError(f"RANK must be in [0, {runtime.world_size}), got {rank}")
        if not 0 <= local_rank < runtime.world_size:
            raise ValueError(
                f"LOCAL_RANK must be in [0, {runtime.world_size}), got {local_rank}"
            )
        device = f"cuda:{local_rank}"

    return ResolvedRuntime(
        runtime=runtime,
        rank=rank,
        local_rank=local_rank,
        device=device,
        local_num_envs=runtime.local_num_envs,
        local_minibatch_size=(
            None
            if global_minibatch_size is None
            else global_minibatch_size // runtime.world_size
        ),
    )


__all__ = ["ResolvedRuntime", "RuntimeConfig", "resolve_launcher_runtime"]
