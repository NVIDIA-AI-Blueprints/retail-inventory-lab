# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distributed training primitives for inventory-lab.

This module is the only place that reads ``torchrun`` rank environment
variables.  Single-process execution is the default: when ``WORLD_SIZE`` is
unset or ``1``, initialization is a no-op and all collectives return their
inputs unchanged.
"""

from __future__ import annotations

import atexit
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor

if TYPE_CHECKING:
    from inventory_lab.config.runtime import ResolvedRuntime

SEED_STRIDE = 10_000

_RENDEZVOUS_ENV_KEYS = (
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "TORCHELASTIC_RUN_ID",
)
_NCCL_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "NCCL_DEBUG",
    "NCCL_SOCKET_IFNAME",
    "NCCL_IB_HCA",
    "NCCL_IB_DISABLE",
    "NCCL_NET_GDR_LEVEL",
    "NCCL_ASYNC_ERROR_HANDLING",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING",
)


@dataclass(frozen=True)
class DistInfo:
    """Runtime distributed process metadata."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    is_distributed: bool = False


_DIST_INFO = DistInfo()
_CLEANUP_REGISTERED = False


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def init_distributed(device: str) -> tuple[DistInfo, str]:
    """Initialize torch.distributed when launched under ``torchrun``.

    Parameters
    ----------
    device:
        Requested device string from config.  Multi-process DDP currently
        requires CUDA/NCCL; single-process CPU and CUDA runs are unchanged.

    Returns
    -------
    tuple[DistInfo, str]
        Distributed process metadata and the resolved PyTorch device string.
        Under DDP, the device is ``cuda:<LOCAL_RANK>``; otherwise it is the
        requested device.
    """
    global _CLEANUP_REGISTERED, _DIST_INFO

    world_size = _env_int("WORLD_SIZE", 1)
    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", 0)

    if world_size <= 1:
        _DIST_INFO = DistInfo()
        return _DIST_INFO, device

    requested = torch.device(device)
    if requested.type != "cuda":
        raise RuntimeError(
            "Distributed training requires a CUDA device because the DDP "
            "backend is NCCL. Launch with a CUDA simulator device."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA, but CUDA is unavailable.")
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA "
            "device(s) are visible."
        )

    resolved_device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        # Bind the process group to this rank's CUDA device so NCCL knows
        # the rank-to-GPU mapping. Without ``device_id`` PyTorch falls back
        # to a guess on the first collective (typically ``barrier()``) and
        # emits ``ProcessGroupNCCL`` "using GPU N to perform barrier as
        # devices used by this process are currently unknown" warnings on
        # every rank; the explicit binding also avoids the potential hang
        # the warning calls out if the guess is wrong.
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(resolved_device),
        )

    _DIST_INFO = DistInfo(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        is_distributed=True,
    )
    if not _CLEANUP_REGISTERED:
        atexit.register(cleanup)
        _CLEANUP_REGISTERED = True
    return _DIST_INFO, resolved_device


def init_resolved_runtime(resolved_runtime: ResolvedRuntime) -> DistInfo:
    """Initialize and verify distributed state for a resolved launcher runtime."""
    info, device = init_distributed(resolved_runtime.device)
    if (
        info.rank != resolved_runtime.rank
        or info.world_size != resolved_runtime.world_size
        or info.local_rank != resolved_runtime.local_rank
        or info.is_distributed != resolved_runtime.is_distributed
        or device != resolved_runtime.device
    ):
        raise RuntimeError("initialized distributed state does not match resolved runtime")
    return info


def get_dist_info() -> DistInfo:
    """Return the current distributed metadata."""
    return _DIST_INFO


def is_main_process() -> bool:
    """Whether this process owns user-facing IO."""
    return _DIST_INFO.rank == 0


def shard_env_batch_size(global_num_envs: int) -> int:
    """Return this process's vector-env batch size."""
    if global_num_envs <= 0:
        raise ValueError(f"global num_envs must be positive, got {global_num_envs}.")
    if not _DIST_INFO.is_distributed:
        return global_num_envs
    if _DIST_INFO.world_size <= 0:
        raise ValueError(f"WORLD_SIZE must be positive, got {_DIST_INFO.world_size}.")
    if global_num_envs % _DIST_INFO.world_size != 0:
        raise ValueError("num_envs must be divisible by WORLD_SIZE for distributed execution.")
    return global_num_envs // _DIST_INFO.world_size


def shard_seed(base_seed: int) -> int:
    """Return this process's rank-offset RNG seed."""
    return base_seed + _DIST_INFO.rank * SEED_STRIDE


def allreduce_mean(tensor: Tensor) -> Tensor:
    """Return the world mean of ``tensor``; no-op at world size 1."""
    if not _DIST_INFO.is_distributed:
        return tensor
    result = tensor.clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    result /= _DIST_INFO.world_size
    return result


def allreduce_sum(tensor: Tensor) -> Tensor:
    """Return the world sum of ``tensor``; no-op at world size 1."""
    if not _DIST_INFO.is_distributed:
        return tensor
    result = tensor.clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


def broadcast(tensor: Tensor, src: int = 0) -> Tensor:
    """Broadcast ``tensor`` in-place from ``src``; no-op at world size 1."""
    if _DIST_INFO.is_distributed:
        dist.broadcast(tensor, src=src)
    return tensor


def broadcast_object(obj: Any, src: int = 0) -> Any:
    """Broadcast a Python object from ``src``; no-op at world size 1."""
    if not _DIST_INFO.is_distributed:
        return obj
    objects = [obj if _DIST_INFO.rank == src else None]
    dist.broadcast_object_list(objects, src=src)
    return objects[0]


def all_gather_object(obj: Any) -> list[Any]:
    """Gather a Python object from every rank; no-op at world size 1."""
    if not _DIST_INFO.is_distributed:
        return [obj]
    objects: list[Any] = [None for _ in range(_DIST_INFO.world_size)]
    dist.all_gather_object(objects, obj)
    return objects


def barrier() -> None:
    """Synchronize all ranks; no-op at world size 1."""
    if _DIST_INFO.is_distributed:
        dist.barrier()


def cleanup() -> None:
    """Destroy the process group if this process initialized one."""
    global _DIST_INFO
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    _DIST_INFO = DistInfo()


def nccl_env_snapshot() -> dict[str, str]:
    """Return the DDP/NCCL environment values that should appear in logs.

    The snapshot includes torchrun rendezvous variables, common NCCL transport
    overrides, and any additional ``NCCL_*`` / ``TORCH_NCCL_*`` variables set
    by the operator. Unset common keys are retained as ``"<unset>"`` so logs
    make both explicit overrides and default behavior visible.
    """
    dynamic_keys = tuple(
        sorted(
            key for key in os.environ if key.startswith("NCCL_") or key.startswith("TORCH_NCCL_")
        )
    )
    keys = tuple(dict.fromkeys((*_RENDEZVOUS_ENV_KEYS, *_NCCL_ENV_KEYS, *dynamic_keys)))
    return {key: os.environ.get(key, "<unset>") for key in keys}


def format_env_snapshot(snapshot: Mapping[str, str]) -> str:
    """Format an environment snapshot for deterministic multi-line logging."""
    return "\n".join(f"  {key}={snapshot[key]}" for key in sorted(snapshot))


__all__ = [
    "SEED_STRIDE",
    "DistInfo",
    "all_gather_object",
    "allreduce_mean",
    "allreduce_sum",
    "barrier",
    "broadcast",
    "broadcast_object",
    "cleanup",
    "format_env_snapshot",
    "get_dist_info",
    "init_distributed",
    "init_resolved_runtime",
    "is_main_process",
    "nccl_env_snapshot",
    "shard_env_batch_size",
    "shard_seed",
]
