# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for distributed-training primitives."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch

import inventory_lab.distributed as dist_mod
from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime


@pytest.fixture(autouse=True)
def _reset_dist() -> Iterator[None]:
    dist_mod.cleanup()
    yield
    dist_mod.cleanup()


def _clear_rank_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)


def test_init_distributed_unset_world_size_is_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_rank_env(monkeypatch)
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_init_process_group(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(dist_mod.dist, "init_process_group", fake_init_process_group)

    info, device = dist_mod.init_distributed("cpu")

    assert info.rank == 0
    assert info.world_size == 1
    assert info.local_rank == 0
    assert not info.is_distributed
    assert device == "cpu"
    assert calls == []


def test_init_distributed_world_size_one_is_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_rank_env(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_init_process_group(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(dist_mod.dist, "init_process_group", fake_init_process_group)

    info, device = dist_mod.init_distributed("cuda:0")

    assert info == dist_mod.DistInfo()
    assert device == "cuda:0"
    assert calls == []


def test_init_resolved_runtime_verifies_initialized_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=4, world_size=2)
    resolved = resolve_launcher_runtime(
        runtime,
        launcher_environment={"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"},
    )
    expected = dist_mod.DistInfo(
        rank=1, world_size=2, local_rank=1, is_distributed=True
    )
    calls: list[str] = []
    monkeypatch.setattr(
        dist_mod,
        "init_distributed",
        lambda device: calls.append(device) or (expected, "cuda:1"),
    )

    assert dist_mod.init_resolved_runtime(resolved) == expected
    assert calls == ["cuda:1"]


def test_init_resolved_runtime_rejects_mismatched_initialized_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=4, world_size=2)
    resolved = resolve_launcher_runtime(
        runtime,
        launcher_environment={"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"},
    )
    monkeypatch.setattr(
        dist_mod,
        "init_distributed",
        lambda device: (dist_mod.DistInfo(), device),
    )

    with pytest.raises(RuntimeError, match="does not match resolved runtime"):
        dist_mod.init_resolved_runtime(resolved)


def test_collectives_are_noops_at_world_size_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_rank_env(monkeypatch)
    dist_mod.init_distributed("cpu")

    tensor = torch.tensor([1.0, 2.0])
    assert dist_mod.allreduce_mean(tensor) is tensor
    assert dist_mod.allreduce_sum(tensor) is tensor
    assert dist_mod.broadcast(tensor) is tensor
    assert torch.equal(tensor, torch.tensor([1.0, 2.0]))

    payload = {"rank": 0}
    assert dist_mod.broadcast_object(payload) is payload
    assert dist_mod.all_gather_object(payload) == [payload]
    dist_mod.barrier()


def test_shard_env_batch_size_single_process_returns_global() -> None:
    assert dist_mod.shard_env_batch_size(128) == 128


def test_shard_env_batch_size_distributed_returns_local_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dist_mod,
        "_DIST_INFO",
        dist_mod.DistInfo(
            rank=2,
            world_size=8,
            local_rank=2,
            is_distributed=True,
        ),
    )

    assert dist_mod.shard_env_batch_size(16_384) == 2_048


def test_shard_env_batch_size_distributed_requires_even_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dist_mod,
        "_DIST_INFO",
        dist_mod.DistInfo(world_size=3, is_distributed=True),
    )

    with pytest.raises(ValueError, match="divisible by WORLD_SIZE"):
        dist_mod.shard_env_batch_size(128)


def test_shard_env_batch_size_rejects_non_positive_batch() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        dist_mod.shard_env_batch_size(0)


def test_shard_seed_single_process_returns_base_seed() -> None:
    assert dist_mod.shard_seed(123) == 123


def test_shard_seed_offsets_by_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dist_mod,
        "_DIST_INFO",
        dist_mod.DistInfo(
            rank=3,
            world_size=8,
            local_rank=3,
            is_distributed=True,
        ),
    )

    assert dist_mod.shard_seed(123) == 123 + 3 * dist_mod.SEED_STRIDE


def test_distributed_cpu_device_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_rank_env(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")

    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        dist_mod.init_distributed("cpu")


def test_nccl_env_snapshot_includes_common_unset_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_rank_env(monkeypatch)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.setenv("NCCL_DEBUG", "INFO")
    monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    snapshot = dist_mod.nccl_env_snapshot()

    assert snapshot["MASTER_ADDR"] == "<unset>"
    assert snapshot["NCCL_SOCKET_IFNAME"] == "<unset>"
    assert snapshot["NCCL_DEBUG"] == "INFO"
    assert snapshot["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"


def test_format_env_snapshot_is_sorted() -> None:
    text = dist_mod.format_env_snapshot({"B": "2", "A": "1"})

    assert text.splitlines() == ["  A=1", "  B=2"]
