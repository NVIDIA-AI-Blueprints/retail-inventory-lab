"""Tests for distributed-training primitives."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch

import inventory_lab.distributed as dist_mod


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

    monkeypatch.setattr(
        dist_mod.dist, "init_process_group", fake_init_process_group
    )

    info = dist_mod.init_distributed("cpu")

    assert info.rank == 0
    assert info.world_size == 1
    assert info.local_rank == 0
    assert not info.is_distributed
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

    monkeypatch.setattr(
        dist_mod.dist, "init_process_group", fake_init_process_group
    )

    info = dist_mod.init_distributed("cuda:0")

    assert info == dist_mod.DistInfo()
    assert calls == []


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
