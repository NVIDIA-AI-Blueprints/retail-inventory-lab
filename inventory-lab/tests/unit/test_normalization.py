# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent population-moment oracles on CPU and explicitly marked CUDA."""

import copy

import pytest
import torch
from tensordict import TensorDict

from inventory_lab.training import normalization
from inventory_lab.training.normalization import (
    RunningMeanStd,
    RunningMeanStdTransform,
    normalize_and_clip_transform_from_state,
)


def _oracle(value: torch.Tensor, feature_ndim: int) -> tuple[torch.Tensor, torch.Tensor]:
    data = value.double()
    dims = tuple(range(data.ndim - feature_ndim)) if feature_ndim else tuple(range(data.ndim))
    mean = data.mean(dim=dims)
    return mean, ((data - mean) ** 2).mean(dim=dims)


@pytest.mark.parametrize("feature_ndim", [0, 1, 2])
def test_offset_population_moments(device: str, feature_ndim: int) -> None:
    value = torch.tensor([10000.0, 10001.0, 10002.0], device=device)
    if feature_ndim:
        value = value.reshape(3, *([1] * feature_ndim)).expand(3, *([2] * feature_ndim))
    stats = RunningMeanStd(feature_ndim=feature_ndim)
    stats.update(value)
    mean, var = _oracle(value, feature_ndim)
    torch.testing.assert_close(stats.mean, mean.float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stats.var, var.float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stats.var, torch.full_like(stats.var, 2 / 3), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stats.normalize(value), ((value.double() - mean) / (var.sqrt() + stats.eps)).float())
    assert stats.mean.dtype == stats.var.dtype == torch.float32
    assert stats.count.dtype == torch.float64
    assert stats.count.item() == 3
    assert stats.mean.device == stats.var.device == stats.count.device == value.device


@pytest.mark.parametrize("feature_ndim", [0, 1])
def test_unequal_updates_empty_and_constant(device: str, feature_ndim: int) -> None:
    value = torch.tensor(
        [[10000.0, -10000.0], [10002.0, -9998.0], [10004.0, -9996.0], [10006.0, -9994.0]], device=device
    )
    stats = RunningMeanStd(feature_ndim=feature_ndim)
    stats.update(value[:0])
    assert stats.count.item() == 0
    assert torch.equal(stats.mean, torch.zeros_like(stats.mean))
    assert torch.equal(stats.var, torch.ones_like(stats.var))
    stats.update(value[:1])
    stats.update(value[1:])
    mean, var = _oracle(value, feature_ndim)
    torch.testing.assert_close(stats.mean, mean.float())
    torch.testing.assert_close(stats.var, var.float())
    assert stats.count.item() == (value.numel() if feature_ndim == 0 else len(value))
    saved = copy.deepcopy(stats.state_dict())
    stats.update(value[:0])
    for key, tensor in saved.items():
        assert torch.equal(stats.state_dict()[key], tensor)
    constant = torch.full((3, 2), 10000.0, device=device)
    fresh = RunningMeanStd(feature_ndim=feature_ndim)
    fresh.update(constant)
    assert torch.equal(fresh.normalize(constant), torch.zeros_like(constant))


@pytest.mark.parametrize("feature_ndim", [0, 1])
@pytest.mark.parametrize("sizes", [(1, 3), (0, 4), (0, 0)])
def test_reduction_oracle_unequal_and_empty_ranks(
    device: str, feature_ndim: int, sizes: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mock only collectives; this establishes arithmetic, not NCCL qualification."""
    values = torch.tensor(
        [[10000.0, 20000.0], [10002.0, 20002.0], [10004.0, 20004.0], [10006.0, 20006.0]], device=device
    )
    shards = [values[: sizes[0]], values[sizes[0] : sum(sizes)]]
    combined = torch.cat(shards)
    if combined.numel():
        expected_mean, expected_var = _oracle(combined, feature_ndim)
    else:
        shape = (2,) if feature_ndim else ()
        expected_mean = torch.zeros(shape, dtype=torch.float64, device=device)
        expected_var = torch.zeros_like(expected_mean)
    # Derive each rank contribution independently in float64. The collective
    # double checks the real local operands before supplying the summed result.
    sums = [s.double().sum(dim=0) if feature_ndim else s.double().sum() for s in shards]
    counts = [
        torch.tensor(s.shape[0] if feature_ndim else s.numel(), dtype=torch.float64, device=device) for s in shards
    ]
    deviations = [(s.double() - expected_mean).square() for s in shards]
    m2s = [d.sum(dim=0) if feature_ndim else d.sum() for d in deviations]
    contributions = [sums, counts, m2s]
    for rank, shard in enumerate(shards):
        calls = 0

        def reduce_sum(local: torch.Tensor, rank: int = rank) -> torch.Tensor:
            nonlocal calls
            terms = contributions[calls]
            torch.testing.assert_close(local, terms[rank].to(local.dtype))
            assert local.device == values.device
            calls += 1
            return torch.stack(terms).sum(dim=0).to(local.dtype)

        monkeypatch.setattr(normalization, "allreduce_sum", reduce_sum)
        stats = RunningMeanStd(feature_ndim=feature_ndim)
        mean, var, count = stats.batch_stats(shard)
        assert calls == 3
        torch.testing.assert_close(mean, expected_mean.float())
        torch.testing.assert_close(var, expected_var.float())
        assert count.item() == sum(c.item() for c in counts)
        assert count.dtype == torch.float64


@pytest.mark.parametrize("feature_ndim", [0, 1])
def test_checkpoint_extra_state_and_frozen_restore(device: str, feature_ndim: int) -> None:
    key = "reward" if feature_ndim == 0 else "observation"
    value = torch.tensor([[10000.0, 20000.0], [10002.0, 20002.0]], device=device)
    transform = RunningMeanStdTransform(in_keys=[key], feature_ndim=feature_ndim)
    transform(TensorDict({key: value.clone()}, batch_size=[2]))
    transform.freeze()
    state = copy.deepcopy(transform.state_dict())
    assert set(state) == {"_extra_state", "stats.mean", "stats.var", "stats.count", "stats.initialized"}
    restored = RunningMeanStdTransform(in_keys=[key], feature_ndim=feature_ndim)
    restored.load_state_dict(state)
    extra_restored = RunningMeanStdTransform(in_keys=[key], feature_ndim=feature_ndim)
    extra_restored.set_extra_state(copy.deepcopy(transform.get_extra_state()))
    frozen = normalize_and_clip_transform_from_state(
        {"running_mean_std": copy.deepcopy(transform.get_extra_state())},
        in_key=key,
        feature_ndim=feature_ndim,
        device=torch.device(device),
    )
    assert isinstance(frozen, RunningMeanStdTransform)
    probe = value + 4
    mean, var = _oracle(value, feature_ndim)
    expected = ((probe.double() - mean) / (var.sqrt() + transform.eps)).float()
    for loaded in [restored, extra_restored, frozen]:
        assert loaded.frozen
        before = copy.deepcopy(loaded.stats.state_dict())
        torch.testing.assert_close(loaded(TensorDict({key: probe.clone()}, batch_size=[2]))[key], expected)
        for name, tensor in before.items():
            assert torch.equal(loaded.stats.state_dict()[name], tensor)
        loaded.unfreeze()
        result = loaded(TensorDict({key: probe.clone()}, batch_size=[2]))[key]
        updated_mean, updated_var = _oracle(torch.cat([value, probe]), feature_ndim)
        torch.testing.assert_close(loaded.mean, updated_mean.float())
        torch.testing.assert_close(loaded.var, updated_var.float())
        torch.testing.assert_close(
            result, ((probe.double() - updated_mean) / (updated_var.sqrt() + loaded.eps)).float()
        )
        assert loaded.count.item() == (8 if feature_ndim == 0 else 4)


@pytest.mark.parametrize("feature_ndim", [0, 1])
@pytest.mark.parametrize("assign", [False, True])
def test_direct_state_dict_load_rebuilds_readiness(device: str, feature_ndim: int, assign: bool) -> None:
    value = torch.tensor([[10000.0, 20000.0], [10002.0, 20002.0]], device=device)
    source = RunningMeanStd(feature_ndim=feature_ndim)
    source.update(value)
    saved = copy.deepcopy(source.state_dict())
    assert set(saved) == {"mean", "var", "count", "initialized"}
    loaded = RunningMeanStd(feature_ndim=feature_ndim).to(device)
    loaded.load_state_dict(saved, assign=assign)
    expected_mean, expected_var = _oracle(value, feature_ndim)
    torch.testing.assert_close(
        loaded.normalize(value), ((value.double() - expected_mean) / (expected_var.sqrt() + loaded.eps)).float()
    )
    for name, tensor in saved.items():
        assert torch.equal(loaded.state_dict()[name], tensor)
    loaded.update(value + 4)
    mean, var = _oracle(torch.cat([value, value + 4]), feature_ndim)
    torch.testing.assert_close(loaded.mean, mean.float())
    torch.testing.assert_close(loaded.var, var.float())

    # Loading an uninitialized checkpoint into a used object must clear readiness.
    fresh_state = RunningMeanStd(feature_ndim=feature_ndim).state_dict()
    loaded.load_state_dict(fresh_state, assign=assign)
    loaded.update(value)
    torch.testing.assert_close(loaded.mean, expected_mean.float())
    torch.testing.assert_close(loaded.var, expected_var.float())
    assert loaded.initialized.item()


def test_shape_change_and_uninitialized_extra_state(device: str) -> None:
    transform = RunningMeanStdTransform(in_keys=["observation"], feature_ndim=1).to(device)
    value = torch.tensor([[1.0, 3.0], [5.0, 7.0]], device=device)
    transform(TensorDict({"observation": value.clone()}, batch_size=[2]))
    transform.freeze()
    changed = torch.tensor([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]], device=device)
    result = transform(TensorDict({"observation": changed.clone()}, batch_size=[2]))
    torch.testing.assert_close(result["observation"], changed)
    assert transform.count.item() == 0
    assert transform.mean.shape == (3,)
    transform.unfreeze()
    transform(TensorDict({"observation": changed.clone()}, batch_size=[2]))
    mean, var = _oracle(changed, 1)
    torch.testing.assert_close(transform.mean, mean.float())
    torch.testing.assert_close(transform.var, var.float())
    transform.set_extra_state(copy.deepcopy(
        RunningMeanStdTransform(in_keys=["observation"], feature_ndim=1).get_extra_state()
    ))
    transform(TensorDict({"observation": value.clone()}, batch_size=[2]))
    mean, var = _oracle(value, 1)
    torch.testing.assert_close(transform.mean, mean.float())
    torch.testing.assert_close(transform.var, var.float())
    assert transform.count.item() == 2


@pytest.mark.gpu
@pytest.mark.parametrize("explicit_move", [False, True])
def test_device_moves_preserve_initialized_statistics(gpu_device, explicit_move: bool) -> None:
    transform = RunningMeanStdTransform(in_keys=["observation"], feature_ndim=1)
    value = torch.tensor([[10000.0, 20000.0], [10002.0, 20002.0]])
    transform(TensorDict({"observation": value.clone()}, batch_size=[2]))
    transform.freeze()
    saved = copy.deepcopy(transform.stats.state_dict())
    for target in [gpu_device, "cpu", gpu_device]:
        if explicit_move:
            transform.to(target)
        probe = (value + 4).to(target)
        output = transform(TensorDict({"observation": probe}, batch_size=[2]))["observation"]
        mean, var = _oracle(value, 1)
        expected = ((value.double() + 4 - mean) / (var.sqrt() + transform.eps)).float()
        torch.testing.assert_close(output.cpu(), expected)
        for name, tensor in saved.items():
            actual = transform.stats.state_dict()[name]
            assert actual.device == probe.device
            assert torch.equal(actual.cpu(), tensor)
    transform.unfreeze()
    transform(TensorDict({"observation": (value + 4).to(gpu_device)}, batch_size=[2]))
    mean, var = _oracle(torch.cat([value, value + 4]), 1)
    torch.testing.assert_close(transform.mean.cpu(), mean.float())
    torch.testing.assert_close(transform.var.cpu(), var.float())
    assert transform.count.item() == 4


@pytest.mark.parametrize("load_path", ["stats", "transform", "extra_state", "initialized_setter"])
def test_loaded_false_readiness_with_matching_shape_initializes(device: str, load_path: str) -> None:
    """A matching allocated shape cannot override the serialized false flag."""
    transform = RunningMeanStdTransform(in_keys=["observation"], feature_ndim=1)
    value = torch.tensor([[1.0, 3.0], [5.0, 7.0]], device=device)
    transform(TensorDict({"observation": value.clone()}, batch_size=[2]))
    transform.freeze()
    if load_path == "stats":
        state = copy.deepcopy(transform.stats.state_dict())
        state["initialized"].fill_(False)
        transform.stats.load_state_dict(state)
    elif load_path == "transform":
        state = copy.deepcopy(transform.state_dict())
        state["stats.initialized"].fill_(False)
        state["_extra_state"]["initialized"].fill_(False)
        transform.load_state_dict(state)
    elif load_path == "extra_state":
        state = copy.deepcopy(transform.get_extra_state())
        state["initialized"].fill_(False)
        transform.set_extra_state(state)
    else:
        transform.initialized = torch.zeros((), dtype=torch.bool, device=device)
    output = transform(TensorDict({"observation": value.clone()}, batch_size=[2]))["observation"]
    torch.testing.assert_close(output, value)
    assert transform.initialized.item()
    assert transform.count.item() == 0
    assert torch.equal(transform.mean, torch.zeros_like(transform.mean))
    assert torch.equal(transform.var, torch.ones_like(transform.var))
