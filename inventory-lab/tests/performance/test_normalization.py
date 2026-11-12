# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warmed CUDA normalization residency, including the real training wrapper."""

import copy

import pytest
import torch
from tensordict import TensorDict

from inventory_lab.config import ActionConfig, ObservationConstructionConfig, RuntimeConfig
from inventory_lab.config.training import PPOTrainingParams
from inventory_lab.envs import make_scenario_torchrl_env, transform_torchrl_training_env
from inventory_lab.training.normalization import (
    RunningMeanStdTransform,
    normalize_and_clip_transform_from_state,
)
from tests.profiler_helpers import assert_profile_range_has_no_sync_or_d2h

pytestmark = [pytest.mark.gpu, pytest.mark.performance]


def _assert_resident(profiler, name):
    events = list(profiler.events())
    assert_profile_range_has_no_sync_or_d2h(events, name, require_cuda_activity=True)
    scalar_events = []
    for event in events:
        current = event
        while current is not None:
            if current.name == name:
                if event.name in {"aten::item", "aten::_local_scalar_dense", "aten::is_nonzero"}:
                    scalar_events.append(event.name)
                break
            current = current.cpu_parent
    assert not scalar_events, f"{name} contains host scalar extractions: {scalar_events}"


@pytest.mark.parametrize("mode", ["observation", "reward", "restored_frozen"])
def test_warmed_normalization_has_no_host_reads(gpu_device, mode):
    key = "reward" if mode == "reward" else "observation"
    ndim = 0 if mode == "reward" else 1
    value = torch.arange(64, device=gpu_device, dtype=torch.float32).reshape(32, 2) + 10000
    transform = RunningMeanStdTransform(in_keys=[key], feature_ndim=ndim)
    transform(TensorDict({key: value.clone()}, batch_size=[32]))
    if mode == "restored_frozen":
        # The exact restoration factory called by simulator policy adapters.
        transform = normalize_and_clip_transform_from_state(
            {"running_mean_std": copy.deepcopy(transform.get_extra_state())},
            in_key=key, feature_ndim=ndim, device=torch.device(gpu_device),
        )
    batches = [TensorDict({key: value.clone()}, batch_size=[32]) for _ in range(4)]
    for batch in batches[:3]:
        transform(batch)
    before = transform.count.clone()
    torch.cuda.synchronize()
    name = f"normalization.{mode}"
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as profiler, torch.profiler.record_function(name):
        output = transform(batches[3])
    _assert_resident(profiler, name)
    assert torch.isfinite(output[key]).all()
    expected_count = before if mode == "restored_frozen" else before + (64 if ndim == 0 else 32)
    torch.testing.assert_close(transform.count, expected_count)


def test_warmed_normalized_environment_step_has_no_host_reads(gpu_device, monkeypatch):
    # Attribute all actual product normalization work inside env.step. ATen's
    # index_put_ in simulator rationing/transition reads two CPU scalar constants;
    # those are outside normalization and perform no device transfer or sync.
    original = RunningMeanStdTransform._normalize_tensordict

    def profile_normalization(self, td):
        with torch.profiler.record_function(f"normalization.environment.{self.in_keys[0]}"):
            return original(self, td)

    monkeypatch.setattr(RunningMeanStdTransform, "_normalize_tensordict", profile_normalization)

    base = make_scenario_torchrl_env(
        scenario="constrained_economic_sku_classes", runtime=RuntimeConfig(device=str(gpu_device), num_envs=2),
        horizon=16, base_seed=7,
        observation=ObservationConstructionConfig(time_scale_steps=16, normalize=True),
        action_decoder=ActionConfig(method="clamp", scale=1.0, round_to_int=False),
    )
    env = transform_torchrl_training_env(base, training=PPOTrainingParams(
        total_steps=16, rollout_length=4, minibatch_size=4, update_epochs=1,
        gamma=0.99, gae_lambda=0.95, clip_ratio=0.2, value_loss_coef=0.5,
        entropy_coef=0.0, normalize_rewards=True,
    ))
    try:
        td = env.reset()
        action = torch.zeros(2, base.num_actions, device=gpu_device)
        for _ in range(3):
            td.set("action", action)
            td = env.step(td)["next"]
        td.set("action", action)
        normalizers = [t for t in env.transform.transforms if isinstance(t, RunningMeanStdTransform)]
        assert [t.in_keys for t in normalizers] == [["observation"], ["reward"]]
        counts = [t.count.clone() for t in normalizers]
        torch.cuda.synchronize()
        name = "normalization.environment_step"
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
        ]) as profiler, torch.profiler.record_function(name):
            result = env.step(td)["next"]
        assert_profile_range_has_no_sync_or_d2h(profiler.events(), name, require_cuda_activity=True)
        for key in ("observation", "reward"):
            _assert_resident(profiler, f"normalization.environment.{key}")
        for transform, count in zip(normalizers, counts, strict=True):
            torch.testing.assert_close(transform.count, count + 2)
        assert torch.isfinite(result["observation"]).all()
        assert torch.isfinite(result["reward"]).all()
        assert not torch.equal(result["reward"], result["raw_reward"])
    finally:
        env.close()
