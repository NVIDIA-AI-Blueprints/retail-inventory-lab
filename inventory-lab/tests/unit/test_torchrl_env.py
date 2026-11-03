# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the TorchRL environment adapter."""

from __future__ import annotations

import pytest
import torch

from inventory_lab.config import ActionConfig, ObservationConstructionConfig, RuntimeConfig
from inventory_lab.envs import make_scenario_torchrl_env, make_scenario_vec_env

OBSERVATION = ObservationConstructionConfig(time_scale_steps=4)
ACTION = ActionConfig()


@pytest.mark.parametrize("scenario", ["constrained_economic_sku_classes"])
@pytest.mark.parametrize("include_kpis", [False, True])
def test_specs_and_rollout_across_episode_boundaries(scenario: str, include_kpis: bool) -> None:
    pytest.importorskip("torchrl")

    from torchrl.envs.utils import check_env_specs

    env = make_scenario_torchrl_env(
        scenario=scenario,
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=7,
        observation=OBSERVATION,
        action_decoder=ACTION,
        include_kpis=include_kpis,
        run_type_checks=True,
    )
    try:
        check_env_specs(env)
        reset = env.reset()
        assert env.observation_spec.is_in(reset)
        assert reset["raw_reward"].shape == (2, 1)
        assert reset["raw_reward"].dtype == torch.float32
        assert not reset["raw_reward"].any()
        kpi_keys = {key for key in reset.keys() if key.startswith("kpi_")}  # noqa: SIM118 - TensorDict iterates rows.
        assert bool(kpi_keys) == include_kpis
        for key in kpi_keys:
            assert not reset[key].any()

        rollout = env.rollout(8, break_when_any_done=False, return_contiguous=True)
        assert rollout.batch_size == torch.Size([2, 8])
        expected_done = torch.zeros(2, 8, 1, dtype=torch.bool)
        expected_done[:, 3::4] = True
        torch.testing.assert_close(rollout["next", "done"], expected_done)
        torch.testing.assert_close(rollout["next", "raw_reward"], rollout["next", "reward"])
        assert set(rollout["next"].keys()) == set(reset.keys()) | {"reward"}
        if include_kpis:
            torch.testing.assert_close(rollout["next", "kpi_done"], expected_done)
            assert rollout["next", "kpi_cost_by_component"].shape == (2, 8, 5)
            assert rollout["next", "kpi_fill_rate_by_node_sku"].shape == (
                2,
                8,
                int(env.graph.retailer_mask.sum()),
                env.graph.num_skus,
            )
            assert (rollout["next", "kpi_total_cost"][:, 3::4] > 0).all()

        reset = env.reset()
        for key in {"raw_reward"} | kpi_keys:
            assert not reset[key].any()
    finally:
        env.close()


def _make_env(
    seed: int,
    *,
    observation: ObservationConstructionConfig = OBSERVATION,
):
    return make_scenario_torchrl_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=seed,
        observation=observation,
        action_decoder=ACTION,
    )


def test_from_vec_env_wraps_existing_vector_env() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.envs.torchrl_env import InventoryTorchRLEnv

    vec_env = make_scenario_vec_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=7,
        observation=OBSERVATION,
        action_decoder=ACTION,
    )
    env = InventoryTorchRLEnv.from_vec_env(vec_env, seed=7)

    try:
        assert env.vec_env is vec_env
        assert env.num_envs == vec_env.num_envs
        assert env.observation_dim == vec_env.observation_dim
        assert env.num_actions == vec_env.num_actions

        tensordict = env.reset()
        assert tensordict["observation"].shape == (2, vec_env.observation_dim)

        tensordict["action"] = torch.zeros(2, vec_env.num_actions)
        step = env.step(tensordict)
        assert step["next", "observation"].shape == (2, vec_env.observation_dim)
        assert step["next", "reward"].shape == (2, 1)
        assert step["next", "raw_reward"].shape == (2, 1)
        torch.testing.assert_close(step["next", "raw_reward"], step["next", "reward"])
    finally:
        env.close()


def test_scenario_torchrl_env_wraps_factory_vector_env() -> None:
    pytest.importorskip("torchrl")

    env = _make_env(11)

    try:
        assert env.vec_env.num_envs == 2
        assert env.batch_size == torch.Size([2])

        tensordict = env.reset()
        tensordict["action"] = torch.zeros(2, env.num_actions)
        step = env.step(tensordict)
        assert step["next", "done"].shape == (2, 1)
    finally:
        env.close()


def test_training_env_observation_clip_is_checkpointed() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.config.training import PPOTrainingParams
    from inventory_lab.envs import transform_torchrl_training_env

    observation = ObservationConstructionConfig(
        time_scale_steps=4,
        normalize=True,
        clip=0.25,
    )
    base_env = _make_env(13, observation=observation)
    env = transform_torchrl_training_env(
        base_env,
        training=PPOTrainingParams(
            total_steps=4,
            rollout_length=2,
            minibatch_size=2,
            update_epochs=1,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.0,
            normalize_rewards=False,
        ),
    )

    try:
        state = env.state_dict()
        lows = [value for key, value in state.items() if key.endswith(".low")]
        highs = [value for key, value in state.items() if key.endswith(".high")]

        assert len(lows) == 1
        assert len(highs) == 1
        assert lows[0].item() == pytest.approx(-0.25)
        assert highs[0].item() == pytest.approx(0.25)
    finally:
        env.close()


def test_training_env_reward_clip_is_checkpointed() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.config.training import PPOTrainingParams
    from inventory_lab.envs import transform_torchrl_training_env

    base_env = _make_env(17)
    env = transform_torchrl_training_env(
        base_env,
        training=PPOTrainingParams(
            total_steps=4,
            rollout_length=2,
            minibatch_size=2,
            update_epochs=1,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.0,
            normalize_rewards=True,
            reward_clip=0.5,
        ),
    )

    try:
        state = env.state_dict()
        lows = [value for key, value in state.items() if key.endswith(".low")]
        highs = [value for key, value in state.items() if key.endswith(".high")]

        assert len(lows) == 1
        assert len(highs) == 1
        assert lows[0].item() == pytest.approx(-0.5)
        assert highs[0].item() == pytest.approx(0.5)
    finally:
        env.close()


def test_training_env_rejects_obsolete_loose_observation_transform_arguments() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.config.training import PPOTrainingParams
    from inventory_lab.envs import transform_torchrl_training_env

    base_env = _make_env(18)
    training = PPOTrainingParams(
        total_steps=4,
        rollout_length=2,
        minibatch_size=2,
        update_epochs=1,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.0,
        normalize_rewards=False,
    )
    try:
        with pytest.raises(TypeError, match="normalize_observations"):
            transform_torchrl_training_env(
                base_env,
                training=training,
                normalize_observations=True,  # type: ignore[call-arg]
            )
        with pytest.raises(TypeError, match="observation_clip"):
            transform_torchrl_training_env(
                base_env,
                training=training,
                observation_clip=0.25,  # type: ignore[call-arg]
            )
    finally:
        base_env.close()


def test_training_normalization_uses_cumulative_welford_stats() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.config.training import PPOTrainingParams
    from inventory_lab.envs import transform_torchrl_training_env
    from inventory_lab.training.normalization import (
        RUNNING_MEAN_STD_EPS,
        RunningMeanStdTransform,
    )

    observation = ObservationConstructionConfig(time_scale_steps=4, normalize=True)
    base_env = _make_env(19, observation=observation)
    env = transform_torchrl_training_env(
        base_env,
        training=PPOTrainingParams(
            total_steps=4,
            rollout_length=2,
            minibatch_size=2,
            update_epochs=1,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.0,
            normalize_rewards=True,
        ),
    )

    try:
        normalizers = [
            transform for transform in env.transform.transforms if isinstance(transform, RunningMeanStdTransform)
        ]

        assert len(normalizers) == 2
        assert normalizers[0].in_keys == ["observation"]
        assert normalizers[0].feature_ndim == 1
        assert normalizers[0].eps == pytest.approx(RUNNING_MEAN_STD_EPS)
        assert normalizers[1].in_keys == ["reward"]
        assert normalizers[1].feature_ndim == 0
        assert normalizers[1].eps == pytest.approx(RUNNING_MEAN_STD_EPS)
    finally:
        env.close()


def test_running_mean_std_matches_cumulative_welford_update() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.training.normalization import RunningMeanStd

    stats = RunningMeanStd(feature_ndim=1)
    first_batch = torch.tensor(
        [
            [1.0, 10.0],
            [3.0, 14.0],
            [5.0, 18.0],
        ]
    )
    second_batch = torch.tensor(
        [
            [7.0, 20.0],
            [9.0, 22.0],
        ]
    )

    stats.update(first_batch)
    stats.update(second_batch)

    expected = torch.cat([first_batch, second_batch], dim=0)
    torch.testing.assert_close(stats.mean, expected.mean(dim=0))
    torch.testing.assert_close(stats.var, expected.var(dim=0, unbiased=False))
    torch.testing.assert_close(stats.count, torch.tensor(5.0, dtype=torch.float64))


def test_running_mean_std_transform_matches_welford_update() -> None:
    pytest.importorskip("torchrl")
    tensordict = pytest.importorskip("tensordict")

    from inventory_lab.training.normalization import RunningMeanStdTransform

    transform = RunningMeanStdTransform(in_keys=["observation"], feature_ndim=1)
    observation = torch.tensor(
        [
            [1.0, 10.0],
            [3.0, 14.0],
            [5.0, 18.0],
        ]
    )
    batch = tensordict.TensorDict(
        {"observation": observation.clone()},
        batch_size=(3,),
    )

    transformed = transform(batch)

    expected_mean = torch.tensor([3.0, 14.0])
    expected_var = torch.tensor([8.0 / 3.0, 32.0 / 3.0])
    torch.testing.assert_close(transform.mean, expected_mean)
    torch.testing.assert_close(transform.var, expected_var)
    torch.testing.assert_close(transform.count, torch.tensor(3.0, dtype=torch.float64))
    torch.testing.assert_close(
        transformed["observation"],
        (observation - expected_mean) / (expected_var.sqrt() + transform.eps),
    )


@pytest.mark.parametrize("reseed", ["set_seed", "tensordict"])
def test_reset_rollout_preserves_stream_until_explicit_reseed(reseed: str) -> None:
    """This self-contained lifecycle test also runs against installed endpoints."""
    pytest.importorskip("torchrl")
    from tensordict import TensorDict

    env = make_scenario_torchrl_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=7,
        observation=OBSERVATION,
        action_decoder=ActionConfig(method="clamp", scale=1.0, round_to_int=False),
        include_kpis=True,
    )

    def zero_action(td):
        return td.set("action", torch.zeros(2, env.num_actions))

    def sequence():
        return env.rollout(12, policy=zero_action, break_when_any_done=False)["next"]

    try:
        initial = env.reset()["observation"].clone()
        first = sequence()
        demand = first["kpi_cumulative_demand_by_node_sku"][:, 3::4]
        assert (demand[:, 1:] != demand[:, :-1]).flatten(2).any(-1).all()
        continued = sequence()
        assert not torch.equal(
            first["kpi_cumulative_demand_by_node_sku"],
            continued["kpi_cumulative_demand_by_node_sku"],
        )
        if reseed == "set_seed":
            env.set_seed(7)
        else:
            env.reset(TensorDict({"seed": torch.full((2,), 7)}, batch_size=[2]))
        reset = env.reset()
        torch.testing.assert_close(reset["observation"], initial, rtol=0, atol=0)
        assert not reset["kpi_done"].any()
        replay = sequence()
        for key in first.keys():  # noqa: SIM118 - TensorDict iterates rows.
            torch.testing.assert_close(first[key], replay[key], rtol=0, atol=0)
    finally:
        env.close()


@pytest.mark.parametrize(
    "seed_source", ["constructor", "inherited", "inherited_consumed", "set_seed", "set_seed_none", "tensordict"]
)
def test_adapter_initial_seed_and_explicit_override(seed_source: str) -> None:
    pytest.importorskip("torchrl")
    from tensordict import TensorDict

    from inventory_lab.envs.torchrl_env import InventoryTorchRLEnv

    kwargs = dict(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        observation=OBSERVATION,
        action_decoder=ActionConfig(method="clamp", scale=1.0, round_to_int=False),
    )
    inherited = seed_source in {"inherited", "inherited_consumed", "set_seed_none"}
    vec = make_scenario_vec_env(base_seed=11 if inherited else 7, **kwargs)
    # An already-used vector also exercises overriding a noninitial stream.
    if seed_source != "inherited":
        vec.reset()
        for _ in range(4):
            vec.step(torch.zeros(2, vec.num_actions))
    env = InventoryTorchRLEnv.from_vec_env(
        vec,
        seed=(
            None if seed_source in {"inherited", "inherited_consumed"}
            else (11 if seed_source == "constructor" else 7)
        ),
        include_kpis=True,
    )
    reference = make_scenario_torchrl_env(base_seed=11, include_kpis=True, **kwargs)

    def zero_action(td):
        return td.set("action", torch.zeros(2, env.num_actions))

    try:
        # Override before the first reset: the constructor seed must not later
        # overwrite an explicit request. No seed must preserve the vector RNG.
        if seed_source in {"inherited_consumed", "set_seed_none"}:
            reference.rollout(4, policy=zero_action)
        if seed_source == "set_seed":
            env.set_seed(11)
        elif seed_source == "set_seed_none":
            env.set_seed(None)
        elif seed_source == "tensordict":
            env.reset(TensorDict({"seed": torch.full((2,), 11)}, batch_size=[2]))
        actual = env.rollout(12, policy=zero_action, break_when_any_done=False)
        expected = reference.rollout(12, policy=zero_action, break_when_any_done=False)
        torch.testing.assert_close(
            actual["next", "kpi_cumulative_demand_by_node_sku"],
            expected["next", "kpi_cumulative_demand_by_node_sku"],
            rtol=0,
            atol=0,
        )
    finally:
        env.close()
        reference.close()


# The installed endpoint check copies this module without conftest and uses a
# CPU-only PyTorch build. Source CUDA builds collect separately marked GPU cases.
_RESET_DEVICES = ["cpu"]
if torch.version.cuda is not None:
    _RESET_DEVICES.append(pytest.param("cuda:0", marks=pytest.mark.gpu))


def _reset_mask_env(device, include_kpis):
    return make_scenario_torchrl_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device=device, num_envs=2),
        horizon=3,
        base_seed=17,
        observation=OBSERVATION,
        action_decoder=ActionConfig(method="clamp", scale=1.0, round_to_int=False),
        include_kpis=include_kpis,
    )


def _reset_mask_step(env, td):
    td = td.clone()
    td["action"] = torch.ones(2, env.num_actions, device=env.device)
    return env.step(td)["next"]


def _reset_mask_snapshot(env):
    from dataclasses import fields

    return (
        {field.name: value.clone() for field in fields(env.vec_env.state)
         if isinstance(value := getattr(env.vec_env.state, field.name), torch.Tensor)},
        env.vec_env._generator.get_state().clone(),
        env.vec_env._steps_since_reset,
        env._pending_seed,
        env.vec_env.state.policy_inputs,
    )


def _assert_reset_mask_unchanged(env, before):
    tensors, rng, clock, pending, inputs = before
    for name, expected in tensors.items():
        torch.testing.assert_close(getattr(env.vec_env.state, name), expected, rtol=0, atol=0)
    torch.testing.assert_close(env.vec_env._generator.get_state(), rng, rtol=0, atol=0)
    assert env.vec_env._steps_since_reset == clock
    assert env._pending_seed == pending
    assert env.vec_env.state.policy_inputs is inputs


@pytest.mark.parametrize("device", _RESET_DEVICES)
@pytest.mark.parametrize("include_kpis", [False, True])
@pytest.mark.parametrize("mask_only", [False, True])
def test_reset_mask_noop_preserves_episode_and_diagnostics(device, include_kpis, mask_only, monkeypatch):
    from tensordict import TensorDict

    from inventory_lab.envs.observations import build_obs

    env = _reset_mask_env(device, include_kpis)
    reference = _reset_mask_env(device, include_kpis)
    try:
        current = env.reset()
        expected = reference.reset()
        assert (env.vec_env.state.inventory[:, env.graph.retailer_mask] > 0).all()
        for step in range(1, 7):
            current = _reset_mask_step(env, current)
            expected = _reset_mask_step(reference, expected)
            for key in expected.keys():  # noqa: SIM118 - TensorDict iterates rows.
                torch.testing.assert_close(current[key], expected[key], rtol=0, atol=0)
            assert bool(current["done"].all()) == (step % 3 == 0)
            request = TensorDict({}, batch_size=[2]) if mask_only else current.clone()
            request["_reset"] = torch.zeros(2, 1, dtype=torch.bool, device=device)
            request["seed"] = torch.full((2,), 999, device=device)
            original = request.clone()
            # A pending seed must not be consumed by a no-op, either.
            env._pending_seed = 91
            before = _reset_mask_snapshot(env)
            with monkeypatch.context() as patch:
                def forbidden_reset(*args, **kwargs):
                    raise AssertionError("A no-op must not reset or resolve policy inputs")
                patch.setattr(env.vec_env, "reset", forbidden_reset)
                patch.setattr("inventory_lab.envs.vec_env.resolve_policy_inputs", forbidden_reset)
                result = env.reset(request)
            _assert_reset_mask_unchanged(env, before)
            assert set(request.keys()) == set(original.keys())
            for key in original.keys():  # noqa: SIM118 - TensorDict iterates rows.
                torch.testing.assert_close(request[key], original[key], rtol=0, atol=0)
            for key in current.keys():  # noqa: SIM118 - TensorDict iterates rows.
                if key != "reward":
                    torch.testing.assert_close(result[key], current[key], rtol=0, atol=0)
            torch.testing.assert_close(
                result["observation"], build_obs(env.vec_env.state, env.graph, OBSERVATION),
                rtol=0, atol=0,
            )
            # Returned no-op data must not alias the input or retained diagnostics.
            result["observation"].zero_()
            result["raw_reward"].zero_()
            again = env.reset(original.clone())
            torch.testing.assert_close(again["observation"], current["observation"], rtol=0, atol=0)
            torch.testing.assert_close(again["raw_reward"], current["raw_reward"], rtol=0, atol=0)
    finally:
        env.close()
        reference.close()


@pytest.mark.parametrize("device", _RESET_DEVICES)
@pytest.mark.parametrize("mask_kind", ["mixed", "dtype", "shape", "device"])
def test_reset_mask_rejects_before_mutation(device, mask_kind):
    env = _reset_mask_env(device, True)
    reference = _reset_mask_env(device, True)
    try:
        current = _reset_mask_step(env, env.reset())
        expected = _reset_mask_step(reference, reference.reset())
        request = current.clone()
        mask = torch.tensor([[True], [False]], device=device)
        message = "synchronized"
        if mask_kind == "dtype":
            mask = mask.float()
            message = "Boolean"
        elif mask_kind == "shape":
            mask = mask.flatten()
            message = "shape"
        elif mask_kind == "device":
            mask = torch.zeros(2, 1, dtype=torch.bool, device="meta")
            message = "device"
        # No TensorDict device constraint, so the malformed device stays intact.
        request.clear_device_()
        request["_reset"] = mask
        request["seed"] = torch.full((2,), 999, device=device)
        before = _reset_mask_snapshot(env)
        with pytest.raises(ValueError, match=message):
            env.reset(request)
        _assert_reset_mask_unchanged(env, before)
        assert "_reset" in request
        for _ in range(3):
            current = _reset_mask_step(env, current)
            expected = _reset_mask_step(reference, expected)
            for key in expected.keys():  # noqa: SIM118 - TensorDict iterates rows.
                torch.testing.assert_close(current[key], expected[key], rtol=0, atol=0)
    finally:
        env.close()
        reference.close()


@pytest.mark.parametrize("device", _RESET_DEVICES)
def test_reset_mask_uninitialized_noop_preserves_pending_seed(device):
    from tensordict import TensorDict

    env = _reset_mask_env(device, False)
    try:
        rng = env.vec_env._generator.get_state().clone()
        request = TensorDict({"_reset": torch.zeros(2, 1, dtype=torch.bool, device=device),
                              "seed": torch.full((2,), 999, device=device)}, batch_size=[2])
        with pytest.raises(ValueError, match="initial"):
            env.reset(request)
        assert env.vec_env._state is None
        assert env._pending_seed == 17
        torch.testing.assert_close(env.vec_env._generator.get_state(), rng, rtol=0, atol=0)
        assert "_reset" in request
    finally:
        env.close()


@pytest.mark.parametrize("device", _RESET_DEVICES)
@pytest.mark.parametrize("all_true", [False, True])
@pytest.mark.parametrize("include_kpis", [False, True])
def test_reset_mask_full_reset_and_reseed(device, all_true, include_kpis):
    from tensordict import TensorDict

    env = _reset_mask_env(device, include_kpis)
    reference = _reset_mask_env(device, include_kpis)
    try:
        initial = env.reset()["observation"].clone()
        _reset_mask_step(env, env.reset())
        request = TensorDict({"seed": torch.full((2,), 17, device=device)}, batch_size=[2])
        if all_true:
            request["_reset"] = torch.ones(2, 1, dtype=torch.bool, device=device)
        original = request.clone()
        current = env.reset(request)
        expected = reference.reset()
        torch.testing.assert_close(current["observation"], initial, rtol=0, atol=0)
        assert env.vec_env._steps_since_reset == 0
        assert env._pending_seed is None
        assert set(request.keys()) == set(original.keys())
        for key in original.keys():  # noqa: SIM118 - TensorDict iterates rows.
            torch.testing.assert_close(request[key], original[key], rtol=0, atol=0)
        for key in current.keys():  # noqa: SIM118 - TensorDict iterates rows.
            if key.startswith("kpi_") or key == "raw_reward":
                assert not current[key].any()
        for _ in range(4):
            current = _reset_mask_step(env, current)
            expected = _reset_mask_step(reference, expected)
            for key in expected.keys():  # noqa: SIM118 - TensorDict iterates rows.
                torch.testing.assert_close(current[key], expected[key], rtol=0, atol=0)
    finally:
        env.close()
        reference.close()


@pytest.mark.parametrize("device", _RESET_DEVICES)
def test_reset_mask_after_close_rejects_noop(device):
    from tensordict import TensorDict

    env = _reset_mask_env(device, True)
    env.reset()
    env.close()
    assert env._last_output is None
    request = TensorDict(
        {"_reset": torch.zeros(2, 1, dtype=torch.bool, device=device)}, batch_size=[2]
    )
    with pytest.raises(ValueError, match="initialized"):
        env.reset(request)
