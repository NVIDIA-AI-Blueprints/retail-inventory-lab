"""Tests for the TorchRL environment adapter."""

from __future__ import annotations

import pytest
import torch

from inventory_lab.config import ActionConfig, ObservationConstructionConfig, RuntimeConfig
from inventory_lab.envs import make_scenario_torchrl_env, make_scenario_vec_env

OBSERVATION = ObservationConstructionConfig(time_scale_steps=4)
ACTION = ActionConfig()


def _make_env(
    seed: int,
    *,
    observation: ObservationConstructionConfig = OBSERVATION,
):
    return make_scenario_torchrl_env(
        scenario="baseline",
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
        scenario="baseline",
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
