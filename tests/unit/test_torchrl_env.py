"""Tests for the TorchRL environment adapter."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

EXPERIMENT_FIXTURE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "experiment_trainable_tiny.yaml"
)


def test_from_vec_env_wraps_existing_vector_env() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.envs import make_vec_env
    from inventory_lab.envs.torchrl_env import InventoryTorchRLEnv

    vec_env = make_vec_env(
        experiment=EXPERIMENT_FIXTURE,
        num_envs=2,
        device="cpu",
        seed=7,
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
    finally:
        env.close()


def test_make_torchrl_env_wraps_factory_vector_env() -> None:
    pytest.importorskip("torchrl")

    from inventory_lab.envs import make_torchrl_env

    env = make_torchrl_env(
        experiment=EXPERIMENT_FIXTURE,
        num_envs=2,
        device="cpu",
        seed=11,
    )

    try:
        assert env.vec_env.num_envs == 2
        assert env.batch_size == torch.Size([2])

        tensordict = env.reset()
        tensordict["action"] = torch.zeros(2, env.num_actions)
        step = env.step(tensordict)
        assert step["next", "done"].shape == (2, 1)
    finally:
        env.close()
