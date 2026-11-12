# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario-native environment factory tests."""

from __future__ import annotations

import pytest
import torch

from inventory_lab.config import (
    ActionConfig,
    ObservationConstructionConfig,
    RuntimeConfig,
    load_scenario_components,
)
from inventory_lab.envs import build_obs, make_scenario_torchrl_env, make_scenario_vec_env

OBSERVATION = ObservationConstructionConfig(time_scale_steps=90)
ACTION = ActionConfig()


def test_scenario_vector_factory_needs_only_scenario_and_caller_inputs() -> None:
    env = make_scenario_vec_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=17,
        observation=OBSERVATION,
        action_decoder=ACTION,
    )
    try:
        observation, _ = env.reset()
        assert observation.shape[0] == 2
        assert env.episode_length == 4
    finally:
        env.close()


def test_scenario_torchrl_factory_forwards_policy_input_provider() -> None:
    pytest.importorskip("torchrl")

    class Provider:
        def resolve(self, state):
            raise AssertionError("provider should not resolve before reset")

    provider = Provider()
    env = make_scenario_torchrl_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=17,
        observation=OBSERVATION,
        action_decoder=ACTION,
        policy_input_provider=provider,
    )
    try:
        assert env.policy_input_provider is provider
        assert env.vec_env.policy_input_provider is provider
    finally:
        env.close()


def test_scenario_vector_factory_uses_template_for_initial_and_reset_inventory() -> None:
    components = load_scenario_components("constrained_economic_sku_classes", device="cpu")
    env = make_scenario_vec_env(
        scenario=components,
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=17,
        observation=OBSERVATION,
        action_decoder=ACTION,
    )
    try:
        env.reset()
        expected = components.initial_inventory_template.unsqueeze(0).expand(2, -1, -1)
        assert torch.equal(env.state.inventory, expected)

        env.state.inventory.add_(1.0)
        env.reset()
        assert torch.equal(env.state.inventory, expected)
    finally:
        env.close()


def test_observation_time_scale_is_independent_of_runtime_horizon() -> None:
    env = make_scenario_vec_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=365,
        base_seed=17,
        observation=OBSERVATION,
        action_decoder=ACTION,
    )
    try:
        env.reset()
        env.state.time_step.fill_(45)
        observation = build_obs(env.state, env.graph, env.observation_config)
        time_index = (
            2 * env.graph.num_nodes * env.graph.num_skus
            + int(env.graph.retailer_mask.sum().item()) * env.graph.num_skus
        )
        torch.testing.assert_close(observation[:, time_index], torch.full((2,), 0.5))
        assert env.episode_length == 365
    finally:
        env.close()
