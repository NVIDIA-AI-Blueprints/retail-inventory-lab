"""Scenario-native environment factory tests."""

from __future__ import annotations

from inventory_lab.config import RuntimeConfig
from inventory_lab.envs import make_scenario_torchrl_env, make_scenario_vec_env


def test_scenario_vector_factory_needs_only_scenario_and_caller_inputs() -> None:
    env = make_scenario_vec_env(
        scenario="baseline",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=17,
    )
    try:
        observation, _ = env.reset()
        assert observation.shape[0] == 2
        assert env.episode_length == 4
    finally:
        env.close()


def test_scenario_torchrl_factory_forwards_policy_input_provider() -> None:
    class Provider:
        def resolve(self, state):
            raise AssertionError("provider should not resolve before reset")

    provider = Provider()
    env = make_scenario_torchrl_env(
        scenario="baseline",
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        horizon=4,
        base_seed=17,
        policy_input_provider=provider,
    )
    try:
        assert env.policy_input_provider is provider
        assert env.vec_env.policy_input_provider is provider
    finally:
        env.close()
