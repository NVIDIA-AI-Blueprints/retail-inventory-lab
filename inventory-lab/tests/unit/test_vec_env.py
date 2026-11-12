# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the vectorized environment wrapper.

Covers:
- Space shapes and dtypes
- reset() returns GPU tensors with correct shapes
- step() returns GPU tensors with correct shapes
- Reward matches simulator cost semantics (reward = -total_cost)
- Info dict contains cost_components, terminal-step fixed-shape KPIs, and done_mask
- Masked auto-reset: done envs are reset, non-done envs are untouched
- final_obs is provided for auto-reset envs
- No wrapper-introduced transition logic (wrapper is thin)
- Basic API coverage on both CPU and CUDA
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import pytest
import torch
import yaml

import inventory_lab.envs.vec_env as vec_env_module
from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
from inventory_lab.envs.vec_env import InventoryVecEnv, obs_dim
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.costs import CostModule, CostParameters
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import PolicyInputs

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dev(graph) -> torch.device:
    return graph.node_types.device


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def graph(device):
    return compile_graph(BASELINE_CSV_DIR, device=device)


@pytest.fixture
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ObjectiveConfig.model_validate(raw)
    return CostModule(config, graph, device=str(_dev(graph)))


B = 8
T = 10
OBSERVATION_CONFIG = ObservationConstructionConfig(time_scale_steps=T)
ACTION_CONFIG = ActionConfig()


@pytest.fixture
def env(graph, cost_module, demand_sampler, lead_time_module):
    return InventoryVecEnv(
        num_envs=B,
        episode_length=T,
        graph=graph,
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        observation_config=OBSERVATION_CONFIG,
        action_config=ACTION_CONFIG,
        device=str(_dev(graph)),
        seed=42,
    )


@pytest.fixture
def one_step_env(graph, cost_module, demand_sampler, lead_time_module):
    return InventoryVecEnv(
        num_envs=B,
        episode_length=1,
        graph=graph,
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        observation_config=OBSERVATION_CONFIG,
        action_config=ACTION_CONFIG,
        device=str(_dev(graph)),
        seed=42,
    )


class RecordingPolicyInputProvider:
    def __init__(
        self,
        graph,
        demand_sampler: DemandSampler,
        lead_time_module: LeadTimeModule,
        cost_module: CostModule,
    ) -> None:
        self.graph = graph
        self.demand_sampler = demand_sampler
        self.lead_time_module = lead_time_module
        self.cost_module = cost_module
        self.calls: list[int] = []
        self.snapshots: list[PolicyInputs] = []

    def resolve(self, state) -> PolicyInputs:
        self.calls.append(int(state.time_step[0].item()))
        offset = float(len(self.calls))
        batch_size = state.inventory.shape[0]
        demand_shape = (batch_size, *self.demand_sampler.mu.shape)
        lead_shape = (batch_size, self.graph.num_edges)
        defaults = self.cost_module.default_parameters
        snapshot = PolicyInputs(
            demand_forecast=ForecastMoments(
                mu=self.demand_sampler.mu.unsqueeze(0).expand(demand_shape) + offset,
                sigma=self.demand_sampler.sigma.unsqueeze(0).expand(demand_shape),
            ),
            lead_time_forecast=ForecastMoments(
                mu=self.lead_time_module.mu_e.unsqueeze(0).expand(lead_shape) + offset,
                sigma=self.lead_time_module.sigma_e.unsqueeze(0).expand(lead_shape),
            ),
            costs=CostParameters(
                holding=defaults.holding + offset,
                lost_sales_penalty=defaults.lost_sales_penalty + offset,
                fixed_order=defaults.fixed_order + offset,
                variable_order=defaults.variable_order + offset,
                shipping=defaults.shipping + offset,
            ),
        )
        self.snapshots.append(snapshot)
        return snapshot


def _policy_input_suffix_start(graph) -> int:
    return 2 * graph.num_nodes * graph.num_skus + int(graph.retailer_mask.sum().item()) * graph.num_skus + 1


# ---------------------------------------------------------------------------
# Tests: spaces
# ---------------------------------------------------------------------------


class TestSpaces:
    """Observation and action spaces have correct shapes and dtypes."""

    @pytest.mark.parametrize("name", ["observation", "action"])
    def test_space_contract(self, env, graph, name):
        import numpy as np

        space = getattr(env, name + "_space")
        width = obs_dim(graph, OBSERVATION_CONFIG) if name == "observation" else graph.num_actions
        assert space.shape == (B, width)
        assert space.dtype == np.float32
        if name == "action":
            assert space.low.min() == 0.0

    def test_declares_same_step_autoreset_mode(self, env):
        assert env.metadata["autoreset_mode"] == gym.vector.AutoresetMode.SAME_STEP


# ---------------------------------------------------------------------------
# Tests: reset
# ---------------------------------------------------------------------------


class TestReset:
    """reset() returns GPU tensors with correct shapes."""

    def test_reset_contract(self, env, graph):
        obs, info = env.reset()
        assert obs.shape == (B, obs_dim(graph, OBSERVATION_CONFIG))
        assert obs.dtype == torch.float32
        assert obs.device == _dev(graph)
        assert info["cost_components"].shape == (B, 5)
        assert (obs[:, : _policy_input_suffix_start(graph)] == 0.0).all()

    def test_reset_with_seed(self, env):
        obs1, _ = env.reset(seed=123)
        obs2, _ = env.reset(seed=123)
        assert torch.equal(obs1, obs2)


# ---------------------------------------------------------------------------
# Tests: step
# ---------------------------------------------------------------------------


class TestStep:
    """step() returns GPU tensors with correct shapes and types."""

    def test_step_output_contract(self, env, graph):
        env.reset(seed=42)
        result = env.step(torch.zeros(B, graph.num_actions, device=_dev(graph)))
        assert len(result) == 5
        obs, reward, terminated, truncated, info = result
        for name, tensor, shape, dtype in (
            ("observation", obs, (B, obs_dim(graph, OBSERVATION_CONFIG)), torch.float32),
            ("reward", reward, (B,), torch.float32),
            ("terminated", terminated, (B,), torch.bool),
            ("truncated", truncated, (B,), torch.bool),
        ):
            assert tensor.shape == shape, name
            assert tensor.dtype == dtype, name
            assert tensor.device == _dev(graph), name
        assert not truncated.any()
        assert info["cost_components"].shape == (B, 5)

    def test_step_rejects_wrong_action_batch_size(self, env, graph):
        env.reset(seed=42)
        action = torch.zeros(1, graph.num_actions, device=_dev(graph))
        with pytest.raises(ValueError, match="Expected action shape"):
            env.step(action)




    def test_reward_is_negative_cost(self, env, graph):
        """Reward should equal -sum(cost_components) from the sim."""
        env.reset(seed=42)
        action = torch.zeros(B, graph.num_actions, device=_dev(graph))
        _, reward, _, _, info = env.step(action)
        total_cost = info["cost_components"].sum(dim=-1)
        torch.testing.assert_close(reward, -total_cost)


# ---------------------------------------------------------------------------
# Tests: episode lifecycle and auto-reset
# ---------------------------------------------------------------------------


class TestEpisodeLifecycle:
    """Masked auto-reset and episode termination."""

    def test_terminated_after_T_steps(self, env, graph):
        """All envs terminate after exactly T steps."""
        env.reset(seed=42)
        dev = _dev(graph)
        F = graph.num_actions

        for t in range(T):
            action = torch.zeros(B, F, device=dev)
            _obs, _reward, terminated, _truncated, _info = env.step(action)

            if t < T - 1:
                assert not terminated.any(), f"Premature termination at step {t}"
            else:
                assert terminated.all(), f"Not all terminated at step {T - 1}"

    def test_auto_reset_produces_zero_obs(self, env, graph):
        """After auto-reset, done envs have a fresh physical-state prefix."""
        env.reset(seed=42)
        dev = _dev(graph)
        F = graph.num_actions

        for _ in range(T):
            action = torch.zeros(B, F, device=dev)
            obs, _reward, _terminated, _truncated, _info = env.step(action)

        physical_dim = 2 * graph.num_nodes * graph.num_skus + int(graph.retailer_mask.sum().item()) * graph.num_skus + 1
        assert (obs[:, :physical_dim] == 0.0).all()

    def test_final_obs_in_info(self, env, graph):
        """Info contains fixed-shape final_obs rows keyed by done_mask."""
        env.reset(seed=42)
        dev = _dev(graph)
        F = graph.num_actions

        for _ in range(T):
            action = torch.zeros(B, F, device=dev)
            _obs, _, _terminated, _, info = env.step(action)

        assert "final_obs" in info
        assert "done_mask" in info
        od = obs_dim(graph, OBSERVATION_CONFIG)
        assert info["final_obs"].shape == (B, od)
        assert info["final_obs"].device == dev
        assert torch.equal(info["done_mask"], _terminated)

    def test_final_obs_has_standard_presence_mask(self, one_step_env, graph):
        one_step_env.reset(seed=42)
        action = torch.zeros(B, graph.num_actions, device=_dev(graph))

        _obs, _, terminated, _, info = one_step_env.step(action)

        assert terminated.all()
        assert torch.equal(info["_final_obs"], terminated)

    def test_gym_vector_wrapper_can_transform_same_step_final_obs(self, one_step_env, graph):
        class AddOneObservation(gym.vector.VectorWrapper):
            def reset(
                self,
                *,
                seed: int | list[int] | None = None,
                options: dict[str, Any] | None = None,
            ):
                obs, info = self.env.reset(seed=seed, options=options)
                return obs + 1.0, info

            def step(self, actions):
                obs, reward, terminated, truncated, info = self.env.step(actions)
                obs = obs + 1.0
                final_obs = info["final_obs"]
                final_mask = info["_final_obs"]
                info["final_obs"] = torch.where(final_mask.unsqueeze(1), final_obs + 1.0, final_obs)
                return obs, reward, terminated, truncated, info

        wrapped = AddOneObservation(one_step_env)
        wrapped.reset(seed=42)
        action = torch.zeros(B, graph.num_actions, device=_dev(graph))

        obs, _, terminated, _, info = wrapped.step(action)

        assert terminated.all()
        physical_dim = 2 * graph.num_nodes * graph.num_skus + int(graph.retailer_mask.sum().item()) * graph.num_skus + 1
        assert (obs[:, :physical_dim] == 1.0).all()
        assert torch.equal(info["_final_obs"], terminated)
        assert (info["final_obs"] >= 1.0).all()

    def test_kpis_use_fixed_shape_done_mask(self, env, graph):
        """Terminal-step info contains full-batch KPI tensors and a done mask."""
        env.reset(seed=42)
        dev = _dev(graph)
        F = graph.num_actions

        action = torch.zeros(B, F, device=dev)
        _obs, _, terminated, _, info = env.step(action)
        assert "done_mask" not in info
        assert "kpis" not in info
        assert not terminated.any()
        assert info["final_obs"].shape == (B, obs_dim(graph, OBSERVATION_CONFIG))

        for _ in range(T - 1):
            action = torch.zeros(B, F, device=dev)
            _obs, _, terminated, _, info = env.step(action)

        assert "kpis" in info
        kpis = info["kpis"]
        assert torch.equal(info["done_mask"], terminated)
        assert "total_cost" in kpis
        assert "fill_rate" in kpis
        assert kpis["total_cost"].shape == (B,)
        assert kpis["fill_rate"].shape == (B,)

    def test_kpis_are_computed_once_per_episode(self, env, graph, monkeypatch):
        """Avoid recomputing expensive episode KPIs on nonterminal steps."""
        calls = 0
        original_compute = vec_env_module.compute_episode_kpis

        def counted_compute(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_compute(*args, **kwargs)

        monkeypatch.setattr(vec_env_module, "compute_episode_kpis", counted_compute)
        env.reset(seed=42)
        dev = _dev(graph)
        F = graph.num_actions

        for step_idx in range(T):
            action = torch.zeros(B, F, device=dev)
            _obs, _reward, _terminated, _truncated, info = env.step(action)
            if step_idx < T - 1:
                assert "kpis" not in info
            else:
                assert "kpis" in info

        assert calls == 1

        action = torch.zeros(B, F, device=dev)
        _obs, _reward, _terminated, _truncated, info = env.step(action)
        assert "kpis" not in info
        assert calls == 1

    def test_step_avoids_single_arg_torch_where(self, env, graph, monkeypatch):
        """Regression guard for data-dependent ``torch.where(mask)[0]`` in step()."""
        original_where = torch.where

        def guarded_where(*args, **kwargs):
            if len(args) == 1 and not kwargs:
                raise AssertionError("single-argument torch.where is not allowed in step()")
            return original_where(*args, **kwargs)

        monkeypatch.setattr(torch, "where", guarded_where)
        env.reset(seed=42)
        dev = _dev(graph)
        F = graph.num_actions

        for _ in range(T):
            action = torch.zeros(B, F, device=dev)
            env.step(action)

    def test_continuous_stepping_across_resets(self, env, graph):
        """Can step continuously across multiple episodes without error."""
        env.reset(seed=42)
        dev = _dev(graph)
        F = graph.num_actions

        # Run 2.5 episodes worth of steps
        for _ in range(int(T * 2.5)):
            action = torch.zeros(B, F, device=dev)
            obs, _reward, _terminated, _truncated, _info = env.step(action)
            assert obs.shape == (B, obs_dim(graph, OBSERVATION_CONFIG))
            assert not obs.isnan().any()

    def test_provider_timing_and_cost_identity(
        self,
        graph,
        cost_module,
        demand_sampler,
        lead_time_module,
    ):
        provider = RecordingPolicyInputProvider(
            graph,
            demand_sampler,
            lead_time_module,
            cost_module,
        )
        env = InventoryVecEnv(
            num_envs=B,
            episode_length=2,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            policy_input_provider=provider,
            observation_config=ObservationConstructionConfig(time_scale_steps=90),
            action_config=ActionConfig(method="clamp", scale=1.0, round_to_int=False),
            device=str(_dev(graph)),
            seed=42,
        )
        try:
            obs, _ = env.reset()
            charged_inputs = provider.snapshots[0]
            suffix_start = _policy_input_suffix_start(graph)
            demand_width = charged_inputs.demand_forecast.mu[0].numel()
            torch.testing.assert_close(
                obs[:, suffix_start : suffix_start + demand_width],
                charged_inputs.demand_forecast.mu.reshape(B, -1),
            )

            action = BaselineSSPolicy(graph)(env.state)
            assert (action > 0).any()
            next_obs, _reward, terminated, _truncated, info = env.step(action)

            assert not terminated.any()
            assert provider.calls == [0, 1]
            expected_costs = CostModule.compute(
                env.state.inventory,
                env.state.lost_sales,
                env.state.realized_shipments,
                cost_module.default_parameters,
            )
            torch.testing.assert_close(info["cost_components"], expected_costs)
            torch.testing.assert_close(
                next_obs[:, suffix_start : suffix_start + demand_width],
                provider.snapshots[1].demand_forecast.mu.reshape(B, -1),
            )
        finally:
            env.close()

    def test_terminal_final_obs_keeps_charged_snapshot_and_reset_resolves_step_zero(
        self,
        graph,
        cost_module,
        demand_sampler,
        lead_time_module,
    ):
        provider = RecordingPolicyInputProvider(
            graph,
            demand_sampler,
            lead_time_module,
            cost_module,
        )
        env = InventoryVecEnv(
            num_envs=B,
            episode_length=1,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            policy_input_provider=provider,
            observation_config=OBSERVATION_CONFIG,
            action_config=ACTION_CONFIG,
            device=str(_dev(graph)),
            seed=42,
        )
        try:
            env.reset()
            obs, _reward, terminated, _truncated, info = env.step(torch.zeros(B, graph.num_actions, device=_dev(graph)))

            assert terminated.all()
            assert provider.calls == [0, 0]
            suffix_start = _policy_input_suffix_start(graph)
            demand_width = provider.snapshots[0].demand_forecast.mu[0].numel()
            torch.testing.assert_close(
                info["final_obs"][:, suffix_start : suffix_start + demand_width],
                provider.snapshots[0].demand_forecast.mu.reshape(B, -1),
            )
            torch.testing.assert_close(
                obs[:, suffix_start : suffix_start + demand_width],
                provider.snapshots[1].demand_forecast.mu.reshape(B, -1),
            )
        finally:
            env.close()


# ---------------------------------------------------------------------------
# Tests: wrapper thinness
# ---------------------------------------------------------------------------


class TestWrapperThinness:
    """Wrapper does not introduce transition or reward logic."""

    def test_no_wrapper_state_modification(self, env, graph):
        """After reset, internal state matches SimState.zeros()."""
        env.reset(seed=42)
        state = env.state
        assert (state.inventory == 0.0).all()
        assert (state.pipeline == 0.0).all()
        assert (state.time_step == 0).all()
        assert not state.done.any()

    def test_num_envs_property(self, env):
        assert env.num_envs == B

    def test_close_uses_vector_env_lifecycle_and_is_idempotent(self, env, monkeypatch):
        env.reset(seed=42)
        cleanup_calls = 0
        original_close_extras = env.close_extras

        def counted_close_extras(**kwargs):
            nonlocal cleanup_calls
            cleanup_calls += 1
            original_close_extras(**kwargs)

        monkeypatch.setattr(env, "close_extras", counted_close_extras)

        env.close()
        env.close()

        assert env.closed is True
        assert cleanup_calls == 1
        assert env._state is None
        assert env._buffers is None
        assert env._pipe_buffer is None
        assert env._truncated is None


# ---------------------------------------------------------------------------
# GPU-specific coverage
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.smoke
class TestGPUSmoke:
    """GPU-only vector environment coverage."""

    def test_full_episode_on_gpu(self, gpu_device):
        """Complete a full episode on GPU without error."""
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        dev = gpu_device

        lt_path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
        with open(lt_path) as f:
            lt_config = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_mod = LeadTimeModule(lt_config, graph, device=dev)

        dm_path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
        with open(dm_path) as f:
            dm_config = ActualDemandConfig.model_validate(yaml.safe_load(f))
        dm_sampler = DemandSampler(dm_config, graph, device=dev)

        cost_path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
        with open(cost_path) as f:
            cost_config = ObjectiveConfig.model_validate(yaml.safe_load(f))
        cost_mod = CostModule(cost_config, graph, device=dev)

        env = InventoryVecEnv(
            num_envs=64,
            episode_length=30,
            graph=graph,
            cost_module=cost_mod,
            demand_sampler=dm_sampler,
            lead_time_module=lt_mod,
            observation_config=ObservationConstructionConfig(time_scale_steps=30),
            action_config=ACTION_CONFIG,
            device=dev,
            seed=42,
        )

        obs, _info = env.reset()
        assert obs.device.type == "cuda"

        for _ in range(30):
            action = torch.zeros(64, graph.num_actions, device=dev)
            obs, reward, terminated, _truncated, _info = env.step(action)
            assert obs.device.type == "cuda"
            assert reward.device.type == "cuda"

        assert terminated.all()


@pytest.mark.parametrize("method", ["clamp", "relu", "softplus"])
@pytest.mark.parametrize("round_to_int", [False, True])
def test_public_cpu_decoded_overflow_preserves_state(method, round_to_int):
    from dataclasses import fields

    from inventory_lab.config import RuntimeConfig
    from inventory_lab.envs import make_scenario_vec_env

    env = make_scenario_vec_env(
        scenario="constrained_economic_sku_classes", runtime=RuntimeConfig(device="cpu", num_envs=1),
        horizon=3, base_seed=7, observation=ObservationConstructionConfig(time_scale_steps=3),
        action_decoder=ActionConfig.model_validate({"method": method, "scale": 2.0, "round_to_int": round_to_int}),
    )
    try:
        env.reset()
        env.step(torch.ones(1, env.num_actions))
        # Snapshot every physical, clock, diagnostic and KPI tensor after a real
        # transition, so rejection cannot accidentally reset accumulated values.
        before = {
            field.name: value.clone() for field in fields(env.state)
            if isinstance(value := getattr(env.state, field.name), torch.Tensor)
        }
        clock = env._steps_since_reset
        rng = env._generator.get_state().clone()
        policy_inputs = env.state.policy_inputs
        with pytest.raises(RuntimeError, match="decoded actions must contain only finite values"):
            env.step(torch.full((1, env.num_actions), torch.finfo(torch.float32).max))
        for name, value in before.items():
            torch.testing.assert_close(getattr(env.state, name), value, rtol=0, atol=0)
        assert env._steps_since_reset == clock
        assert env.state.policy_inputs is policy_inputs
        torch.testing.assert_close(env._generator.get_state(), rng, rtol=0, atol=0)
        _, reward, _, _, _ = env.step(torch.ones(1, env.num_actions))
        assert torch.isfinite(reward).all()
    finally:
        env.close()
