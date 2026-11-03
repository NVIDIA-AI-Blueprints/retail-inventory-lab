# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution device aliases preserve physical placement and seeded behavior."""

import pytest
import torch

from inventory_lab.config import ActionConfig, ObservationConstructionConfig, RuntimeConfig
from inventory_lab.envs import make_scenario_vec_env
from tests.scenario_fixtures import load_test_scenario_components


@pytest.mark.gpu
def test_original_unqualified_cuda_factory_reset():
    env = make_scenario_vec_env(
        scenario="constrained_economic_sku_classes", runtime=RuntimeConfig(device="cuda", num_envs=1),
        horizon=2, base_seed=7, action_decoder=ActionConfig(),
        observation=ObservationConstructionConfig(time_scale_steps=2),
    )
    try:
        env.reset()
        _, reward, _, _, _ = env.step(torch.zeros(1, env.graph.num_actions, device="cuda:0"))
        assert torch.isfinite(reward).all()
    finally:
        env.close()


def test_setup_resolution_preserves_ordinals_and_launcher_purity(monkeypatch):
    from inventory_lab._device import resolve_execution_device
    from inventory_lab.config.runtime import resolve_launcher_runtime

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert resolve_execution_device("cuda") == torch.device("cuda:1")
    assert resolve_execution_device("cuda:0") == torch.device("cuda:0")

    def forbidden():
        raise AssertionError("unexpected CUDA discovery")

    monkeypatch.setattr(torch.cuda, "current_device", forbidden)
    assert resolve_execution_device("cpu") == torch.device("cpu")
    assert resolve_execution_device("cuda:7") == torch.device("cuda:7")
    runtime = RuntimeConfig(device="cuda", num_envs=1)
    assert resolve_launcher_runtime(runtime, launcher_environment={}).device == "cuda"
    env = make_scenario_vec_env(
        scenario="constrained_economic_sku_classes", runtime=RuntimeConfig(device="cpu", num_envs=1),
        horizon=2, base_seed=7, action_decoder=ActionConfig(),
        observation=ObservationConstructionConfig(time_scale_steps=2),
    )
    try:
        env.reset()
        env.step(torch.zeros(1, env.graph.num_actions))
    finally:
        env.close()


def _rollout(components, device, policy, mask):
    from inventory_lab.sim.rollout import run_rollout

    return run_rollout(
        num_envs=1, episode_horizon=2, device=device, graph=components.graph,
        policy=policy, cost_module=components.cost_module,
        demand_sampler=components.demand_sampler, lead_time_module=components.lead_time_module,
        num_episodes=1, seeds=[7], store_trajectories=True,
        initial_inventory_template=components.initial_inventory_template,
        action_metric_mask=mask,
    )


@pytest.mark.parametrize("policy_kind", ["baseline_ss", "local"])
def test_device_aliases_preserve_execution(device, policy_kind, tmp_path):
    from inventory_lab.config import (
        BaselineSSPolicyConfig,
        EvaluationProtocol,
        LocalPythonPolicyConfig,
        scenario_components_digest,
    )
    from inventory_lab.evaluation import run_scenario_evaluation
    from inventory_lab.policies import build_evaluation_policy

    spellings = ("cuda", "cuda:0") if device.startswith("cuda") else ("cpu", "cpu")
    (tmp_path / "policy.py").write_text(
        'import torch\ndef build_policy(context, parameters, assets):\n'
        '    return lambda state: torch.ones(state.inventory.shape[0], '
        'context.graph.num_actions, device=context.device)\n'
    )
    config = (BaselineSSPolicyConfig(kind="baseline_ss_policy") if policy_kind == "baseline_ss" else
              LocalPythonPolicyConfig(source_path="policy.py"))
    results = []
    evaluations = []
    observations = []
    digests = []
    for index, spelling in enumerate(spellings):
        components = load_test_scenario_components("constrained_economic_sku_classes", device=spelling)
        assert components.device == device
        assert components.graph.device == torch.device(device)
        digests.append(scenario_components_digest(components))
        # Cross-spelling preloaded components must be compatible.
        runtime = RuntimeConfig(device=spellings[1 - index], num_envs=1)
        env = make_scenario_vec_env(
            scenario=components, runtime=runtime, horizon=2, base_seed=7,
            observation=ObservationConstructionConfig(time_scale_steps=2), action_decoder=ActionConfig(),
        )
        try:
            first, _ = env.reset()
            after, reward, _, _, _ = env.step(torch.zeros(1, env.graph.num_actions, device=device))
            observations.append((first.clone(), after.clone(), reward.clone()))
        finally:
            env.close()
        policy = build_evaluation_policy(config, components.graph, scenario_digest=components.scenario.digest,
                                         device=spelling, policy_root=tmp_path)
        mask = torch.arange(components.graph.num_actions, device=device) % 2 == 0
        results.append(_rollout(components, spelling, policy, mask))
        evaluations.append(run_scenario_evaluation(
            scenario_components=components, policy=policy, runtime=runtime,
            evaluation_protocol=EvaluationProtocol(num_episodes=1, episode_seeds=[7], metrics=["total_cost"]),
            horizon=2, action_metric_mask=mask, include_node_sku_records=False,
        ))
        assert runtime.device == spellings[1 - index]
    assert digests[0] == digests[1]
    for first, second in zip(observations[0], observations[1], strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    for name in results[0].trajectories:
        torch.testing.assert_close(results[0].trajectories[name], results[1].trajectories[name], rtol=0, atol=0)
    assert evaluations[0].episode_records == evaluations[1].episode_records
    assert evaluations[0].metadata["execution_identity"] == evaluations[1].metadata["execution_identity"]


@pytest.mark.gpu
@pytest.mark.multi_gpu
def test_constructed_devices_remain_bound_and_other_gpu_is_rejected():

    from inventory_lab.policies import BaselineSSPolicy, PolicyBuildContext, ValidatedPolicy
    from inventory_lab.sim import SimState

    original = torch.cuda.current_device()
    try:
        torch.cuda.set_device(1)
        components = load_test_scenario_components("constrained_economic_sku_classes", device="cuda")
        graph = components.graph
        context = PolicyBuildContext(graph, components.scenario.digest, torch.device("cuda"))
        policy = ValidatedPolicy(lambda state: torch.ones(1, graph.num_actions, device=context.device),
                                 graph.num_actions, torch.device("cuda"))
        env = make_scenario_vec_env(
            scenario=components, runtime=RuntimeConfig(device="cuda", num_envs=1),
            horizon=2, base_seed=7, action_decoder=ActionConfig(),
            observation=ObservationConstructionConfig(time_scale_steps=2),
        )
        torch.cuda.set_device(0)
        try:
            env.reset()
            assert env.device == context.device == policy.device == graph.device == torch.device("cuda:1")
            assert policy(env.state).device == torch.device("cuda:1")
            env.step(torch.zeros(1, graph.num_actions, device="cuda:1"))
            env.reset()
            assert env.state.inventory.device == torch.device("cuda:1")
            with pytest.raises(ValueError, match="initial_inventory_template must be on"):
                SimState.zeros(1, graph, components.lead_time_module.L_max, "cuda:1",
                               initial_inventory_template=components.initial_inventory_template.to("cuda:0"))
            with pytest.raises(ValueError, match="action_metric_mask must be on"):
                _rollout(components, "cuda:1", policy, torch.ones(graph.num_actions, dtype=torch.bool, device="cuda:0"))
            wrong_state = SimState.zeros(1, graph, components.lead_time_module.L_max, "cuda:0")
            with pytest.raises(ValueError, match="local policy state must be on"):
                policy(wrong_state)
            with pytest.raises(ValueError, match="must be on"):
                BaselineSSPolicy(graph)(wrong_state)
            with pytest.raises(ValueError, match="policy graph must be on"):
                PolicyBuildContext(graph, components.scenario.digest, torch.device("cuda"))
            with pytest.raises(ValueError, match="preloaded scenario components device"):
                make_scenario_vec_env(
                    scenario=components, runtime=RuntimeConfig(device="cuda:0", num_envs=1),
                    horizon=2, base_seed=7, action_decoder=ActionConfig(),
                    observation=ObservationConstructionConfig(time_scale_steps=2),
                )
        finally:
            env.close()
    finally:
        torch.cuda.set_device(original)


@pytest.mark.gpu
def test_cuda_alias_torchrl_factory_and_wrong_cpu_tensors():
    from inventory_lab.config import EvaluationProtocol
    from inventory_lab.envs import make_scenario_torchrl_env
    from inventory_lab.evaluation import run_scenario_evaluation
    from inventory_lab.policies import PolicyBuildContext, ValidatedPolicy
    from inventory_lab.sim import SimState

    components = load_test_scenario_components("constrained_economic_sku_classes", device="cuda:0")
    env = make_scenario_torchrl_env(
        scenario=components, runtime=RuntimeConfig(device="cuda", num_envs=1),
        horizon=2, base_seed=7, action_decoder=ActionConfig(),
        observation=ObservationConstructionConfig(time_scale_steps=2),
    )
    try:
        td = env.reset()
        td["action"] = torch.zeros(1, components.graph.num_actions, device="cuda:0")
        assert torch.isfinite(env.step(td)["next", "reward"]).all()
    finally:
        env.close()
    graph = components.graph
    with pytest.raises(ValueError, match="initial_inventory_template must be on"):
        SimState.zeros(1, graph, components.lead_time_module.L_max, "cuda",
                       initial_inventory_template=components.initial_inventory_template.cpu())
    policy = ValidatedPolicy(lambda state: torch.zeros(1, graph.num_actions, device=state.inventory.device),
                             graph.num_actions, torch.device("cuda"))
    wrong_mask = torch.ones(graph.num_actions, dtype=torch.bool)
    with pytest.raises(ValueError, match="action_metric_mask must be on"):
        _rollout(components, "cuda", policy, wrong_mask)
    with pytest.raises(ValueError, match="action_metric_mask must be on"):
        run_scenario_evaluation(
            scenario_components=components, policy=policy,
            runtime=RuntimeConfig(device="cuda", num_envs=1),
            evaluation_protocol=EvaluationProtocol(num_episodes=1, episode_seeds=[7], metrics=["total_cost"]),
            horizon=2, action_metric_mask=wrong_mask,
        )
    with pytest.raises(ValueError, match="policy graph must be on"):
        PolicyBuildContext(graph, components.scenario.digest, torch.device("cpu"))
    with pytest.raises(ValueError, match="local policy state must be on"):
        policy(SimState.zeros(1, graph, components.lead_time_module.L_max, "cpu"))
