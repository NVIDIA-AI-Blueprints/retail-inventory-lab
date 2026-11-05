# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check administrative bootstrap, GAE boundaries, joint loss, and native rewards."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from actor import GatedRoutes
from collection import NativeSimulator, SKUTrainingEnv, collect_rollout, make_collector
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components
from objective import PPOObjective, generalised_advantage, pooled_advantage_rms
from torchrl.envs.utils import check_env_specs

from common.evaluation import write_json
from common.policy_bundle import (
    load_policy_bundle,
    validate_policy_bundle_for_scenario,
)


def check_objective(model, features: torch.Tensor, route_sample: torch.Tensor) -> None:
    """Compare the library loss and gradients with the original recipe.

    Deliberately move joint SKU ratios above/below both clipping thresholds,
    with both advantage signs. Also verify the fixed decoder Jacobian cancels
    between latent and bounded-action likelihood ratios.
    """
    logits, locations, values = model(features)
    distribution = GatedRoutes(logits, locations, model=model)
    log_prob = distribution.log_prob(route_sample)
    gates, latents = route_sample.unbind(-2)
    physical_log_prob, entropy = model.distribution_from_outputs(
        logits, locations, gates, latents
    )
    shifted = GatedRoutes(logits + 0.1, locations + 0.01, model=model)
    shifted_physical, _ = model.distribution_from_outputs(
        logits + 0.1, locations + 0.01, gates, latents
    )
    torch.testing.assert_close(
        shifted.log_prob(route_sample) - log_prob,
        shifted_physical - physical_log_prob,
        rtol=2e-4,
        atol=2e-4,
    )
    ratios = log_prob.new_tensor([0.5, 0.95, 1.0, 1.05, 1.5])
    ratios = ratios[torch.arange(log_prob.numel(), device=log_prob.device) % 5]
    old_log_prob = log_prob.detach() - ratios.reshape_as(log_prob).log()
    advantage = torch.ones_like(log_prob)
    advantage[:, ::2] = -1
    target = values.detach() + 0.5
    objective = PPOObjective(
        model, clip_ratio=0.1, value_coef=0.5, gate_entropy_coef=0.001
    )
    actual, statistics = objective(
        logits, locations, route_sample, old_log_prob, advantage, values, target
    )
    ratio = (log_prob - old_log_prob).exp()
    expected_actor = -torch.minimum(
        ratio * advantage, ratio.clamp(0.9, 1.1) * advantage
    ).mean()
    expected = (
        expected_actor
        + 0.5 * (values - target).square().mean()
        - 0.001 * entropy.mean()
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(statistics["actor_loss"], expected_actor)
    torch.testing.assert_close(
        statistics["clip_fraction"], ((ratio - 1).abs() > 0.1).float().mean()
    )
    parameters = tuple(model.parameters())
    actual_grad = torch.autograd.grad(actual, parameters, retain_graph=True)
    expected_grad = torch.autograd.grad(expected, parameters)
    for actual_tensor, expected_tensor in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=1e-4, atol=1e-6)


def check_live_collector(model, components) -> None:
    """Updates must reach a persistent collector without resetting its episode."""
    simulator = NativeSimulator(components, 2, 3, [5300000, 5300001])
    check_env_specs(
        SKUTrainingEnv(
            NativeSimulator(components, 2, 3, [5400000, 5400001]),
            model,
            100.0,
            seed_start=5400000,
            rank=0,
            global_num_envs=2,
        )
    )
    collector = make_collector(
        model, simulator, 2, 100.0, seed_start=5300000, rank=0, global_num_envs=2
    )
    parameter = next(model.critic_parameters())
    original = parameter.detach().clone()
    try:
        first, cycle = collect_rollout(model, collector)
        first_snapshot = first["features"].clone()
        assert cycle == 1 and simulator.period == 2
        boundary_features = model.features_from_state(simulator.state).clone()
        with torch.no_grad():
            previous_value = model(boundary_features)[2]
            parameter.add_(0.1)
            expected_value = model(boundary_features)[2]
        assert not torch.equal(previous_value, expected_value)
        second, cycle = collect_rollout(model, collector)
        assert cycle == 2 and simulator.period == 1
        assert second["resets"][0].all() and not second["resets"][1].any()
        torch.testing.assert_close(second["features"][0], boundary_features)
        torch.testing.assert_close(second["values"][0], expected_value)
        # Advancing the collector must not overwrite a previously returned batch.
        torch.testing.assert_close(first["features"], first_snapshot, rtol=0, atol=0)
    finally:
        with torch.no_grad():
            parameter.copy_(original)
        collector.shutdown()


def check_reset_and_value(model, components) -> None:
    """Check synchronized resets and critic-only inference for either policy family."""
    env = SKUTrainingEnv(
        NativeSimulator(components, 2, 3, [71, 72]),
        model,
        100.0,
        seed_start=71,
        rank=0,
        global_num_envs=2,
    )
    data = env.reset()
    features = data["features"]
    with torch.no_grad():
        expected = model(features)[2]
        with patch.object(
            model.actor, "forward", side_effect=AssertionError("Actor ran")
        ):
            torch.testing.assert_close(model.value(features), expected, rtol=0, atol=0)
    data["action"] = env.action_spec.zero()
    data = env.step(data)["next"]
    before = model.features_from_state(env.simulator.state).clone()
    cycle = env.next_cycle
    data["_reset"] = torch.zeros(2, 1, dtype=torch.bool, device=env.device)
    env.reset(data)
    assert env.simulator.period == 1 and env.next_cycle == cycle
    torch.testing.assert_close(model.features_from_state(env.simulator.state), before)
    data["_reset"] = torch.tensor([[True], [False]], device=env.device)
    try:
        env.reset(data)
    except ValueError as error:
        assert "full-batch" in str(error)
    else:
        raise AssertionError(
            "Partial reset must be rejected before native state changes"
        )
    assert env.simulator.period == 1 and env.next_cycle == cycle
    snapshots = []
    for _ in range(2):
        env.set_seed(91)
        data = env.reset()
        data["action"] = env.action_spec.zero()
        snapshots.append(env.step(data)["next", "features"].clone())
    torch.testing.assert_close(*snapshots, rtol=0, atol=0)
    env.close()


def main() -> None:
    """Check PPO boundaries with a bundle for the explicitly selected scenario."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    reward = torch.tensor([1.0, 2.0, 3.0]).reshape(3, 1, 1)
    value = torch.tensor([1.0, 2.0, 3.0]).reshape(3, 1, 1)
    next_value = torch.tensor([2.0, 99.0, 4.0]).reshape(3, 1, 1)
    reset = torch.tensor([[False], [True], [False]])
    advantage, returns = generalised_advantage(
        reward, value, next_value, reset, 0.9, 0.8
    )
    expected = torch.tensor([1.8 + 0.72 * 89.1, 89.1, 3.6]).reshape(3, 1, 1)
    torch.testing.assert_close(advantage, expected)
    torch.testing.assert_close(returns, expected + value)
    assert float(pooled_advantage_rms(torch.tensor([3.0, 3.0]))) == 3.0
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device=args.device
    )
    validate_policy_bundle_for_scenario(args.checkpoint, scenario_components=components)
    model, _ = load_policy_bundle(args.checkpoint, device=args.device)
    simulator = NativeSimulator(components, 2, 3, [5200000, 5200001])
    final_values = []
    native_reset = simulator.reset

    def capture_reset(labels: list[int]) -> None:
        """Capture the final value before the simulator resets its state."""
        final_values.append(
            model(model.features_from_state(simulator.state))[2].detach().clone()
        )
        native_reset(labels)

    simulator.reset = capture_reset
    collector = make_collector(
        model,
        simulator,
        5,
        100.0,
        seed_start=5200000,
        rank=0,
        global_num_envs=2,
    )
    try:
        rollout, cycles = collect_rollout(model, collector)
    finally:
        collector.shutdown()
    assert cycles == 2 and rollout["resets"][2].all() and not rollout["resets"][3].any()
    torch.testing.assert_close(
        rollout["next_values"][2], final_values[0], rtol=0, atol=0
    )
    torch.testing.assert_close(
        rollout["next_values"][-1],
        model(model.features_from_state(simulator.state))[2],
        rtol=0,
        atol=0,
    )
    # Summing 2,000 FP32 SKU costs and summing native cost components use
    # different reduction orders; compare relative to the actual cost scale.
    assert float(rollout["reward_reconciliation_max_rel"]) < 1e-6
    check_objective(model, rollout["features"][0], rollout["route_sample"][0])
    logits, locations, values = model(rollout["features"][0])
    objective = PPOObjective(
        model, clip_ratio=0.1, value_coef=0.5, gate_entropy_coef=0.001
    )
    loss, _ = objective(
        logits,
        locations,
        rollout["route_sample"][0],
        rollout["log_prob"][0],
        torch.ones_like(values),
        values,
        torch.ones_like(values),
        actor_enabled=False,
    )
    loss.backward()
    assert all(p.grad is None or (p.grad == 0).all() for p in model.actor_parameters())
    assert any(
        p.grad is not None and (p.grad != 0).any() for p in model.critic_parameters()
    )
    check_live_collector(model, components)
    check_reset_and_value(model, components)
    write_json(
        args.output / "checks.json",
        {
            "pre_reset_bootstrap": True,
            "gae_stops_across_reset": True,
            "ordinary_boundary_bootstrap": True,
            "advantage_rms_not_centered": True,
            "critic_only_warmup_actor_gradient_zero": True,
            "torchrl_clipping_loss_and_gradient_parity": True,
            "decoder_jacobian_cancels_in_joint_sku_ratio": True,
            "collector_episode_continuity_and_live_weights": True,
            "full_batch_reset_contract_and_reseeding": True,
            "bootstrap_does_not_run_actor": True,
            "native_reward_reconciliation_max_abs": float(
                rollout["reward_reconciliation_max_abs"]
            ),
            "native_reward_reconciliation_max_rel": float(
                rollout["reward_reconciliation_max_rel"]
            ),
        },
    )


if __name__ == "__main__":
    main()
