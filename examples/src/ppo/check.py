# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check administrative bootstrap, GAE boundaries, joint loss, and native rewards."""

import argparse
from pathlib import Path

import torch
from collection import NativeSimulator
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components
from objective import generalised_advantage, pooled_advantage_rms, ppo_objective
from train import collect_rollout

from common.evaluation import write_json
from common.policy_bundle import (
    load_policy_bundle,
    validate_policy_bundle_for_scenario,
)


def main() -> None:
    """Check PPO boundaries with a bundle for the explicitly selected scenario."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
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
    components = load_scenario_components(args.scenario, catalog_root=args.catalog)
    validate_policy_bundle_for_scenario(args.checkpoint, scenario_components=components)
    model, _ = load_policy_bundle(args.checkpoint)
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
    rollout, cycles = collect_rollout(
        model,
        simulator,
        5,
        100.0,
        next_cycle=1,
        seed_start=5200000,
        rank=0,
        global_num_envs=2,
    )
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
    assert float(rollout["reward_reconciliation_max_abs"]) < 0.01
    logits, locations, values = model(rollout["features"][0])
    log_prob, entropy = model.distribution_from_outputs(
        logits, locations, rollout["gates"][0], rollout["latents"][0]
    )
    loss, _ = ppo_objective(
        log_prob,
        log_prob.detach(),
        torch.ones_like(log_prob),
        values,
        torch.ones_like(values),
        entropy,
        clip_ratio=0.1,
        value_coef=0.5,
        gate_entropy_coef=0.001,
        actor_enabled=False,
    )
    loss.backward()
    assert all(p.grad is None or (p.grad == 0).all() for p in model.actor_parameters())
    assert any(
        p.grad is not None and (p.grad != 0).any() for p in model.critic_parameters()
    )
    write_json(
        args.output / "checks.json",
        {
            "pre_reset_bootstrap": True,
            "gae_stops_across_reset": True,
            "ordinary_boundary_bootstrap": True,
            "advantage_rms_not_centered": True,
            "critic_only_warmup_actor_gradient_zero": True,
            "native_reward_reconciliation_max_abs": float(
                rollout["reward_reconciliation_max_abs"]
            ),
        },
    )


if __name__ == "__main__":
    main()
