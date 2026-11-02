# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check frozen PPO decoding, paired action RNGs, and an eight-day CPU replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from deployment import DEPLOYMENT_MODES, DeploymentPolicy
from inventory_lab.config import load_scenario_components

from common.evaluation import sha256, write_json
from common.policy_bundle import GatedPolicy, validate_policy_bundle_for_scenario
from ppo.collection import NativeSimulator


def main() -> None:
    """Verify action rules without training or changing the loaded policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario", default="retail_10n_2000sku_v1")
    parser.add_argument("--catalog", type=Path, default=Path("configs/scenarios"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device="cpu"
    )
    validate_policy_bundle_for_scenario(args.checkpoint, scenario_components=components)
    original = GatedPolicy.from_checkpoint(args.checkpoint)
    model = original.model
    labels = [40001, 40002]
    action_seed = 93217
    simulator = NativeSimulator(components, 2, 8, labels)
    global_rng_before = torch.get_rng_state().clone()
    deterministic = DeploymentPolicy(model, "deterministic", action_seed)
    default_threshold = DeploymentPolicy(model, "upstream_threshold", action_seed)
    torch.testing.assert_close(
        deterministic(simulator.state), original(simulator.state), rtol=0, atol=0
    )
    torch.testing.assert_close(
        default_threshold(simulator.state), original(simulator.state), rtol=0, atol=0
    )
    try:
        DeploymentPolicy(model, "gates", action_seed)(simulator.state)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Uninitialized action streams were not rejected")
    deterministic.reset_group([40001])
    try:
        deterministic(simulator.state)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched episode group was not rejected")
    deterministic.reset_group(labels)
    default_threshold.reset_group(labels)
    for _ in range(8):
        expected = original(simulator.state)
        actual = deterministic(simulator.state)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            default_threshold(simulator.state), expected, rtol=0, atol=0
        )
        simulator.step(actual)

    simulator.reset(labels)
    for mode in DEPLOYMENT_MODES:
        policy = DeploymentPolicy(model, mode, action_seed)
        policy.reset_group(labels)
        first = [policy(simulator.state) for _ in range(3)]
        policy.reset_group(labels)
        second = [policy(simulator.state) for _ in range(3)]
        for left, right in zip(first, second, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            if not torch.isfinite(left).all() or (left < 0).any():
                raise AssertionError("Action rule returned invalid requests")

    gates = DeploymentPolicy(model, "gates", action_seed)
    full = DeploymentPolicy(model, "full", action_seed)
    upstream = DeploymentPolicy(model, "upstream_gates", action_seed)
    for policy in (gates, full, upstream):
        policy.reset_group(labels)
    gate_actions = gates(simulator.state)
    full_actions = full(simulator.state)
    upstream_actions = upstream(simulator.state)
    torch.testing.assert_close(gate_actions > 0, full_actions > 0, rtol=0, atol=0)
    if torch.equal(gate_actions, full_actions):
        raise AssertionError("Full sampling did not change any open-gate quantities")
    graph = components.graph
    upstream_actions_mask = (
        graph.supplier_mask[graph.edge_src[graph.action_edge]]
        & model.supported_mask[graph.action_sku, graph.action_edge]
    )
    deterministic_actions = original(simulator.state)
    torch.testing.assert_close(
        upstream_actions[:, ~upstream_actions_mask],
        deterministic_actions[:, ~upstream_actions_mask],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        upstream_actions[:, upstream_actions_mask],
        gate_actions[:, upstream_actions_mask],
        rtol=0,
        atol=0,
    )
    lower_threshold = DeploymentPolicy(
        model, "upstream_threshold", action_seed, upstream_threshold=0.1
    )
    lower_threshold.reset_group(labels)
    threshold_actions = lower_threshold(simulator.state)
    changed = threshold_actions != deterministic_actions
    if not changed.any():
        raise AssertionError("Check state does not exercise lower-threshold decisions")
    if (changed & ~upstream_actions_mask).any():
        raise AssertionError("Upstream threshold changed another route's action")
    if not (deterministic_actions[changed] == 0).all():
        raise AssertionError("Lower threshold modified an already-open order")
    if not (threshold_actions[changed] > 0).all():
        raise AssertionError("Newly opened orders must request positive quantities")
    with torch.no_grad():
        _, quantity_loc, _ = model(model.features_from_state(simulator.state))
        conditional_quantity = model.decode(torch.ones_like(quantity_loc), quantity_loc)
    torch.testing.assert_close(
        threshold_actions[changed], conditional_quantity[changed], rtol=0, atol=0
    )
    torch.testing.assert_close(
        lower_threshold(simulator.state), threshold_actions, rtol=0, atol=0
    )
    another_seed = DeploymentPolicy(
        model, "upstream_threshold", action_seed + 1, upstream_threshold=0.1
    )
    another_seed.reset_group(labels)
    torch.testing.assert_close(
        another_seed(simulator.state), threshold_actions, rtol=0, atol=0
    )
    for invalid in (-0.1, 0.0, 1.0, 1.1, float("nan"), float("inf"), -float("inf")):
        try:
            DeploymentPolicy(
                model, "upstream_threshold", action_seed, upstream_threshold=invalid
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid upstream threshold was accepted: {invalid}")
    gates.reset_group(list(reversed(labels)))
    if torch.equal(gates(simulator.state), gate_actions):
        raise AssertionError("Changing ordered group labels did not change actions")
    torch.testing.assert_close(torch.get_rng_state(), global_rng_before, rtol=0, atol=0)
    write_json(
        args.output / "checks.json",
        {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256(args.checkpoint),
            "scenario": args.scenario,
            "device": "cpu",
            "num_envs": 2,
            "episode_labels": labels,
            "action_seed": action_seed,
            "simulated_days": 8,
            "deterministic_exact_callback_parity": True,
            "same_seed_and_group_repeat": True,
            "global_rng_unchanged": True,
            "gates_and_full_share_first_call_gates": True,
            "full_quantities_differ": True,
            "upstream_sampling_preserves_other_routes": True,
            "upstream_threshold_half_exact_callback_parity": True,
            "upstream_threshold_tenth_only_opens_supported_supplier_orders": True,
            "upstream_threshold_tenth_changed_action_lines": int(changed.sum()),
            "upstream_threshold_preserves_conditional_quantities": True,
            "upstream_threshold_repeated_call_and_seed_independence": True,
            "invalid_upstream_thresholds_rejected": True,
            "group_order_changes_action_stream": True,
            "missing_stochastic_reset_rejected": True,
            "deterministic_modes_work_without_group_reset": True,
            "mismatched_group_rejected": True,
            "limitation": "Focused CPU checks; no policy-quality or GPU claim.",
        },
    )


if __name__ == "__main__":
    main()
