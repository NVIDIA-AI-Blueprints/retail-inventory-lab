# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused checks for feature visibility, native collection and gated likelihood."""

import argparse
from pathlib import Path

import torch
from inventory_lab.config import (
    DEFAULT_SCENARIO_ID,
    load_scenario_components,
    scenario_components_digest,
)
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim import SimState, run_rollout
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from torch.distributions import Bernoulli, Normal
from training import collect_teacher_data

from common.evaluation import write_json
from common.gated_mlp_policy.bundle import (
    load_policy_bundle,
    save_policy_bundle,
)
from common.gated_mlp_policy.distribution import effective_gate_logits
from common.gated_mlp_policy.model import GatedActorCritic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    components = load_scenario_components(DEFAULT_SCENARIO_ID)
    state = SimState.zeros(
        2,
        components.graph,
        components.lead_time_module.L_max,
        "cpu",
        initial_inventory_template=components.initial_inventory_template,
    )

    def reset():
        state.reset(torch.ones(2, dtype=torch.bool))
        resolve_policy_inputs(
            state,
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )

    reset()
    model = GatedActorCritic(components.graph, state)
    raw_features = model.features_from_state(state)
    assert (
        raw_features.shape[:2] == (2, components.graph.num_skus)
        and torch.isfinite(raw_features).all()
    )
    state.time_step.add_(100)
    assert torch.equal(raw_features, model.features_from_state(state))
    state.inventory[:, components.graph.node_name_to_idx["dc_0"], 0].add_(128)
    changed = model.features_from_state(state)
    assert torch.equal(raw_features[:, 1:], changed[:, 1:])
    assert not torch.equal(raw_features[:, 0], changed[:, 0])
    reset()
    assert not (
        set(map(id, model.actor_parameters())) & set(map(id, model.critic_parameters()))
    )
    actions = torch.arange(float(2 * components.graph.num_actions)).reshape(
        2, components.graph.num_actions
    )
    assert torch.equal(
        model.encoder.routes_to_flat(model.flat_to_routes(actions)), actions
    )
    # Moving arrival dates without changing total inbound stock cannot alter features.
    state.pipeline[..., 0] = 3
    features = model.features_from_state(state).clone()
    state.pipeline.copy_(state.pipeline.roll(1, -1))
    assert torch.equal(features, model.features_from_state(state))
    reset()
    gates, locations, _ = model(raw_features)
    gates = gates.detach().requires_grad_()
    locations = locations.detach().requires_grad_()
    closed = torch.zeros_like(locations)
    latent = torch.zeros_like(locations)
    log_prob, _ = model.distribution_from_outputs(gates, locations, closed, latent)
    log_prob.sum().backward()
    assert torch.equal(locations.grad, torch.zeros_like(locations))
    opened = model.eligible_mask.expand_as(locations).float()
    latent = torch.full_like(locations, 0.3)
    log_prob, _ = model.distribution_from_outputs(gates, locations, opened, latent)
    effective = effective_gate_logits(gates, model.supported_mask, 0.005)
    quantity = model.bounds * latent.sigmoid()
    jacobian = torch.log(quantity * (1 - quantity / model.bounds))
    expected = Bernoulli(logits=effective).log_prob(opened) + opened * (
        Normal(locations, 0.1).log_prob(latent) - jacobian
    )
    torch.testing.assert_close(
        log_prob, expected.masked_fill(~model.eligible_mask, 0).sum(-1)
    )
    decoded = model.decode(closed, latent)
    assert (decoded == 0).all()
    sampled = model.sample(raw_features)
    assert torch.isfinite(sampled["log_prob"]).all() and (sampled["action"] >= 0).all()
    save_policy_bundle(
        model,
        args.output / "policy.pt",
        {"scenario_digest": scenario_components_digest(components)},
    )
    loaded, _ = load_policy_bundle(args.output / "policy.pt")
    assert torch.equal(
        model.sample(raw_features, deterministic=True)["action"],
        loaded.sample(raw_features, deterministic=True)["action"],
    )
    labels = [91001, 91002, 91003, 91004]
    teacher_data = collect_teacher_data(
        model, components, episode_labels=labels, num_envs=2, horizon=8
    )
    expected_actions = []
    # Replay each original batch independently: episode labels seed each batch.
    for group in (labels[:2], labels[2:]):
        native = run_rollout(
            num_envs=2,
            episode_horizon=8,
            device="cpu",
            graph=components.graph,
            policy=BaselineSSPolicy(components.graph),
            cost_module=components.cost_module,
            demand_sampler=components.demand_sampler,
            lead_time_module=components.lead_time_module,
            num_episodes=2,
            seeds=group,
            store_trajectories=True,
            initial_inventory_template=components.initial_inventory_template,
        )
        expected_actions.append(
            native.trajectories["actions"].transpose(0, 1).flatten(0, 1)
        )
    actions = torch.cat(expected_actions)
    torch.testing.assert_close(
        teacher_data.requests, model.flat_to_routes(actions), rtol=0, atol=0
    )
    assert teacher_data.seed_groups == [labels[:2], labels[2:]]
    write_json(
        args.output / "checks.json",
        {
            "feature_shape": list(raw_features.shape),
            "native_collector_equivalent": True,
            "independent_teacher_batch_streams": True,
            "no_arrival_date_features": True,
            "no_clock_features": True,
            "no_other_sku_state": True,
            "gated_density_jacobian": True,
            "closed_quantity_gradient_zero": True,
            "action_mapping": True,
            "actor_critic_disjoint": True,
            "bundle_reload_equal": True,
        },
    )


if __name__ == "__main__":
    main()
