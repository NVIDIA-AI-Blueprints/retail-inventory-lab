# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small property-test construction helpers; assertions stay with each oracle."""

import torch

from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step


def publish_zero_policy_inputs(
    state: SimState,
    graph,
    costs: CostParameters | None = None,
) -> None:
    """Publish an explicit zero-cost snapshot for physical invariants."""
    batch_size = state.inventory.shape[0]
    num_retailers = int(graph.retailer_mask.sum().item())
    device = state.inventory.device
    state.policy_inputs = PolicyInputs(
        ForecastMoments(
            torch.zeros(batch_size, num_retailers, graph.num_skus, device=device),
            torch.zeros(batch_size, num_retailers, graph.num_skus, device=device),
        ),
        ForecastMoments(
            torch.ones(batch_size, graph.num_edges, device=device),
            torch.zeros(batch_size, graph.num_edges, device=device),
        ),
        costs
        or CostParameters(
            holding=torch.zeros(graph.num_nodes, graph.num_skus, device=device),
            lost_sales_penalty=torch.zeros(num_retailers, graph.num_skus, device=device),
            fixed_order=torch.zeros(graph.num_edges, device=device),
            variable_order=torch.zeros(graph.num_edges, graph.num_skus, device=device),
            shipping=torch.zeros(graph.num_edges, graph.num_skus, device=device),
        ),
    )


def small_rollout(
    graph, lead_time_module, demand_sampler, *, batch, seed, steps, inventory, scale=50.0, cost_module=None, horizon=100
):
    device = graph.node_types.device
    state = SimState.zeros(batch, graph, lead_time_module.L_max, device)
    publish_zero_policy_inputs(state, graph, None if cost_module is None else cost_module.default_parameters)
    state.inventory.fill_(inventory)
    process = torch.Generator(device=device).manual_seed(seed)
    actions = torch.Generator(device=device).manual_seed(seed ^ 0xA571)
    for _ in range(steps):
        requested = torch.rand(batch, graph.num_actions, device=device, generator=actions) * scale
        step(
            state,
            requested,
            graph,
            demand_sampler,
            lead_time_module,
            episode_length=horizon,
            generator=process,
            cost_module=cost_module,
        )
        yield state
