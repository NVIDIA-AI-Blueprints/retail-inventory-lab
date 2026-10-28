# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit native sampling moments, public route laws and inventory timing."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from inventory_lab.graph.types import LANE_TYPE_MAP
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from planning import PlanningSampler


def main() -> None:
    """Run isolated sampler/timing checks without touching an evaluator stream."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    graph = components.graph
    sampler = PlanningSampler(components)
    draws = sampler.demand.sample(
        2048, generator=torch.Generator().manual_seed(7393991)
    ).double()
    means = draws.mean(dim=0)
    variances = draws.var(dim=0)
    expected_mean = sampler.demand.mu.double()
    expected_variance = sampler.demand.sigma.double().square()
    active = expected_variance > 0
    z = (means[active] - expected_mean[active]) / torch.sqrt(
        expected_variance[active] / 2048
    )
    mean_variance_ratio = float((variances[active] / expected_variance[active]).mean())
    if (
        not (0.95 < mean_variance_ratio < 1.05)
        or abs(float(z.mean())) > 0.1
        or float(z.square().mean()) > 1.2
    ):
        raise AssertionError("Native planning demand moment audit failed")
    delays, clipped = sampler.lead.sample_edge_day(
        100000, generator=torch.Generator().manual_seed(7393992)
    )
    if clipped.any():
        raise AssertionError("Categorical sampling unexpectedly clipped")
    lane_names = {v: k for k, v in LANE_TYPE_MAP.items()}
    edge_names = {v: k for k, v in graph.edge_id_to_idx.items()}
    route_laws = []
    for edge in range(graph.num_edges):
        public = components.scenario.lead_time
        parameters = public.edge_overrides.get(
            edge_names[edge],
            public.edge_groups[lane_names[int(graph.lane_types[edge])]],
        )
        pmf = parameters.probabilities
        frequencies = {
            day: float((delays[:, edge] == day).float().mean()) for day in pmf
        }
        for day, probability in pmf.items():
            if abs(frequencies[day] - probability) > 0.01:
                raise AssertionError("Native planning lead-time PMF audit failed")
        route_laws.append(
            {
                "edge": edge,
                "edge_id": edge_names[edge],
                "pmf": pmf,
                "observed_frequencies": frequencies,
                "mean": float(sampler.lead.mu_e[edge]),
                "sigma": float(sampler.lead.sigma_e[edge]),
            }
        )
    shared = sampler.lead.sample(7, generator=torch.Generator().manual_seed(7393993))
    assert torch.equal(shared, shared[:, :, :1].expand_as(shared))
    # Use actual native transitions with fixed test overrides. No surrogate
    # simulation or random future evaluator data enters this timing fixture.
    state = SimState.zeros(2, graph, sampler.lead.L_max, "cpu")
    state.policy_inputs = configured_policy_inputs(
        state,
        components.demand_sampler,
        components.lead_time_module,
        cost_module=components.cost_module,
    )
    chosen = next(
        i
        for i in range(graph.num_actions)
        if not graph.supplier_mask[graph.edge_src[graph.action_edge[i]]]
    )
    edge = int(graph.action_edge[chosen])
    sku = int(graph.action_sku[chosen])
    source = int(graph.edge_src[edge])
    destination = int(graph.edge_dst[edge])
    incoming = next(
        i for i in range(graph.num_edges) if int(graph.edge_dst[i]) == source
    )
    state.pipeline[:, incoming, sku, 0] = 3
    request = torch.zeros(2, graph.num_actions)
    request[:, chosen] = 3
    zero_demand = torch.zeros(2, len(graph.retailer_indices), graph.num_skus)
    lead_one = torch.ones(2, graph.num_edges, graph.num_skus, dtype=torch.int64)
    step(
        state,
        request,
        graph,
        components.demand_sampler,
        components.lead_time_module,
        episode_length=425,
        cost_module=components.cost_module,
        demand_override=zero_demand,
        lead_time_override=lead_one,
    )
    assert torch.equal(state.realized_shipments[:, edge, sku], torch.full((2,), 3.0))
    assert torch.equal(state.inventory[:, destination, sku], torch.zeros(2))
    assert torch.equal(state.pipeline[:, edge, sku, 0], torch.full((2,), 3.0))
    step(
        state,
        torch.zeros_like(request),
        graph,
        components.demand_sampler,
        components.lead_time_module,
        episode_length=425,
        cost_module=components.cost_module,
        demand_override=zero_demand,
        lead_time_override=lead_one,
    )
    assert torch.equal(state.inventory[:, destination, sku], torch.full((2,), 3.0))
    # Independent actual-process generators produce identical observed native
    # transitions with planning calls inserted; their state is never inspected.
    actual_a = SimState.zeros(
        2, graph, sampler.lead.L_max, "cpu", components.initial_inventory_template
    )
    actual_a.policy_inputs = configured_policy_inputs(
        actual_a,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    actual_b = copy.deepcopy(actual_a)
    generator_a = torch.Generator().manual_seed(7393994)
    generator_b = torch.Generator().manual_seed(7393994)
    hashes = []
    for day in range(3):
        step(
            actual_a,
            torch.zeros_like(request),
            graph,
            components.demand_sampler,
            components.lead_time_module,
            episode_length=425,
            cost_module=components.cost_module,
            generator=generator_a,
        )
        sampler.sample(7393001, 0, day, 4, 3)
        step(
            actual_b,
            torch.zeros_like(request),
            graph,
            components.demand_sampler,
            components.lead_time_module,
            episode_length=425,
            cost_module=components.cost_module,
            generator=generator_b,
        )
        for name in ("inventory", "pipeline", "demand", "lost_sales", "costs"):
            assert torch.equal(getattr(actual_a, name), getattr(actual_b, name))
        hashes.append(hashlib.sha256(actual_a.demand.numpy().tobytes()).hexdigest())
    result = {
        "passed": True,
        "demand_draw_count": 2048,
        "aggregate_standardized_mean_error": float(z.mean()),
        "mean_squared_standardized_mean_error": float(z.square().mean()),
        "mean_sample_to_configured_variance_ratio": mean_variance_ratio,
        "lead_draw_count": 100000,
        "route_laws": route_laws,
        "edge_day_shared_across_all_skus": True,
        "timing": "native bucket-zero arrivals can fund same-day source shipments; new lead-one shipment arrives next day",
        "planning_calls_leave_native_observed_trajectories_identical": True,
        "observed_demand_hashes": hashes,
        "scope": "isolated three-day transition fixture, not native evaluator performance or registered episode streams",
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "route_laws"}, indent=2))


if __name__ == "__main__":
    main()
