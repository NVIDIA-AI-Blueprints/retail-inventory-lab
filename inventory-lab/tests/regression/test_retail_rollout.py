# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supply-path and rollout contracts on the maintained retail network."""

from __future__ import annotations

import pytest
import torch

from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import SimState
from tests.retail_fixtures import _dev as _dev
from tests.retail_fixtures import components as components
from tests.retail_fixtures import cost_module as cost_module
from tests.retail_fixtures import demand_sampler as demand_sampler
from tests.retail_fixtures import graph as graph
from tests.retail_fixtures import lead_time_module as lead_time_module
from tests.retail_fixtures import policy as policy
from tests.scenario_fixtures import load_test_scenario_components


class TestSupplyPaths:
    def test_every_action_lies_on_a_supplier_to_demand_path(self, graph):
        """Every retail action must be both supply-reachable and demand-useful."""
        configured_demand = load_test_scenario_components("retail_18n_100sku_v1", device="cpu").demand_sampler
        action_pairs = set(
            zip(
                graph.action_edge.detach().cpu().tolist(),
                graph.action_sku.detach().cpu().tolist(),
                strict=True,
            )
        )
        edge_src = graph.edge_src.detach().cpu().tolist()
        edge_dst = graph.edge_dst.detach().cpu().tolist()
        retailer_indices = graph.retailer_indices.detach().cpu().tolist()

        supply_reachable = {
            (node_idx, sku_idx)
            for node_idx in graph.supplier_mask.detach().cpu().nonzero(as_tuple=False).flatten().tolist()
            for sku_idx in range(graph.num_skus)
        }
        changed = True
        while changed:
            changed = False
            for edge_idx, sku_idx in action_pairs:
                source = edge_src[edge_idx]
                destination = edge_dst[edge_idx]
                if (source, sku_idx) in supply_reachable and (
                    destination,
                    sku_idx,
                ) not in supply_reachable:
                    supply_reachable.add((destination, sku_idx))
                    changed = True

        demand_useful = {
            (retailer_indices[retailer_idx], sku_idx)
            for retailer_idx, sku_idx in (configured_demand.mu > 0).nonzero(as_tuple=False).tolist()
        }
        changed = True
        while changed:
            changed = False
            for edge_idx, sku_idx in action_pairs:
                source = edge_src[edge_idx]
                destination = edge_dst[edge_idx]
                if (destination, sku_idx) in demand_useful and (
                    source,
                    sku_idx,
                ) not in demand_useful:
                    demand_useful.add((source, sku_idx))
                    changed = True

        edge_idx_to_id = {idx: edge_id for edge_id, idx in graph.edge_id_to_idx.items()}
        sku_idx_to_id = {idx: sku_id for sku_id, idx in graph.sku_id_to_idx.items()}
        impossible = []
        dead_ends = []
        for edge_idx, sku_idx in sorted(action_pairs):
            source = edge_src[edge_idx]
            destination = edge_dst[edge_idx]
            action_id = (edge_idx_to_id[edge_idx], sku_idx_to_id[sku_idx])
            if (source, sku_idx) not in supply_reachable:
                impossible.append(action_id)
            if (destination, sku_idx) not in demand_useful:
                dead_ends.append(action_id)

        assert impossible == []
        assert dead_ends == []


@pytest.mark.smoke
class TestRolloutSmoke:
    """Verify batched rollout completes on the scaled network."""

    def test_small_rollout_completes(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """32-env rollout of 10-step episodes completes on retail."""
        result = run_rollout(
            num_envs=32,
            episode_horizon=10,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=32,
            seeds=list(range(32)),
        )
        assert isinstance(result, RolloutResult)
        assert result.num_episodes == 32
        assert result.horizon == 10

    @pytest.mark.regression
    def test_retail_deterministic_replay(self, graph, demand_sampler, lead_time_module, cost_module):
        """Same-seed transition.step trajectories on retail produce identical state."""
        from inventory_lab.sim.transition import step as sim_step

        device = str(_dev(graph))
        B = 4
        L_max = lead_time_module.L_max

        def _run(seed: int) -> list[torch.Tensor]:
            st = SimState.zeros(B, graph, L_max, device=device)
            st.inventory[:] = 50.0
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            actions = torch.zeros(B, graph.num_actions, device=device)
            snapshots: list[torch.Tensor] = []
            for _ in range(8):
                resolve_policy_inputs(
                    st,
                    graph,
                    demand_sampler,
                    lead_time_module,
                    cost_module,
                )
                sim_step(
                    st,
                    actions,
                    graph,
                    demand_sampler,
                    lead_time_module,
                    episode_length=20,
                    cost_module=cost_module,
                    generator=gen,
                )
                snapshots.append(st.inventory.clone())
            return snapshots

        traj1 = _run(seed=7)
        traj2 = _run(seed=7)
        for t, (s1, s2) in enumerate(zip(traj1, traj2, strict=True)):
            torch.testing.assert_close(
                s1,
                s2,
                rtol=0.0,
                atol=0.0,
                msg=lambda m, t=t: f"retail trajectories differ at step {t}: {m}",
            )

    @pytest.mark.regression
    def test_retail_rollout_reproducible(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Same-seed retail rollouts produce identical KPIs (regression lock)."""
        kwargs = dict(
            num_envs=4,
            episode_horizon=10,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=[1, 2, 3, 4],
        )
        r1 = run_rollout(**kwargs)
        r2 = run_rollout(**kwargs)
        assert r1.num_episodes == r2.num_episodes == 4
        for i in range(r1.num_episodes):
            for key in ("total_cost", "fill_rate", "service_level"):
                torch.testing.assert_close(
                    r1.episode_kpis[i][key],
                    r2.episode_kpis[i][key],
                    rtol=0.0,
                    atol=0.0,
                )

    def test_rollout_kpis_valid(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """One rollout validates KPI keys, cost decomposition, and fill-rate bounds."""
        result = run_rollout(
            num_envs=8,
            episode_horizon=10,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=8,
            seeds=list(range(8)),
        )
        expected_keys = {"fill_rate", "total_cost", "cost_by_component", "service_level"}
        for ep_kpis in result.episode_kpis:
            assert expected_keys.issubset(ep_kpis.keys())

            cost_by_comp = ep_kpis["cost_by_component"]
            assert cost_by_comp.shape[-1] == 5
            assert torch.isfinite(cost_by_comp).all()

            fill_rate = ep_kpis["fill_rate"]
            assert (fill_rate >= 0.0).all()
            assert (fill_rate <= 1.0).all()
