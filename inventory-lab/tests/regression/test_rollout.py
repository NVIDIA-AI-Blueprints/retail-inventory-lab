# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rollout correctness: completion, KPI/trajectory contracts and seeded replay."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import SimState
from tests.rollout_fixtures import _dev as _dev
from tests.rollout_fixtures import cost_module as cost_module
from tests.rollout_fixtures import demand_sampler as demand_sampler
from tests.rollout_fixtures import graph as graph
from tests.rollout_fixtures import lead_time_module as lead_time_module
from tests.rollout_fixtures import policy as policy

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"


CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"




class TestSmoke:
    """Basic rollout completes without error."""

    def test_small_rollout_completes(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """64-env rollout of 10-step episodes completes."""
        result = run_rollout(
            num_envs=64,
            episode_horizon=10,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=64,
            seeds=list(range(64)),
        )
        assert isinstance(result, RolloutResult)
        assert result.num_episodes == 64
        assert result.horizon == 10
        assert result.wall_clock_seconds > 0.0

    def test_fewer_envs_than_episodes(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Collects more episodes than batch size via auto-reset."""
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=12,
            seeds=list(range(12)),
        )
        assert result.num_episodes == 12
        assert len(result.episode_kpis) == 12
        assert len(result.episode_seeds) == 12

    @pytest.mark.parametrize("horizon", [1, 4])
    def test_fixed_horizon_executes_exact_transition_count(
        self,
        graph,
        cost_module,
        demand_sampler,
        lead_time_module,
        horizon,
    ):
        """Terminal KPI collection follows exactly T policy/transition calls."""
        policy_calls = 0

        def counting_policy(state: SimState) -> torch.Tensor:
            nonlocal policy_calls
            policy_calls += 1
            return torch.zeros(
                state.inventory.shape[0],
                graph.num_actions,
                device=state.inventory.device,
            )

        result = run_rollout(
            num_envs=3,
            episode_horizon=horizon,
            device=str(_dev(graph)),
            graph=graph,
            policy=counting_policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=3,
            seeds=[11, 12, 13],
        )

        assert policy_calls == horizon
        assert [kpis["measured_step_count"].item() for kpis in result.episode_kpis] == [horizon, horizon, horizon]


class TestKPIShapes:
    """Completed episodes yield KPI dicts with expected keys and shapes."""

    def test_kpi_contract(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
        )
        N_ret, K = int(graph.retailer_mask.sum()), graph.num_skus
        expected_keys = {
            "fill_rate",
            "fill_rate_by_node_sku",
            "stockout_rate_by_node_sku",
            "cumulative_lost_sales_by_node_sku",
            "cumulative_demand_by_node_sku",
            "service_level",
            "total_cost",
            "cost_by_component",
            "holding_cost",
            "lost_sales_cost",
            "fixed_cost",
            "variable_cost",
            "shipping_cost",
            "average_daily_total_cost",
            "average_daily_holding_cost",
            "average_daily_lost_sales_cost",
            "average_daily_fixed_order_cost",
            "average_daily_variable_order_cost",
            "average_daily_shipping_cost",
            "total_lost_units",
            "stockout_node_sku_days",
            "average_on_hand_units",
            "average_pipeline_units",
            "requested_order_frequency",
            "average_accepted_order_size",
            "total_requested_quantity",
            "total_accepted_quantity",
            "constraint_binding_frequency",
            "measured_step_count",
            "positive_requested_action_lines",
            "positive_accepted_action_lines",
            "constraint_binding_action_lines",
            "inventory_turns",
        }
        # var_95 and cvar_95 are batch-level metrics excluded from
        # per-episode KPIs (computed only at aggregation stage).
        for kpi in result.episode_kpis:
            assert set(kpi.keys()) == expected_keys
            # Single-env KPIs: batch dim = 1
            assert kpi["fill_rate"].shape == (1,)
            assert kpi["service_level"].shape == (1,)
            assert kpi["total_cost"].shape == (1,)
            assert kpi["cost_by_component"].shape == (1, 5)
            assert kpi["fill_rate_by_node_sku"].shape == (1, N_ret, K)
            assert "working_capital_proxy" not in kpi
            assert kpi["inventory_turns"].shape == (1,)
            # var_95 and cvar_95 are NOT in per-episode KPIs
            assert "var_95" not in kpi
            assert "cvar_95" not in kpi

    def test_kpi_values_sensible(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Fill rate in [0,1], costs are non-negative."""
        result = run_rollout(
            num_envs=8,
            episode_horizon=20,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=8,
            seeds=list(range(8)),
        )
        for kpi in result.episode_kpis:
            fr = kpi["fill_rate"].item()
            assert 0.0 <= fr <= 1.0, f"fill_rate {fr} out of range"

            sl = kpi["service_level"].item()
            assert 0.0 <= sl <= 1.0, f"service_level {sl} out of range"

            tc = kpi["total_cost"].item()
            assert tc >= 0.0, f"total_cost {tc} negative"


class TestTrajectory:
    """Trajectory storage on and off."""

    def test_trajectory_off_returns_none(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
            store_trajectories=False,
        )
        assert result.trajectories is None

    def test_trajectory_on_shapes(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        N = graph.num_nodes
        K = graph.num_skus
        N_ret = int(graph.retailer_mask.sum().item())
        F = graph.num_actions
        T = 5
        num_ep = 4

        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        assert result.trajectories is not None
        traj = result.trajectories
        for name, tensor in traj.items():
            assert tensor.device == torch.device("cpu"), name

        assert set(traj) == {
            "inventory",
            "inventory_after_arrivals",
            "demand",
            "lost_sales",
            "costs",
            "actions",
            "costs_by_node_sku",
            "realized_inbound_shipments_by_node_sku",
            "lead_times",
        }

        assert traj["inventory"].shape == (num_ep, T, N, K)
        assert traj["demand"].shape == (num_ep, T, N_ret, K)
        assert traj["lost_sales"].shape == (num_ep, T, N_ret, K)
        assert traj["costs"].shape == (num_ep, T, 5)
        assert traj["actions"].shape == (num_ep, T, F)
        assert traj["costs_by_node_sku"].shape == (num_ep, T, N, K, 5)
        assert traj["realized_inbound_shipments_by_node_sku"].shape == (
            num_ep,
            T,
            N,
            K,
        )

        E = graph.num_edges
        assert traj["lead_times"].shape == (num_ep, T, E, K)

    def test_trajectory_costs_nk_sums_match_global(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Summing costs_by_node_sku over (N, K) must recover global costs."""
        T = 5
        num_ep = 4
        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        traj = result.trajectories
        assert traj is not None
        global_costs = traj["costs"]  # (B, T, 5)
        nk_costs = traj["costs_by_node_sku"]  # (B, T, N, K, 5)
        summed = nk_costs.sum(dim=(2, 3))  # (B, T, 5)
        torch.testing.assert_close(summed, global_costs, atol=1e-4, rtol=1e-5)

    def test_trajectory_realized_inbound_shipments_nonnegative(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Realized inbound shipments per (node, SKU) must be non-negative."""
        T = 5
        num_ep = 4
        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        traj = result.trajectories
        assert traj is not None
        assert (traj["realized_inbound_shipments_by_node_sku"] >= -1e-6).all()

    def test_requested_action_exceeds_constrained_realized_inbound_shipment(
        self, graph, cost_module, demand_sampler, lead_time_module
    ):
        action_index = next(
            index
            for index, edge_index in enumerate(graph.action_edge.cpu().tolist())
            if not bool(graph.supplier_mask[graph.edge_src[edge_index]].detach().cpu().item())
        )
        edge_index = int(graph.action_edge[action_index].detach().cpu().item())
        sku_index = int(graph.action_sku[action_index].detach().cpu().item())
        destination_index = int(graph.edge_dst[edge_index].detach().cpu().item())

        def constrained_policy(state):
            actions = torch.zeros(
                state.inventory.shape[0],
                graph.num_actions,
                dtype=torch.float32,
                device=state.inventory.device,
            )
            actions[:, action_index] = 10.0
            return actions

        result = run_rollout(
            num_envs=1,
            episode_horizon=1,
            device=str(_dev(graph)),
            graph=graph,
            policy=constrained_policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=1,
            seeds=[0],
            store_trajectories=True,
        )

        assert result.trajectories is not None
        requested = result.trajectories["actions"][0, 0, action_index]
        realized = result.trajectories["realized_inbound_shipments_by_node_sku"][0, 0, destination_index, sku_index]
        assert requested == 10.0
        assert realized == 0.0
        assert realized < requested

    def test_trajectory_with_auto_reset(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Trajectory storage works when episodes > num_envs (auto-reset)."""
        T = 5
        num_ep = 8
        num_envs = 4

        result = run_rollout(
            num_envs=num_envs,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        assert result.trajectories is not None
        assert result.trajectories["inventory"].shape[0] == num_ep

    def test_trajectory_inventory_lost_sales_consistency(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Trajectory inventory (end-of-period on-hand) is consistent with
        demand and lost_sales from the same period.

        Invariants checked at every retailer, every step:
        1. Nonnegativity: inventory >= 0, lost_sales >= 0.
        2. Lost sales bounded by demand: lost_sales <= demand.
        3. Complementary slackness: inventory * lost_sales ≈ 0 — at each
           (retailer, SKU, step), either there is remaining on-hand stock
           or there are lost sales, but not both simultaneously.
        """
        T = 30
        num_ep = 4
        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        traj = result.trajectories
        assert traj is not None

        inv = traj["inventory"]  # (num_ep, T, N, K) — end-of-period
        demand = traj["demand"]  # (num_ep, T, N_ret, K)
        lost = traj["lost_sales"]  # (num_ep, T, N_ret, K)

        retailer_idxs = torch.where(graph.retailer_mask.cpu())[0]

        for r_dim, r_node in enumerate(retailer_idxs):
            inv_ret = inv[:, :, r_node, :]  # (num_ep, T, K)
            demand_ret = demand[:, :, r_dim, :]  # (num_ep, T, K)
            lost_ret = lost[:, :, r_dim, :]  # (num_ep, T, K)

            # 1. Nonnegativity
            assert (inv_ret >= -1e-5).all(), f"Retailer {r_node}: end-of-period inventory must be >= 0"
            assert (lost_ret >= -1e-5).all(), f"Retailer {r_node}: lost_sales must be >= 0"

            # 2. Lost sales bounded by demand
            assert (lost_ret <= demand_ret + 1e-5).all(), f"Retailer {r_node}: lost_sales must be <= demand"

            # 3. Complementary slackness: inv * lost ≈ 0
            product = inv_ret * lost_ret
            assert (product <= 1e-3).all(), (
                f"Retailer {r_node}: complementary slackness violated — "
                f"inventory and lost_sales are both positive simultaneously"
            )

    def test_trajectory_lead_times_valid(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Lead-time trajectories are on CPU, within [1, L_max], and positive."""
        T = 10
        num_ep = 4
        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        traj = result.trajectories
        assert traj is not None
        lt = traj["lead_times"]  # (num_ep, T, E, K)

        E = graph.num_edges
        K = graph.num_skus
        assert lt.shape == (num_ep, T, E, K)
        assert lt.device == torch.device("cpu")
        # Lead times should be >= 1 and <= L_max
        L_max = lead_time_module.L_max
        assert (lt >= 1.0).all(), "Lead times must be >= 1"
        assert (lt <= float(L_max)).all(), f"Lead times must be <= L_max={L_max}"


class TestMetadata:
    """Result metadata is correct."""

    def test_metadata_fields(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
        )
        assert result.metadata["num_envs"] == 4
        assert "device" in result.metadata

    def test_episode_seeds_match(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        seeds = [10, 20, 30, 40]
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=seeds,
        )
        assert result.episode_seeds == seeds


class TestSeedValidation:
    """Seed list length validation."""

    def test_insufficient_seeds_raises(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        with pytest.raises(ValueError, match="seeds list length"):
            run_rollout(
                num_envs=4,
                episode_horizon=5,
                device=str(_dev(graph)),
                graph=graph,
                policy=policy,
                cost_module=cost_module,
                demand_sampler=demand_sampler,
                lead_time_module=lead_time_module,
                num_episodes=10,
                seeds=[1, 2, 3],  # too few
            )

    def test_excess_seeds_are_not_silently_discarded(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        with pytest.raises(ValueError, match="must equal num_episodes"):
            run_rollout(
                num_envs=2,
                episode_horizon=2,
                device=str(_dev(graph)),
                graph=graph,
                policy=policy,
                cost_module=cost_module,
                demand_sampler=demand_sampler,
                lead_time_module=lead_time_module,
                num_episodes=2,
                seeds=[1, 2, 3],
            )

    def test_full_rollout_reproducibility(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Same seed list + same num_envs = identical results across runs.

        With batched sampling, per-episode isolation across different seed
        lists is no longer guaranteed.  This test verifies the weaker (but
        sufficient) per-rollout reproducibility contract.
        """
        dev = str(_dev(graph))
        seeds = [111, 2, 3, 4]
        kwargs = dict(
            num_envs=4,
            episode_horizon=10,
            device=dev,
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=seeds,
        )
        r1 = run_rollout(**kwargs)
        r2 = run_rollout(**kwargs)

        for i in range(r1.num_episodes):
            for key in ("total_cost", "fill_rate", "service_level"):
                torch.testing.assert_close(
                    r1.episode_kpis[i][key],
                    r2.episode_kpis[i][key],
                )

    def test_different_seeds_different_results(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Different seed lists produce different episode outcomes."""
        dev = str(_dev(graph))
        base_kwargs = dict(
            num_envs=4,
            episode_horizon=10,
            device=dev,
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
        )
        r1 = run_rollout(**base_kwargs, seeds=[111, 2, 3, 4])
        r2 = run_rollout(**base_kwargs, seeds=[999, 998, 997, 996])

        costs1 = [kpi["total_cost"].item() for kpi in r1.episode_kpis]
        costs2 = [kpi["total_cost"].item() for kpi in r2.episode_kpis]
        assert costs1 != costs2, "Different seed lists must produce different results"

    def test_direct_partial_final_cycle_replays_with_fixed_allocated_batch(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """A 4-row rollout collecting 10 episodes keeps its fixed topology.

        Rows 2 and 3 in the final cycle are intentionally stepped and may
        consume named-stream draws, but they never produce episode records.
        """
        kwargs = dict(
            num_envs=4,
            episode_horizon=3,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=10,
            seeds=list(range(10)),
            store_trajectories=True,
        )
        first = run_rollout(**kwargs)
        second = run_rollout(**kwargs)

        assert first.episode_seeds == list(range(10))
        assert first.metadata["rollout_batch_size"] == 4
        assert first.metadata["episode_batch_rows"] == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
        assert first.metadata["episode_batch_cycles"] == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
        assert first.metadata == second.metadata
        assert first.trajectories is not None and second.trajectories is not None
        for key in first.trajectories:
            torch.testing.assert_close(
                first.trajectories[key],
                second.trajectories[key],
                rtol=0.0,
                atol=0.0,
            )
