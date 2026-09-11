"""Tests for the rollout runner.

Covers:
- Smoke: 64-env rollout of 10-step episodes completes without error
- Reproducibility: identical seeds produce identical rollout KPIs
- KPI shapes: completed episodes yield dicts with expected keys and shapes
- Trajectory on: tensors have shapes (num_episodes, T, N, K) etc. and are on CPU
- Trajectory off: trajectory fields are None
- Large-scale smoke (@pytest.mark.slow): 4096-env, 365-step episodes on GPU
- No .cpu() in hot path: verified via monkeypatch
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from torch.autograd.profiler_util import FunctionEvent

from inventory_lab.config import load_scenario_components
from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import SimState

BASELINE_CSV_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "scenarios" / "baseline" / "graph"
)
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


def _dev(graph) -> torch.device:
    return graph.node_types.device


def _assert_profile_range_has_no_sync_or_d2h(
    events: Iterable[FunctionEvent],
    range_name: str,
) -> None:
    """Reject synchronization, D2H copies, and dynamic indices in one range."""
    all_events = list(events)
    selected_indices: set[int] = set()
    selected_ids: set[int] = set()
    for index, event in enumerate(all_events):
        current = event
        while current is not None:
            if current.name == range_name:
                selected_indices.add(index)
                selected_ids.add(event.id)
                break
            current = current.cpu_parent

    assert selected_indices, f"profile range {range_name!r} was not recorded"
    # CUDA activities have no cpu_parent; Kineto links them to CPU events by
    # correlation ID instead.
    changed = True
    while changed:
        changed = False
        for index, event in enumerate(all_events):
            if index in selected_indices:
                continue
            if (
                event.linked_correlation_id > 0
                and event.linked_correlation_id in selected_ids
            ):
                selected_indices.add(index)
                selected_ids.add(event.id)
                changed = True

    forbidden = (
        "cudadevicesynchronize",
        "cudastreamsynchronize",
        "cudaeventsynchronize",
        "cudamemcpydtoh",
        "memcpy dtoh",
        "memcpy d2h",
        "aten::nonzero",
    )
    offenders = [
        all_events[index].name
        for index in sorted(selected_indices)
        if any(token in all_events[index].name.lower() for token in forbidden)
    ]
    assert not offenders, f"{range_name} contains forbidden CUDA events: {offenders}"


def _function_event(
    event_id: int,
    name: str,
    *,
    device_type: torch.autograd.DeviceType = torch.autograd.DeviceType.CPU,
    linked_correlation_id: int = 0,
) -> FunctionEvent:
    return FunctionEvent(
        id=event_id,
        name=name,
        thread=1,
        start_us=float(event_id),
        end_us=float(event_id + 1),
        use_device="cuda",
        device_type=device_type,
        linked_correlation_id=linked_correlation_id,
    )


def test_profile_range_attributes_linked_d2h_device_event() -> None:
    range_name = "configured_hot_path"
    profile_range = _function_event(1, range_name)
    runtime_copy = _function_event(2, "cudaMemcpyAsync")
    runtime_copy.set_cpu_parent(profile_range)
    _assert_profile_range_has_no_sync_or_d2h(
        [profile_range, runtime_copy],
        range_name,
    )

    device_copy = _function_event(
        3,
        "Memcpy DtoH",
        device_type=torch.autograd.DeviceType.CUDA,
        linked_correlation_id=runtime_copy.id,
    )
    with pytest.raises(AssertionError, match="Memcpy DtoH"):
        _assert_profile_range_has_no_sync_or_d2h(
            [profile_range, runtime_copy, device_copy],
            range_name,
        )

    dynamic_index = _function_event(4, "aten::nonzero")
    dynamic_index.set_cpu_parent(profile_range)
    with pytest.raises(AssertionError, match="aten::nonzero"):
        _assert_profile_range_has_no_sync_or_d2h(
            [profile_range, dynamic_index],
            range_name,
        )


def test_partial_kpi_profile_reads_no_physical_or_policy_state(graph) -> None:
    """Profile partial KPI extraction with non-accumulator state inaccessible."""
    state = SimState.zeros(4, graph, 5, _dev(graph))
    state.measured_step_count.fill_(3)
    inaccessible = object()
    for name in (
        "inventory",
        "pipeline",
        "time_step",
        "done",
        "lost_sales",
        "demand",
        "costs",
        "realized_shipments",
        "inventory_after_arrivals",
        "policy_inputs",
    ):
        setattr(state, name, inaccessible)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profiler:
        kpis = compute_episode_kpis(state, graph, row_count=2)

    assert kpis["total_cost"].shape == (2,)
    assert any(event.name == "aten::slice" for event in profiler.events())


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=_available_devices(), ids=lambda d: d.replace(":", ""))
def graph(request):
    return compile_graph(BASELINE_CSV_DIR, device=request.param)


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


@pytest.fixture
def policy(graph) -> DynamicSSPolicy:
    return DynamicSSPolicy(graph)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


class TestSmoke:
    """Basic rollout completes without error."""

    def test_small_rollout_completes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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

    def test_fewer_envs_than_episodes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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
        assert [
            kpis["measured_step_count"].item() for kpis in result.episode_kpis
        ] == [horizon, horizon, horizon]


# ---------------------------------------------------------------------------
# KPI shapes
# ---------------------------------------------------------------------------


class TestKPIShapes:
    """Completed episodes yield KPI dicts with expected keys and shapes."""

    def test_kpi_keys_present(self, graph, policy, cost_module, demand_sampler, lead_time_module):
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

    def test_kpi_shapes(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        N_ret = int(graph.retailer_mask.sum().item())
        K = graph.num_skus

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
        for kpi in result.episode_kpis:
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

    def test_kpi_values_sensible(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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


# ---------------------------------------------------------------------------
# Trajectory storage
# ---------------------------------------------------------------------------


class TestTrajectory:
    """Trajectory storage on and off."""

    def test_trajectory_off_returns_none(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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

    def test_trajectory_on_shapes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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

    def test_trajectory_on_cpu(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Trajectory tensors are on CPU after rollout."""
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
            store_trajectories=True,
        )
        assert result.trajectories is not None
        for key, tensor in result.trajectories.items():
            assert tensor.device == torch.device("cpu"), (
                f"Trajectory '{key}' not on CPU: {tensor.device}"
            )

    def test_trajectory_costs_nk_sums_match_global(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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
            if not bool(
                graph.supplier_mask[graph.edge_src[edge_index]].detach().cpu().item()
            )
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
        realized = result.trajectories["realized_inbound_shipments_by_node_sku"][
            0, 0, destination_index, sku_index
        ]
        assert requested == 10.0
        assert realized == 0.0
        assert realized < requested

    def test_trajectory_with_auto_reset(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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
            assert (inv_ret >= -1e-5).all(), (
                f"Retailer {r_node}: end-of-period inventory must be >= 0"
            )
            assert (lost_ret >= -1e-5).all(), f"Retailer {r_node}: lost_sales must be >= 0"

            # 2. Lost sales bounded by demand
            assert (lost_ret <= demand_ret + 1e-5).all(), (
                f"Retailer {r_node}: lost_sales must be <= demand"
            )

            # 3. Complementary slackness: inv * lost ≈ 0
            product = inv_ret * lost_ret
            assert (product <= 1e-3).all(), (
                f"Retailer {r_node}: complementary slackness violated — "
                f"inventory and lost_sales are both positive simultaneously"
            )

    def test_trajectory_lead_times_valid(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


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

    def test_episode_seeds_match(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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


# ---------------------------------------------------------------------------
# No .cpu() in hot path
# ---------------------------------------------------------------------------


class TestNoCpuInHotPath:
    """Verify no .cpu() calls occur during the step loop."""

    def test_no_cpu_call_during_rollout(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Patch Tensor.cpu to detect calls during rollout."""
        cpu_calls: list[str] = []
        original_cpu = torch.Tensor.cpu

        def _tracking_cpu(self, *args, **kwargs):
            # Collect a note but still allow the call
            cpu_calls.append("cpu_called")
            return original_cpu(self, *args, **kwargs)

        # Only patch during the actual rollout, not during setup
        dev = str(_dev(graph))
        # Run once to warm up
        run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=dev,
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
            store_trajectories=False,
        )

        # Now run with tracking.  The .cpu() at the end for trajectory
        # transfer is acceptable; we test with store_trajectories=False
        # so the ONLY .cpu() calls would be from the hot path.
        cpu_calls.clear()
        with patch.object(torch.Tensor, "cpu", _tracking_cpu):
            run_rollout(
                num_envs=4,
                episode_horizon=5,
                device=dev,
                graph=graph,
                policy=policy,
                cost_module=cost_module,
                demand_sampler=demand_sampler,
                lead_time_module=lead_time_module,
                num_episodes=4,
                seeds=list(range(4)),
                store_trajectories=False,
            )

        # Three .cpu() calls are acceptable at the rollout boundary: episode
        # seed labels plus named-stream batch-row and batch-cycle provenance.
        # Zero hot-path calls remain.
        assert len(cpu_calls) <= 3, (
            f"Tensor.cpu() was called {len(cpu_calls)} time(s) during "
            f"rollout with store_trajectories=False (expected at most 3 "
            f"post-loop provenance transfers)"
        )


@pytest.mark.gpu
@pytest.mark.performance
def test_warmed_configured_resolver_default_path_has_no_cuda_sync_or_d2h(
    gpu_device,
) -> None:
    """Profile the resolver-only path used by default/MLP policy callers."""
    graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
    lead_time_module = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed.yaml").read_text())
        ),
        graph,
        gpu_device,
    )
    demand_sampler = DemandSampler(
        ActualDemandConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid.yaml").read_text())
        ),
        graph,
        gpu_device,
    )
    cost_module = CostModule(
        ObjectiveConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "costs" / "baseline_costs.yaml").read_text())
        ),
        graph,
        gpu_device,
    )
    state = SimState.zeros(32, graph, lead_time_module.L_max, gpu_device)
    for _ in range(3):
        resolve_policy_inputs(
            state,
            graph,
            demand_sampler,
            lead_time_module,
            cost_module,
        )
    torch.cuda.synchronize()

    range_name = "configured_resolver_default_policy"
    with (
        torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler,
        torch.profiler.record_function(range_name),
    ):
        resolve_policy_inputs(
            state,
            graph,
            demand_sampler,
            lead_time_module,
            cost_module,
        )
    _assert_profile_range_has_no_sync_or_d2h(profiler.events(), range_name)


@pytest.mark.gpu
@pytest.mark.performance
@pytest.mark.parametrize("scenario", ["baseline", "ts1"])
def test_warmed_synchronized_rollout_cycle_has_no_cuda_sync_d2h_or_nonzero(
    gpu_device, scenario,
) -> None:
    """Profile one product cycle before boundary result materialization."""
    graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
    lead_time_module = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed.yaml").read_text())
        ),
        graph,
        gpu_device,
    )
    demand_sampler = DemandSampler(
        ActualDemandConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid.yaml").read_text())
        ),
        graph,
        gpu_device,
    )
    cost_module = CostModule(
        ObjectiveConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "costs" / "baseline_costs.yaml").read_text())
        ),
        graph,
        gpu_device,
    )
    if scenario == "ts1":
        components = load_scenario_components("ts1", device=gpu_device)
        graph = components.graph
        lead_time_module = components.lead_time_module
        demand_sampler = components.demand_sampler
        cost_module = components.cost_module
    policy = DynamicSSPolicy(graph)
    kwargs = {
        "num_envs": 32,
        "episode_horizon": 8,
        "device": gpu_device,
        "graph": graph,
        "policy": policy,
        "cost_module": cost_module,
        "demand_sampler": demand_sampler,
        "lead_time_module": lead_time_module,
        "num_episodes": 32,
        "seeds": list(range(32)),
    }

    # Establish kernels and allocator state before profiling the product range.
    run_rollout(**kwargs)
    torch.cuda.synchronize()

    range_name = "inventory_lab.rollout.synchronized_cycle"
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profiler:
        result = run_rollout(**kwargs)

    assert result.num_episodes == 32
    _assert_profile_range_has_no_sync_or_d2h(profiler.events(), range_name)


# ---------------------------------------------------------------------------
# Seed validation
# ---------------------------------------------------------------------------


class TestSeedValidation:
    """Seed list length validation."""

    def test_insufficient_seeds_raises(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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

    def test_full_rollout_reproducibility(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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

    def test_different_seeds_different_results(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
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


# ---------------------------------------------------------------------------
# Batched sampling verification
# ---------------------------------------------------------------------------


class TestBatchedSampling:
    """Verify the hot loop uses batched sampling, not per-env iteration."""

    def test_batched_demand_shape(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Batched demand sampling returns (B, N_ret, K) in one call."""
        B = 16
        gen = torch.Generator(device=_dev(graph))
        gen.manual_seed(42)
        sample = demand_sampler.sample(B, generator=gen)
        N_ret = int(graph.retailer_mask.sum().item())
        K = graph.num_skus
        assert sample.shape == (B, N_ret, K)

    def test_batched_lt_shape(self, graph, policy, cost_module, demand_sampler, lead_time_module):
        """Batched lead-time sampling returns (E, K) for fixed or (B, E, K) for stochastic."""
        B = 16
        gen = torch.Generator(device=_dev(graph))
        gen.manual_seed(42)
        sample = lead_time_module.sample(B, generator=gen)
        E = graph.num_edges
        K = graph.num_skus
        assert sample.shape in ((E, K), (B, E, K))


# ---------------------------------------------------------------------------
# Large-scale smoke test
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.performance
class TestLargeScale:
    """4096-env, 365-step episodes on GPU."""

    def test_large_rollout(self):
        """Full-scale rollout matching acceptance criteria."""
        device = "cuda:0"
        graph = compile_graph(BASELINE_CSV_DIR, device=device)

        lt_path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
        with open(lt_path) as f:
            lt_raw = yaml.safe_load(f)
        lt_config = ActualLeadTimeConfig.model_validate(lt_raw)
        lt_module = LeadTimeModule(lt_config, graph, device=device)

        demand_path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
        with open(demand_path) as f:
            demand_raw = yaml.safe_load(f)
        demand_config = ActualDemandConfig.model_validate(demand_raw)
        ds = DemandSampler(demand_config, graph, device=device)

        cost_path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
        with open(cost_path) as f:
            cost_raw = yaml.safe_load(f)
        cost_config = ObjectiveConfig.model_validate(cost_raw)
        cm = CostModule(cost_config, graph, device=device)

        pol = DynamicSSPolicy(graph)

        result = run_rollout(
            num_envs=4096,
            episode_horizon=365,
            device=device,
            graph=graph,
            policy=pol,
            cost_module=cm,
            demand_sampler=ds,
            lead_time_module=lt_module,
            num_episodes=4096,
            seeds=list(range(4096)),
        )
        assert result.num_episodes == 4096
        assert result.horizon == 365
        # Sanity: at least some cost > 0
        some_cost = result.episode_kpis[0]["total_cost"].item()
        assert some_cost > 0.0, "Expected positive costs for baseline scenario"


def _gpu_benchmark_namespace():
    import runpy
    from pathlib import Path

    return runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_gpu_simulator.py"))


def test_gpu_benchmark_matrix_keeps_scaling_work_constant():
    ns = _gpu_benchmark_namespace()
    rows = ns["workloads"]("execution")
    assert len(rows) == 16
    for scenario in ("baseline", "ts1"):
        fixed = [w for w in rows if w.scenario == scenario and not w.stochastic and w.horizon == 8]
        assert [(w.batch, w.episodes) for w in fixed] == [(1, 32), (8, 32), (32, 32), (128, 512), (512, 512)]
        assert {(w.horizon, w.stochastic) for w in rows if w.scenario == scenario and w.batch == 32} == {
            (8, False), (64, False), (8, True), (64, True),
        }
    assert len(ns["workloads"]("pipeline")) == 9
    assert len(ns["workloads"]("trajectories")) == 16


def test_gpu_benchmark_summarizes_wall_time_and_full_spread():
    ns = _gpu_benchmark_namespace()
    samples = [{"wall_seconds": t, "device_seconds": t / 2,
                "peak_allocated_bytes": 100, "peak_reserved_bytes": 200} for t in (1, 2, 3, 4, 5)]
    result = ns["summarize"](samples, 300)
    assert result["median_environment_steps_per_second"] == 100
    assert result["relative_spread"] == 4 / 3
    assert result["median_device_seconds"] == 1.5


@pytest.mark.parametrize("episodes", [2, 6])
@pytest.mark.parametrize("mode", ["legacy", "chunked", "disabled"])
def test_gpu_benchmark_trajectory_accounting_with_partial_batches(episodes, mode):
    from inventory_lab.sim.rollout import RolloutResult

    # Four allocated rows, with either a partial only batch or partial last batch.
    metadata = {"num_envs": 4, "device": "cuda:0"}
    tensors = None if mode == "disabled" else {
        "inventory": torch.empty(episodes, 5, 3, 2, dtype=torch.float32),
        "actions": torch.empty(episodes, 5, 2, dtype=torch.float32),
    }
    if mode == "chunked":
        metadata.update(trajectory_chunk_size=2, trajectory_device_buffer_bytes=256,
                        trajectory_pinned_staging_bytes=256)
    result = RolloutResult([], [], episodes, 5, 0.0, tensors, metadata)
    accounting = _gpu_benchmark_namespace()["trajectory_accounting"](result)
    host = episodes * 160 if mode != "disabled" else 0
    buffer = {"legacy": 640, "chunked": 256, "disabled": 0}[mode]
    clones = host if mode == "legacy" else 0
    concat = episodes * 120 if mode == "legacy" else 0
    assert accounting == {
        "host_result_bytes": host,
        "trajectory_device_buffer_bytes": buffer,
        "trajectory_pinned_staging_bytes": 256 if mode == "chunked" else 0,
        "trajectory_retained_clone_bytes": clones,
        "trajectory_concatenation_bytes": concat,
        "trajectory_logical_peak_bytes": buffer + clones + concat,
    }
    if mode == "legacy":
        assert metadata == {"num_envs": 4, "device": "cuda:0"}


@pytest.mark.gpu
def test_gpu_benchmark_resolves_modes_and_replays_cycles(gpu_device):
    ns = _gpu_benchmark_namespace()
    for stochastic in (False, True):
        runner = ns["Runner"](ns["Workload"]("ts1", 2, 4, 2, stochastic))
        assert runner.lt._config.mode == ("stochastic" if stochastic else "fixed")
        for complete in (False, True):
            runner.prepare()
            runner.cycle(complete)
            inventory = runner.state.inventory.clone()
            pipeline = runner.state.pipeline.clone()
            costs = runner.state.cumulative_cost.clone()
            runner.prepare()
            runner.cycle(complete)
            torch.testing.assert_close(runner.state.inventory, inventory, rtol=0, atol=0)
            torch.testing.assert_close(runner.state.pipeline, pipeline, rtol=0, atol=0)
            torch.testing.assert_close(runner.state.cumulative_cost, costs, rtol=0, atol=0)


@pytest.mark.gpu
def test_gpu_benchmark_pipeline_overrides_survive_repeated_multicycle_resets(gpu_device, monkeypatch):
    ns = _gpu_benchmark_namespace()
    from inventory_lab.sim import transition

    runner = ns["Runner"](ns["Workload"]("baseline", 2, 4, 5, depth=3))
    assert runner.matched_demand is None
    assert runner.matched_lead_times is None
    runner.prepare_matched_inputs()
    expected_demand = runner.matched_demand.clone()
    expected_lead_times = runner.matched_lead_times.clone()
    snapshots = []
    for implementation in (
        transition._advance_pipeline, ns["reference_advance_pipeline"], transition._advance_pipeline
    ):
        runner.prepare()
        torch.testing.assert_close(runner.matched_demand, expected_demand, rtol=0, atol=0)
        with monkeypatch.context() as patcher:
            patcher.setattr(transition, "_advance_pipeline", implementation)
            runner.cycle(True, matched_inputs=True)
        # Within-cycle reset must also restore the nonzero demand fixture.
        torch.testing.assert_close(runner.state.demand, expected_demand, rtol=0, atol=0)
        torch.testing.assert_close(runner.state.cumulative_demand, 5 * expected_demand, rtol=0, atol=0)
        torch.testing.assert_close(runner.matched_lead_times, expected_lead_times, rtol=0, atol=0)
        snapshots.append({key: value.clone() for key, value in vars(runner.state).items()
                          if isinstance(value, torch.Tensor)})
    torch.testing.assert_close(snapshots[0], snapshots[1], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(snapshots[0], snapshots[2], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("initial", [False, True])
def test_gpu_benchmark_pipeline_restores_determinism_on_failure(initial, monkeypatch):
    ns = _gpu_benchmark_namespace()
    scope = ns["benchmark_pipeline"].__globals__
    original = torch.are_deterministic_algorithms_enabled()
    original_warn = torch.is_deterministic_algorithms_warn_only_enabled()

    def ordinary(*args):
        assert torch.are_deterministic_algorithms_enabled() is initial
        return {}

    def paired(*args):
        assert torch.are_deterministic_algorithms_enabled()
        raise RuntimeError("paired measurement failed")

    monkeypatch.setitem(scope, "benchmark", ordinary)
    monkeypatch.setitem(scope, "_paired_pipeline", paired)
    try:
        torch.use_deterministic_algorithms(initial, warn_only=True)
        with pytest.raises(RuntimeError, match="paired measurement failed"):
            ns["benchmark_pipeline"](ns["Workload"]("baseline", 2, 2, 2, depth=3), 5)
        assert torch.are_deterministic_algorithms_enabled() is initial
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(original, warn_only=original_warn)


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("chunk", [1, 3, 20])
@pytest.mark.parametrize("fields", [None, ("lead_times", "costs", "inventory", "actions")])
def test_chunked_trajectories_match_full_recording(device, chunk, fields):
    """Partial chunks/batches, warmup and three reset cycles retain owned values."""
    components = load_scenario_components("baseline", device=device)
    kwargs = dict(
        num_envs=2, num_episodes=5, episode_horizon=7, warmup_steps=2,
        graph=components.graph, device=device, policy=DynamicSSPolicy(components.graph),
        demand_sampler=components.demand_sampler, lead_time_module=components.lead_time_module,
        cost_module=components.cost_module, initial_inventory_template=components.initial_inventory_template,
        seeds=[10, 11, 12, 13, 14], store_trajectories=True,
    )
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        reference = run_rollout(**kwargs)
        actual = run_rollout(**kwargs, trajectory_chunk_size=chunk, trajectory_fields=fields)
        full_selected = run_rollout(**kwargs, trajectory_fields=fields)
        assert actual.trajectories is not None and reference.trajectories is not None
        expected_fields = tuple(name for name in reference.trajectories if fields is None or name in fields)
        assert tuple(actual.trajectories) == expected_fields
        saved = {name: value.clone() for name, value in actual.trajectories.items()}
        # Additional rollout and buffer reuse cannot alter returned CPU tensors.
        run_rollout(**kwargs, trajectory_chunk_size=1)
        assert reference.trajectories["actions"].abs().sum() > 0
        assert reference.trajectories["costs"].abs().sum() > 0
        for name, value in actual.trajectories.items():
            assert value.device.type == "cpu" and value.dtype == torch.float32
            torch.testing.assert_close(value, reference.trajectories[name], rtol=0, atol=0)
            torch.testing.assert_close(value, full_selected.trajectories[name], rtol=0, atol=0)
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
        for expected, observed in zip(reference.episode_kpis, actual.episode_kpis, strict=True):
            for name in expected:
                torch.testing.assert_close(observed[name], expected[name], rtol=0, atol=0)
        assert actual.episode_seeds == reference.episode_seeds
        assert actual.metadata["random_stream_seeds"] == reference.metadata["random_stream_seeds"]
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.mark.parametrize("fields,chunk,store", [
    ((), None, True), (("inventory", "inventory"), None, True),
    (("unknown",), None, True), (("inventory",), None, False),
    (None, 2, False), (None, 0, True), (None, -1, True),
    (None, True, True), (None, 1.5, True), ("inventory", None, True),
])
def test_trajectory_options_reject_invalid_inputs_before_allocation(fields, chunk, store):
    with pytest.raises(ValueError, match="trajectory"):
        run_rollout(num_envs=1, num_episodes=1, episode_horizon=1, device="cpu",
                    graph=None, policy=None, cost_module=None, demand_sampler=None, lead_time_module=None,
                    store_trajectories=store, trajectory_fields=fields, trajectory_chunk_size=chunk)


@pytest.mark.parametrize("device", _available_devices())
def test_recorder_storage_is_bounded_and_float32(device):
    from inventory_lab.sim._trajectory import TrajectoryRecorder

    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        records = [TrajectoryRecorder({"inventory": (3, 2)}, 2, horizon, episodes,
                                      torch.device(device), 3)
                   for horizon, episodes in ((7, 5), (70, 50))]
        assert records[0].device_storage_bytes == records[1].device_storage_bytes
        assert records[0].pinned_storage_bytes == records[1].pinned_storage_bytes
        for recorder in records:
            assert recorder.outputs["inventory"].dtype == torch.float32
            assert recorder.outputs["inventory"].device.type == "cpu"
            assert recorder.buffers["inventory"].dtype == torch.float32
            for period in range(7):
                recorder.record("inventory", period, torch.full((2, 3, 2), period, device=device))
                recorder.boundary(period, 0, 2)
            # First two full chunks have been completed; read CPU without a sync.
            for period in range(6):
                torch.testing.assert_close(recorder.outputs["inventory"][:2, period],
                                           torch.full((2, 3, 2), period, dtype=torch.float32), rtol=0, atol=0)
    finally:
        torch.set_default_dtype(old)


def test_chunked_recorder_does_not_retain_action_autograd_graph():
    from inventory_lab.sim._trajectory import TrajectoryRecorder

    recorder = TrajectoryRecorder({"actions": (2,)}, 1, 2, 1, torch.device("cpu"), 1)
    actions = torch.ones(1, 2, requires_grad=True) * 2
    for period in range(2):
        recorder.record("actions", period, actions)
        recorder.boundary(period, 0, 1)
    output = recorder.finish()["actions"]
    assert output.grad_fn is None
    torch.testing.assert_close(output, torch.full((1, 2, 2), 2.0))
