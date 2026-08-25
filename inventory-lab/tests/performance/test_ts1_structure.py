"""Tests for the test_structure_1 scaled network.

Covers:
- Graph compilation and dimension assertions (N, E, K, |F|, N_ret)
- DC nodes get NODE_TYPE_DC in node_types tensor
- DC nodes excluded from retailer_mask and supplier_mask
- Edge topology validation (correct sources and destinations)
- Short batched rollout smoke test on the new structure
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable
from pathlib import Path

import pytest
import torch
import yaml
from torch.autograd.profiler_util import FunctionEvent

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, load_scenario_components
from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.policy import DynamicSSPolicyConfig
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import (
    NODE_TYPE_DC,
    NODE_TYPE_RETAILER,
    NODE_TYPE_SUPPLIER,
    NODE_TYPE_WAREHOUSE,
)
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import SimState

# NOTE: Smoke marker is applied per-class below rather than module-wide so the
# heavy ``TestTS1LargeScale`` performance/slow test is not auto-promoted into
# ``pytest -m smoke``. Smoke selection covers the lightweight structure,
# rollout, and GPU smoke classes; large-scale stress tests stay opt-in via
# ``pytest -m performance`` or ``pytest -m slow``.

TS1_NETWORK_DIR = Path(__file__).resolve().parents[2] / "src" / "scenarios" / "ts1" / "graph"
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
    """Reject CUDA synchronization and device-to-host copies in one range."""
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=_available_devices(), ids=lambda d: d.replace(":", ""))
def graph(request):
    return compile_graph(TS1_NETWORK_DIR, device=request.param)


@pytest.fixture
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "ts1_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ObjectiveConfig.model_validate(raw)
    return CostModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def ss_config():
    path = CONFIGS_DIR / "policies" / "ss_policy_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return DynamicSSPolicyConfig.model_validate(raw)


@pytest.fixture
def policy(ss_config, graph) -> DynamicSSPolicy:
    assert ss_config.kind == "dynamic_ss_policy"
    return DynamicSSPolicy(graph)


# ---------------------------------------------------------------------------
# Graph compilation and dimension tests
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestGraphDimensions:
    """Verify compiled graph dimensions match expected values."""

    def test_num_nodes(self, graph):
        assert graph.num_nodes == 18

    def test_num_edges(self, graph):
        assert graph.num_edges == 25

    def test_num_skus(self, graph):
        assert graph.num_skus == 40

    def test_num_actions(self, graph):
        assert graph.num_actions == 378

    def test_num_retailers(self, graph):
        assert graph.retailer_mask.sum().item() == 12


@pytest.mark.smoke
class TestNodeTypes:
    """Verify DC node type is correctly assigned."""

    def test_dc_nodes_have_correct_type(self, graph):
        """DC nodes (indices 3, 4, 5) should have NODE_TYPE_DC."""
        dc_indices = [3, 4, 5]
        for idx in dc_indices:
            assert graph.node_types[idx].item() == NODE_TYPE_DC

    def test_dc_nodes_excluded_from_retailer_mask(self, graph):
        dc_indices = [3, 4, 5]
        for idx in dc_indices:
            assert graph.retailer_mask[idx].item() is False

    def test_dc_nodes_excluded_from_supplier_mask(self, graph):
        dc_indices = [3, 4, 5]
        for idx in dc_indices:
            assert graph.supplier_mask[idx].item() is False

    def test_supplier_node_type(self, graph):
        assert graph.node_types[0].item() == NODE_TYPE_SUPPLIER

    def test_warehouse_node_types(self, graph):
        for idx in [1, 2]:
            assert graph.node_types[idx].item() == NODE_TYPE_WAREHOUSE

    def test_retailer_node_types(self, graph):
        for idx in range(6, 18):
            assert graph.node_types[idx].item() == NODE_TYPE_RETAILER

    def test_supplier_mask_count(self, graph):
        assert graph.supplier_mask.sum().item() == 1

    def test_retailer_mask_count(self, graph):
        assert graph.retailer_mask.sum().item() == 12


@pytest.mark.smoke
class TestEdgeTopology:
    """Verify edge sources, destinations, and lane types."""

    def test_inbound_edges(self, graph):
        """E-1 and E-2: supplier_0 -> warehouse_0, warehouse_1."""
        # E-1: node 1 -> node 2 (tensor idx 0 -> 1)
        e1_idx = graph.edge_id_to_idx["E-1"]
        assert graph.edge_src[e1_idx].item() == 0  # supplier_0
        assert graph.edge_dst[e1_idx].item() == 1  # warehouse_0

        # E-2: node 1 -> node 3 (tensor idx 0 -> 2)
        e2_idx = graph.edge_id_to_idx["E-2"]
        assert graph.edge_src[e2_idx].item() == 0  # supplier_0
        assert graph.edge_dst[e2_idx].item() == 2  # warehouse_1

    def test_warehouse_to_dc_edges(self, graph):
        """E-3 through E-7: warehouse -> DC connections."""
        expected = {
            "E-3": (1, 3),  # wh0 -> dc0
            "E-4": (1, 5),  # wh0 -> dc2
            "E-5": (2, 4),  # wh1 -> dc1
            "E-6": (2, 5),  # wh1 -> dc2
            "E-7": (2, 3),  # wh1 -> dc0 (secondary)
        }
        for eid, (src, dst) in expected.items():
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_src[idx].item() == src, f"{eid} src mismatch"
            assert graph.edge_dst[idx].item() == dst, f"{eid} dst mismatch"

    def test_primary_dc_to_retailer_edges(self, graph):
        """E-8 through E-19: primary DC -> retailer edges."""
        # dc_0 (idx 3) -> retailers 0-3 (idx 6-9)
        for i, eid in enumerate(["E-8", "E-9", "E-10", "E-11"]):
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_src[idx].item() == 3, f"{eid} src"
            assert graph.edge_dst[idx].item() == 6 + i, f"{eid} dst"

        # dc_1 (idx 4) -> retailers 4-7 (idx 10-13)
        for i, eid in enumerate(["E-12", "E-13", "E-14", "E-15"]):
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_src[idx].item() == 4, f"{eid} src"
            assert graph.edge_dst[idx].item() == 10 + i, f"{eid} dst"

        # dc_2 (idx 5) -> retailers 8-11 (idx 14-17)
        for i, eid in enumerate(["E-16", "E-17", "E-18", "E-19"]):
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_src[idx].item() == 5, f"{eid} src"
            assert graph.edge_dst[idx].item() == 14 + i, f"{eid} dst"

    def test_secondary_dc_to_retailer_edges(self, graph):
        """E-20 through E-25: secondary cross-region DC -> retailer edges."""
        expected = {
            "E-20": (3, 10),  # dc0 -> retailer_4
            "E-21": (3, 14),  # dc0 -> retailer_8
            "E-22": (4, 6),  # dc1 -> retailer_0
            "E-23": (4, 14),  # dc1 -> retailer_8
            "E-24": (5, 9),  # dc2 -> retailer_3
            "E-25": (5, 13),  # dc2 -> retailer_7
        }
        for eid, (src, dst) in expected.items():
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_src[idx].item() == src, f"{eid} src mismatch"
            assert graph.edge_dst[idx].item() == dst, f"{eid} dst mismatch"

    def test_secondary_edges_have_higher_priority_rank(self, graph):
        """Secondary edges should have priority_rank > 1."""
        secondary_eids = ["E-7", "E-20", "E-21", "E-22", "E-23", "E-24", "E-25"]
        for eid in secondary_eids:
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_priority[idx].item() > 1, f"{eid} should be secondary"

    def test_total_edge_count(self, graph):
        assert graph.num_edges == 25


@pytest.mark.smoke
class TestSKUEligibility:
    """Verify SKU eligibility on edges."""

    def test_edge_sku_mask_shape(self, graph):
        assert graph.edge_sku_mask.shape == (25, 40)

    def test_core_skus_on_inbound_edges(self, graph):
        """Core SKUs (1001-1010) should be eligible on both inbound edges."""
        for eid in ["E-1", "E-2"]:
            idx = graph.edge_id_to_idx[eid]
            for sku_id in range(1001, 1011):
                sku_idx = graph.sku_id_to_idx[sku_id]
                assert graph.edge_sku_mask[idx, sku_idx].item(), (
                    f"Core SKU {sku_id} should be eligible on {eid}"
                )

    def test_regional_skus_follow_region_rules(self, graph):
        """Region A SKUs should not appear on wh1->dc1 (E-5) since dc1 doesn't stock them."""
        e5_idx = graph.edge_id_to_idx["E-5"]
        for sku_id in range(1011, 1021):  # Region A
            sku_idx = graph.sku_id_to_idx[sku_id]
            assert not graph.edge_sku_mask[e5_idx, sku_idx].item(), (
                f"Region A SKU {sku_id} should not be eligible on E-5 (wh1->dc1)"
            )

    def test_total_eligible_pairs(self, graph):
        assert graph.num_actions == 378

    def test_every_action_lies_on_a_supplier_to_demand_path(self, graph):
        """Every TS1 action must be both supply-reachable and demand-useful."""
        configured_demand = load_scenario_components("ts1", device="cpu").demand_sampler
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
            for node_idx in graph.supplier_mask.detach()
            .cpu()
            .nonzero(as_tuple=False)
            .flatten()
            .tolist()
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
            for retailer_idx, sku_idx in (configured_demand.mu > 0).nonzero(
                as_tuple=False
            ).tolist()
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


# ---------------------------------------------------------------------------
# Config loading tests
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestConfigLoading:
    """Verify all ts1 configs load without error."""

    def test_cost_holding_shape(self, cost_module, graph):
        assert cost_module.holding_costs.shape == (graph.num_nodes, graph.num_skus)

    def test_dc_holding_cost_nonzero(self, cost_module, graph):
        """DC nodes should have positive holding cost (0.75)."""
        dc_indices = [3, 4, 5]
        for idx in dc_indices:
            # At least some SKUs at DC should have nonzero holding cost
            assert cost_module.holding_costs[idx].max().item() > 0


# ---------------------------------------------------------------------------
# Batched rollout smoke test
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestRolloutSmoke:
    """Verify batched rollout completes on the scaled network."""

    def test_small_rollout_completes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """32-env rollout of 10-step episodes completes on ts1."""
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
    def test_ts1_deterministic_replay(self, graph, demand_sampler, lead_time_module, cost_module):
        """Same-seed transition.step trajectories on TS1 produce identical state."""
        from inventory_lab.sim.policy_inputs import resolve_policy_inputs
        from inventory_lab.sim.state import SimState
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
                msg=lambda m, t=t: f"TS1 trajectories differ at step {t}: {m}",
            )

    @pytest.mark.regression
    def test_ts1_rollout_reproducible(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Same-seed TS1 rollouts produce identical KPIs (regression lock)."""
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


# ---------------------------------------------------------------------------
# GPU-marked TS1 smoke test (selectable via pytest -m gpu)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.smoke
class TestTS1GpuSmoke:
    """GPU-only TS1 rollout smoke test, selectable via ``pytest -m gpu``."""

    def test_gpu_rollout(self, gpu_device):
        """Short GPU rollout on the scaled network."""
        graph = compile_graph(TS1_NETWORK_DIR, device=gpu_device)
        path = CONFIGS_DIR / "policies" / "ss_policy_ts1.yaml"
        with open(path) as f:
            raw = yaml.safe_load(f)
        DynamicSSPolicyConfig.model_validate(raw)
        policy = DynamicSSPolicy(graph)

        lt_raw = yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed_ts1.yaml").open())
        lt_mod = LeadTimeModule(ActualLeadTimeConfig.model_validate(lt_raw), graph, device=gpu_device)
        dm_raw = yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid_ts1.yaml").open())
        dm_mod = DemandSampler(ActualDemandConfig.model_validate(dm_raw), graph, device=gpu_device)
        c_raw = yaml.safe_load((CONFIGS_DIR / "costs" / "ts1_costs.yaml").open())
        c_mod = CostModule(ObjectiveConfig.model_validate(c_raw), graph, device=gpu_device)

        result = run_rollout(
            num_envs=16,
            episode_horizon=10,
            device=gpu_device,
            graph=graph,
            policy=policy,
            cost_module=c_mod,
            demand_sampler=dm_mod,
            lead_time_module=lt_mod,
            num_episodes=16,
            seeds=list(range(16)),
        )
        assert isinstance(result, RolloutResult)
        assert result.num_episodes == 16


@pytest.mark.gpu
@pytest.mark.performance
def test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h(
    gpu_device,
) -> None:
    components = load_scenario_components("ts1", device=gpu_device)
    policy = DynamicSSPolicy(components.graph)
    state = SimState.zeros(
        32,
        components.graph,
        components.lead_time_module.L_max,
        gpu_device,
    )
    for _ in range(3):
        resolve_policy_inputs(
            state,
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )
        policy(state)
    torch.cuda.synchronize()

    range_name = "configured_resolver_dynamic_ss"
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
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )
        policy(state)
    _assert_profile_range_has_no_sync_or_d2h(profiler.events(), range_name)


@pytest.mark.gpu
@pytest.mark.performance
class TestTS1MonteCarloScaling:
    """Synchronized fixed-workload CUDA scaling regression."""

    def test_dynamic_ss_monte_carlo_batch_scaling(self, gpu_device):
        components = load_scenario_components("ts1", device=gpu_device)
        policy = DynamicSSPolicy(components.graph)
        protocol = EvaluationProtocol(
            num_episodes=32,
            episode_seeds=list(range(32)),
            metrics=["total_cost"],
        )
        measurements: dict[int, dict[str, float | int]] = {}

        for batch_size in (1, 8, 32):
            runtime = RuntimeConfig(device=gpu_device, num_envs=batch_size)
            kwargs = {
                "scenario_components": components,
                "policy": policy,
                "runtime": runtime,
                "evaluation_protocol": protocol,
                "horizon": 64,
                "store_trajectories": False,
                "retain_rollout_results": False,
                "include_node_sku_records": False,
            }

            # One untimed warm-up establishes kernels and allocator state.
            warm = run_scenario_evaluation(**kwargs)
            expected_groups = [batch_size] * (32 // batch_size)
            assert warm.metadata["rollout_batch_sizes"] == expected_groups

            throughputs: list[float] = []
            peak_bytes: list[int] = []
            for _ in range(5):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                result = run_scenario_evaluation(**kwargs)
                end.record()
                end.synchronize()
                elapsed_seconds = start.elapsed_time(end) / 1_000.0
                throughputs.append((32 * 64) / elapsed_seconds)
                peak_bytes.append(torch.cuda.max_memory_allocated())
                assert result.metadata["rollout_batch_sizes"] == expected_groups

            measurements[batch_size] = {
                "median_environment_steps_per_second": statistics.median(throughputs),
                "peak_allocated_cuda_bytes": max(peak_bytes),
            }

        baseline = float(measurements[1]["median_environment_steps_per_second"])
        for batch_size in (1, 8, 32):
            measurements[batch_size]["speedup_vs_batch_1"] = (
                float(measurements[batch_size]["median_environment_steps_per_second"])
                / baseline
            )

        assert float(measurements[8]["median_environment_steps_per_second"]) >= baseline
        assert float(measurements[32]["median_environment_steps_per_second"]) >= float(
            measurements[8]["median_environment_steps_per_second"]
        )
        assert float(measurements[32]["speedup_vs_batch_1"]) >= 1.25
        print(json.dumps(measurements, sort_keys=True))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.performance
class TestTS1LargeScale:
    """Large-scale TS1 GPU rollout stress test (memory / kernel surface)."""

    def test_large_rollout(self, gpu_device):
        graph = compile_graph(TS1_NETWORK_DIR, device=gpu_device)
        DynamicSSPolicyConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "policies" / "ss_policy_ts1.yaml").open())
        )
        policy = DynamicSSPolicy(graph)
        lt_mod = LeadTimeModule(
            ActualLeadTimeConfig.model_validate(
                yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed_ts1.yaml").open())
            ),
            graph,
            device=gpu_device,
        )
        dm_mod = DemandSampler(
            ActualDemandConfig.model_validate(
                yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid_ts1.yaml").open())
            ),
            graph,
            device=gpu_device,
        )
        c_mod = CostModule(
            ObjectiveConfig.model_validate(
                yaml.safe_load((CONFIGS_DIR / "costs" / "ts1_costs.yaml").open())
            ),
            graph,
            device=gpu_device,
        )
        # Smaller (B, T) than baseline TestLargeScale — TS1 per-env tensor
        # footprint is ~20-30x baseline, so 1024 x 90 keeps the test within
        # a single H100 budget while still exercising the scaled (N, E, K, |F|)
        # dimensions.
        result = run_rollout(
            num_envs=1024,
            episode_horizon=90,
            device=gpu_device,
            graph=graph,
            policy=policy,
            cost_module=c_mod,
            demand_sampler=dm_mod,
            lead_time_module=lt_mod,
            num_episodes=1024,
            seeds=list(range(1024)),
        )
        assert result.num_episodes == 1024
        assert result.horizon == 90
        assert result.episode_kpis[0]["total_cost"].item() > 0.0
