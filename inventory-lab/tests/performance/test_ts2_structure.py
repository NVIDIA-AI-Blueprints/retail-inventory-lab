"""Tests for the test_structure_2 scaled network.

Covers the maintained TS2 scale scenario:
- Graph compilation succeeds with the planned (N, E, K, |F|, N_ret).
- Plants reuse NODE_TYPE_WAREHOUSE. Plants and DCs are excluded from
  retailer_mask and supplier_mask.
- The path-loaded ts2 scenario bundle resolves demand, lead-time, and cost
  components against the compiled graph.
- The (s,S) baseline batched rollout completes on CPU at smoke num_envs.

The tests intentionally exercise the full ts2 dimensions so any future
graph-compiler / scenario-loader regression breaks here. The maintained
fixtures and rollout are explicitly CPU-only.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.config import ScenarioReference, load_scenario_components
from inventory_lab.config.policy import DynamicSSPolicyConfig
from inventory_lab.graph.types import (
    NODE_TYPE_DC,
    NODE_TYPE_RETAILER,
    NODE_TYPE_SUPPLIER,
    NODE_TYPE_WAREHOUSE,
)
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim.rollout import RolloutResult, run_rollout

# NOTE: Smoke marker is applied per-class so heavy classes are not promoted
# into ``pytest -m smoke``. Smoke selection covers structure, config loading,
# and short rollout checks; the heavier PPO acceptance regression stays opt-in
# via ``pytest -m regression`` or the full suite.

TS2_SCENARIO_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "scenarios" / "ts2"

# CPU smoke num_envs / horizon — deliberately small enough for routine tests.
SMOKE_B = 16
SMOKE_T = 10

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dev(graph) -> torch.device:
    return graph.node_types.device


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenario_components():
    return load_scenario_components(
        ScenarioReference(path="ts2"),
        workspace_root=TS2_SCENARIO_DIR.parent,
        device="cpu",
    )


@pytest.fixture
def graph(scenario_components):
    return scenario_components.graph


@pytest.fixture
def lead_time_module(scenario_components):
    return scenario_components.lead_time_module


@pytest.fixture
def demand_sampler(scenario_components):
    return scenario_components.demand_sampler


@pytest.fixture
def cost_module(scenario_components):
    return scenario_components.cost_module


@pytest.fixture
def ss_config():
    return DynamicSSPolicyConfig(kind="dynamic_ss_policy")


@pytest.fixture
def policy(ss_config, graph) -> DynamicSSPolicy:
    assert ss_config.kind == "dynamic_ss_policy"
    return DynamicSSPolicy(graph)


# ---------------------------------------------------------------------------
# Graph compilation and dimension tests
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestGraphDimensions:
    """ts2 compiled graph reports the planned (N, E, K, |F|, N_ret)."""

    def test_dimensions_match_plan(self, graph, ts2_scenario_dims):
        assert graph.num_nodes == ts2_scenario_dims["N"]
        assert graph.num_edges == ts2_scenario_dims["E"]
        assert graph.num_skus == ts2_scenario_dims["K"]
        assert graph.num_actions == ts2_scenario_dims["F"]
        assert graph.retailer_mask.sum().item() == ts2_scenario_dims["N_ret"]

    def test_l_max_matches_lead_time_yaml(self, lead_time_module, ts2_scenario_dims):
        assert lead_time_module.L_max == ts2_scenario_dims["L_max"]


@pytest.mark.smoke
class TestNodeTypes:
    """Plants reuse NODE_TYPE_WAREHOUSE (no NODE_TYPE_PLANT introduced).

    This test pins the modeling decision that plants reuse WAREHOUSE rather
    than introducing a separate NODE_TYPE_PLANT.
    """

    def test_supplier_node_type(self, graph):
        # Tensor index 0 is supplier_0 (node_id=1, sorted first).
        assert graph.node_types[0].item() == NODE_TYPE_SUPPLIER

    def test_plants_and_warehouses_share_warehouse_type(self, graph):
        # Tensor indices 1..9 cover the 3 plants + 6 regional warehouses.
        for idx in range(1, 10):
            assert graph.node_types[idx].item() == NODE_TYPE_WAREHOUSE

    def test_dc_nodes_have_dc_type(self, graph):
        # Tensor indices 10..21 cover the 12 DCs.
        for idx in range(10, 22):
            assert graph.node_types[idx].item() == NODE_TYPE_DC

    def test_retailer_nodes_have_retailer_type(self, graph):
        # Tensor indices 22..81 cover the 60 retailers.
        for idx in range(22, 82):
            assert graph.node_types[idx].item() == NODE_TYPE_RETAILER

    def test_dc_nodes_excluded_from_retailer_mask(self, graph):
        for idx in range(10, 22):
            assert graph.retailer_mask[idx].item() is False

    def test_warehouse_nodes_excluded_from_retailer_mask(self, graph):
        for idx in range(1, 10):
            assert graph.retailer_mask[idx].item() is False

    def test_supplier_excluded_from_retailer_mask(self, graph):
        assert graph.retailer_mask[0].item() is False

    def test_dc_nodes_excluded_from_supplier_mask(self, graph):
        for idx in range(10, 22):
            assert graph.supplier_mask[idx].item() is False

    def test_warehouse_nodes_excluded_from_supplier_mask(self, graph):
        for idx in range(1, 10):
            assert graph.supplier_mask[idx].item() is False

    def test_supplier_mask_count(self, graph):
        assert graph.supplier_mask.sum().item() == 1


@pytest.mark.smoke
class TestEdgeTopology:
    """Edge topology — tier-by-tier sanity checks."""

    def test_inbound_supplier_to_plants(self, graph):
        """E-1, E-2, E-3: supplier -> 3 plants (warehouse_0..warehouse_2 by
        compiler-canonical naming)."""
        for eid, plant_idx in [("E-1", 1), ("E-2", 2), ("E-3", 3)]:
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_src[idx].item() == 0  # supplier
            assert graph.edge_dst[idx].item() == plant_idx

    def test_total_edges(self, graph, ts2_scenario_dims):
        assert graph.num_edges == ts2_scenario_dims["E"]

    def test_secondary_edges_have_higher_priority_rank(self, graph):
        """Cross-region T2->T3 (E-10..E-15) and lateral transfers carry
        priority_rank > 1 so the (s,S) policy routes via primaries first."""
        secondary_eids = [f"E-{i}" for i in range(10, 16)]
        for eid in secondary_eids:
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_priority[idx].item() > 1


@pytest.mark.smoke
class TestSKUEligibility:
    """SKU eligibility — broad shape + targeted spot checks."""

    def test_edge_sku_mask_shape(self, graph, ts2_scenario_dims):
        assert graph.edge_sku_mask.shape == (ts2_scenario_dims["E"], ts2_scenario_dims["K"])

    def test_total_eligible_pairs(self, graph, ts2_scenario_dims):
        assert graph.num_actions == ts2_scenario_dims["F"]

    def test_core_skus_eligible_on_supplier_to_plants(self, graph):
        """Core SKUs (1001-1040) flow on every supplier->plant edge."""
        for eid in ("E-1", "E-2", "E-3"):
            e_idx = graph.edge_id_to_idx[eid]
            for sku_id in range(1001, 1041):
                k_idx = graph.sku_id_to_idx[sku_id]
                assert graph.edge_sku_mask[e_idx, k_idx].item(), (
                    f"core SKU {sku_id} missing from {eid}"
                )

    def test_regional_a_skus_isolated_from_region_30(self, graph):
        """Regional A SKUs (1041-1080) belong to region 10. They must not
        appear on a region-30 primary delivery edge (warehouse_4 -> dc_8 =
        E-24)."""
        e_idx = graph.edge_id_to_idx["E-24"]
        for sku_id in range(1041, 1081):
            k_idx = graph.sku_id_to_idx[sku_id]
            assert not graph.edge_sku_mask[e_idx, k_idx].item(), (
                f"regional A SKU {sku_id} should not flow on E-24 (region 30 primary)"
            )


# ---------------------------------------------------------------------------
# Config loading tests
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestConfigLoading:
    """All ts2 companion YAMLs load and produce shape-correct modules."""

    def test_cost_holding_shape(self, cost_module, graph):
        assert cost_module.holding_costs.shape == (graph.num_nodes, graph.num_skus)

    def test_dc_holding_cost_nonzero(self, cost_module):
        # DC nodes (idx 10..21) have positive holding cost (0.75 per ts2_costs).
        for idx in range(10, 22):
            assert cost_module.holding_costs[idx].max().item() > 0

    def test_demand_shape(self, demand_sampler, graph):
        N_ret = int(graph.retailer_mask.sum().item())
        assert demand_sampler.mu.shape == (N_ret, graph.num_skus)
        assert demand_sampler.sigma.shape == (N_ret, graph.num_skus)

    def test_dynamic_policy_config_is_strict(self, ss_config):
        assert ss_config.model_dump() == {"kind": "dynamic_ss_policy"}


# ---------------------------------------------------------------------------
# Batched (s,S) baseline rollout
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestRolloutSmoke:
    """A short batched (s,S) rollout completes on the ts2 scaled network."""

    def test_small_rollout_outputs_valid(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        result = run_rollout(
            num_envs=SMOKE_B,
            episode_horizon=SMOKE_T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=SMOKE_B,
            seeds=list(range(SMOKE_B)),
        )
        assert isinstance(result, RolloutResult)
        assert result.num_episodes == SMOKE_B
        assert result.horizon == SMOKE_T
        expected_keys = {"fill_rate", "total_cost", "cost_by_component", "service_level"}
        for ep_kpis in result.episode_kpis:
            assert expected_keys.issubset(ep_kpis.keys())
            cost_by_comp = ep_kpis["cost_by_component"]
            assert cost_by_comp.shape[-1] == 5
            assert torch.isfinite(cost_by_comp).all()
