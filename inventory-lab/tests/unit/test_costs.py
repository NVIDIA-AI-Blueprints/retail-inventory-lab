# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the cost module (inventory_lab/sim/costs.py).

Acceptance criteria:
- Decomposed costs match hand-computed values on a toy 2-node scenario.
- Reward = negative total cost.

Cost formula (A.6):
  c_hold  = sum_{n,k}  h[n,k]  * I[n,k]
  c_lost  = sum_{n,k}  p[n,k]  * lost[n,k]   (retailers only)
  c_fixed = sum_{e,k}  K_e      * 1[a_bar[e,k] > 0]
  c_var   = sum_{e,k}  c_v[e,k] * a_bar[e,k]
  c_ship  = sum_{e,k}  c_s[e,k] * a_bar[e,k]

  K_e     = graph.edge_fixed_costs[e] + config.fixed_order_cost[dst_name]
  c_v     = config.variable_order_cost.default_per_unit
  c_s     = graph.edge_costs[e,k] + config.shipping_cost.default_per_unit
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import (
    COL_FIXED,
    COL_HOLDING,
    COL_LOST,
    COL_SHIP,
    COL_VAR,
    CostModule,
    CostParameters,
)

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"


# ---------------------------------------------------------------------------
# Device parametrization
# ---------------------------------------------------------------------------


def _dev(graph) -> torch.device:
    return graph.node_types.device


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def graph(device):
    return compile_graph(BASELINE_CSV_DIR, device=device)


@pytest.fixture(scope="module")
def cost_config():
    path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ObjectiveConfig.model_validate(raw)


@pytest.fixture(scope="module")
def cost_module(cost_config, graph):
    return CostModule(cost_config, graph, device=str(_dev(graph)))


# ---------------------------------------------------------------------------
# Parameter tensor shapes and values
# ---------------------------------------------------------------------------


class TestCostParameterTensors:
    def test_holding_cost_shape(self, cost_module, graph):
        assert cost_module.holding_costs.shape == (graph.num_nodes, graph.num_skus)

    def test_lost_sales_penalty_shape(self, cost_module, graph):
        N_ret = int(graph.retailer_mask.sum().item())
        assert cost_module.lost_sales_penalties.shape == (N_ret, graph.num_skus)

    def test_fixed_cost_shape(self, cost_module, graph):
        assert cost_module.fixed_costs_per_edge.shape == (graph.num_edges,)

    def test_variable_cost_shape(self, cost_module, graph):
        assert cost_module.variable_costs.shape == (graph.num_edges, graph.num_skus)

    def test_shipping_cost_shape(self, cost_module, graph):
        assert cost_module.shipping_costs.shape == (graph.num_edges, graph.num_skus)

    def test_holding_cost_supplier_zero(self, cost_module, graph):
        """Supplier holding cost must be zero (infinite stock, no holding cost)."""
        supplier_h = cost_module.holding_costs[graph.supplier_mask, :]
        assert (supplier_h == 0.0).all()

    def test_holding_cost_warehouse_positive(self, cost_module, graph):
        """Warehouse holding cost must be positive."""
        wh_mask = graph.node_types == 1  # warehouse
        wh_h = cost_module.holding_costs[wh_mask, :]
        assert (wh_h > 0.0).all()

    def test_holding_cost_retailer_positive(self, cost_module, graph):
        """Retailer holding cost must be positive."""
        ret_h = cost_module.holding_costs[graph.retailer_mask, :]
        assert (ret_h > 0.0).all()

    def test_lost_sales_penalty_positive(self, cost_module):
        """Lost-sales penalty must be positive for all retailers."""
        assert (cost_module.lost_sales_penalties > 0.0).all()

    def test_variable_cost_ineligible_zero(self, cost_module, graph):
        """Variable cost must be zero for ineligible (e,k) pairs."""
        ineligible = ~graph.edge_sku_mask
        assert (cost_module.variable_costs[ineligible] == 0.0).all()

    def test_shipping_cost_ineligible_zero(self, cost_module, graph):
        """Shipping cost must be zero for ineligible (e,k) pairs."""
        ineligible = ~graph.edge_sku_mask
        assert (cost_module.shipping_costs[ineligible] == 0.0).all()

    def test_fixed_cost_includes_both_sources(self, cost_module, graph):
        """K_e combines edge_fixed_costs from the graph and config.fixed_order_cost at dst.
        Both sources must contribute (positive total for edges with non-zero config).
        """
        e3_idx = graph.edge_id_to_idx["E-3"]
        k_e3 = cost_module.fixed_costs_per_edge[e3_idx].item()
        edge_compiled = graph.edge_fixed_costs[e3_idx].item()
        assert k_e3 >= edge_compiled, f"Total fixed cost {k_e3} should be >= compiled edge cost {edge_compiled}"

    @pytest.mark.parametrize(
        "field_name",
        [
            "holding_cost",
            "lost_sales_penalty",
            "fixed_order_cost",
            "variable_order_cost",
            "shipping_cost",
        ],
    )
    @pytest.mark.parametrize(
        "value",
        [float("nan"), float("inf"), float("-inf"), 1e100],
    )
    def test_objective_rates_reject_nonexecutable_float32_values(self, cost_config, field_name, value):
        raw = cost_config.model_dump()
        if field_name in {
            "holding_cost",
            "lost_sales_penalty",
            "fixed_order_cost",
        }:
            first_key = next(iter(raw[field_name]))
            if field_name == "fixed_order_cost":
                raw[field_name][first_key] = value
            else:
                raw[field_name][first_key]["default"] = value
        else:
            raw[field_name]["default_per_unit"] = value

        with pytest.raises(ValidationError, match="finite float32"):
            ObjectiveConfig.model_validate(raw)

    @pytest.mark.parametrize(
        "field_name",
        [
            "holding_cost",
            "lost_sales_penalty",
            "fixed_order_cost",
            "variable_order_cost",
            "shipping_cost",
        ],
    )
    def test_objective_rates_preserve_nonnegative_sign_rule(self, cost_config, field_name):
        raw = cost_config.model_dump()
        if field_name in {
            "holding_cost",
            "lost_sales_penalty",
            "fixed_order_cost",
        }:
            first_key = next(iter(raw[field_name]))
            if field_name == "fixed_order_cost":
                raw[field_name][first_key] = -1.0
            else:
                raw[field_name][first_key]["default"] = -1.0
        else:
            raw[field_name]["default_per_unit"] = -1.0

        with pytest.raises(ValidationError, match="non-negative"):
            ObjectiveConfig.model_validate(raw)

    @pytest.mark.parametrize("field_name", ["fixed_order_cost", "shipping_cost"])
    def test_graph_config_sum_overflow_is_rejected(self, cost_config, graph, field_name):
        raw = cost_config.model_dump()
        float32_max = float.fromhex("0x1.fffffep127")
        if field_name == "fixed_order_cost":
            raw[field_name]["retailer_0"] = float32_max
            combined_graph = replace(
                graph,
                edge_fixed_costs=torch.full_like(graph.edge_fixed_costs, float32_max),
            )
        else:
            raw[field_name]["default_per_unit"] = float32_max
            combined_graph = replace(
                graph,
                edge_costs=torch.full_like(graph.edge_costs, float32_max),
            )
        config = ObjectiveConfig.model_validate(raw)

        with pytest.raises(ValueError, match="configured costs"):
            CostModule(config, combined_graph, device=str(_dev(graph)))


# ---------------------------------------------------------------------------
# Component 0: Holding cost
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field_name", ["holding_cost", "lost_sales_penalty"])
@pytest.mark.parametrize("rates", [2.0, {}, {1001: 2.0}, {"per_sku": {1001: 2.0}}])
def test_sku_costs_require_an_explicit_default(cost_config, field_name, rates):
    raw = cost_config.model_dump()
    raw[field_name]["retailer_0"] = rates
    with pytest.raises(ValidationError):
        ObjectiveConfig.model_validate(raw)


@pytest.mark.parametrize("field_name", ["holding_cost", "lost_sales_penalty"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), 1e100])
def test_sku_cost_overrides_require_executable_rates(cost_config, field_name, value):
    raw = cost_config.model_dump()
    raw[field_name]["retailer_0"]["per_sku"] = {1001: value}
    with pytest.raises(ValidationError):
        ObjectiveConfig.model_validate(raw)


def test_distinct_sku_rates_resolve_by_id_and_charge_native_costs(graph):
    # Nonconsecutive IDs whose tensor order differs from numeric SKU order.
    sku_ids = [2001 + 17 * index for index in reversed(range(graph.num_skus))]
    graph = replace(graph, sku_id_to_idx={sku: index for index, sku in enumerate(sku_ids)})
    holding = {"default": 0.5, "per_sku": {sku_ids[1]: 2.0, sku_ids[2]: 0.0}}
    penalty = {"default": 3.0, "per_sku": {sku_ids[1]: 7.0, sku_ids[2]: 0.0}}
    config = ObjectiveConfig(
        reward_mode="negative_total_cost",
        holding_cost={"retailer_0": holding},
        lost_sales_penalty={"retailer_0": penalty},
        fixed_order_cost={},
        variable_order_cost={"default_per_unit": 0.0},
        shipping_cost={"default_per_unit": 0.0},
    )
    module = CostModule(config, graph, device=graph.device)
    actual = module.actual_parameters
    retailer = graph.node_name_to_idx["retailer_0"]
    torch.testing.assert_close(actual.holding[retailer, :2], torch.tensor([0.5, 2.0], device=graph.device))
    torch.testing.assert_close(actual.lost_sales_penalty[0, :2], torch.tensor([3.0, 7.0], device=graph.device))
    assert actual.holding[retailer, 2] == 0
    assert actual.lost_sales_penalty[0, 2] == 0
    torch.testing.assert_close(module.default_parameters.holding, actual.holding)
    torch.testing.assert_close(module.default_parameters.lost_sales_penalty, actual.lost_sales_penalty)
    module.default_parameters.holding.fill_(999)
    module.default_parameters.lost_sales_penalty.fill_(999)

    inventory = torch.zeros(1, graph.num_nodes, graph.num_skus, device=graph.device)
    lost = torch.zeros(1, len(graph.retailer_indices), graph.num_skus, device=graph.device)
    flows = torch.zeros(1, graph.num_edges, graph.num_skus, device=graph.device)
    inventory[0, retailer, :2] = torch.tensor([4.0, 6.0], device=graph.device)
    lost[0, 0, :2] = torch.tensor([2.0, 5.0], device=graph.device)
    costs = module.compute(inventory, lost, flows, actual)
    torch.testing.assert_close(costs, torch.tensor([[14.0, 41.0, 0.0, 0.0, 0.0]], device=graph.device))
    detailed = module.compute_detailed(inventory, lost, flows, graph, actual)
    torch.testing.assert_close(detailed.sum((1, 2)), costs)
    torch.testing.assert_close(
        detailed[0, retailer, :2, :2], torch.tensor([[2.0, 6.0], [12.0, 35.0]], device=graph.device),
    )


def test_supplier_sku_holding_is_ignored(cost_config, graph):
    raw = cost_config.model_dump()
    raw["holding_cost"]["supplier_0"]["per_sku"][1001] = 2.0
    with pytest.warns(UserWarning, match="supplier.*ignored"):
        module = CostModule(ObjectiveConfig.model_validate(raw), graph, device=graph.device)
    assert (module.actual_parameters.holding[graph.supplier_mask] == 0).all()


class TestHoldingCost:
    def test_holding_cost_hand_computed(self, cost_module, graph):
        """Holding cost: h[n,k] * I[n,k] summed over all n, k.

        Set I[wh0, :] = 10 for all SKUs. Expected = sum_k( h_wh0_k * 10 ).
        """
        B = 1
        wh0_idx = graph.node_id_to_idx[2]  # warehouse_0 has node_id=2
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        inventory[:, wh0_idx, :] = 10.0

        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)

        h_wh0 = cost_module.holding_costs[wh0_idx]  # (K,)
        expected = (h_wh0 * 10.0).sum().item()
        assert abs(costs[0, COL_HOLDING].item() - expected) < 1e-4, (
            f"Expected holding={expected}, got {costs[0, COL_HOLDING].item()}"
        )

    def test_holding_cost_all_nodes(self, cost_module, graph):
        """Holding cost sums contributions from all nodes independently."""
        B = 1
        inventory = torch.ones(B, graph.num_nodes, graph.num_skus, device=_dev(graph))

        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)

        expected = cost_module.holding_costs.sum().item()
        assert abs(costs[0, COL_HOLDING].item() - expected) < 1e-4, (
            f"Expected holding={expected}, got {costs[0, COL_HOLDING].item()}"
        )


# ---------------------------------------------------------------------------
# Component 1: Lost-sales penalty
# ---------------------------------------------------------------------------


class TestLostSalesPenalty:
    def test_lost_sales_hand_computed(self, cost_module, graph):
        """Lost-sales penalty: p[n,k] * lost[n,k] summed over retailers and SKUs.

        Set lost[:, ret0, :] = 5 for all SKUs.
        Expected = sum_k( p_ret0_k * 5 ).
        """
        B = 1
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        lost[:, 0, :] = 5.0  # retailer_0 (index 0 among retailers)
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)

        p_ret0 = cost_module.lost_sales_penalties[0]  # (K,)
        expected = (p_ret0 * 5.0).sum().item()
        assert abs(costs[0, COL_LOST].item() - expected) < 1e-4, (
            f"Expected lost_penalty={expected}, got {costs[0, COL_LOST].item()}"
        )

    def test_lost_sales_both_retailers(self, cost_module, graph):
        """Contributions from both retailers sum correctly."""
        B = 1
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        lost[:, 0, :] = 3.0
        lost[:, 1, :] = 2.0
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)

        p = cost_module.lost_sales_penalties  # (N_ret, K)
        expected = (p[0] * 3.0).sum().item() + (p[1] * 2.0).sum().item()
        assert abs(costs[0, COL_LOST].item() - expected) < 1e-4


# ---------------------------------------------------------------------------
# Component 2: Fixed ordering cost
# ---------------------------------------------------------------------------


class TestFixedOrderingCost:
    def test_fixed_cost_one_edge_activation(self, cost_module, graph):
        """Activating E-3 charges K_e3 = edge_fixed(50) + config_ret0(50) = 100."""
        B = 1
        e3_idx = graph.edge_id_to_idx["E-3"]
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        # Any positive flow on E-3 activates the edge.
        a_bar[:, e3_idx, 0] = 1.0

        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)
        k_e3 = cost_module.fixed_costs_per_edge[e3_idx].item()
        assert abs(costs[0, COL_FIXED].item() - k_e3) < 1e-4

    def test_fixed_cost_multiple_edges(self, cost_module, graph):
        """Activating multiple edges charges sum of their K_e values."""
        B = 1
        e3_idx = graph.edge_id_to_idx["E-3"]
        e5_idx = graph.edge_id_to_idx["E-5"]
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar[:, e3_idx, 0] = 5.0
        a_bar[:, e5_idx, 0] = 3.0

        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)
        expected = cost_module.fixed_costs_per_edge[e3_idx].item() + cost_module.fixed_costs_per_edge[e5_idx].item()
        assert abs(costs[0, COL_FIXED].item() - expected) < 1e-4

    def test_fixed_cost_scales_with_sku_count(self, cost_module, graph):
        """Fixed cost K_e charged per active SKU on each edge."""
        B = 1
        e3_idx = graph.edge_id_to_idx["E-3"]
        k_e3 = cost_module.fixed_costs_per_edge[e3_idx].item()
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))

        a_bar_one = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar_one[:, e3_idx, 0] = 10.0
        cost_one = cost_module.compute(inventory, lost, a_bar_one, cost_module.default_parameters)[0, COL_FIXED].item()
        assert abs(cost_one - k_e3) < 1e-4

        eligible_skus = graph.edge_sku_mask[e3_idx].nonzero(as_tuple=True)[0]
        n_eligible = len(eligible_skus)
        a_bar_all = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar_all[:, e3_idx, eligible_skus] = 10.0
        cost_all = cost_module.compute(inventory, lost, a_bar_all, cost_module.default_parameters)[0, COL_FIXED].item()

        assert abs(cost_all - k_e3 * n_eligible) < 1e-4, (
            f"Fixed cost should scale with active SKU count: expected {k_e3 * n_eligible}, got {cost_all}"
        )


# ---------------------------------------------------------------------------
# Component 3: Variable ordering cost
# ---------------------------------------------------------------------------


class TestVariableOrderingCost:
    def test_variable_cost_hand_computed(self, cost_module, graph):
        """Variable cost = c_v * shipped = 1.0 * Q for each eligible unit.

        Ship 10 on E-3 SKU 0 (eligible).
        Expected variable = 1.0 * 10 = 10.
        """
        B = 1
        e3_idx = graph.edge_id_to_idx["E-3"]
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar[:, e3_idx, 0] = 10.0

        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)
        c_v = cost_module.variable_costs[e3_idx, 0].item()
        expected = c_v * 10.0
        assert abs(costs[0, COL_VAR].item() - expected) < 1e-4

    def test_variable_cost_scales_with_quantity(self, cost_module, graph):
        """Variable cost is linear in shipped quantity."""
        B = 1
        e5_idx = graph.edge_id_to_idx["E-5"]
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))

        a_bar_5 = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar_5[:, e5_idx, 0] = 5.0
        cost_5 = cost_module.compute(inventory, lost, a_bar_5, cost_module.default_parameters)[0, COL_VAR].item()

        a_bar_10 = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar_10[:, e5_idx, 0] = 10.0
        cost_10 = cost_module.compute(inventory, lost, a_bar_10, cost_module.default_parameters)[0, COL_VAR].item()

        assert abs(cost_10 - 2 * cost_5) < 1e-4


# ---------------------------------------------------------------------------
# Component 4: Shipping cost
# ---------------------------------------------------------------------------


class TestShippingCost:
    def test_shipping_cost_hand_computed(self, cost_module, graph):
        """Shipping cost = (graph.edge_costs + config.default_per_unit) * Q.

        E-3 SKU 0: graph.edge_costs[E-3, 0] = 0.60, default=0.50 → c_s=1.10.
        Ship 10 → expected shipping = 1.10 * 10 = 11.0.
        """
        B = 1
        e3_idx = graph.edge_id_to_idx["E-3"]
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar[:, e3_idx, 0] = 10.0

        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)
        c_s = cost_module.shipping_costs[e3_idx, 0].item()
        expected = c_s * 10.0
        assert abs(costs[0, COL_SHIP].item() - expected) < 1e-4


# ---------------------------------------------------------------------------
# Full decomposition and reward
# ---------------------------------------------------------------------------


class TestFullDecompositionAndReward:
    def test_output_shape(self, cost_module, graph):
        B = 8
        inventory = torch.rand(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.rand(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.rand(B, graph.num_edges, graph.num_skus, device=_dev(graph)) * graph.edge_sku_mask.float()
        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)
        assert costs.shape == (B, 5)
        assert costs.dtype == torch.float32

    def test_all_components_nonneg(self, cost_module, graph):
        """All 5 cost components must be >= 0 (costs are always non-negative)."""
        B = 16
        inventory = torch.rand(B, graph.num_nodes, graph.num_skus, device=_dev(graph)).abs()
        lost = torch.rand(B, 2, graph.num_skus, device=_dev(graph)).abs()
        a_bar = torch.rand(B, graph.num_edges, graph.num_skus, device=_dev(graph)).abs() * graph.edge_sku_mask.float()
        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)
        assert (costs >= -1e-6).all(), f"Negative cost component: {costs.min().item()}"

    def test_hand_computed_full_scenario(self, cost_module, graph):
        """Full scenario check for B=1 with specific inputs.

        All expected values are derived from cost_module tensors so the test
        survives config parameter changes.

        Setup:
          inventory[wh0, :] = 20 for all K
          inventory[ret0, :] = 10 for all K
          lost_sales[ret0, :] = 3 for all K
          a_bar on E-3 (wh0→ret0), SKU 0 = 10.
        """
        B = 1
        wh0_idx = graph.node_id_to_idx[2]  # warehouse_0
        ret0_idx = graph.node_id_to_idx[4]  # retailer_0
        e3_idx = graph.edge_id_to_idx["E-3"]

        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        inventory[:, wh0_idx, :] = 20.0
        inventory[:, ret0_idx, :] = 10.0

        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        lost[:, 0, :] = 3.0  # retailer_0 is index 0

        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar[:, e3_idx, 0] = 10.0

        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)

        h = cost_module.holding_costs  # (N, K)
        expected_holding = (h[wh0_idx] * 20.0).sum().item() + (h[ret0_idx] * 10.0).sum().item()
        assert abs(costs[0, COL_HOLDING].item() - expected_holding) < 1e-3, (
            f"holding={costs[0, COL_HOLDING].item()}, expected {expected_holding}"
        )

        p = cost_module.lost_sales_penalties  # (N_ret, K)
        expected_lost = (p[0] * 3.0).sum().item()
        assert abs(costs[0, COL_LOST].item() - expected_lost) < 1e-3, (
            f"lost={costs[0, COL_LOST].item()}, expected {expected_lost}"
        )

        k_e3 = cost_module.fixed_costs_per_edge[e3_idx].item()
        assert abs(costs[0, COL_FIXED].item() - k_e3) < 1e-3, f"fixed={costs[0, COL_FIXED].item()}, expected {k_e3}"

        c_v_e3_0 = cost_module.variable_costs[e3_idx, 0].item()
        expected_var = c_v_e3_0 * 10.0
        assert abs(costs[0, COL_VAR].item() - expected_var) < 1e-3, (
            f"var={costs[0, COL_VAR].item()}, expected {expected_var}"
        )

        c_s_e3_0 = cost_module.shipping_costs[e3_idx, 0].item()
        expected_ship = c_s_e3_0 * 10.0
        assert abs(costs[0, COL_SHIP].item() - expected_ship) < 1e-3, (
            f"ship={costs[0, COL_SHIP].item()}, expected {expected_ship}"
        )

        total = costs[0].sum().item()
        expected_total = expected_holding + expected_lost + k_e3 + expected_var + expected_ship
        assert abs(total - expected_total) < 1e-2, f"total={total}, expected {expected_total}"

    def test_batched_costs_independent(self, cost_module, graph):
        """Different batch entries have independent cost calculations."""
        B = 4
        wh0_idx = graph.node_id_to_idx[2]

        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        for b in range(B):
            inventory[b, wh0_idx, :] = float(b + 1) * 10.0  # 10, 20, 30, 40

        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        costs = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)

        # Holding costs should scale with inventory amount.
        for b in range(B - 1):
            assert costs[b, COL_HOLDING].item() < costs[b + 1, COL_HOLDING].item(), (
                f"Holding cost not increasing with inventory: b={b}"
            )


# ---------------------------------------------------------------------------
# Integration: costs wired into step()
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestCostsInTransition:
    """Verify that step() correctly updates state.costs and cumulative_cost."""

    def test_step_charges_actual_cost_module_not_policy_forecast(self, cost_module, graph):
        """Policy-visible cost changes do not override charged costs."""
        from pathlib import Path

        import yaml

        from inventory_lab.config.demand import ActualDemandConfig
        from inventory_lab.config.lead_time import ActualLeadTimeConfig
        from inventory_lab.sim.demand import DemandSampler
        from inventory_lab.sim.lead_time import LeadTimeModule
        from inventory_lab.sim.policy_inputs import (
            configured_policy_inputs,
            resolve_policy_inputs,
        )
        from inventory_lab.sim.state import SimState
        from inventory_lab.sim.transition import step

        configs_dir = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"
        device = str(_dev(graph))

        with open(configs_dir / "lead_times" / "fixed.yaml") as f:
            lt_config = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_module = LeadTimeModule(lt_config, graph, device=device)

        demand_cfg = ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {
                    "retailer_0": {"mean": 0.1, "std": 0.0},
                    "retailer_1": {"mean": 0.1, "std": 0.0},
                },
            }
        )
        demand_sampler = DemandSampler(demand_cfg, graph, device=device)

        B = 4
        state = SimState.zeros(B, graph, lt_module.L_max, device)
        state.inventory[:] = 50.0

        configured_inputs = configured_policy_inputs(state, demand_sampler, lt_module, cost_module)
        actual_costs = CostParameters(
            holding=configured_inputs.costs.holding.clone(),
            lost_sales_penalty=configured_inputs.costs.lost_sales_penalty.clone(),
            fixed_order=configured_inputs.costs.fixed_order.clone(),
            variable_order=configured_inputs.costs.variable_order.clone(),
            shipping=configured_inputs.costs.shipping.clone(),
        )
        configured_inputs.costs.holding.fill_(7.0)
        configured_inputs.costs.lost_sales_penalty.fill_(11.0)
        configured_inputs.costs.fixed_order.fill_(13.0)
        configured_inputs.costs.variable_order.fill_(17.0)
        configured_inputs.costs.shipping.fill_(19.0)

        class CustomProvider:
            def resolve(self, _state):
                return configured_inputs

        resolve_policy_inputs(
            state,
            graph,
            demand_sampler,
            lt_module,
            cost_module=cost_module,
            provider=CustomProvider(),
        )
        assert state.policy_inputs is configured_inputs

        actions = torch.full((B, graph.num_actions), 20.0, device=device)
        demand = torch.full(
            (B, int(graph.retailer_mask.sum().item()), graph.num_skus),
            100.0,
            device=device,
        )
        result = step(
            state,
            actions,
            graph,
            demand_sampler,
            lt_module,
            episode_length=100,
            cost_module=cost_module,
            demand_override=demand,
            compute_detailed_costs=True,
        )
        assert isinstance(result, tuple)
        reward, detailed_costs = result

        forecast_costs = CostModule.compute(
            state.inventory,
            state.lost_sales,
            state.realized_shipments,
            configured_inputs.costs,
        )
        expected = CostModule.compute(
            state.inventory,
            state.lost_sales,
            state.realized_shipments,
            actual_costs,
        )
        expected_detailed = CostModule.compute_detailed(
            state.inventory,
            state.lost_sales,
            state.realized_shipments,
            graph,
            actual_costs,
        )

        assert (expected > 0).all()
        assert ((expected - forecast_costs).abs() > 1e-4).all()
        torch.testing.assert_close(state.costs, expected)
        torch.testing.assert_close(reward, -expected.sum(dim=1))
        torch.testing.assert_close(state.cumulative_cost, expected.sum(dim=1))
        torch.testing.assert_close(state.cumulative_costs_by_component, expected)
        torch.testing.assert_close(detailed_costs, expected_detailed)
        torch.testing.assert_close(detailed_costs.sum(dim=(1, 2)), expected)

    def test_step_without_policy_inputs_rejected(self, cost_module, graph):
        """Transition rejects a missing atomic policy-input snapshot."""
        from pathlib import Path

        import yaml

        from inventory_lab.config.demand import ActualDemandConfig
        from inventory_lab.config.lead_time import ActualLeadTimeConfig
        from inventory_lab.sim.demand import DemandSampler
        from inventory_lab.sim.lead_time import LeadTimeModule
        from inventory_lab.sim.state import SimState
        from inventory_lab.sim.transition import step

        configs_dir = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"
        device = str(_dev(graph))
        with open(configs_dir / "lead_times" / "fixed.yaml") as f:
            lt_config = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_module = LeadTimeModule(lt_config, graph, device=device)

        demand_cfg = ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {
                    "retailer_0": {"mean": 0.1, "std": 0.0},
                    "retailer_1": {"mean": 0.1, "std": 0.0},
                },
            }
        )
        demand_sampler = DemandSampler(demand_cfg, graph, device=device)

        B = 4
        state = SimState.zeros(B, graph, lt_module.L_max, device)
        state.inventory[:] = 50.0

        actions = torch.zeros(B, graph.num_actions, device=device)
        with pytest.raises(ValueError, match="policy_inputs"):
            step(
                state,
                actions,
                graph,
                demand_sampler,
                lt_module,
                episode_length=100,
                cost_module=cost_module,
            )
        assert state.time_step.eq(0).all()


# ---------------------------------------------------------------------------
# GPU-specific smoke tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# compute_detailed: per-node x SKU cost breakdown
# ---------------------------------------------------------------------------


class TestComputeDetailed:
    """Tests for CostModule.compute_detailed() → (B, N, K, 5)."""

    def test_repeated_destination_columns_and_input_ownership(self, graph):
        """Unequal incoming edges accumulate by destination without changing inputs."""
        dev = _dev(graph)
        n, k, e = graph.num_nodes, graph.num_skus, graph.num_edges
        first = graph.edge_id_to_idx["E-3"]  # warehouse_0 -> retailer_0
        second = graph.edge_id_to_idx["E-7"]  # warehouse_1 -> retailer_0
        dst = graph.node_id_to_idx[4]
        inventory = torch.zeros(2, n, k, device=dev)
        lost = torch.zeros(2, len(graph.retailer_indices), k, device=dev)
        shipments = torch.zeros(2, e, k, device=dev)
        inventory[:, dst, 0] = 4
        lost[:, 0, 0] = 3
        shipments[0, first, 0] = 2
        shipments[0, second, 0] = 5
        shipments[1, second, 0] = 3
        # SKU 1 stays inactive despite nonzero rates on both incoming edges.
        fixed = torch.zeros(e, device=dev)
        variable = torch.zeros(e, k, device=dev)
        shipping = torch.zeros(e, k, device=dev)
        fixed[first], fixed[second] = 7, 11
        variable[first, :], variable[second, :] = 3, 4
        shipping[first, :], shipping[second, :] = 5, 6
        parameters = CostParameters(
            holding=torch.full((n, k), 2.0, device=dev),
            lost_sales_penalty=torch.full((len(graph.retailer_indices), k), 9.0, device=dev),
            fixed_order=fixed, variable_order=variable, shipping=shipping,
        )
        inputs = [inventory, lost, shipments, graph.edge_dst, graph.retailer_indices,
                  parameters.holding, parameters.lost_sales_penalty,
                  fixed, variable, shipping]
        originals = [value.clone() for value in inputs]
        aggregate, detailed = CostModule.compute_with_detailed(
            inventory, lost, shipments, graph, parameters,
        )
        expected = torch.zeros(2, n, k, 5, device=dev)
        # [4*2, 3*9, 7+11, 2*3+5*4, 2*5+5*6]
        expected[0, dst, 0] = torch.tensor([8, 27, 18, 26, 40], device=dev)
        # Only the second incoming edge is active for the other batch row.
        expected[1, dst, 0] = torch.tensor([8, 27, 11, 12, 18], device=dev)
        torch.testing.assert_close(detailed, expected, rtol=0, atol=0)
        torch.testing.assert_close(aggregate, expected.sum(dim=(1, 2)), rtol=0, atol=0)
        for value, original in zip(inputs, originals, strict=True):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        # Returned storage belongs to the result, not any caller-owned tensor.
        detailed.fill_(-1)
        for value, original in zip(inputs, originals, strict=True):
            torch.testing.assert_close(value, original, rtol=0, atol=0)

    def test_output_shape(self, cost_module, graph):
        B = 4
        inventory = torch.rand(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.rand(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.rand(B, graph.num_edges, graph.num_skus, device=_dev(graph)) * graph.edge_sku_mask.float()
        detailed = cost_module.compute_detailed(inventory, lost, a_bar, graph, cost_module.default_parameters)
        assert detailed.shape == (B, graph.num_nodes, graph.num_skus, 5)
        assert detailed.dtype == torch.float32

    def test_sums_match_compute(self, cost_module, graph):
        """Summing detailed (B, N, K, 5) over (N, K) must recover compute (B, 5)."""
        B = 8
        inventory = torch.rand(B, graph.num_nodes, graph.num_skus, device=_dev(graph)).abs()
        lost = torch.rand(B, 2, graph.num_skus, device=_dev(graph)).abs()
        a_bar = torch.rand(B, graph.num_edges, graph.num_skus, device=_dev(graph)).abs() * graph.edge_sku_mask.float()
        aggregated = cost_module.compute(inventory, lost, a_bar, cost_module.default_parameters)  # (B, 5)
        detailed = cost_module.compute_detailed(
            inventory, lost, a_bar, graph, cost_module.default_parameters
        )  # (B, N, K, 5)
        summed = detailed.sum(dim=(1, 2))  # (B, 5)
        torch.testing.assert_close(summed, aggregated, atol=1e-4, rtol=1e-5)

    def test_holding_attribution(self, cost_module, graph):
        """Holding cost at (n, k) equals h[n,k] * I[b,n,k]."""
        B = 1
        wh0_idx = graph.node_id_to_idx[2]
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        inventory[:, wh0_idx, 0] = 10.0
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        detailed = cost_module.compute_detailed(inventory, lost, a_bar, graph, cost_module.default_parameters)

        h_wh0_sku0 = cost_module.holding_costs[wh0_idx, 0].item()
        expected = h_wh0_sku0 * 10.0
        assert abs(detailed[0, wh0_idx, 0, COL_HOLDING].item() - expected) < 1e-4

    def test_zero_inputs_zero_output(self, cost_module, graph):
        """All-zero inputs produce all-zero detailed costs."""
        B = 2
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        detailed = cost_module.compute_detailed(inventory, lost, a_bar, graph, cost_module.default_parameters)
        assert detailed.sum().item() == 0.0

    def test_all_components_nonneg(self, cost_module, graph):
        """All 5 components in the detailed breakdown must be >= 0."""
        B = 16
        inventory = torch.rand(B, graph.num_nodes, graph.num_skus, device=_dev(graph)).abs()
        lost = torch.rand(B, 2, graph.num_skus, device=_dev(graph)).abs()
        a_bar = torch.rand(B, graph.num_edges, graph.num_skus, device=_dev(graph)).abs() * graph.edge_sku_mask.float()
        detailed = cost_module.compute_detailed(inventory, lost, a_bar, graph, cost_module.default_parameters)
        assert (detailed >= -1e-6).all(), f"Negative detailed cost: {detailed.min().item()}"

    def test_fixed_cost_zero_for_inactive_sku_detailed(self, cost_module, graph):
        """In compute_detailed, a SKU with no shipments must show zero fixed cost."""
        B = 1
        e3_idx = graph.edge_id_to_idx["E-3"]
        dst_idx = int(graph.edge_dst[e3_idx].item())
        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=_dev(graph))
        lost = torch.zeros(B, 2, graph.num_skus, device=_dev(graph))
        a_bar = torch.zeros(B, graph.num_edges, graph.num_skus, device=_dev(graph))
        a_bar[:, e3_idx, 0] = 10.0

        detailed = cost_module.compute_detailed(inventory, lost, a_bar, graph, cost_module.default_parameters)

        k_e3 = cost_module.fixed_costs_per_edge[e3_idx].item()
        assert abs(detailed[0, dst_idx, 0, COL_FIXED].item() - k_e3) < 1e-4, (
            f"Active SKU 0 should have fixed cost {k_e3}"
        )
        for k in range(1, graph.num_skus):
            assert abs(detailed[0, dst_idx, k, COL_FIXED].item()) < 1e-6, (
                f"Inactive SKU {k} at dst node should have zero fixed cost, "
                f"got {detailed[0, dst_idx, k, COL_FIXED].item()}"
            )


@pytest.mark.gpu
@pytest.mark.smoke
class TestGPUCosts:
    """GPU-only test verifying cost decomposition matches CPU values."""

    def test_cost_decomposition_device(self, gpu_device):
        """Hand-computed scenario on GPU matches CPU values."""
        graph_cpu = compile_graph(BASELINE_CSV_DIR, device="cpu")
        graph_gpu = compile_graph(BASELINE_CSV_DIR, device=gpu_device)

        path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
        with open(path) as f:
            raw = yaml.safe_load(f)
        cost_cfg = ObjectiveConfig.model_validate(raw)
        cm_cpu = CostModule(cost_cfg, graph_cpu, device="cpu")
        cm_gpu = CostModule(cost_cfg, graph_gpu, device=gpu_device)

        B = 4
        wh0_idx = graph_cpu.node_id_to_idx[2]
        e3_idx = graph_cpu.edge_id_to_idx["E-3"]

        inv_cpu = torch.zeros(B, graph_cpu.num_nodes, graph_cpu.num_skus)
        inv_cpu[:, wh0_idx, :] = 20.0
        lost_cpu = torch.zeros(B, 2, graph_cpu.num_skus)
        lost_cpu[:, 0, :] = 3.0
        abar_cpu = torch.zeros(B, graph_cpu.num_edges, graph_cpu.num_skus)
        abar_cpu[:, e3_idx, 0] = 10.0
        costs_cpu = cm_cpu.compute(inv_cpu, lost_cpu, abar_cpu, cm_cpu.actual_parameters)

        costs_gpu = cm_gpu.compute(
            inv_cpu.to(gpu_device), lost_cpu.to(gpu_device), abar_cpu.to(gpu_device),
            cm_gpu.actual_parameters,
        )

        torch.testing.assert_close(costs_gpu.cpu(), costs_cpu, atol=1e-4, rtol=1e-5)


def test_zero_inputs_have_zero_cost_components(graph, cost_module):
    batch = 4
    device = _dev(graph)
    costs = cost_module.compute(
        torch.zeros(batch, graph.num_nodes, graph.num_skus, device=device),
        torch.zeros(batch, int(graph.retailer_mask.sum()), graph.num_skus, device=device),
        torch.zeros(batch, graph.num_edges, graph.num_skus, device=device),
        cost_module.default_parameters,
    )
    assert costs.shape == (batch, 5)
    torch.testing.assert_close(costs, torch.zeros_like(costs))
