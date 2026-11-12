# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the transition kernel.

Tests cover the 10-step transition contract from docs/lab/mathematics.md A.5:
  1. Arrivals are scatter-added to inventory via edge_dst.
  2. Available inventory = on-hand + arrivals.
  3. Actions are provided externally.
  4. Proportional rationing enforces inventory feasibility.
  5. Shipments deducted from source (not supplier) nodes.
  6. Pipeline shift; new entries at lead-time bucket.
  7. Demand sampled at retailer nodes.
  8. Sales = min(inv, demand); lost = demand - sales.
  9. Costs and KPI accounting are validated in dedicated test modules.
 10. time_step advances; done set at episode horizon.

Acceptance criteria:
- Fixed lead-time bucket shift delivers units after exact number of steps.
- Proportional rationing never allocates more than available stock.
- Inventory never goes negative.
- Pipeline quantities are conserved across shifts.
- Deterministic scenario produces identical trajectory under replay.
- Unit tests and property tests pass.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.scenario import ScenarioReference
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim import transition as transition_module
from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from tests.scenario_fixtures import load_test_scenario_components

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"

pytestmark = pytest.mark.filterwarnings("ignore:transition\\.step\\(\\) called without a CostModule.*:RuntimeWarning")

# ---------------------------------------------------------------------------
# Device parametrization
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def graph(device):
    return compile_graph(BASELINE_CSV_DIR, device=device)


@pytest.fixture(scope="module")
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    device = graph.node_types.device
    return LeadTimeModule(config, graph, device=str(device))


@pytest.fixture(scope="module")
def zero_demand_sampler(graph):
    """DemandSampler that returns exactly zero demand (mean=0.1, std=0 → round(0.1)=0)."""
    config = ActualDemandConfig.model_validate(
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
    device = graph.node_types.device
    return DemandSampler(config, graph, device=str(device))


@pytest.fixture(scope="module")
def real_demand_sampler(graph):
    """Demand sampler with baseline-structure parameters for smoke/replay tests."""
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    device = graph.node_types.device
    return DemandSampler(config, graph, device=str(device))


def _fresh_state(graph, lead_time_module, B=4, inventory_value=0.0):
    """Return a zeroed SimState with optional uniform inventory fill."""
    L_max = lead_time_module.L_max
    device = graph.node_types.device
    st = SimState.zeros(B, graph, L_max, device=str(device))
    num_retailers = int(graph.retailer_mask.sum().item())
    st.policy_inputs = PolicyInputs(
        demand_forecast=ForecastMoments(
            mu=torch.zeros(B, num_retailers, graph.num_skus, device=device),
            sigma=torch.zeros(B, num_retailers, graph.num_skus, device=device),
        ),
        lead_time_forecast=ForecastMoments(
            mu=torch.ones(B, graph.num_edges, device=device),
            sigma=torch.zeros(B, graph.num_edges, device=device),
        ),
        costs=CostParameters(
            holding=torch.zeros(graph.num_nodes, graph.num_skus, device=device),
            lost_sales_penalty=torch.zeros(num_retailers, graph.num_skus, device=device),
            fixed_order=torch.zeros(graph.num_edges, device=device),
            variable_order=torch.zeros(graph.num_edges, graph.num_skus, device=device),
            shipping=torch.zeros(graph.num_edges, graph.num_skus, device=device),
        ),
    )
    if inventory_value != 0.0:
        st.inventory[:] = inventory_value
    return st


def _find_action_idx(graph, edge_id: str, sku_idx: int) -> int:
    """Return the flat action index for a given edge_id and sku tensor index."""
    e_idx = graph.edge_id_to_idx[edge_id]
    matches = ((graph.action_edge == e_idx) & (graph.action_sku == sku_idx)).nonzero(as_tuple=False)
    assert matches.shape[0] == 1, f"No eligible action found for edge {edge_id}, sku {sku_idx}"
    return int(matches[0, 0].item())


def _dev(graph) -> torch.device:
    """Return the device used by the compiled graph."""
    return graph.node_types.device


def _zero_actions(B: int, graph) -> torch.Tensor:
    return torch.zeros(B, graph.num_actions, device=_dev(graph))


def _make_gen(seed: int, graph) -> torch.Generator:
    gen = torch.Generator(device=_dev(graph))
    gen.manual_seed(seed)
    return gen


# ---------------------------------------------------------------------------
# Step 1 & 2: Arrivals added to inventory
# ---------------------------------------------------------------------------


class TestArrivals:
    def test_arrivals_scatter_to_dst(self, graph, lead_time_module, zero_demand_sampler):
        """Units in pipeline slot 0 arrive at edge_dst after one step."""
        B = 2
        st = _fresh_state(graph, lead_time_module, B=B)

        # Place 10.0 in pipeline slot 0 for edge E-5 (warehouse_1 → retailer_1), SKU 0.
        e5_idx = graph.edge_id_to_idx["E-5"]
        dst_idx = int(graph.edge_dst[e5_idx].item())
        st.pipeline[:, e5_idx, 0, 0] = 10.0

        inv_before = st.inventory[:, dst_idx, 0].clone()
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        inv_after = st.inventory[:, dst_idx, 0]
        added = (inv_after - inv_before).tolist()
        assert all(abs(v - 10.0) < 1e-5 for v in added), f"Expected 10.0 added at dst after arrival, got {added}"

    def test_no_arrivals_when_pipeline_empty(self, graph, lead_time_module, zero_demand_sampler):
        """Zero pipeline → zero arrivals → inventory unchanged (no demand case)."""
        B = 3
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=50.0)
        inv_before = st.inventory.clone()

        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        # No arrivals, no demand (zero sampler), no shipments → inventory unchanged.
        torch.testing.assert_close(st.inventory, inv_before)

    def test_inventory_after_arrivals_equals_prev_plus_arrivals(self, graph, lead_time_module, zero_demand_sampler):
        """inventory_after_arrivals == I_{t-1} + arrivals from pipeline slot 0."""
        B = 2
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=30.0)

        e5_idx = graph.edge_id_to_idx["E-5"]
        dst_idx = int(graph.edge_dst[e5_idx].item())
        st.pipeline[:, e5_idx, 0, 0] = 7.0

        inv_before = st.inventory.clone()

        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        expected = inv_before.clone()
        expected[:, dst_idx, 0] += 7.0
        torch.testing.assert_close(st.inventory_after_arrivals, expected)

    def test_inventory_after_arrivals_shape_and_device(self, graph, lead_time_module, zero_demand_sampler):
        """inventory_after_arrivals has shape (B, N, K) on the correct device."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B)
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )
        assert st.inventory_after_arrivals.shape == (B, graph.num_nodes, graph.num_skus)
        assert st.inventory_after_arrivals.device == st.inventory.device


# ---------------------------------------------------------------------------
# Step 7 & 8: Demand and fulfillment
# ---------------------------------------------------------------------------


class TestDemandFulfillment:
    def test_zero_demand_leaves_inventory_unchanged(self, graph, lead_time_module, zero_demand_sampler):
        """With zero-demand sampler and no pipeline, inventory stays constant."""
        B = 2
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=100.0)
        inv_before = st.inventory.clone()
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )
        torch.testing.assert_close(st.inventory, inv_before)

    def test_demand_deducts_from_retailer(self, graph, lead_time_module, real_demand_sampler):
        """With fixed seed, retailer inventory decreases by exactly sales."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=1000.0)
        retailer_idxs = torch.where(graph.retailer_mask)[0]

        inv_ret_before = st.inventory[:, retailer_idxs, :].clone()

        gen = _make_gen(42, graph)
        step(
            st,
            _zero_actions(B, graph),
            graph,
            real_demand_sampler,
            lead_time_module,
            episode_length=100,
            generator=gen,
        )

        # With 1000 inventory, all demand is satisfied (no lost sales).
        assert st.lost_sales.sum().item() == 0.0, "Expected no lost sales with large inventory"
        inv_ret_after = st.inventory[:, retailer_idxs, :]
        sales = inv_ret_before - inv_ret_after
        # Sales should equal demand (recorded in state).
        torch.testing.assert_close(sales, st.demand, atol=1e-4, rtol=0.0)

    def test_lost_sales_when_stockout(self, graph, lead_time_module, real_demand_sampler):
        """With zero inventory and positive demand, all demand becomes lost sales."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=0.0)

        gen = _make_gen(7, graph)
        step(
            st,
            _zero_actions(B, graph),
            graph,
            real_demand_sampler,
            lead_time_module,
            episode_length=100,
            generator=gen,
        )

        # No inventory → all demand is lost.
        torch.testing.assert_close(st.lost_sales, st.demand, atol=1e-4, rtol=0.0)

    def test_lost_sales_zero_with_enough_stock(self, graph, lead_time_module, real_demand_sampler):
        """With very large inventory, lost sales must be zero."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=1e6)

        gen = _make_gen(99, graph)
        step(
            st,
            _zero_actions(B, graph),
            graph,
            real_demand_sampler,
            lead_time_module,
            episode_length=100,
            generator=gen,
        )

        assert st.lost_sales.sum().item() == 0.0

    def test_demand_recorded_in_state(self, graph, lead_time_module, real_demand_sampler):
        """Demand values stored in state.demand are non-negative integers."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=0.0)

        gen = _make_gen(11, graph)
        step(
            st,
            _zero_actions(B, graph),
            graph,
            real_demand_sampler,
            lead_time_module,
            episode_length=100,
            generator=gen,
        )

        assert (st.demand >= 0.0).all()
        # Integer-valued (float representation of integers).
        torch.testing.assert_close(st.demand, st.demand.round(), atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# Step 5: Inventory deduction from source nodes
# ---------------------------------------------------------------------------


class TestInventoryDeduction:
    def test_source_inventory_deducted_by_shipment(self, graph, lead_time_module, zero_demand_sampler):
        """Shipping Q units from a warehouse reduces its inventory by Q."""
        B = 2
        # E-3: warehouse_0 → retailer_0, eligible SKU 0 (sku_id=1001).
        e3_idx = graph.edge_id_to_idx["E-3"]
        src_idx = int(graph.edge_src[e3_idx].item())
        # Find SKU 0 action on E-3.
        action_idx = _find_action_idx(graph, "E-3", sku_idx=0)

        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=100.0)
        inv_src_before = st.inventory[:, src_idx, 0].clone()

        actions = _zero_actions(B, graph)
        actions[:, action_idx] = 20.0

        step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)

        inv_src_after = st.inventory[:, src_idx, 0]
        deducted = (inv_src_before - inv_src_after).tolist()
        assert all(abs(v - 20.0) < 1e-5 for v in deducted), f"Expected 20.0 deducted from source, got {deducted}"

    def test_supplier_inventory_not_deducted(self, graph, lead_time_module, zero_demand_sampler):
        """Supplier inventory must not be decremented by any outbound shipments."""
        B = 2
        supplier_idxs = torch.where(graph.supplier_mask)[0]

        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=50.0)
        sup_inv_before = st.inventory[:, supplier_idxs, :].clone()

        # Request maximum shipments from supplier-sourced edges (E-1, E-2).
        actions = torch.ones(B, graph.num_actions, device=_dev(graph)) * 10.0

        step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)

        sup_inv_after = st.inventory[:, supplier_idxs, :]
        torch.testing.assert_close(sup_inv_after, sup_inv_before)

    def test_capacitated_supplier_ignores_on_hand_but_limits_outbound(self, tmp_path: Path) -> None:
        """Configured production capacity, not sentinel on-hand, limits supply."""
        bundle = tmp_path / "scenario"
        shutil.copytree(
            Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline",
            bundle,
        )
        (bundle / "supplier.yaml").write_text(
            "mode: capacitated\ninfinite_stock: true\ncapacity_per_period: 150.0\n",
            encoding="utf-8",
        )
        components = load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)
        graph = components.graph
        state = _fresh_state(graph, components.lead_time_module, B=2)
        supplier_idxs = torch.where(graph.supplier_mask)[0]
        assert supplier_idxs.numel() == 1
        state.inventory[0, supplier_idxs, :] = 0.0
        state.inventory[1, supplier_idxs, :] = 1e9
        supplier_inventory_before = state.inventory[:, supplier_idxs, :].clone()

        actions = torch.full((2, graph.num_actions), 20.0, device=_dev(graph))
        step(
            state,
            actions,
            graph,
            components.demand_sampler,
            components.lead_time_module,
            episode_length=100,
        )

        supplier_edges = graph.supplier_mask[graph.edge_src]
        outbound = state.realized_shipments[:, supplier_edges, :].sum(dim=(1, 2))
        torch.testing.assert_close(outbound, torch.full_like(outbound, 150.0))
        torch.testing.assert_close(outbound[0], outbound[1])
        torch.testing.assert_close(state.inventory[:, supplier_idxs, :], supplier_inventory_before)


# ---------------------------------------------------------------------------
# Step 6: Pipeline shift and lead-time delivery
# ---------------------------------------------------------------------------


class TestOrderingRegression:
    def test_transition_call_order_is_action_before_demand(
        self, graph, lead_time_module, real_demand_sampler, monkeypatch
    ):
        """Regression guard for corrected order: rationing/lead-time before demand."""
        B = 2
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=100.0)
        actions = _zero_actions(B, graph)

        order: list[str] = []

        orig_rationing = transition_module.proportional_rationing
        orig_lead_time_sample = lead_time_module.sample
        orig_demand_sample = real_demand_sampler.sample

        def _wrapped_rationing(*args, **kwargs):
            order.append("rationing")
            return orig_rationing(*args, **kwargs)

        def _wrapped_lead_time_sample(*args, **kwargs):
            order.append("lead_time")
            return orig_lead_time_sample(*args, **kwargs)

        def _wrapped_demand_sample(*args, **kwargs):
            order.append("demand")
            return orig_demand_sample(*args, **kwargs)

        monkeypatch.setattr(transition_module, "proportional_rationing", _wrapped_rationing)
        monkeypatch.setattr(lead_time_module, "sample", _wrapped_lead_time_sample)
        monkeypatch.setattr(real_demand_sampler, "sample", _wrapped_demand_sample)

        step(
            st,
            actions,
            graph,
            real_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        assert order[:3] == ["rationing", "lead_time", "demand"], f"Unexpected order: {order}"


class TestPipelineShift:
    def test_pipeline_shifts_by_one_each_step(self, graph, lead_time_module, zero_demand_sampler):
        """Contents at pipeline slot i move to slot i-1 after each step."""
        B = 2
        e3_idx = graph.edge_id_to_idx["E-3"]
        L_max = lead_time_module.L_max

        st = _fresh_state(graph, lead_time_module, B=B)
        # Place units in slot 2 (will take 2 more steps to reach slot 0 after shift).
        st.pipeline[:, e3_idx, 0, 2] = 5.0

        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        # After 1 step, units should be in slot 1.
        assert (st.pipeline[:, e3_idx, 0, 1] == 5.0).all(), (
            f"Expected 5.0 in slot 1, got {st.pipeline[:, e3_idx, 0, 1]}"
        )
        # Slot 2 should be empty after shift.
        if L_max > 2:
            assert (st.pipeline[:, e3_idx, 0, 2] == 0.0).all()

    def test_lead_time_1_delivers_next_step(self, graph, lead_time_module, zero_demand_sampler):
        """Shipment on E-5 (L=1) arrives exactly 1 step after placement."""
        # E-5: warehouse_1 → retailer_1, lead time = 1.
        e5_idx = graph.edge_id_to_idx["E-5"]
        dst_idx = int(graph.edge_dst[e5_idx].item())
        action_idx = _find_action_idx(graph, "E-5", sku_idx=0)
        src_idx = int(graph.edge_src[e5_idx].item())

        B = 2
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=0.0)
        st.inventory[:, src_idx, :] = 500.0  # Give source plenty of stock.

        # Step 1: place shipment of 10 on E-5.
        actions = _zero_actions(B, graph)
        actions[:, action_idx] = 10.0
        step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)

        # After step 1: pipeline slot 0 holds the shipment (L-1 = 0).
        assert (st.pipeline[:, e5_idx, 0, 0] == 10.0).all(), (
            f"Expected 10.0 in pipeline slot 0, got {st.pipeline[:, e5_idx, 0, 0]}"
        )

        # Step 2: no new actions.
        inv_dst_before = st.inventory[:, dst_idx, 0].clone()
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        inv_dst_after = st.inventory[:, dst_idx, 0]
        delivered = (inv_dst_after - inv_dst_before).tolist()
        assert all(abs(v - 10.0) < 1e-5 for v in delivered), f"Expected delivery of 10.0 at retailer_1, got {delivered}"

    def test_lead_time_2_delivers_after_2_steps(self, graph, lead_time_module, zero_demand_sampler):
        """Shipment on E-3 (L=2) arrives exactly 2 steps after placement.

        Timeline (0-indexed):
          call #1 (t=0→1): place 15 on E-3; goes into pipeline bucket 1 (L-1=1).
          call #2 (t=1→2): shift; bucket 1 moves to bucket 0.  No arrival yet.
          call #3 (t=2→3): Step 1 picks up bucket 0 → inventory at dst += 15.
        """
        # E-3: warehouse_0 → retailer_0, lead time = 2.
        e3_idx = graph.edge_id_to_idx["E-3"]
        dst_idx = int(graph.edge_dst[e3_idx].item())
        src_idx = int(graph.edge_src[e3_idx].item())
        action_idx = _find_action_idx(graph, "E-3", sku_idx=0)

        B = 2
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=0.0)
        st.inventory[:, src_idx, :] = 500.0

        # Call #1: place shipment; goes into bucket 1.
        actions = _zero_actions(B, graph)
        actions[:, action_idx] = 15.0
        step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)
        # Verify shipment is in bucket 1 (not yet shifted).
        assert (st.pipeline[:, e3_idx, 0, 1] == 15.0).all(), (
            f"Expected 15.0 in bucket 1 after call #1, got {st.pipeline[:, e3_idx, 0, 1]}"
        )

        # Call #2: no actions; bucket 1 shifts to bucket 0.  No arrival.
        inv_dst_before_call3 = st.inventory[:, dst_idx, 0].clone()
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )
        # Verify units shifted to bucket 0.
        assert (st.pipeline[:, e3_idx, 0, 0] == 15.0).all(), (
            f"Expected 15.0 in bucket 0 after call #2 shift, got {st.pipeline[:, e3_idx, 0, 0]}"
        )
        # No arrival yet.
        torch.testing.assert_close(st.inventory[:, dst_idx, 0], inv_dst_before_call3, atol=1e-5, rtol=0.0)

        # Call #3: Step 1 receives from bucket 0 → delivery.
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        inv_dst_after_call3 = st.inventory[:, dst_idx, 0]
        delivered = (inv_dst_after_call3 - inv_dst_before_call3).tolist()
        assert all(abs(v - 15.0) < 1e-5 for v in delivered), f"Expected 15.0 delivered at call #3, got {delivered}"

    def test_pipeline_slot_cleared_after_receipt(self, graph, lead_time_module, zero_demand_sampler):
        """Pipeline slot 0 is cleared after units are received in Step 1."""
        B = 2
        e5_idx = graph.edge_id_to_idx["E-5"]

        st = _fresh_state(graph, lead_time_module, B=B)
        st.pipeline[:, e5_idx, 0, 0] = 8.0

        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        # Slot 0 after shift = old slot 1 = 0; the 8.0 was received and is gone.
        assert (st.pipeline[:, e5_idx, 0, 0] == 0.0).all()


# ---------------------------------------------------------------------------
# Step 9: Costs (stub)
# ---------------------------------------------------------------------------


class TestCostsStub:
    def test_costs_are_zero(self, graph, lead_time_module, zero_demand_sampler):
        """Cost stub keeps costs at zero."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=100.0)
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )
        assert st.costs.sum().item() == 0.0

    def test_reward_shape_and_zero(self, graph, lead_time_module, zero_demand_sampler):
        """Reward tensor has shape (B,) and is zero in the cost stub."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B)
        reward = step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )
        assert reward.shape == (B,)
        assert reward.sum().item() == 0.0

    def test_detailed_costs_are_zero(self, graph, lead_time_module, zero_demand_sampler):
        """Detailed mode preserves its tuple contract without a cost module."""
        B = 2
        st = _fresh_state(graph, lead_time_module, B=B)
        result = step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
            compute_detailed_costs=True,
        )

        assert isinstance(result, tuple)
        reward, detailed = result
        torch.testing.assert_close(reward, torch.zeros_like(reward))
        torch.testing.assert_close(detailed, torch.zeros_like(detailed))
        assert detailed.shape == (B, graph.num_nodes, graph.num_skus, 5)


# ---------------------------------------------------------------------------
# Step 10: Time and done flags
# ---------------------------------------------------------------------------


class TestTimeAndDone:
    def test_time_step_advances(self, graph, lead_time_module, zero_demand_sampler):
        """time_step increments by 1 each step."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B)
        for expected_t in range(1, 6):
            step(
                st,
                _zero_actions(B, graph),
                graph,
                zero_demand_sampler,
                lead_time_module,
                episode_length=100,
            )
            assert (st.time_step == expected_t).all()

    def test_done_false_before_horizon(self, graph, lead_time_module, zero_demand_sampler):
        """done is False when time_step < episode_length."""
        B = 4
        T = 5
        st = _fresh_state(graph, lead_time_module, B=B)
        for _ in range(T - 1):
            step(
                st,
                _zero_actions(B, graph),
                graph,
                zero_demand_sampler,
                lead_time_module,
                episode_length=T,
            )
        assert not st.done.any()

    def test_done_set_at_horizon(self, graph, lead_time_module, zero_demand_sampler):
        """done is True for all environments when time_step >= episode_length."""
        B = 4
        T = 5
        st = _fresh_state(graph, lead_time_module, B=B)
        for _ in range(T):
            step(
                st,
                _zero_actions(B, graph),
                graph,
                zero_demand_sampler,
                lead_time_module,
                episode_length=T,
            )
        assert st.done.all()

    def test_done_set_when_already_past_horizon(self, graph, lead_time_module, zero_demand_sampler):
        """Stepping past episode_length still keeps done=True."""
        B = 2
        T = 3
        st = _fresh_state(graph, lead_time_module, B=B)
        for _ in range(T + 2):
            step(
                st,
                _zero_actions(B, graph),
                graph,
                zero_demand_sampler,
                lead_time_module,
                episode_length=T,
            )
        assert st.done.all()


# ---------------------------------------------------------------------------
# Rationing
# ---------------------------------------------------------------------------


class TestRationing:
    def test_action_batch_mismatch_raises(self, graph, lead_time_module, zero_demand_sampler):
        """The simulator must not broadcast one action row across a larger batch."""
        B = 2
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=100.0)
        actions = _zero_actions(1, graph)

        with pytest.raises(ValueError, match="Expected actions_flat shape"):
            step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)

    def test_rationing_scales_down_excess_requests(self, graph, lead_time_module, zero_demand_sampler):
        """When total outbound > stock, shipped quantities are scaled proportionally."""
        B = 2
        # Use warehouse_0 as source; it has outbound edges E-3, E-4, E-6.
        # Find E-3 and E-4 action indices for SKU 0.
        e3_idx = graph.edge_id_to_idx["E-3"]
        e4_idx = graph.edge_id_to_idx["E-4"]
        src_idx = int(graph.edge_src[e3_idx].item())  # warehouse_0
        assert int(graph.edge_src[e4_idx].item()) == src_idx

        # Available inventory at source = 10 for SKU 0.
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=0.0)
        st.inventory[:, src_idx, 0] = 10.0

        # Request 8 on E-3 and 12 on E-4 (total = 20 > 10).
        a3 = _find_action_idx(graph, "E-3", sku_idx=0)
        a4 = _find_action_idx(graph, "E-4", sku_idx=0)
        actions = _zero_actions(B, graph)
        actions[:, a3] = 8.0
        actions[:, a4] = 12.0

        step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)

        torch.testing.assert_close(st.realized_shipments[:, e3_idx, 0], torch.full((B,), 4.0, device=_dev(graph)))
        torch.testing.assert_close(st.realized_shipments[:, e4_idx, 0], torch.full((B,), 6.0, device=_dev(graph)))
        torch.testing.assert_close(st.inventory[:, src_idx, 0], torch.zeros(B, device=_dev(graph)))


# ---------------------------------------------------------------------------
# Realized shipments stored on state
# ---------------------------------------------------------------------------


class TestRealizedShipments:
    """Verify that step() records post-rationing shipments on state."""

    def test_zero_actions_zero_realized(self, graph, lead_time_module, zero_demand_sampler):
        """Zero actions produce zero realized shipments."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=100.0)
        step(
            st,
            _zero_actions(B, graph),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )
        assert st.realized_shipments.shape == (B, graph.num_edges, graph.num_skus)
        assert st.realized_shipments.sum().item() == 0.0

    def test_realized_shipments_shape(self, graph, lead_time_module, zero_demand_sampler):
        """realized_shipments has shape (B, E, K)."""
        B = 2
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=100.0)
        actions = _zero_actions(B, graph)
        a_idx = _find_action_idx(graph, "E-3", sku_idx=0)
        actions[:, a_idx] = 5.0
        step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)
        assert st.realized_shipments.shape == (B, graph.num_edges, graph.num_skus)

    def test_realized_nonneg(self, graph, lead_time_module, zero_demand_sampler):
        """Realized shipments are never negative."""
        B = 4
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=50.0)
        actions = _zero_actions(B, graph)
        a_idx = _find_action_idx(graph, "E-3", sku_idx=0)
        actions[:, a_idx] = 10.0
        step(st, actions, graph, zero_demand_sampler, lead_time_module, episode_length=100)
        assert (st.realized_shipments >= -1e-6).all()


class TestActionMetrics:
    def test_masked_metrics_gather_partially_rationed_flat_action(self, graph, lead_time_module, zero_demand_sampler):
        st = _fresh_state(graph, lead_time_module, B=1, inventory_value=0.0)
        selected = _find_action_idx(graph, "E-3", sku_idx=0)
        excluded = _find_action_idx(graph, "E-1", sku_idx=0)
        source = int(graph.edge_src[graph.edge_id_to_idx["E-3"]].item())
        st.inventory[:, source, 0] = 100.0

        actions = _zero_actions(1, graph)
        actions[:, selected] = 150.0
        actions[:, excluded] = 50.0
        mask = torch.zeros(graph.num_actions, dtype=torch.bool, device=_dev(graph))
        mask[selected] = True

        step(
            st,
            actions,
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=1,
            action_metric_mask=mask,
        )

        accepted_flat = st.realized_shipments[:, graph.action_edge, graph.action_sku]
        assert accepted_flat[0, selected].item() == pytest.approx(100.0)
        assert st.cumulative_requested_quantity.item() == pytest.approx(150.0)
        assert st.cumulative_accepted_quantity.item() == pytest.approx(100.0)
        assert st.positive_requested_action_lines.item() == 1
        assert st.positive_accepted_action_lines.item() == 1
        assert st.constraint_binding_action_lines.item() == 1

    def test_action_metric_mask_validation(self, graph, lead_time_module, zero_demand_sampler):
        st = _fresh_state(graph, lead_time_module, B=1)
        actions = _zero_actions(1, graph)
        with pytest.raises(ValueError, match="Boolean with shape"):
            step(
                st,
                actions,
                graph,
                zero_demand_sampler,
                lead_time_module,
                episode_length=1,
                action_metric_mask=torch.ones(graph.num_actions, device=_dev(graph)),
            )


# ---------------------------------------------------------------------------
# Deterministic replay
# ---------------------------------------------------------------------------


@pytest.mark.regression
class TestDeterministicReplay:
    def _run_trajectory(self, graph, lead_time_module, real_demand_sampler, seed):
        B = 8
        st = _fresh_state(graph, lead_time_module, B=B, inventory_value=50.0)
        gen = _make_gen(seed, graph)
        snapshots = []
        for _ in range(10):
            actions = _zero_actions(B, graph)
            step(
                st,
                actions,
                graph,
                real_demand_sampler,
                lead_time_module,
                episode_length=20,
                generator=gen,
            )
            snapshots.append(st.inventory.clone())
        return snapshots

    def test_same_seed_same_trajectory(self, graph, lead_time_module, real_demand_sampler):
        """Two runs with the same seed produce identical state trajectories."""
        traj1 = self._run_trajectory(graph, lead_time_module, real_demand_sampler, seed=0)
        traj2 = self._run_trajectory(graph, lead_time_module, real_demand_sampler, seed=0)
        for t, (s1, s2) in enumerate(zip(traj1, traj2, strict=True)):
            torch.testing.assert_close(s1, s2, msg=f"Trajectories differ at step {t}")

    def test_different_seeds_differ(self, graph, lead_time_module, real_demand_sampler):
        """Two runs with different seeds produce different demand outcomes."""
        traj1 = self._run_trajectory(graph, lead_time_module, real_demand_sampler, seed=1)
        traj2 = self._run_trajectory(graph, lead_time_module, real_demand_sampler, seed=999)
        # At least one step should differ (seeds almost certainly give different demand).
        any_diff = any(not torch.allclose(s1, s2) for s1, s2 in zip(traj1, traj2, strict=True))
        assert any_diff, "Different seeds produced identical trajectories"


# ---------------------------------------------------------------------------
# GPU-specific smoke tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.smoke
class TestGPUTransition:
    """GPU-only tests verifying device placement and CPU/GPU numerical parity."""

    def test_step_output_devices(self, gpu_device):
        """All returned state tensors are on CUDA after step()."""
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        with open(CONFIGS_DIR / "lead_times" / "fixed.yaml") as f:
            lt_cfg = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_mod = LeadTimeModule(lt_cfg, graph, device=gpu_device)
        demand_cfg = ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {
                    "retailer_0": {"mean": 5.0, "std": 1.0},
                    "retailer_1": {"mean": 3.0, "std": 1.0},
                },
            }
        )
        ds = DemandSampler(demand_cfg, graph, device=gpu_device)
        B = 4
        st = _fresh_state(graph, lt_mod, B=B)
        st.inventory[:] = 100.0

        gen = torch.Generator(device=gpu_device)
        gen.manual_seed(42)
        reward = step(
            st,
            torch.zeros(B, graph.num_actions, device=gpu_device),
            graph,
            ds,
            lt_mod,
            episode_length=20,
            generator=gen,
        )

        assert str(st.inventory.device).startswith("cuda")
        assert str(st.pipeline.device).startswith("cuda")
        assert str(st.demand.device).startswith("cuda")
        assert str(st.lost_sales.device).startswith("cuda")
        assert str(st.costs.device).startswith("cuda")
        assert str(reward.device).startswith("cuda")

    def test_cpu_gpu_parity(self, gpu_device):
        """Matched nonzero realizations obey independent transition/cost arithmetic."""
        results = {}
        for dev in ("cpu", gpu_device):
            components = load_test_scenario_components("baseline", device=dev)
            graph = components.graph
            st = _fresh_state(graph, components.lead_time_module, B=2)
            warehouse = graph.node_id_to_idx[3]
            retailer = graph.node_id_to_idx[5]
            edge = graph.edge_id_to_idx["E-5"]
            st.inventory[:, warehouse, 0] = 20.0
            st.inventory[:, retailer, 0] = 3.0
            actions = _zero_actions(2, graph)
            actions[:, _find_action_idx(graph, "E-5", 0)] = 8.0
            demand = torch.zeros_like(st.demand)
            demand[:, 1, 0] = 5.0
            lead_times = torch.full((2, graph.num_edges, graph.num_skus), 2, dtype=torch.int64, device=dev)
            reward = step(
                st,
                actions,
                graph,
                components.demand_sampler,
                components.lead_time_module,
                episode_length=20,
                cost_module=components.cost_module,
                demand_override=demand,
                lead_time_override=lead_times,
            )
            expected_inventory = torch.zeros_like(st.inventory)
            expected_inventory[:, warehouse, 0] = 12.0
            expected_pipeline = torch.zeros_like(st.pipeline)
            expected_pipeline[:, edge, 0, 1] = 8.0
            expected_lost = torch.zeros_like(st.lost_sales)
            expected_lost[:, 1, 0] = 2.0
            torch.testing.assert_close(st.inventory, expected_inventory)
            torch.testing.assert_close(st.pipeline, expected_pipeline)
            torch.testing.assert_close(st.lost_sales, expected_lost)
            torch.testing.assert_close(st.costs, torch.tensor([[6.0, 100.0, 80.0, 8.0, 8.0]], device=dev).expand(2, -1))
            torch.testing.assert_close(reward, torch.full((2,), -202.0, device=dev))
            results[dev] = [value.cpu() for value in (st.inventory, st.pipeline, st.lost_sales, st.costs, reward)]
        for cpu, cuda in zip(results["cpu"], results[gpu_device], strict=True):
            torch.testing.assert_close(cpu, cuda)


@pytest.mark.gpu
def test_cpu_gpu_repeated_transition_parity(gpu_device):
    """Explicit matched demand, lead times and shipments agree across devices."""
    B = 8

    results = {}
    for dev in ("cpu", gpu_device):
        graph = compile_graph(BASELINE_CSV_DIR, device=dev)
        with open(CONFIGS_DIR / "lead_times" / "fixed.yaml") as f:
            lt_cfg = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_mod = LeadTimeModule(lt_cfg, graph, device=dev)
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
        ds = DemandSampler(demand_cfg, graph, device=dev)
        st = _fresh_state(graph, lt_mod, B=B)
        st.inventory[:] = 50.0

        for _ in range(5):
            step(
                st,
                torch.full((B, graph.num_actions), 2.0, device=dev),
                graph,
                ds,
                lt_mod,
                episode_length=20,
                demand_override=torch.full((B, graph.retailer_indices.numel(), graph.num_skus), 3.0, device=dev),
                lead_time_override=torch.ones(graph.num_edges, graph.num_skus, dtype=torch.long, device=dev),
            )
        results[dev] = {
            name: getattr(st, name).cpu() for name in (
                "inventory", "pipeline", "demand", "lost_sales", "realized_shipments",
                "cumulative_inventory", "cumulative_on_hand_units",
            )
        }

    for name in results["cpu"]:
        torch.testing.assert_close(results["cpu"][name], results[gpu_device][name], atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("supplier_value", [1e9, float("inf")])
def test_on_hand_metric_excludes_supplier_stock(graph, lead_time_module, zero_demand_sampler, supplier_value):
    state = _fresh_state(graph, lead_time_module, B=2)
    state.inventory[:, graph.supplier_mask, :] = supplier_value
    # Warehouse 0 SKU 0 and retailer 0 SKU 0 are independently countable.
    state.inventory[:, graph.node_name_to_idx["warehouse_0"], 0] = 7.0
    state.inventory[:, graph.node_name_to_idx["retailer_0"], 0] = 3.0
    for _ in range(2):
        step(state, _zero_actions(2, graph), graph, zero_demand_sampler,
             lead_time_module, episode_length=2)
    torch.testing.assert_close(state.cumulative_on_hand_units,
                               torch.full((2,), 20.0, device=_dev(graph)))


@pytest.mark.parametrize("depth", [1, 3, 8])
@pytest.mark.parametrize("buffered", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_pipeline_reference_aliases_and_resets(depth, buffered, device, monkeypatch):
    """Logical buckets survive arbitrary writes, dirty scratch, arrivals and resets."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from inventory_lab.config.policy import ObservationConstructionConfig
    from inventory_lab.envs.observations import build_obs
    from inventory_lab.sim.buffers import StepBuffers
    from inventory_lab.sim.kpi import compute_episode_kpis
    from inventory_lab.sim.policy_inputs import resolve_policy_inputs

    components = load_test_scenario_components("baseline", device=device)
    graph = components.graph
    states = [SimState.zeros(2, graph, depth, device, components.initial_inventory_template) for _ in range(2)]
    buffers = [StepBuffers.create(2, graph, depth, device) if buffered else None for _ in states]
    retained = [state.pipeline for state in states]
    views = [tensor[..., 0] for tensor in retained]
    initial = torch.arange(retained[0].numel(), dtype=torch.float32).reshape(retained[0].shape).remainder(5)
    for tensor in retained:
        tensor.copy_(initial)
    obs_config = ObservationConstructionConfig(time_scale_steps=4 * depth + 5)
    generator = torch.Generator().manual_seed(197)

    def reference(pipeline, shipments, bucket_idx, scratch):
        # Independent shift/insert oracle: no scratch, scatter or production helper.
        old = pipeline.clone()
        for slot in range(depth):
            shifted = old[..., slot + 1] if slot + 1 < depth else torch.zeros_like(shipments)
            pipeline[..., slot] = shifted + torch.where(bucket_idx[..., 0] == slot, shipments, 0.0)

    for period in range(4 * depth + 5):
        if period in (depth + 1, 3 * depth + 2):
            mask = torch.tensor([True, period == 3 * depth + 2], device=device)
            for state, tensor in zip(states, retained, strict=True):
                untouched = {key: value[1].clone() for key, value in vars(state).items()
                             if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 2}
                state.reset(mask)
                assert state.pipeline is tensor
                if period == depth + 1:
                    for key, expected in untouched.items():
                        torch.testing.assert_close(getattr(state, key)[1], expected, rtol=0, atol=0)
        if period == 2 * depth + 1:
            for state in states:
                state.reset_metrics()
        if period % 3 == 0:
            # A caller holding a view can schedule additional next-period arrivals.
            for view in views:
                view.add_(2.0)
        actions = torch.randint(1, 35, (2, graph.num_actions), generator=generator).float().to(device)
        demand = torch.randint(0, 12, states[0].demand.shape, generator=generator).float().to(device)
        lead_times = torch.randint(1, depth + 1, (2, graph.num_edges, graph.num_skus), generator=generator).to(device)
        # Cover maximum lead time and a shared fixed assignment as well as varying rows.
        if period % 4 == 0:
            lead_times.fill_(depth)
        if period % 5 == 0:
            lead_times = lead_times[0]
        old_pipeline = states[0].pipeline.clone()
        old_inventory = states[0].inventory.clone()
        arrival = torch.zeros_like(old_inventory)
        for edge, dst in enumerate(graph.edge_dst.cpu().tolist()):
            arrival[:, dst, :] += old_pipeline[:, edge, :, 0]
        outputs = []
        observations = []
        for index, state in enumerate(states):
            resolve_policy_inputs(
                state, graph, components.demand_sampler, components.lead_time_module, components.cost_module
            )
            if buffers[index] is not None:
                buffers[index].new_pipeline.fill_(float("nan"))
            with monkeypatch.context() as patcher:
                if index:
                    patcher.setattr(transition_module, "_advance_pipeline", reference)
                outputs.append(step(state, actions, graph, components.demand_sampler, components.lead_time_module,
                                    4 * depth + 5, components.cost_module, demand_override=demand,
                                    lead_time_override=lead_times, buffers=buffers[index], compute_detailed_costs=True))
            assert state.pipeline is retained[index]
            observations.append(build_obs(state, graph, obs_config))
        torch.testing.assert_close(states[0].inventory_after_arrivals, old_inventory + arrival)
        torch.testing.assert_close(states[0].pipeline.sum((1, 2, 3)),
                                   old_pipeline[..., 1:].sum((1, 2, 3)) + states[0].realized_shipments.sum((1, 2)))
        for key, actual in vars(states[0]).items():
            if isinstance(actual, torch.Tensor):
                torch.testing.assert_close(actual, getattr(states[1], key), atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(outputs[0], outputs[1])
        torch.testing.assert_close(observations[0], observations[1])
        torch.testing.assert_close(compute_episode_kpis(states[0], graph), compute_episode_kpis(states[1], graph))
        # Independently retained observations must not alias the mutable pipeline.
        snapshot = observations[0].clone()
        saved_pipeline = retained[0].clone()
        retained[0].add_(1)
        torch.testing.assert_close(observations[0], snapshot, rtol=0, atol=0)
        retained[0].copy_(saved_pipeline)


@pytest.mark.parametrize("mean,override,delay", [(1000.0, 1.0, 1), (1.49999999, None, 2)])
@pytest.mark.parametrize("buffered", [False, True])
def test_corrected_implicit_fixed_arrival_timing(graph, zero_demand_sampler, mean, override, delay, buffered):
    from inventory_lab.sim.buffers import StepBuffers

    config = ActualLeadTimeConfig.model_validate(dict(
        mode="fixed", family="deterministic", bucket_semantics="discrete_arrival_buckets",
        integer_projection="round",
        edge_groups={name: {"mean": mean} for name in ("INBOUND", "DELIVERY", "TRANSFER")},
        edge_overrides={} if override is None else {edge: {"mean": override} for edge in graph.edge_id_to_idx},
    ))
    module = LeadTimeModule(config, graph, _dev(graph))
    assert module.L_max == delay
    state = _fresh_state(graph, module, B=2)
    edge = graph.edge_id_to_idx["E-3"]
    source, destination = int(graph.edge_src[edge]), int(graph.edge_dst[edge])
    state.inventory[:, source, 0] = 20.0
    actions = _zero_actions(2, graph)
    actions[:, _find_action_idx(graph, "E-3", 0)] = 8.0
    buffers = StepBuffers.create(2, graph, module.L_max, _dev(graph)) if buffered else None
    if buffers is not None:
        buffers.new_pipeline.fill_(float("nan"))
    retained = state.pipeline
    for period in range(delay + 1):
        step(state, actions if period == 0 else _zero_actions(2, graph), graph,
             zero_demand_sampler, module, episode_length=delay + 1,
             demand_override=torch.zeros_like(state.demand), buffers=buffers)
        expected_pipeline = torch.zeros_like(state.pipeline)
        if period < delay:
            expected_pipeline[:, edge, 0, delay - period - 1] = 8.0
        torch.testing.assert_close(state.pipeline, expected_pipeline)
        assert state.pipeline is retained
        assert (state.inventory[:, source, 0] == 12.0).all()
        assert (state.inventory[:, destination, 0] == (8.0 if period == delay else 0.0)).all()
        assert (state.inventory.sum((1, 2)) + state.pipeline.sum((1, 2, 3)) == 20.0).all()
