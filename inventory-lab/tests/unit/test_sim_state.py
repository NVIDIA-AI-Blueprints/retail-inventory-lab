# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for batched simulator state.

Acceptance criteria:
- State initializes on the target device with correct shapes for the
  baseline-structure graph (N=5, E=7, K=10, N_ret=2, L_max=5).
- Masked reset zeros only flagged environments; unflagged environments
  are left unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.config.simulator import SupplierModelConfig
from inventory_lab.graph import compile_graph
from inventory_lab.sim import CostParameters, ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.state import build_scenario_initial_inventory_template

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"
BASELINE_L_MAX = 5  # determined by lead-time config; max lead time = 5 (E-2)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def baseline_graph_cpu():
    """Compile baseline graph on CPU once per module for shape/dtype/zero tests."""
    return compile_graph(BASELINE_CSV_DIR, device="cpu")


@pytest.fixture
def baseline_graph(device):
    """Per-test compile on the test device (cpu or cuda)."""
    return compile_graph(BASELINE_CSV_DIR, device=device)


# ---------------------------------------------------------------------------
# Shape checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 8])
def test_zero_state_tensor_contract(baseline_graph, device, batch):
    graph = baseline_graph
    state = SimState.zeros(batch, graph, BASELINE_L_MAX, device)
    n, e, k, r = graph.num_nodes, graph.num_edges, graph.num_skus, 2
    contracts = {
        "inventory": ((batch, n, k), torch.float32),
        "pipeline": ((batch, e, k, BASELINE_L_MAX), torch.float32),
        "time_step": ((batch,), torch.int64),
        "done": ((batch,), torch.bool),
        "lost_sales": ((batch, r, k), torch.float32),
        "demand": ((batch, r, k), torch.float32),
        "costs": ((batch, 5), torch.float32),
        "cumulative_cost": ((batch,), torch.float32),
        "cumulative_lost_sales": ((batch, r, k), torch.float32),
        "cumulative_demand": ((batch, r, k), torch.float32),
        "inventory_after_arrivals": ((batch, n, k), torch.float32),
    }
    for name, (shape, dtype) in contracts.items():
        tensor = getattr(state, name)
        assert tensor.shape == shape, name
        assert tensor.dtype == dtype, name
        assert tensor.device == torch.device(device), name
        assert torch.count_nonzero(tensor) == 0, name
    for name in (
        "measured_step_count",
        "cumulative_on_hand_units",
        "cumulative_pipeline_units",
        "cumulative_requested_quantity",
        "cumulative_accepted_quantity",
        "positive_requested_action_lines",
        "positive_accepted_action_lines",
        "constraint_binding_action_lines",
    ):
        tensor = getattr(state, name)
        assert tensor.shape == (batch,), name
        assert tensor.device == torch.device(device), name
        assert torch.count_nonzero(tensor) == 0, name
    assert state.policy_inputs is None


def test_subset_api_is_absent() -> None:
    assert not hasattr(SimState, "subset")


def test_physical_reset_clears_policy_inputs(baseline_graph_cpu) -> None:
    state = SimState.zeros(2, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
    costs = CostParameters(
        holding=torch.zeros(baseline_graph_cpu.num_nodes, baseline_graph_cpu.num_skus),
        lost_sales_penalty=torch.zeros(2, baseline_graph_cpu.num_skus),
        fixed_order=torch.zeros(baseline_graph_cpu.num_edges),
        variable_order=torch.zeros(baseline_graph_cpu.num_edges, baseline_graph_cpu.num_skus),
        shipping=torch.zeros(baseline_graph_cpu.num_edges, baseline_graph_cpu.num_skus),
    )
    state.policy_inputs = PolicyInputs(
        ForecastMoments(
            torch.zeros(2, 2, baseline_graph_cpu.num_skus),
            torch.zeros(2, 2, baseline_graph_cpu.num_skus),
        ),
        ForecastMoments(
            torch.ones(2, baseline_graph_cpu.num_edges),
            torch.zeros(2, baseline_graph_cpu.num_edges),
        ),
        costs,
    )
    state.reset(torch.tensor([True, False]))
    assert state.policy_inputs is None


# ---------------------------------------------------------------------------
# Dtype checks
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Device placement
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Zero initialisation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Masked reset
# ---------------------------------------------------------------------------


class TestMaskedReset:
    def _make_dirty_state(self, baseline_graph, device):
        """Return a state with non-zero values in every tensor."""
        B = 6
        st = SimState.zeros(B, baseline_graph, BASELINE_L_MAX, device)
        st.inventory[:] = 1.0
        st.pipeline[:] = 2.0
        st.time_step[:] = 3
        st.done[:] = True
        st.lost_sales[:] = 4.0
        st.demand[:] = 5.0
        st.costs[:] = 6.0
        st.cumulative_cost[:] = 7.0
        st.cumulative_lost_sales[:] = 8.0
        st.cumulative_demand[:] = 9.0
        st.inventory_after_arrivals[:] = 10.0
        return st

    def test_flagged_envs_zeroed(self, baseline_graph, device):
        st = self._make_dirty_state(baseline_graph, device)
        mask = torch.tensor([True, True, False, False, True, False], device=device)
        st.reset(mask)
        flagged = torch.where(mask)[0]
        assert st.inventory[flagged].sum().item() == 0.0
        assert st.pipeline[flagged].sum().item() == 0.0
        assert st.time_step[flagged].sum().item() == 0
        assert not st.done[flagged].any().item()
        assert st.cumulative_cost[flagged].sum().item() == 0.0
        assert st.inventory_after_arrivals[flagged].sum().item() == 0.0

    def test_unflagged_envs_unchanged(self, baseline_graph, device):
        st = self._make_dirty_state(baseline_graph, device)
        mask = torch.tensor([True, True, False, False, True, False], device=device)
        st.reset(mask)
        unflagged = torch.where(~mask)[0]
        # inventory was set to 1.0 and should remain 1.0 for unflagged envs
        assert (st.inventory[unflagged] == 1.0).all().item()
        assert (st.time_step[unflagged] == 3).all().item()
        assert st.done[unflagged].all().item()
        assert (st.cumulative_cost[unflagged] == 7.0).all().item()

    def test_all_reset(self, baseline_graph, device):
        st = self._make_dirty_state(baseline_graph, device)
        B = st.inventory.shape[0]
        mask = torch.ones(B, dtype=torch.bool, device=device)
        st.reset(mask)
        assert st.inventory.sum().item() == 0.0
        assert st.pipeline.sum().item() == 0.0
        assert not st.done.any().item()

    def test_none_reset(self, baseline_graph, device):
        st = self._make_dirty_state(baseline_graph, device)
        B = st.inventory.shape[0]
        mask = torch.zeros(B, dtype=torch.bool, device=device)
        st.reset(mask)
        # nothing should change
        assert (st.inventory == 1.0).all().item()
        assert (st.time_step == 3).all().item()

    def test_wrong_mask_shape_raises(self, baseline_graph, device):
        st = SimState.zeros(4, baseline_graph, BASELINE_L_MAX, device)
        bad_mask = torch.zeros(3, dtype=torch.bool, device=device)
        with pytest.raises(ValueError, match="mask shape"):
            st.reset(bad_mask)


class TestMetricReset:
    def test_partial_reset_preserves_physical_and_per_step_state(self, baseline_graph, device):
        st = SimState.zeros(3, baseline_graph, BASELINE_L_MAX, device)
        st.inventory.fill_(1.0)
        st.pipeline.fill_(2.0)
        st.time_step[:] = torch.tensor([4, 5, 6], device=device)
        st.done[:] = torch.tensor([False, True, False], device=device)
        st.lost_sales.fill_(3.0)
        st.demand.fill_(4.0)
        st.costs.fill_(5.0)
        st.realized_shipments.fill_(6.0)
        st.inventory_after_arrivals.fill_(7.0)

        metric_tensors = (
            st.cumulative_cost,
            st.cumulative_costs_by_component,
            st.cumulative_lost_sales,
            st.cumulative_demand,
            st.stockout_steps,
            st.cumulative_inventory,
            st.measured_step_count,
            st.cumulative_on_hand_units,
            st.cumulative_pipeline_units,
            st.cumulative_requested_quantity,
            st.cumulative_accepted_quantity,
            st.positive_requested_action_lines,
            st.positive_accepted_action_lines,
            st.constraint_binding_action_lines,
        )
        for tensor in metric_tensors:
            tensor.fill_(9)

        physical = {
            "inventory": st.inventory.clone(),
            "pipeline": st.pipeline.clone(),
            "time_step": st.time_step.clone(),
            "done": st.done.clone(),
            "lost_sales": st.lost_sales.clone(),
            "demand": st.demand.clone(),
            "costs": st.costs.clone(),
            "realized_shipments": st.realized_shipments.clone(),
            "inventory_after_arrivals": st.inventory_after_arrivals.clone(),
        }
        mask = torch.tensor([True, False, True], dtype=torch.bool, device=device)
        st.reset_metrics(mask)

        for name, expected in physical.items():
            torch.testing.assert_close(getattr(st, name), expected)
        for tensor in metric_tensors:
            assert (tensor[mask] == 0).all()
            assert (tensor[~mask] == 9).all()

    def test_mask_validation(self, baseline_graph_cpu):
        st = SimState.zeros(2, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
        with pytest.raises(ValueError, match="Boolean with shape"):
            st.reset_metrics(torch.ones(2))
        with pytest.raises(ValueError, match="Boolean with shape"):
            st.reset_metrics(torch.ones(3, dtype=torch.bool))


# ---------------------------------------------------------------------------
# Factory guard-rails
# ---------------------------------------------------------------------------


class TestFactoryValidation:
    def test_zero_batch_raises(self, baseline_graph_cpu):
        with pytest.raises(ValueError, match="batch_size"):
            SimState.zeros(0, baseline_graph_cpu, BASELINE_L_MAX, "cpu")

    def test_negative_batch_raises(self, baseline_graph_cpu):
        with pytest.raises(ValueError, match="batch_size"):
            SimState.zeros(-1, baseline_graph_cpu, BASELINE_L_MAX, "cpu")

    def test_zero_lmax_raises(self, baseline_graph_cpu):
        with pytest.raises(ValueError, match="L_max"):
            SimState.zeros(4, baseline_graph_cpu, 0, "cpu")


# ---------------------------------------------------------------------------
# Scenario-owned initial inventory
# ---------------------------------------------------------------------------


def test_scenario_initial_inventory_supports_per_node_and_per_sku(
    baseline_graph_cpu,
):
    template = build_scenario_initial_inventory_template(
        {
            "warehouse_0": {1001: 12.0, 1002: 7.0},
            "retailer_0": 3.0,
        },
        SupplierModelConfig(mode="uncapacitated", infinite_stock=True),
        baseline_graph_cpu,
        "cpu",
    )
    state = SimState.zeros(
        2,
        baseline_graph_cpu,
        BASELINE_L_MAX,
        "cpu",
        initial_inventory_template=template,
    )
    warehouse = baseline_graph_cpu.node_name_to_idx["warehouse_0"]
    retailer = baseline_graph_cpu.node_name_to_idx["retailer_0"]
    sku_1001 = baseline_graph_cpu.sku_id_to_idx[1001]
    sku_1002 = baseline_graph_cpu.sku_id_to_idx[1002]
    assert state.inventory[:, warehouse, sku_1001].tolist() == [12.0, 12.0]
    assert state.inventory[:, warehouse, sku_1002].tolist() == [7.0, 7.0]
    assert torch.all(state.inventory[:, retailer] == 3.0)
    assert torch.all(state.inventory[:, baseline_graph_cpu.supplier_mask] == 1e9)


def test_initial_inventory_template_is_reapplied_only_to_masked_rows(
    baseline_graph_cpu,
) -> None:
    template = torch.arange(
        baseline_graph_cpu.num_nodes * baseline_graph_cpu.num_skus,
        dtype=torch.float32,
    ).reshape(baseline_graph_cpu.num_nodes, baseline_graph_cpu.num_skus)
    state = SimState.zeros(
        3,
        baseline_graph_cpu,
        BASELINE_L_MAX,
        "cpu",
        initial_inventory_template=template,
    )
    expected_initial = template.unsqueeze(0).expand(3, -1, -1)
    assert torch.equal(state.inventory, expected_initial)

    state.inventory.add_(100.0)
    mask = torch.tensor([True, False, True])
    state.reset(mask)
    assert torch.equal(state.inventory[mask], expected_initial[mask])
    assert torch.equal(state.inventory[~mask], expected_initial[~mask] + 100.0)


@pytest.mark.parametrize(
    ("template", "message"),
    [
        (torch.zeros(1, 1), "shape"),
        (torch.zeros(5, 10, dtype=torch.float64), "dtype float32"),
    ],
)
def test_initial_inventory_template_validation(baseline_graph_cpu, template: torch.Tensor, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SimState.zeros(
            2,
            baseline_graph_cpu,
            BASELINE_L_MAX,
            "cpu",
            initial_inventory_template=template,
        )
