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

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "src" / "scenarios" / "baseline" / "graph"
BASELINE_L_MAX = 5  # determined by lead-time config; max lead time = 5 (E-2)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def baseline_graph_cpu():
    """Compile baseline graph on CPU once per module for shape/dtype/zero tests."""
    return compile_graph(BASELINE_CSV_DIR, device="cpu")


@pytest.fixture(scope="module")
def batch_size() -> int:
    return 8


@pytest.fixture(scope="module")
def state(baseline_graph_cpu, batch_size):
    return SimState.zeros(batch_size, baseline_graph_cpu, BASELINE_L_MAX, "cpu")


@pytest.fixture
def baseline_graph(device):
    """Per-test compile on the test device (cpu or cuda)."""
    return compile_graph(BASELINE_CSV_DIR, device=device)


# ---------------------------------------------------------------------------
# Shape checks
# ---------------------------------------------------------------------------


class TestShapes:
    def test_inventory_shape(self, state, batch_size, baseline_scenario_dims):
        N, K = baseline_scenario_dims["N"], baseline_scenario_dims["K"]
        assert state.inventory.shape == (batch_size, N, K)

    def test_pipeline_shape(self, state, batch_size, baseline_scenario_dims):
        E = baseline_scenario_dims["E"]
        K = baseline_scenario_dims["K"]
        L = baseline_scenario_dims["L_max"]
        assert state.pipeline.shape == (batch_size, E, K, L)

    def test_time_step_shape(self, state, batch_size):
        assert state.time_step.shape == (batch_size,)

    def test_done_shape(self, state, batch_size):
        assert state.done.shape == (batch_size,)

    def test_lost_sales_shape(self, state, batch_size, baseline_scenario_dims):
        N_ret, K = baseline_scenario_dims["N_ret"], baseline_scenario_dims["K"]
        assert state.lost_sales.shape == (batch_size, N_ret, K)

    def test_demand_shape(self, state, batch_size, baseline_scenario_dims):
        N_ret, K = baseline_scenario_dims["N_ret"], baseline_scenario_dims["K"]
        assert state.demand.shape == (batch_size, N_ret, K)

    def test_costs_shape(self, state, batch_size):
        assert state.costs.shape == (batch_size, 5)

    def test_cumulative_cost_shape(self, state, batch_size):
        assert state.cumulative_cost.shape == (batch_size,)

    def test_cumulative_lost_sales_shape(self, state, batch_size, baseline_scenario_dims):
        N_ret, K = baseline_scenario_dims["N_ret"], baseline_scenario_dims["K"]
        assert state.cumulative_lost_sales.shape == (batch_size, N_ret, K)

    def test_cumulative_demand_shape(self, state, batch_size, baseline_scenario_dims):
        N_ret, K = baseline_scenario_dims["N_ret"], baseline_scenario_dims["K"]
        assert state.cumulative_demand.shape == (batch_size, N_ret, K)

    def test_inventory_after_arrivals_shape(self, state, batch_size, baseline_scenario_dims):
        N, K = baseline_scenario_dims["N"], baseline_scenario_dims["K"]
        assert state.inventory_after_arrivals.shape == (batch_size, N, K)

    def test_measured_metric_shapes(self, state, batch_size):
        assert state.measured_step_count.shape == (batch_size,)
        assert state.cumulative_on_hand_units.shape == (batch_size,)
        assert state.cumulative_pipeline_units.shape == (batch_size,)
        assert state.cumulative_requested_quantity.shape == (batch_size,)
        assert state.cumulative_accepted_quantity.shape == (batch_size,)
        assert state.positive_requested_action_lines.shape == (batch_size,)
        assert state.positive_accepted_action_lines.shape == (batch_size,)
        assert state.constraint_binding_action_lines.shape == (batch_size,)

    def test_policy_inputs_starts_absent(self, state):
        assert state.policy_inputs is None

def test_subset_slices_forecasts_and_preserves_shared_cost_identity(
    baseline_graph_cpu,
) -> None:
    state = SimState.zeros(3, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
    costs = CostParameters(
        holding=torch.zeros(
            baseline_graph_cpu.num_nodes, baseline_graph_cpu.num_skus
        ),
        lost_sales_penalty=torch.zeros(2, baseline_graph_cpu.num_skus),
        fixed_order=torch.zeros(baseline_graph_cpu.num_edges),
        variable_order=torch.zeros(
            baseline_graph_cpu.num_edges, baseline_graph_cpu.num_skus
        ),
        shipping=torch.zeros(
            baseline_graph_cpu.num_edges, baseline_graph_cpu.num_skus
        ),
    )
    state.policy_inputs = PolicyInputs(
        demand_forecast=ForecastMoments(
            torch.arange(
                3 * 2 * baseline_graph_cpu.num_skus, dtype=torch.float32
            ).reshape(3, 2, baseline_graph_cpu.num_skus),
            torch.zeros(3, 2, baseline_graph_cpu.num_skus),
        ),
        lead_time_forecast=ForecastMoments(
            torch.ones(3, baseline_graph_cpu.num_edges),
            torch.zeros(3, baseline_graph_cpu.num_edges),
        ),
        costs=costs,
    )

    subset = state.subset(torch.tensor([2, 0]))

    assert subset.policy_inputs is not None
    torch.testing.assert_close(
        subset.policy_inputs.demand_forecast.mu,
        state.policy_inputs.demand_forecast.mu[[2, 0]],
    )
    assert subset.policy_inputs.costs is costs


def test_physical_reset_clears_policy_inputs(baseline_graph_cpu) -> None:
    state = SimState.zeros(2, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
    costs = CostParameters(
        holding=torch.zeros(
            baseline_graph_cpu.num_nodes, baseline_graph_cpu.num_skus
        ),
        lost_sales_penalty=torch.zeros(2, baseline_graph_cpu.num_skus),
        fixed_order=torch.zeros(baseline_graph_cpu.num_edges),
        variable_order=torch.zeros(
            baseline_graph_cpu.num_edges, baseline_graph_cpu.num_skus
        ),
        shipping=torch.zeros(
            baseline_graph_cpu.num_edges, baseline_graph_cpu.num_skus
        ),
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


class TestDtypes:
    def test_inventory_float32(self, state):
        assert state.inventory.dtype == torch.float32

    def test_pipeline_float32(self, state):
        assert state.pipeline.dtype == torch.float32

    def test_time_step_int64(self, state):
        assert state.time_step.dtype == torch.int64

    def test_done_bool(self, state):
        assert state.done.dtype == torch.bool

    def test_costs_float32(self, state):
        assert state.costs.dtype == torch.float32

    def test_cumulative_cost_float32(self, state):
        assert state.cumulative_cost.dtype == torch.float32

    def test_inventory_after_arrivals_float32(self, state):
        assert state.inventory_after_arrivals.dtype == torch.float32


# ---------------------------------------------------------------------------
# Device placement
# ---------------------------------------------------------------------------


class TestDevicePlacement:
    def test_all_tensors_on_device(self, baseline_graph, device):
        target = torch.device(device)
        st = SimState.zeros(4, baseline_graph, BASELINE_L_MAX, device)
        tensors = [
            st.inventory,
            st.pipeline,
            st.time_step,
            st.done,
            st.lost_sales,
            st.demand,
            st.costs,
            st.cumulative_cost,
            st.cumulative_lost_sales,
            st.cumulative_demand,
            st.inventory_after_arrivals,
        ]
        for t in tensors:
            assert t.device.type == target.type, f"Tensor on {t.device}, expected {target}"


# ---------------------------------------------------------------------------
# Zero initialisation
# ---------------------------------------------------------------------------


class TestZeroInit:
    def test_inventory_all_zero(self, state):
        assert state.inventory.sum().item() == 0.0

    def test_pipeline_all_zero(self, state):
        assert state.pipeline.sum().item() == 0.0

    def test_time_step_all_zero(self, state):
        assert state.time_step.sum().item() == 0

    def test_done_all_false(self, state):
        assert not state.done.any().item()

    def test_costs_all_zero(self, state):
        assert state.costs.sum().item() == 0.0

    def test_cumulative_cost_all_zero(self, state):
        assert state.cumulative_cost.sum().item() == 0.0

    def test_inventory_after_arrivals_all_zero(self, state):
        assert state.inventory_after_arrivals.sum().item() == 0.0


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
def test_initial_inventory_template_validation(
    baseline_graph_cpu, template: torch.Tensor, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        SimState.zeros(
            2,
            baseline_graph_cpu,
            BASELINE_L_MAX,
            "cpu",
            initial_inventory_template=template,
        )
