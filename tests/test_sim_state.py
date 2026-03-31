"""Tests for Phase 1C: Batched Simulator State.

Acceptance criteria (from PLAN.md):
- State initializes on the target device with correct shapes for the
  baseline-structure graph (N=5, E=7, K=10, N_ret=2, L_max=5).
- Masked reset zeros only flagged environments; unflagged environments
  are left unchanged.
- Unit tests pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.graph import compile_graph
from inventory_lab.sim import SimState

BASELINE_CSV_DIR = Path(__file__).parent.parent / "configs" / "networks" / "baseline_structure"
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
            assert t.device.type == target.type, (
                f"Tensor on {t.device}, expected {target}"
            )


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
# Code review fix: unknown node/SKU in apply_initial_inventory
# ---------------------------------------------------------------------------


class TestApplyInitialInventoryValidation:
    """apply_initial_inventory must raise on unknown node names and SKU IDs."""

    def test_unknown_node_raises(self, baseline_graph_cpu):
        from inventory_lab.config.simulator import InitialInventoryConfig, SimulatorConfig

        st = SimState.zeros(4, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
        sim_cfg = SimulatorConfig(
            name="test",
            device="cpu",
            dtype="float32",
            num_envs=4,
            episode_horizon=10,
            reset_mode="masked_batched_reset",
            on_device_metrics=True,
            profile_step_timing=False,
            strict_determinism=False,
            initial_inventory=InitialInventoryConfig(typo_node=100),
        )
        with pytest.raises(ValueError, match="not found in compiled graph"):
            st.apply_initial_inventory(sim_cfg, baseline_graph_cpu)

    def test_unknown_sku_raises(self, baseline_graph_cpu):
        from inventory_lab.config.simulator import InitialInventoryConfig, SimulatorConfig

        st = SimState.zeros(4, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
        sim_cfg = SimulatorConfig(
            name="test",
            device="cpu",
            dtype="float32",
            num_envs=4,
            episode_horizon=10,
            reset_mode="masked_batched_reset",
            on_device_metrics=True,
            profile_step_timing=False,
            strict_determinism=False,
            initial_inventory=InitialInventoryConfig(
                warehouse_0={99999: 100}
            ),
        )
        with pytest.raises(ValueError, match="not found in compiled graph"):
            st.apply_initial_inventory(sim_cfg, baseline_graph_cpu)
