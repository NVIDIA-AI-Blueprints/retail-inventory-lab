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

from inventory_lab.graph import compile_graph
from inventory_lab.sim import CostParameters, ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.state import build_initial_inventory_tensor

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "configs" / "networks" / "baseline_structure"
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

    def test_lead_time_forecast_starts_absent(self, state):
        assert state.lead_time_forecast is None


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

    def test_preserves_lead_time_forecast(self, baseline_graph_cpu):
        st = SimState.zeros(3, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
        st.lead_time_forecast = torch.arange(
            3 * baseline_graph_cpu.num_edges,
            dtype=torch.float32,
        ).reshape(3, baseline_graph_cpu.num_edges)
        before = st.lead_time_forecast.clone()

        st.reset_metrics(torch.tensor([True, False, True]))

        torch.testing.assert_close(st.lead_time_forecast, before)


class TestLeadTimeForecastLifecycle:
    def test_subset_preserves_selected_rows(self, baseline_graph_cpu):
        st = SimState.zeros(3, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
        st.lead_time_forecast = torch.arange(
            3 * baseline_graph_cpu.num_edges,
            dtype=torch.float32,
        ).reshape(3, baseline_graph_cpu.num_edges)
        indices = torch.tensor([2, 0])

        subset = st.subset(indices)

        assert subset.lead_time_forecast is not None
        torch.testing.assert_close(subset.lead_time_forecast, st.lead_time_forecast[indices])

    def test_masked_full_reset_clears_selected_rows(self, baseline_graph_cpu):
        st = SimState.zeros(3, baseline_graph_cpu, BASELINE_L_MAX, "cpu")
        st.lead_time_forecast = torch.arange(
            3 * baseline_graph_cpu.num_edges,
            dtype=torch.float32,
        ).reshape(3, baseline_graph_cpu.num_edges)
        before = st.lead_time_forecast.clone()
        mask = torch.tensor([False, True, False])

        st.reset(mask)

        assert st.lead_time_forecast is not None
        torch.testing.assert_close(st.lead_time_forecast[0], before[0])
        torch.testing.assert_close(
            st.lead_time_forecast[1],
            torch.zeros(baseline_graph_cpu.num_edges),
        )
        torch.testing.assert_close(st.lead_time_forecast[2], before[2])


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
            initial_inventory=InitialInventoryConfig(warehouse_0={99999: 100}),
        )
        with pytest.raises(ValueError, match="not found in compiled graph"):
            st.apply_initial_inventory(sim_cfg, baseline_graph_cpu)


# ---------------------------------------------------------------------------
# build_initial_inventory_tensor
# ---------------------------------------------------------------------------


def _make_sim_cfg(*, source="explicit", **kwargs):
    """Helper to construct a SimulatorConfig for tests."""
    from inventory_lab.config.simulator import SimulatorConfig

    defaults = dict(
        name="test",
        device="cpu",
        dtype="float32",
        num_envs=4,
        episode_horizon=10,
        reset_mode="masked_batched_reset",
        on_device_metrics=True,
        profile_step_timing=False,
        strict_determinism=False,
        initial_inventory_source=source,
    )
    defaults.update(kwargs)
    return SimulatorConfig(**defaults)


def _make_policy_cfg():
    """Build a small SSPolicyConfig matching the baseline structure."""
    from inventory_lab.config.policy import SSNodeParams, SSPolicyConfig, SSSkuParams

    return SSPolicyConfig(
        name="test_ss",
        family="sS",
        inventory_position_definition="on_hand_plus_pipeline",
        parameters={
            "warehouse_0": SSNodeParams(
                per_sku={
                    1001: SSSkuParams(s=113, S=223),
                    1002: SSSkuParams(s=101, S=205),
                }
            ),
            "retailer_0": SSNodeParams(
                per_sku={
                    1001: SSSkuParams(s=75, S=130),
                    1003: SSSkuParams(s=83, S=140),
                }
            ),
        },
    )


class TestBuildInitialInventoryTensor:
    """Tests for build_initial_inventory_tensor with both source modes.

    All index lookups go through the graph's own mapping dicts so the tests
    survive changes to the baseline network CSV files or SKU catalogue.
    """

    def _idx(self, graph, node_name: str) -> int:
        return graph.node_name_to_idx[node_name]

    def _sku(self, graph, sku_id: int) -> int:
        return graph.sku_id_to_idx[sku_id]

    def test_policy_S_per_sku_values(self, baseline_graph_cpu):
        g = baseline_graph_cpu
        sim_cfg = _make_sim_cfg(source="policy_S")
        policy_cfg = _make_policy_cfg()
        t = build_initial_inventory_tensor(
            sim_cfg,
            g,
            "cpu",
            policy_config=policy_cfg,
        )
        assert t.shape == (g.num_nodes, g.num_skus)

        # Every (node, SKU) in the policy gets its S value
        for node_name, params in policy_cfg.parameters.items():
            n = self._idx(g, node_name)
            assert params.per_sku is not None
            for sku_id, sku_params in params.per_sku.items():
                k = self._sku(g, int(sku_id))
                assert t[n, k].item() == sku_params.S

    def test_policy_S_non_listed_skus_are_zero(self, baseline_graph_cpu):
        g = baseline_graph_cpu
        sim_cfg = _make_sim_cfg(source="policy_S")
        policy_cfg = _make_policy_cfg()
        t = build_initial_inventory_tensor(
            sim_cfg,
            g,
            "cpu",
            policy_config=policy_cfg,
        )

        # SKUs NOT in the policy for a given node must be zero
        listed_pairs: set[tuple[int, int]] = set()
        for node_name, params in policy_cfg.parameters.items():
            n = self._idx(g, node_name)
            if params.per_sku:
                for sku_id in params.per_sku:
                    listed_pairs.add((n, self._sku(g, int(sku_id))))

        for n in range(g.num_nodes):
            for k in range(g.num_skus):
                if (n, k) not in listed_pairs:
                    assert t[n, k].item() == 0.0, f"Expected 0 for unlisted ({n}, {k}), got {t[n, k].item()}"

    def test_policy_S_supplier_gets_infinite_stock(self, baseline_graph_cpu):
        from inventory_lab.config.simulator import SupplierModelConfig

        g = baseline_graph_cpu
        sim_cfg = _make_sim_cfg(
            source="policy_S",
            supplier_model=SupplierModelConfig(mode="uncapacitated", infinite_stock=True),
        )
        policy_cfg = _make_policy_cfg()
        t = build_initial_inventory_tensor(
            sim_cfg,
            g,
            "cpu",
            policy_config=policy_cfg,
        )
        assert (t[g.supplier_mask] == 1e9).all()

    def test_policy_S_requires_policy_config(self, baseline_graph_cpu):
        sim_cfg = _make_sim_cfg(source="policy_S")
        with pytest.raises(ValueError, match="policy_config"):
            build_initial_inventory_tensor(sim_cfg, baseline_graph_cpu, "cpu")

    def test_explicit_source_preserves_behavior(self, baseline_graph_cpu):
        from inventory_lab.config.simulator import InitialInventoryConfig

        g = baseline_graph_cpu
        sim_cfg = _make_sim_cfg(
            source="explicit",
            initial_inventory=InitialInventoryConfig(warehouse_0={1001: 100, 1002: 200}),
        )
        t = build_initial_inventory_tensor(sim_cfg, g, "cpu")
        n = self._idx(g, "warehouse_0")
        assert t[n, self._sku(g, 1001)].item() == 100.0
        assert t[n, self._sku(g, 1002)].item() == 200.0
        # An unlisted SKU at the same node stays zero
        assert t[n, self._sku(g, 1003)].item() == 0.0

    def test_explicit_source_broadcast_scalar(self, baseline_graph_cpu):
        from inventory_lab.config.simulator import InitialInventoryConfig

        g = baseline_graph_cpu
        sim_cfg = _make_sim_cfg(
            source="explicit",
            initial_inventory=InitialInventoryConfig(warehouse_0=50),
        )
        t = build_initial_inventory_tensor(sim_cfg, g, "cpu")
        n = self._idx(g, "warehouse_0")
        assert (t[n] == 50.0).all()

    def test_policy_S_scalar_node_broadcasts(self, baseline_graph_cpu):
        """Legacy scalar (s, S) on a node broadcasts S to all SKUs."""
        from inventory_lab.config.policy import SSNodeParams, SSPolicyConfig

        g = baseline_graph_cpu
        policy_cfg = SSPolicyConfig(
            name="scalar_test",
            family="sS",
            inventory_position_definition="on_hand_plus_pipeline",
            parameters={
                "warehouse_0": SSNodeParams(s=100, S=250),
            },
        )
        sim_cfg = _make_sim_cfg(source="policy_S")
        t = build_initial_inventory_tensor(
            sim_cfg,
            g,
            "cpu",
            policy_config=policy_cfg,
        )
        n = self._idx(g, "warehouse_0")
        assert (t[n] == 250.0).all()

    def test_nodes_without_policy_are_zero(self, baseline_graph_cpu):
        g = baseline_graph_cpu
        sim_cfg = _make_sim_cfg(source="policy_S")
        policy_cfg = _make_policy_cfg()
        t = build_initial_inventory_tensor(
            sim_cfg,
            g,
            "cpu",
            policy_config=policy_cfg,
        )
        policy_nodes = set(policy_cfg.parameters.keys())
        for name, idx in g.node_name_to_idx.items():
            if name not in policy_nodes and not g.supplier_mask[idx]:
                assert t[idx].sum().item() == 0.0, f"Expected all zeros for node '{name}' (not in policy)"
