# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the KPI module (inventory_lab/sim/kpi.py).

Acceptance criteria:
- fill_rate, service_level correct on hand-computed scenarios.
- inventory_turns uses measured inventory, independent of cost fixtures.
- VaR / CVaR match the exact empirical tail-mass formula.
- All expected dict keys present.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.kpi import _var_cvar, compute_episode_kpis
from inventory_lab.sim.state import SimState

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"

# Expected KPI keys.
EXPECTED_KEYS = {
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
    "inventory_turns",
    "var_95",
    "cvar_95",
}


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


def _make_state(B: int, graph, L_max: int = 5) -> SimState:
    """Return a zeroed SimState."""
    return SimState.zeros(B, graph, L_max, str(_dev(graph)))


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------


class TestAllKeysPresent:
    def test_output_shapes(self, graph):
        B = 8
        N_ret = int(graph.retailer_mask.sum().item())
        K = graph.num_skus
        state = _make_state(B, graph)
        state.time_step[:] = 20
        kpis = compute_episode_kpis(state, graph)

        assert set(kpis) >= EXPECTED_KEYS
        assert kpis["fill_rate"].shape == (B,)
        assert kpis["fill_rate_by_node_sku"].shape == (B, N_ret, K)
        assert kpis["service_level"].shape == (B,)
        assert kpis["total_cost"].shape == (B,)
        assert kpis["cost_by_component"].shape == (B, 5)
        # VaR / CVaR are scalars (0-dim tensors or at most (1,)).
        assert kpis["var_95"].numel() == 1
        assert kpis["cvar_95"].numel() == 1


# ---------------------------------------------------------------------------
# Prefix selection
# ---------------------------------------------------------------------------


class TestRowCount:
    def test_partial_prefix_matches_full_batch_state_bitwise(self, graph):
        full_state = _make_state(4, graph)
        prefix_state = _make_state(2, graph)
        accumulator_names = (
            "cumulative_cost",
            "cumulative_costs_by_component",
            "cumulative_lost_sales",
            "cumulative_demand",
            "stockout_steps",
            "cumulative_inventory",
            "measured_step_count",
            "cumulative_on_hand_units",
            "cumulative_pipeline_units",
            "cumulative_requested_quantity",
            "cumulative_accepted_quantity",
            "positive_requested_action_lines",
            "positive_accepted_action_lines",
            "constraint_binding_action_lines",
        )

        for offset, name in enumerate(accumulator_names, start=1):
            tensor = getattr(full_state, name)
            values = torch.arange(tensor.numel(), dtype=tensor.dtype, device=tensor.device).reshape(tensor.shape)
            tensor.copy_(values.remainder(7).add(offset))
            getattr(prefix_state, name).copy_(tensor[:2])

        # Make the surplus rows obvious tail-risk outliers.
        full_state.cumulative_cost[:] = torch.tensor([2.0, 9.0, 1000.0, 2000.0], device=_dev(graph))
        prefix_state.cumulative_cost.copy_(full_state.cumulative_cost[:2])

        expected = compute_episode_kpis(prefix_state, graph)
        partial = compute_episode_kpis(full_state, graph, row_count=2)

        assert partial.keys() == expected.keys()
        for name in expected:
            assert torch.equal(partial[name], expected[name]), name
        assert partial["var_95"].item() == 9.0
        assert partial["cvar_95"].item() == 9.0

    @pytest.mark.parametrize("row_count", [0, -1, 5, True, 1.5])
    def test_invalid_row_count_fails(self, graph, row_count):
        state = _make_state(4, graph)
        with pytest.raises(ValueError, match="row_count"):
            compute_episode_kpis(state, graph, row_count=row_count)


# ---------------------------------------------------------------------------
# Fill rate
# ---------------------------------------------------------------------------


class TestFillRate:
    def test_perfect_fill_rate(self, graph):
        """No lost sales → fill rate = 1 everywhere."""
        B = 4
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 10

        state.cumulative_demand[:] = 100.0
        state.cumulative_lost_sales[:] = 0.0

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["fill_rate"], torch.ones(B, device=device), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(
            kpis["fill_rate_by_node_sku"],
            torch.ones_like(kpis["fill_rate_by_node_sku"]),
            atol=1e-5,
            rtol=0.0,
        )

    def test_zero_fill_rate(self, graph):
        """All demand lost → fill rate = 0."""
        B = 4
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 10

        state.cumulative_demand[:] = 50.0
        state.cumulative_lost_sales[:] = 50.0

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["fill_rate"], torch.zeros(B, device=device), atol=1e-5, rtol=0.0)

    def test_partial_fill_rate(self, graph):
        """Half demand fulfilled → fill rate = 0.5."""
        B = 1
        state = _make_state(B, graph)
        state.time_step[:] = 10

        state.cumulative_demand[:] = 100.0
        state.cumulative_lost_sales[:] = 50.0  # half lost

        kpis = compute_episode_kpis(state, graph)
        assert abs(kpis["fill_rate"][0].item() - 0.5) < 1e-5

    def test_no_demand_fill_rate_one(self, graph):
        """Convention: if no demand, fill rate = 1."""
        B = 3
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 10

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["fill_rate"], torch.ones(B, device=device), atol=1e-5, rtol=0.0)

    def test_fill_rate_bounded(self, graph):
        """Fill rate must always be in [0, 1]."""
        B = 16
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 10
        state.cumulative_demand[:] = torch.rand(B, 2, graph.num_skus, device=device).abs() * 100
        state.cumulative_lost_sales[:] = state.cumulative_demand * torch.rand_like(state.cumulative_demand)
        kpis = compute_episode_kpis(state, graph)
        assert (kpis["fill_rate"] >= 0.0).all()
        assert (kpis["fill_rate"] <= 1.0 + 1e-6).all()

    def test_fill_rate_per_env_independent(self, graph):
        """Different batch entries compute fill rates independently."""
        B = 2
        state = _make_state(B, graph)
        state.time_step[:] = 10

        state.cumulative_demand[0] = 100.0
        state.cumulative_lost_sales[0] = 0.0  # env 0: perfect fill

        state.cumulative_demand[1] = 100.0
        state.cumulative_lost_sales[1] = 100.0  # env 1: zero fill

        kpis = compute_episode_kpis(state, graph)
        assert abs(kpis["fill_rate"][0].item() - 1.0) < 1e-5
        assert abs(kpis["fill_rate"][1].item() - 0.0) < 1e-5


# ---------------------------------------------------------------------------
# Service level
# ---------------------------------------------------------------------------


class TestServiceLevel:
    def test_no_stockouts_service_one(self, graph):
        """Zero stockout_steps → service_level = 1."""
        B = 4
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 20

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["service_level"], torch.ones(B, device=device), atol=1e-5, rtol=0.0)

    def test_all_periods_stockout_service_zero(self, graph):
        """Stockout every period at every retailer-SKU → service_level ≈ 0."""
        B = 2
        T = 10
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = T
        state.measured_step_count[:] = T
        state.stockout_steps[:] = T

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["service_level"], torch.zeros(B, device=device), atol=1e-5, rtol=0.0)

    def test_half_periods_stockout(self, graph):
        """Stockout in half the periods → service_level = 0.5."""
        B = 1
        T = 20
        state = _make_state(B, graph)
        state.time_step[:] = T
        state.measured_step_count[:] = T
        state.stockout_steps[:] = T // 2  # half the periods

        kpis = compute_episode_kpis(state, graph)
        assert abs(kpis["service_level"][0].item() - 0.5) < 1e-5

    def test_service_level_bounded(self, graph):
        """Service level must be in [0, 1]."""
        B = 8
        T = 15
        state = _make_state(B, graph)
        state.time_step[:] = T
        state.measured_step_count[:] = T
        state.stockout_steps[:] = torch.randint(0, T + 1, state.stockout_steps.shape, device=_dev(graph))

        kpis = compute_episode_kpis(state, graph)
        assert (kpis["service_level"] >= 0.0).all()
        assert (kpis["service_level"] <= 1.0 + 1e-6).all()

    def test_service_level_at_t_zero(self, graph):
        """time_step=0 → denominator clamped to 1 → no division by zero."""
        B = 2
        state = _make_state(B, graph)
        # time_step stays 0.
        kpis = compute_episode_kpis(state, graph)
        assert not kpis["service_level"].isnan().any()


# ---------------------------------------------------------------------------
# Cost KPIs
# ---------------------------------------------------------------------------


class TestCostKpis:
    def test_total_cost_matches_cumulative_cost(self, graph):
        """total_cost KPI must equal state.cumulative_cost."""
        B = 4
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 10
        state.cumulative_cost[:] = torch.tensor([10.0, 20.0, 30.0, 40.0], device=device)

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["total_cost"], state.cumulative_cost)

    def test_cost_by_component_matches_accumulator(self, graph):
        """cost_by_component KPI must equal state.cumulative_costs_by_component."""
        B = 2
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 5
        state.cumulative_costs_by_component[:] = torch.tensor(
            [[10.0, 20.0, 5.0, 3.0, 2.0], [15.0, 25.0, 8.0, 4.0, 3.0]], device=device
        )
        state.cumulative_cost[:] = state.cumulative_costs_by_component.sum(dim=1)

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["cost_by_component"], state.cumulative_costs_by_component)

    def test_individual_cost_columns(self, graph):
        """Each named cost KPI is the correct column slice of cost_by_component."""
        B = 3
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 8
        costs = torch.tensor(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [6.0, 7.0, 8.0, 9.0, 10.0],
                [11.0, 12.0, 13.0, 14.0, 15.0],
            ],
            device=device,
        )
        state.cumulative_costs_by_component[:] = costs

        kpis = compute_episode_kpis(state, graph)
        torch.testing.assert_close(kpis["holding_cost"], costs[:, 0])
        torch.testing.assert_close(kpis["lost_sales_cost"], costs[:, 1])
        torch.testing.assert_close(kpis["fixed_cost"], costs[:, 2])
        torch.testing.assert_close(kpis["variable_cost"], costs[:, 3])
        torch.testing.assert_close(kpis["shipping_cost"], costs[:, 4])

    def test_state_backed_kpis_survive_state_reset(self, graph):
        """KPI outputs must snapshot mutable SimState accumulators."""
        B = 2
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 5
        state.cumulative_cost[:] = torch.tensor([11.0, 29.0], device=device)
        state.cumulative_costs_by_component[:] = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0, 1.0], [5.0, 6.0, 7.0, 8.0, 3.0]],
            device=device,
        )
        state.cumulative_demand[:] = 13.0
        state.cumulative_lost_sales[:] = 4.0

        expected_total = state.cumulative_cost.clone()
        expected_components = state.cumulative_costs_by_component.clone()
        expected_demand = state.cumulative_demand.clone()
        expected_lost = state.cumulative_lost_sales.clone()
        kpis = compute_episode_kpis(state, graph)

        state.reset(torch.ones(B, dtype=torch.bool, device=device))

        torch.testing.assert_close(kpis["total_cost"], expected_total)
        torch.testing.assert_close(kpis["cost_by_component"], expected_components)
        torch.testing.assert_close(kpis["holding_cost"], expected_components[:, 0])
        torch.testing.assert_close(kpis["cumulative_demand_by_node_sku"], expected_demand)
        torch.testing.assert_close(kpis["cumulative_lost_sales_by_node_sku"], expected_lost)
        assert kpis["total_cost"].data_ptr() != state.cumulative_cost.data_ptr()
        assert kpis["cost_by_component"].data_ptr() != state.cumulative_costs_by_component.data_ptr()


# ---------------------------------------------------------------------------
# Working capital proxy and inventory turns
# ---------------------------------------------------------------------------


class TestInventoryTurns:
    def test_absent_working_capital_proxy(self, graph):
        B = 4
        state = _make_state(B, graph)
        state.measured_step_count[:] = 10
        state.cumulative_inventory[:] = 100.0
        state.cumulative_on_hand_units[:] = state.cumulative_inventory[:, ~graph.supplier_mask, :].sum(dim=(1, 2))
        state.cumulative_demand[:] = 50.0

        kpis = compute_episode_kpis(state, graph)
        assert "working_capital_proxy" not in kpis

    def test_inventory_turns_nonzero(self, graph):
        """Non-zero demand and inventory give positive cost-independent turns."""
        B = 4
        state = _make_state(B, graph)
        state.measured_step_count[:] = 10
        state.cumulative_inventory[:] = 50.0
        state.cumulative_on_hand_units[:] = state.cumulative_inventory[:, ~graph.supplier_mask, :].sum(dim=(1, 2))
        state.cumulative_demand[:] = 200.0

        kpis = compute_episode_kpis(state, graph)
        assert (kpis["inventory_turns"] > 0.0).all()

    def test_inventory_turns_scales_with_demand(self, graph):
        """Doubling demand doubles inventory turns (avg inventory fixed)."""
        B = 1
        state_low = _make_state(B, graph)
        state_low.measured_step_count[:] = 10
        state_low.cumulative_inventory[:] = 50.0
        state_low.cumulative_on_hand_units[:] = state_low.cumulative_inventory[:, ~graph.supplier_mask, :].sum(
            dim=(1, 2)
        )
        state_low.cumulative_demand[:] = 100.0

        state_high = _make_state(B, graph)
        state_high.measured_step_count[:] = 10
        state_high.cumulative_inventory[:] = 50.0
        state_high.cumulative_on_hand_units[:] = state_high.cumulative_inventory[:, ~graph.supplier_mask, :].sum(
            dim=(1, 2)
        )
        state_high.cumulative_demand[:] = 200.0

        kpis_low = compute_episode_kpis(state_low, graph)
        kpis_high = compute_episode_kpis(state_high, graph)

        ratio = kpis_high["inventory_turns"][0].item() / kpis_low["inventory_turns"][0].item()
        assert abs(ratio - 2.0) < 1e-4, f"Expected ratio=2.0, got {ratio}"

    def test_supplier_inventory_is_excluded_from_turns(self, graph):
        B = 1
        state = _make_state(B, graph)
        state.measured_step_count[:] = 10

        # Only put inventory at supplier nodes.
        state.cumulative_inventory[:] = 0.0
        state.cumulative_inventory[:, graph.supplier_mask, :] = 1000.0

        kpis = compute_episode_kpis(state, graph)
        assert kpis["inventory_turns"].sum().item() == 0.0


# ---------------------------------------------------------------------------
# VaR and CVaR
# ---------------------------------------------------------------------------


@pytest.mark.regression
class TestVarCvar:
    @pytest.mark.parametrize(
        "costs, expected_var, expected_cvar",
        [
            ([0.0] * 19 + [1000.0], 0.0, 1000.0),
            (list(range(20)), 18.0, 19.0),
            (list(range(30)), 28.0, 86.0 / 3.0),
        ],
        ids=["outlier", "integer-tail", "fractional-tail"],
    )
    def test_episode_tail_metrics(self, graph, costs, expected_var, expected_cvar):
        state = _make_state(len(costs), graph)
        state.cumulative_cost.copy_(torch.tensor(costs, device=_dev(graph)))
        kpis = compute_episode_kpis(state, graph)
        assert kpis["var_95"].item() == pytest.approx(expected_var)
        assert kpis["cvar_95"].item() == pytest.approx(expected_cvar)

    def test_empty_cost_vector_preserves_zero_scalars(self, device):
        var, cvar = _var_cvar(torch.empty(0, device=device))
        for value in (var, cvar):
            assert value.shape == torch.Size([])
            assert value.device == torch.device(device)
            assert value.dtype == torch.float32
            assert value.item() == 0.0

    def test_single_env_var_equals_cost(self, graph):
        """With B=1, VaR and CVaR equal the single episode cost."""
        B = 1
        state = _make_state(B, graph)
        state.time_step[:] = 10
        state.cumulative_cost[:] = 42.5

        kpis = compute_episode_kpis(state, graph)
        assert abs(kpis["var_95"].item() - 42.5) < 1e-4
        assert abs(kpis["cvar_95"].item() - 42.5) < 1e-4

    def test_var_cvar_scalar(self, graph):
        """VaR and CVaR are scalar tensors (numel == 1)."""
        B = 100
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 20
        state.cumulative_cost[:] = torch.arange(B, dtype=torch.float32, device=device)

        kpis = compute_episode_kpis(state, graph)
        assert kpis["var_95"].numel() == 1
        assert kpis["cvar_95"].numel() == 1

    def test_var_at_95th_percentile(self, graph):
        """VaR_95 is the 95th-percentile episode cost.

        With B=100 costs [0..99], index = ceil(0.95*100)-1 = 94, value = 94.
        CVaR uses exactly five samples: (95+96+97+98+99)/5 = 97.
        """
        B = 100
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 20
        state.cumulative_cost[:] = torch.arange(B, dtype=torch.float32, device=device)

        kpis = compute_episode_kpis(state, graph)
        assert abs(kpis["var_95"].item() - 94.0) < 1e-4
        assert abs(kpis["cvar_95"].item() - 97.0) < 1e-4

    def test_cvar_geq_var(self, graph):
        """CVaR >= VaR by definition."""
        B = 50
        device = _dev(graph)
        state = _make_state(B, graph)
        state.time_step[:] = 10
        state.cumulative_cost[:] = torch.rand(B, device=device) * 100.0

        kpis = compute_episode_kpis(state, graph)
        assert kpis["cvar_95"].item() >= kpis["var_95"].item() - 1e-5

    def test_var_cvar_uniform_costs(self, graph):
        """Uniform costs → VaR = CVaR = that cost."""
        B = 20
        state = _make_state(B, graph)
        state.time_step[:] = 5
        state.cumulative_cost[:] = 10.0  # identical costs

        kpis = compute_episode_kpis(state, graph)
        assert abs(kpis["var_95"].item() - 10.0) < 1e-4
        assert abs(kpis["cvar_95"].item() - 10.0) < 1e-4


# ---------------------------------------------------------------------------
# End-to-end: multi-step rollout with cost_module
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestEndToEndKpis:
    def test_kpis_after_multi_step_rollout(self, graph, cost_module):
        """Run T steps with deterministic zero actions, verify KPI consistency."""
        from pathlib import Path

        import yaml

        from inventory_lab.config.demand import ActualDemandConfig
        from inventory_lab.config.lead_time import ActualLeadTimeConfig
        from inventory_lab.sim.demand import DemandSampler
        from inventory_lab.sim.lead_time import LeadTimeModule
        from inventory_lab.sim.transition import step

        configs_dir = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"
        device = str(_dev(graph))
        with open(configs_dir / "lead_times" / "fixed.yaml") as f:
            lt_cfg = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_module = LeadTimeModule(lt_cfg, graph, device=device)

        demand_cfg = ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {
                    "retailer_0": {"mean": 5.0, "std": 0.0},
                    "retailer_1": {"mean": 3.0, "std": 0.0},
                },
            }
        )
        demand_sampler = DemandSampler(demand_cfg, graph, device=device)

        B = 8
        T = 20
        state = SimState.zeros(B, graph, lt_module.L_max, device)
        state.inventory[:] = 200.0
        from inventory_lab.sim.policy_inputs import resolve_policy_inputs

        resolve_policy_inputs(state, graph, demand_sampler, lt_module, cost_module)

        gen = torch.Generator(device=device)
        gen.manual_seed(0)

        for _ in range(T):
            actions = torch.zeros(B, graph.num_actions, device=device)
            step(
                state,
                actions,
                graph,
                demand_sampler,
                lt_module,
                episode_length=T,
                cost_module=cost_module,
                generator=gen,
            )

        kpis = compute_episode_kpis(state, graph)

        # time_step = T after T steps.
        assert (state.time_step == T).all()

        # With large initial stock and zero actions, demand should be served.
        # Fill rate should be close to 1 (demand ≤ inventory each step).
        assert (kpis["fill_rate"] > 0.9).all(), f"Expected fill_rate > 0.9, got {kpis['fill_rate']}"

        # Service level close to 1.
        assert (kpis["service_level"] > 0.9).all()

        # Total cost equals sum of cost_by_component.
        cost_sum = kpis["cost_by_component"].sum(dim=1)
        torch.testing.assert_close(kpis["total_cost"], cost_sum, atol=1e-4, rtol=0.0)

        # Inventory turns remain cost-independent and positive.
        assert (kpis["inventory_turns"] > 0.0).all()

        # CVaR >= VaR.
        assert kpis["cvar_95"].item() >= kpis["var_95"].item() - 1e-5

    def test_cumulative_cost_equals_sum_of_step_costs(self, graph, cost_module):
        """cumulative_cost must equal sum of per-step total_cost from step()."""
        from pathlib import Path

        import yaml

        from inventory_lab.config.demand import ActualDemandConfig
        from inventory_lab.config.lead_time import ActualLeadTimeConfig
        from inventory_lab.sim.demand import DemandSampler
        from inventory_lab.sim.lead_time import LeadTimeModule
        from inventory_lab.sim.transition import step

        configs_dir = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"
        device = str(_dev(graph))
        with open(configs_dir / "lead_times" / "fixed.yaml") as f:
            lt_cfg = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_module = LeadTimeModule(lt_cfg, graph, device=device)

        demand_cfg = ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {
                    "retailer_0": {"mean": 2.0, "std": 0.0},
                    "retailer_1": {"mean": 2.0, "std": 0.0},
                },
            }
        )
        demand_sampler = DemandSampler(demand_cfg, graph, device=device)

        B = 4
        T = 15
        state = SimState.zeros(B, graph, lt_module.L_max, device)
        state.inventory[:] = 100.0
        from inventory_lab.sim.policy_inputs import resolve_policy_inputs

        resolve_policy_inputs(state, graph, demand_sampler, lt_module, cost_module)

        gen = torch.Generator(device=device)
        gen.manual_seed(7)

        running_cost = torch.zeros(B, device=device)
        for _ in range(T):
            actions = torch.zeros(B, graph.num_actions, device=device)
            reward = step(
                state,
                actions,
                graph,
                demand_sampler,
                lt_module,
                episode_length=T,
                cost_module=cost_module,
                generator=gen,
            )
            running_cost += -reward

        torch.testing.assert_close(state.cumulative_cost, running_cost, atol=1e-4, rtol=0.0)


# ---------------------------------------------------------------------------
# GPU-specific smoke tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.smoke
class TestGPUKpis:
    """GPU-only test verifying KPI computation on CUDA tensors."""

    def test_kpis_on_gpu(self, gpu_device):
        """compute_episode_kpis with GPU tensors returns correct device and values."""
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)

        B = 16
        state = SimState.zeros(B, graph, 5, gpu_device)
        state.time_step[:] = 10
        state.cumulative_demand[:] = 100.0
        state.cumulative_lost_sales[:] = 20.0
        state.cumulative_cost[:] = torch.arange(B, dtype=torch.float32, device=gpu_device)

        kpis = compute_episode_kpis(state, graph)

        assert str(kpis["fill_rate"].device).startswith("cuda")
        assert str(kpis["service_level"].device).startswith("cuda")
        assert str(kpis["total_cost"].device).startswith("cuda")

        expected_fill = 0.8  # 1 - 20/100
        assert (kpis["fill_rate"] - expected_fill).abs().max().item() < 1e-4


@pytest.mark.parametrize("supplier_value", [1e9, float("inf")])
def test_partial_inventory_turns_match_measured_window_arithmetic(graph, supplier_value):
    state = _make_state(3, graph)
    state.time_step[:] = 7  # Includes warm-up; the denominator must use 2.
    state.measured_step_count[:] = 2
    state.cumulative_inventory[:, graph.supplier_mask, :] = supplier_value
    warehouse = graph.node_name_to_idx["warehouse_0"]
    state.cumulative_inventory[:, warehouse, 0] = torch.tensor([8.0, 12.0, 900.0], device=_dev(graph))
    state.cumulative_on_hand_units[:] = torch.tensor([8.0, 12.0, 900.0], device=_dev(graph))
    state.cumulative_demand[:, 0, 0] = torch.tensor([20.0, 12.0, 900.0], device=_dev(graph))
    result = compute_episode_kpis(state, graph, row_count=2)
    torch.testing.assert_close(result["inventory_turns"], torch.tensor([5.0, 2.0], device=_dev(graph)))


def test_partial_kpis_read_only_accumulators(graph):
    state = _make_state(4, graph)
    state.measured_step_count.fill_(3)
    state.cumulative_cost[:] = torch.tensor([3.0, 6.0, 999.0, 999.0], device=_dev(graph))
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
    kpis = compute_episode_kpis(state, graph, row_count=2)
    torch.testing.assert_close(kpis["total_cost"], torch.tensor([3.0, 6.0], device=_dev(graph)))
    torch.testing.assert_close(kpis["average_daily_total_cost"], torch.tensor([1.0, 2.0], device=_dev(graph)))
