"""Hypothesis-driven property tests for simulator invariants.

Uses hypothesis to generate randomized inputs and verify that core simulator
invariants hold across a wide range of scenarios. Complements the manually
constructed tests in test_invariants.py.

Required invariants (from docs/simulator_tests.md):
1. Inventory never negative
2. Shipments never exceed available inventory
3. Pipeline quantities conserved across bucket shifts
4. Cost components finite when inputs finite
5. Batched resets only modify flagged environments
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from inventory_lab.config.cost import CostConfig
from inventory_lab.config.demand import DemandConfig
from inventory_lab.config.lead_time import LeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step

BASELINE_CSV_DIR = Path(__file__).parent.parent / "configs" / "networks" / "baseline_structure"
CONFIGS_DIR = Path(__file__).parent.parent / "configs"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


def _dev(graph) -> torch.device:
    return graph.node_types.device


@pytest.fixture(params=_available_devices(), scope="module")
def graph(request):
    return compile_graph(BASELINE_CSV_DIR, device=request.param)


@pytest.fixture(scope="module")
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = LeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture(scope="module")
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = DemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture(scope="module")
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = CostConfig.model_validate(raw)
    return CostModule(config, graph, device=str(_dev(graph)))


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Batch sizes from small to moderate
batch_sizes = st.sampled_from([1, 2, 4, 8, 16])

# Seeds for reproducibility variation
seeds = st.integers(min_value=0, max_value=2**31 - 1)

# Initial inventory levels including edge cases
init_inventory = st.sampled_from([0.0, 1.0, 5.0, 50.0, 200.0, 1000.0])

# Number of rollout steps
num_steps = st.integers(min_value=1, max_value=15)

# Action scale factors
action_scales = st.sampled_from([0.0, 0.1, 1.0, 10.0, 100.0])


# ---------------------------------------------------------------------------
# Invariant 1: Inventory nonnegativity
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestInventoryNonnegativityHypothesis:
    """Inventory must never go negative regardless of random actions and demand."""

    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        seed=seeds,
        B=batch_sizes,
        inv_level=init_inventory,
        steps=num_steps,
        scale=action_scales,
    )
    def test_inventory_nonneg(
        self, graph, lead_time_module, demand_sampler,
        seed, B, inv_level, steps, scale,
    ):
        device = str(_dev(graph))
        st_state = SimState.zeros(B, graph, lead_time_module.L_max, device=device)
        st_state.inventory[:] = inv_level

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        for _ in range(steps):
            actions = torch.rand(
                B, graph.num_actions, device=device
            ) * scale
            step(
                st_state, actions, graph, demand_sampler, lead_time_module,
                episode_length=100, generator=gen,
            )
            assert (st_state.inventory >= -1e-4).all(), (
                f"Inventory went negative: min={st_state.inventory.min().item():.6f}"
            )


# ---------------------------------------------------------------------------
# Invariant 2: Shipments never exceed available inventory
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestShipmentConservationHypothesis:
    """Total shipped from non-supplier source must not exceed on-hand inventory."""

    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        seed=seeds,
        B=batch_sizes,
        inv_level=init_inventory,
        scale=action_scales,
    )
    def test_shipment_conservation(
        self, graph, lead_time_module, demand_sampler,
        seed, B, inv_level, scale,
    ):
        from inventory_lab.sim.rationing import proportional_rationing

        device = str(_dev(graph))
        st_state = SimState.zeros(B, graph, lead_time_module.L_max, device=device)
        st_state.inventory[:] = inv_level

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        # Run a few steps to get non-trivial state
        for _ in range(3):
            actions = torch.rand(B, graph.num_actions, device=device) * scale
            step(
                st_state, actions, graph, demand_sampler, lead_time_module,
                episode_length=100, generator=gen,
            )

        # Now check rationing directly on current inventory
        actions = torch.rand(B, graph.num_actions, device=device) * scale
        a_bar = proportional_rationing(actions, st_state.inventory, graph)

        # For each non-supplier source node, total shipped <= inventory
        E = graph.num_edges
        K = graph.num_skus
        N = graph.num_nodes
        edge_src_exp = graph.edge_src.view(1, E, 1).expand(B, E, K)
        total_shipped = torch.zeros(B, N, K, dtype=torch.float32, device=device)
        total_shipped.scatter_add_(1, edge_src_exp, a_bar)

        for n in range(N):
            if graph.supplier_mask[n]:
                continue
            excess = total_shipped[:, n, :] - st_state.inventory[:, n, :] - 1e-4
            assert (excess <= 0).all(), (
                f"Node {n}: shipped exceeds inventory by {excess.max().item():.6f}"
            )


# ---------------------------------------------------------------------------
# Invariant 3: Cost components finite when inputs finite
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestCostFinitenessHypothesis:
    """Cost components must be finite when all inputs are finite."""

    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        seed=seeds,
        B=batch_sizes,
        inv_level=init_inventory,
        steps=num_steps,
        scale=action_scales,
    )
    def test_costs_finite(
        self, graph, lead_time_module, demand_sampler, cost_module,
        seed, B, inv_level, steps, scale,
    ):
        device = str(_dev(graph))
        st_state = SimState.zeros(B, graph, lead_time_module.L_max, device=device)
        st_state.inventory[:] = inv_level

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        for _ in range(steps):
            actions = torch.rand(B, graph.num_actions, device=device) * scale
            step(
                st_state, actions, graph, demand_sampler, lead_time_module,
                episode_length=100, generator=gen, cost_module=cost_module,
            )
            assert st_state.costs.isfinite().all(), (
                f"Non-finite costs: {st_state.costs[~st_state.costs.isfinite()]}"
            )
            assert st_state.cumulative_cost.isfinite().all(), (
                "Non-finite cumulative cost"
            )


# ---------------------------------------------------------------------------
# Invariant 4: Batched resets only modify flagged environments
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestBatchedResetIsolationHypothesis:
    """Reset with a mask must only modify flagged environments."""

    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        seed=seeds,
        B=st.sampled_from([4, 8, 16]),
        steps=st.integers(min_value=1, max_value=5),
    )
    def test_reset_isolation(
        self, graph, lead_time_module, demand_sampler,
        seed, B, steps,
    ):
        device = str(_dev(graph))
        st_state = SimState.zeros(B, graph, lead_time_module.L_max, device=device)
        st_state.inventory[:] = 50.0

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        # Run a few steps to accumulate non-trivial state
        for _ in range(steps):
            actions = torch.rand(B, graph.num_actions, device=device) * 10.0
            step(
                st_state, actions, graph, demand_sampler, lead_time_module,
                episode_length=100, generator=gen,
            )

        # Pick a random mask (at least one True and one False for interesting test)
        if B < 2:
            return  # need at least 2 envs

        mask = torch.zeros(B, dtype=torch.bool, device=device)
        # Reset odd-indexed envs
        mask[1::2] = True

        # Snapshot the unflagged state
        inv_before = st_state.inventory[~mask].clone()
        pipe_before = st_state.pipeline[~mask].clone()
        cum_cost_before = st_state.cumulative_cost[~mask].clone()

        st_state.reset(mask)

        # Unflagged envs must be unchanged
        assert torch.equal(st_state.inventory[~mask], inv_before), (
            "Reset modified unflagged inventory"
        )
        assert torch.equal(st_state.pipeline[~mask], pipe_before), (
            "Reset modified unflagged pipeline"
        )
        assert torch.equal(st_state.cumulative_cost[~mask], cum_cost_before), (
            "Reset modified unflagged cumulative_cost"
        )

        # Flagged envs must be zeroed
        assert (st_state.inventory[mask] == 0).all(), (
            "Reset did not zero flagged inventory"
        )
        assert (st_state.pipeline[mask] == 0).all(), (
            "Reset did not zero flagged pipeline"
        )
        assert (st_state.cumulative_cost[mask] == 0).all(), (
            "Reset did not zero flagged cumulative_cost"
        )
