# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hypothesis-driven property tests for simulator invariants.

Uses hypothesis to generate randomized inputs and verify that core simulator
invariants hold across a wide range of scenarios. This file focuses on the
fuzzed checks that add distinct value beyond the manually constructed tests in
test_invariants.py and test_sim_state.py.

Required invariants (from tests/README.md):
1. Inventory never negative
2. Cost components finite when inputs finite
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from hypothesis import HealthCheck, given, note, settings
from hypothesis import strategies as st

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from tests.property.rollout_helpers import small_rollout

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "inventory_lab" / "scenarios" / "baseline" / "graph"
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"

pytestmark = pytest.mark.filterwarnings("ignore:transition\\.step\\(\\) called without a CostModule.*:RuntimeWarning")


def _dev(graph) -> torch.device:
    return graph.node_types.device


@pytest.fixture(scope="module")
def graph():
    return compile_graph(BASELINE_CSV_DIR, device="cpu")


@pytest.fixture(scope="module")
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture(scope="module")
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture(scope="module")
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ObjectiveConfig.model_validate(raw)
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


# ---------------------------------------------------------------------------
# Invariant 2: Cost components finite when inputs finite
# ---------------------------------------------------------------------------


@pytest.mark.property
@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=seeds, B=batch_sizes, inv_level=init_inventory, steps=num_steps, scale=action_scales)
def test_random_rollout_inventory_and_costs(
    graph, lead_time_module, demand_sampler, cost_module, seed, B, inv_level, steps, scale
):
    note(f"process_seed={seed}, action_seed={seed ^ 0xA571}, initial_inventory={inv_level}")
    for state in small_rollout(
        graph,
        lead_time_module,
        demand_sampler,
        batch=B,
        seed=seed,
        steps=steps,
        inventory=inv_level,
        scale=scale,
        cost_module=cost_module,
    ):
        assert (state.inventory >= -1e-4).all(), f"Negative inventory: {state.inventory.min()}"
        assert state.costs.isfinite().all(), "Non-finite costs"
        assert state.cumulative_cost.isfinite().all(), "Non-finite cumulative cost"
