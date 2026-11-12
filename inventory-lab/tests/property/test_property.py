# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seeded property tests for simulator invariants.

Uses repeatable randomized inputs to verify that core simulator invariants
hold across a range of scenarios. These checks complement the manually
constructed tests in test_invariants.py and test_sim_state.py.

Required invariants (from tests/README.md):
1. Inventory never negative
2. Cost components finite when inputs finite
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from tests.property.rollout_helpers import small_rollout

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"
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


def _rollout_cases() -> list[tuple[int, int, float, int, float]]:
    """Cover boundary inputs and replayable randomized rollout combinations."""
    rng = random.Random(0xC0FFEE)
    cases = [
        (0, 1, 0.0, 1, 0.0),
        (2**31 - 1, 16, 1000.0, 15, 100.0),
    ]

    # Keep varied cases stable so a failing rollout can be rerun directly.
    cases.extend(
        (
            rng.randrange(2**31),
            rng.choice((1, 2, 4, 8, 16)),
            rng.choice((0.0, 1.0, 5.0, 50.0, 200.0, 1000.0)),
            rng.randint(1, 15),
            rng.choice((0.0, 0.1, 1.0, 10.0, 100.0)),
        )
        for _ in range(30)
    )
    return cases


@pytest.mark.property
@pytest.mark.parametrize(("seed", "batch", "inv_level", "steps", "scale"), _rollout_cases())
def test_random_rollout_inventory_and_costs(
    graph, lead_time_module, demand_sampler, cost_module, seed, batch, inv_level, steps, scale
):
    for state in small_rollout(
        graph,
        lead_time_module,
        demand_sampler,
        batch=batch,
        seed=seed,
        steps=steps,
        inventory=inv_level,
        scale=scale,
        cost_module=cost_module,
    ):
        assert (state.inventory >= -1e-4).all(), f"Negative inventory: {state.inventory.min()}"
        assert state.costs.isfinite().all(), "Non-finite costs"
        assert state.cumulative_cost.isfinite().all(), "Non-finite cumulative cost"
