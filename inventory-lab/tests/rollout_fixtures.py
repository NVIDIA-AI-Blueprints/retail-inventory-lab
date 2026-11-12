# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh fixed-depth baseline fixtures shared by rollout correctness and GPU gates."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule

BASELINE_CSV_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"


CONFIGS_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "configs"


def _dev(graph) -> torch.device:
    return graph.node_types.device


@pytest.fixture()
def graph(device):
    return compile_graph(BASELINE_CSV_DIR, device=device)


@pytest.fixture
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ObjectiveConfig.model_validate(raw)
    return CostModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def policy(graph) -> BaselineSSPolicy:
    return BaselineSSPolicy(graph)
