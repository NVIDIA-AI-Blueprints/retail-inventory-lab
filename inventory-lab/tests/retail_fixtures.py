# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh retail components for multi-echelon rollout checks."""

import pytest

from inventory_lab.policies import BaselineSSPolicy
from tests.scenario_fixtures import load_test_scenario_components


def _dev(graph):
    return graph.node_types.device


@pytest.fixture
def components(device):
    return load_test_scenario_components("retail_18n_100sku_v1", device=device)


@pytest.fixture
def graph(components):
    return components.graph


@pytest.fixture
def cost_module(components):
    return components.cost_module


@pytest.fixture
def demand_sampler(components):
    return components.demand_sampler


@pytest.fixture
def lead_time_module(components):
    return components.lead_time_module


@pytest.fixture
def policy(graph):
    return BaselineSSPolicy(graph)
