"""Fresh fixed-depth TS1 fixtures shared by correctness and performance gates."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.policy import DynamicSSPolicyConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule

TS1_NETWORK_DIR = Path(__file__).resolve().parents[1] / "src" / "scenarios" / "ts1" / "graph"


CONFIGS_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "configs"


def _dev(graph) -> torch.device:
    return graph.node_types.device


@pytest.fixture()
def graph(device):
    return compile_graph(TS1_NETWORK_DIR, device=device)


@pytest.fixture
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "ts1_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ObjectiveConfig.model_validate(raw)
    return CostModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def ss_config():
    path = CONFIGS_DIR / "policies" / "ss_policy_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return DynamicSSPolicyConfig.model_validate(raw)


@pytest.fixture
def policy(ss_config, graph) -> DynamicSSPolicy:
    assert ss_config.kind == "dynamic_ss_policy"
    return DynamicSSPolicy(graph)
