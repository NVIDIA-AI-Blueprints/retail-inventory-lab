"""Tests for atomic policy-input construction and publication."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config import ActualDemandConfig, ActualLeadTimeConfig, ObjectiveConfig
from inventory_lab.graph import compile_graph
from inventory_lab.sim import (
    CostModule,
    CostParameters,
    ForecastMoments,
    PolicyInputProvider,
    PolicyInputs,
    SimState,
)
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs

CONFIGS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"


def _load(path: Path) -> dict:
    with path.open() as stream:
        return yaml.safe_load(stream)


@pytest.fixture
def components():
    graph = compile_graph(
        Path(__file__).resolve().parents[2] / "src" / "scenarios" / "baseline" / "graph",
        device="cpu",
    )
    demand = DemandSampler(
        ActualDemandConfig.model_validate(_load(CONFIGS / "demand" / "normal_iid.yaml")),
        graph,
        "cpu",
    )
    lead_time = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(_load(CONFIGS / "lead_times" / "fixed.yaml")),
        graph,
        "cpu",
    )
    costs = CostModule(
        ObjectiveConfig.model_validate(_load(CONFIGS / "costs" / "baseline_costs.yaml")),
        graph,
        "cpu",
    )
    state = SimState.zeros(3, graph, lead_time.L_max, "cpu")
    return state, graph, demand, lead_time, costs


def test_public_value_objects_are_frozen(components) -> None:
    state, graph, demand, lead_time, costs = components
    inputs = resolve_policy_inputs(state, graph, demand, lead_time, costs)
    with pytest.raises(FrozenInstanceError):
        inputs.costs = costs.default_parameters  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        inputs.demand_forecast.mu = inputs.demand_forecast.mu  # type: ignore[misc]


def test_public_contracts_import_from_sim_package() -> None:
    assert ForecastMoments.__name__ == "ForecastMoments"
    assert CostParameters.__name__ == "CostParameters"
    assert PolicyInputs.__name__ == "PolicyInputs"
    assert PolicyInputProvider.__name__ == "PolicyInputProvider"


def test_configured_defaults_publish_all_rows_and_shared_costs(components) -> None:
    state, graph, demand, lead_time, costs = components
    inputs = resolve_policy_inputs(state, graph, demand, lead_time, costs)
    assert inputs.demand_forecast.mu.shape == (3, 2, graph.num_skus)
    assert inputs.lead_time_forecast.mu.shape == (3, graph.num_edges)
    torch.testing.assert_close(inputs.demand_forecast.mu[0], demand.mu)
    torch.testing.assert_close(inputs.demand_forecast.sigma[2], demand.sigma)
    torch.testing.assert_close(inputs.lead_time_forecast.mu[1], lead_time.mu_e)
    torch.testing.assert_close(inputs.lead_time_forecast.sigma[0], lead_time.sigma_e)
    assert inputs.costs is costs.default_parameters


def test_invalid_provider_result_is_atomic(components) -> None:
    state, graph, demand, lead_time, costs = components
    prior = resolve_policy_inputs(state, graph, demand, lead_time, costs)

    class InvalidProvider:
        def resolve(self, _state: SimState) -> PolicyInputs:
            return PolicyInputs(
                demand_forecast=ForecastMoments(
                    mu=torch.full_like(prior.demand_forecast.mu, float("nan")),
                    sigma=prior.demand_forecast.sigma,
                ),
                lead_time_forecast=prior.lead_time_forecast,
                costs=prior.costs,
            )

    with pytest.raises(ValueError, match="finite"):
        resolve_policy_inputs(state, graph, demand, lead_time, costs, InvalidProvider())
    assert state.policy_inputs is prior
    assert state.time_step.eq(0).all()


def test_asynchronous_clocks_are_rejected_before_provider_call(components) -> None:
    state, graph, demand, lead_time, costs = components
    state.time_step[1] = 1

    class Provider:
        called = False

        def resolve(self, _state: SimState) -> PolicyInputs:
            self.called = True
            raise AssertionError

    provider = Provider()
    with pytest.raises(ValueError, match="synchronized"):
        resolve_policy_inputs(state, graph, demand, lead_time, costs, provider)
    assert not provider.called


def test_zero_demand_mean_requires_zero_sigma(components) -> None:
    state, graph, demand, lead_time, costs = components
    valid = resolve_policy_inputs(state, graph, demand, lead_time, costs)

    class Provider:
        def resolve(self, _state: SimState) -> PolicyInputs:
            mu = valid.demand_forecast.mu.clone()
            sigma = valid.demand_forecast.sigma.clone()
            mu[0, 0, 0] = 0
            sigma[0, 0, 0] = 1
            return PolicyInputs(
                ForecastMoments(mu, sigma),
                valid.lead_time_forecast,
                valid.costs,
            )

    with pytest.raises(ValueError, match="sigma must be zero"):
        resolve_policy_inputs(state, graph, demand, lead_time, costs, Provider())
