"""Tests for atomic policy-input construction and publication."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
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
from inventory_lab.sim import policy_inputs as policy_inputs_module
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import _is_configured_trusted, resolve_policy_inputs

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


def test_configured_resolution_does_not_repeat_generic_validation(
    components,
    monkeypatch,
) -> None:
    state, graph, demand, lead_time, costs = components

    def unexpected_validation(*_args, **_kwargs) -> None:
        raise AssertionError("configured resolution repeated generic validation")

    monkeypatch.setattr(
        policy_inputs_module,
        "validate_policy_inputs",
        unexpected_validation,
    )
    resolved = resolve_policy_inputs(state, graph, demand, lead_time, costs)
    assert state.policy_inputs is resolved
    assert _is_configured_trusted(state)


@pytest.mark.parametrize("mean", [float("nan"), float("inf")])
def test_demand_sampler_rejects_nonfinite_configured_moments(
    components,
    mean: float,
) -> None:
    _, graph, _, _, _ = components
    raw = _load(CONFIGS / "demand" / "normal_iid.yaml")
    raw["target_nodes"]["retailer_0"]["per_sku"][1001]["mean"] = mean

    with pytest.raises(ValueError, match="finite float32"):
        DemandSampler(ActualDemandConfig.model_validate(raw), graph, "cpu")


def test_demand_sampler_rejects_negative_assembled_moments(components) -> None:
    _, graph, _, _, _ = components
    config = ActualDemandConfig.model_validate(
        _load(CONFIGS / "demand" / "normal_iid.yaml")
    )
    params = config.target_nodes["retailer_0"].per_sku
    assert params is not None
    params[1001].mean = -1.0

    with pytest.raises(ValueError, match="nonnegative"):
        DemandSampler(config, graph, "cpu")


def test_cost_module_rejects_float32_overflow(components) -> None:
    _, graph, _, _, _ = components
    raw = _load(CONFIGS / "costs" / "baseline_costs.yaml")
    raw["variable_order_cost"]["default_per_unit"] = 1e40

    with pytest.raises(ValueError, match=r"costs\.variable_order.*finite float32"):
        CostModule(ObjectiveConfig.model_validate(raw), graph, "cpu")


@pytest.mark.parametrize(
    ("edge_cost", "message"),
    [(float("nan"), "finite float32"), (-1.0, "nonnegative")],
)
def test_cost_module_rejects_invalid_graph_derived_costs(
    components,
    edge_cost: float,
    message: str,
) -> None:
    _, graph, _, _, _ = components
    edge_costs = graph.edge_costs.clone()
    edge_costs[0, 0] = edge_cost
    invalid_graph = replace(graph, edge_costs=edge_costs)
    config = ObjectiveConfig.model_validate(
        _load(CONFIGS / "costs" / "baseline_costs.yaml")
    )

    with pytest.raises(ValueError, match=message):
        CostModule(config, invalid_graph, "cpu")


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
    assert _is_configured_trusted(state)
    assert state.time_step.eq(0).all()


def test_provider_cannot_spoof_configured_trust(components) -> None:
    state, graph, demand, lead_time, costs = components
    configured = resolve_policy_inputs(state, graph, demand, lead_time, costs)

    class SpoofingProvider:
        def resolve(self, provider_state: SimState) -> PolicyInputs:
            provider_state._policy_inputs_origin = object()  # type: ignore[assignment]
            candidate = PolicyInputs(
                configured.demand_forecast,
                configured.lead_time_forecast,
                configured.costs,
            )
            object.__setattr__(candidate, "_policy_inputs_origin", "configured_trusted")
            return candidate

    resolved = resolve_policy_inputs(
        state,
        graph,
        demand,
        lead_time,
        costs,
        SpoofingProvider(),
    )
    assert state.policy_inputs is resolved
    assert not _is_configured_trusted(state)
    assert "_policy_inputs_origin" not in PolicyInputs.__dataclass_fields__


def test_direct_snapshot_replacement_cannot_reuse_stale_configured_trust(
    components,
) -> None:
    state, graph, demand, lead_time, costs = components
    configured = resolve_policy_inputs(state, graph, demand, lead_time, costs)
    state.policy_inputs = PolicyInputs(
        configured.demand_forecast,
        configured.lead_time_forecast,
        configured.costs,
    )
    assert not _is_configured_trusted(state)


@pytest.mark.parametrize(
    "candidate_update",
    [
        lambda valid: PolicyInputs(
            ForecastMoments(valid.demand_forecast.mu[:, :-1], valid.demand_forecast.sigma[:, :-1]),
            valid.lead_time_forecast,
            valid.costs,
        ),
        lambda valid: PolicyInputs(
            valid.demand_forecast,
            ForecastMoments(
                valid.lead_time_forecast.mu.to(torch.float64),
                valid.lead_time_forecast.sigma,
            ),
            valid.costs,
        ),
        lambda valid: PolicyInputs(
            valid.demand_forecast,
            ForecastMoments(
                torch.zeros_like(valid.lead_time_forecast.mu),
                valid.lead_time_forecast.sigma,
            ),
            valid.costs,
        ),
    ],
)
def test_external_provider_candidates_are_completely_validated(
    components,
    candidate_update,
) -> None:
    state, graph, demand, lead_time, costs = components
    valid = resolve_policy_inputs(state, graph, demand, lead_time, costs)

    class InvalidProvider:
        def resolve(self, _state: SimState) -> PolicyInputs:
            return candidate_update(valid)

    with pytest.raises(ValueError):
        resolve_policy_inputs(
            state,
            graph,
            demand,
            lead_time,
            costs,
            InvalidProvider(),
        )
    assert state.policy_inputs is valid
    assert _is_configured_trusted(state)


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
