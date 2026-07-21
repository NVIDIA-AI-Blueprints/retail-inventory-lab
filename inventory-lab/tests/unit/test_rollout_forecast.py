"""Forecast-aware rollout contract and legacy-path regression tests."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import Tensor

from inventory_lab.config import CostConfig, DemandConfig, LeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim import rollout as rollout_module
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rollout import run_rollout
from inventory_lab.sim.state import SimState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
BASELINE_NETWORK = CONFIGS_DIR / "networks" / "baseline_structure"


def _load_config(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        return yaml.safe_load(stream)


def _components(*, stochastic: bool = False):
    graph = compile_graph(BASELINE_NETWORK, device="cpu")
    demand_sampler = DemandSampler(
        DemandConfig.model_validate(_load_config(CONFIGS_DIR / "demand" / "normal_iid.yaml")),
        graph,
        device="cpu",
    )
    lead_time_name = "stochastic.yaml" if stochastic else "fixed.yaml"
    lead_time_module = LeadTimeModule(
        LeadTimeConfig.model_validate(
            _load_config(CONFIGS_DIR / "lead_times" / lead_time_name)
        ),
        graph,
        device="cpu",
    )
    cost_module = CostModule(
        CostConfig.model_validate(_load_config(CONFIGS_DIR / "costs" / "baseline_costs.yaml")),
        graph,
        device="cpu",
    )
    return graph, demand_sampler, lead_time_module, cost_module


def _rollout_kwargs(*, stochastic: bool = False) -> dict[str, Any]:
    graph, demand_sampler, lead_time_module, cost_module = _components(stochastic=stochastic)
    return {
        "num_envs": 2,
        "episode_horizon": 2,
        "device": "cpu",
        "graph": graph,
        "policy": lambda state: torch.zeros(state.inventory.shape[0], graph.num_actions),
        "cost_module": cost_module,
        "demand_sampler": demand_sampler,
        "lead_time_module": lead_time_module,
        "num_episodes": 2,
        "seeds": [41, 42],
        "store_trajectories": True,
    }


class _Forecaster:
    def __init__(self, factory: Callable[[SimState], object]) -> None:
        self._factory = factory

    def forecast(self, state: SimState) -> Tensor:
        return self._factory(state)  # type: ignore[return-value]


def test_forecast_aware_rollout_has_the_required_event_order(monkeypatch) -> None:
    kwargs = _rollout_kwargs()
    kwargs["episode_horizon"] = 1
    events: list[str] = []
    rollout_state: SimState | None = None
    graph = kwargs["graph"]
    lead_time_module = kwargs["lead_time_module"]
    demand_sampler = kwargs["demand_sampler"]

    original_setattr = SimState.__setattr__

    def recording_setattr(self: SimState, name: str, value: object) -> None:
        if (
            name == "lead_time_forecast"
            and isinstance(value, Tensor)
            and self is rollout_state
        ):
            events.append("assignment")
        original_setattr(self, name, value)

    monkeypatch.setattr(SimState, "__setattr__", recording_setattr)

    original_lead_sample = lead_time_module.sample
    original_demand_sample = demand_sampler.sample
    original_step = rollout_module.step

    def lead_sample(*args: Any, **sample_kwargs: Any) -> Tensor:
        events.append("actual_lead_time")
        return original_lead_sample(*args, **sample_kwargs)

    def demand_sample(*args: Any, **sample_kwargs: Any) -> Tensor:
        events.append("demand")
        return original_demand_sample(*args, **sample_kwargs)

    def transition(*args: Any, **step_kwargs: Any) -> Tensor | tuple[Tensor, Tensor]:
        events.append("transition")
        return original_step(*args, **step_kwargs)

    monkeypatch.setattr(lead_time_module, "sample", lead_sample)
    monkeypatch.setattr(demand_sampler, "sample", demand_sample)
    monkeypatch.setattr(rollout_module, "step", transition)

    def forecast(state: SimState) -> Tensor:
        nonlocal rollout_state
        rollout_state = state
        events.append("forecast")
        return torch.full((2, graph.num_edges), 2.0)

    def policy(state: SimState) -> Tensor:
        assert state.lead_time_forecast is not None
        events.append("policy")
        return torch.zeros(2, graph.num_actions)

    kwargs["policy"] = policy
    kwargs["lead_time_forecaster"] = _Forecaster(forecast)
    run_rollout(**kwargs)

    assert events == [
        "forecast",
        "assignment",
        "policy",
        "actual_lead_time",
        "demand",
        "transition",
    ]


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda state: torch.ones(2, state.pipeline.shape[1] + 1), "shape"),
        (lambda state: torch.ones(2, state.pipeline.shape[1], dtype=torch.float64), "dtype"),
        (lambda state: torch.full((2, state.pipeline.shape[1]), math.nan), "finite"),
        (lambda state: torch.zeros(2, state.pipeline.shape[1]), "positive"),
        (
            lambda state: torch.ones(2, state.pipeline.shape[1], device="meta"),
            "simulator device",
        ),
    ],
)
def test_invalid_provider_output_fails_before_policy(
    factory: Callable[[SimState], object],
    message: str,
) -> None:
    kwargs = _rollout_kwargs()
    policy_called = False

    def policy(state: SimState) -> Tensor:
        nonlocal policy_called
        policy_called = True
        return torch.zeros(2, kwargs["graph"].num_actions)

    kwargs["policy"] = policy
    kwargs["lead_time_forecaster"] = _Forecaster(factory)

    with pytest.raises((TypeError, ValueError), match=message):
        run_rollout(**kwargs)
    assert not policy_called


def test_non_tensor_provider_output_fails_before_policy() -> None:
    kwargs = _rollout_kwargs()
    policy_called = False

    def policy(state: SimState) -> Tensor:
        nonlocal policy_called
        policy_called = True
        return torch.zeros(2, kwargs["graph"].num_actions)

    kwargs["policy"] = policy
    kwargs["lead_time_forecaster"] = _Forecaster(lambda state: [[1.0]])

    with pytest.raises(TypeError, match="must return a Tensor"):
        run_rollout(**kwargs)
    assert not policy_called


def test_omitted_forecaster_and_explicit_none_preserve_legacy_seeded_rollout() -> None:
    omitted = run_rollout(**_rollout_kwargs(stochastic=True))
    explicit_none = run_rollout(
        **_rollout_kwargs(stochastic=True),
        lead_time_forecaster=None,
    )

    assert omitted.trajectories is not None
    assert explicit_none.trajectories is not None
    assert omitted.trajectories.keys() == explicit_none.trajectories.keys()
    for key, value in omitted.trajectories.items():
        torch.testing.assert_close(value, explicit_none.trajectories[key])
    for omitted_kpis, explicit_kpis in zip(
        omitted.episode_kpis,
        explicit_none.episode_kpis,
        strict=True,
    ):
        for key, value in omitted_kpis.items():
            torch.testing.assert_close(value, explicit_kpis[key])
