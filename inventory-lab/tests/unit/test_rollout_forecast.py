# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic policy-input timing through the low-level rollout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from inventory_lab.config import ActualDemandConfig, ActualLeadTimeConfig, ObjectiveConfig
from inventory_lab.graph import compile_graph
from inventory_lab.sim import ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim import rollout as rollout_module
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rollout import run_rollout

CONFIGS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _kwargs() -> dict[str, Any]:
    graph = compile_graph(
        Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph",
        device="cpu",
    )
    demand = DemandSampler(
        ActualDemandConfig.model_validate(_load(CONFIGS / "demand" / "normal_iid.yaml")),
        graph,
        "cpu",
    )
    lead_time = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(_load(CONFIGS / "lead_times" / "stochastic.yaml")),
        graph,
        "cpu",
    )
    costs = CostModule(
        ObjectiveConfig.model_validate(_load(CONFIGS / "costs" / "baseline_costs.yaml")),
        graph,
        "cpu",
    )
    return {
        "num_envs": 2,
        "episode_horizon": 1,
        "device": "cpu",
        "graph": graph,
        "policy": lambda state: torch.zeros(2, graph.num_actions),
        "cost_module": costs,
        "demand_sampler": demand,
        "lead_time_module": lead_time,
        "num_episodes": 2,
        "seeds": [41, 42],
        "store_trajectories": True,
    }


class Provider:
    def __init__(self, configured: PolicyInputs, events: list[str] | None = None):
        self.configured = configured
        self.events = events
        self.calls = 0

    def resolve(self, state: SimState) -> PolicyInputs:
        self.calls += 1
        if self.events is not None:
            self.events.append("resolve")
        batch = state.inventory.shape[0]
        return PolicyInputs(
            ForecastMoments(
                self.configured.demand_forecast.mu[:batch],
                self.configured.demand_forecast.sigma[:batch],
            ),
            ForecastMoments(
                self.configured.lead_time_forecast.mu[:batch],
                self.configured.lead_time_forecast.sigma[:batch],
            ),
            self.configured.costs,
        )


def test_provider_resolves_immediately_before_policy_and_actuals(monkeypatch) -> None:
    kwargs = _kwargs()
    graph = kwargs["graph"]
    events: list[str] = []
    configured: PolicyInputs | None = None
    original_resolve = rollout_module.resolve_policy_inputs

    def recording_resolve(*args: Any, **call_kwargs: Any) -> PolicyInputs:
        nonlocal configured
        value = original_resolve(*args, **call_kwargs)
        if call_kwargs or len(args) < 6 or args[5] is None:
            configured = value
        return value

    monkeypatch.setattr(rollout_module, "resolve_policy_inputs", recording_resolve)
    probe = SimState.zeros(2, graph, kwargs["lead_time_module"].L_max, "cpu")
    configured = original_resolve(
        probe,
        graph,
        kwargs["demand_sampler"],
        kwargs["lead_time_module"],
        kwargs["cost_module"],
    )
    provider = Provider(configured, events)

    original_lt = kwargs["lead_time_module"].sample
    original_demand = kwargs["demand_sampler"].sample

    def lt(*args: Any, **call_kwargs: Any):
        events.append("actual_lead_time")
        return original_lt(*args, **call_kwargs)

    def demand(*args: Any, **call_kwargs: Any):
        events.append("demand")
        return original_demand(*args, **call_kwargs)

    monkeypatch.setattr(kwargs["lead_time_module"], "sample", lt)
    monkeypatch.setattr(kwargs["demand_sampler"], "sample", demand)

    def policy(state: SimState):
        assert state.policy_inputs is not None
        events.append("policy")
        return torch.zeros(2, graph.num_actions)

    kwargs["policy"] = policy
    kwargs["policy_input_provider"] = provider
    run_rollout(**kwargs)
    assert events == ["resolve", "policy", "actual_lead_time", "demand"]
    assert provider.calls == 1


def test_invalid_provider_fails_before_policy() -> None:
    kwargs = _kwargs()
    graph = kwargs["graph"]
    probe = SimState.zeros(2, graph, kwargs["lead_time_module"].L_max, "cpu")
    configured = rollout_module.resolve_policy_inputs(
        probe,
        graph,
        kwargs["demand_sampler"],
        kwargs["lead_time_module"],
        kwargs["cost_module"],
    )

    class Invalid:
        def resolve(self, _state: SimState) -> PolicyInputs:
            return PolicyInputs(
                ForecastMoments(
                    torch.full_like(configured.demand_forecast.mu, float("nan")),
                    configured.demand_forecast.sigma,
                ),
                configured.lead_time_forecast,
                configured.costs,
            )

    called = False

    def policy(_state: SimState):
        nonlocal called
        called = True
        return torch.zeros(2, graph.num_actions)

    kwargs["policy"] = policy
    kwargs["policy_input_provider"] = Invalid()
    with pytest.raises(ValueError, match="finite"):
        run_rollout(**kwargs)
    assert not called


def test_provider_none_matches_omission() -> None:
    omitted = run_rollout(**_kwargs())
    explicit = run_rollout(**_kwargs(), policy_input_provider=None)
    assert omitted.trajectories is not None and explicit.trajectories is not None
    assert omitted.trajectories.keys() == explicit.trajectories.keys()
    for key, value in omitted.trajectories.items():
        torch.testing.assert_close(value, explicit.trajectories[key])
    metadata_text = repr(omitted.metadata)
    assert "configured_trusted" not in metadata_text
    assert "external_validated" not in metadata_text
