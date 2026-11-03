# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unconditional named-stream rollout reproducibility tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from inventory_lab.config import ActualDemandConfig, ActualLeadTimeConfig, ObjectiveConfig
from inventory_lab.graph import compile_graph
from inventory_lab.sim import ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from inventory_lab.sim.randomness import (
    RANDOMNESS_CONTRACT_VERSION,
    derive_named_stream_seed,
    derive_rollout_group_seed,
    make_named_generator,
)
from inventory_lab.sim.rollout import run_rollout
from tests.scenario_fixtures import load_test_scenario_components

CONFIGS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def _rollout(lead_scale: float | None):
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
    cost = CostModule(
        ObjectiveConfig.model_validate(_load(CONFIGS / "costs" / "baseline_costs.yaml")),
        graph,
        "cpu",
    )

    class Provider:
        def resolve(self, state: SimState) -> PolicyInputs:
            configured = configured_policy_inputs(state, demand, lead_time, cost)
            assert lead_scale is not None
            return PolicyInputs(
                configured.demand_forecast,
                ForecastMoments(
                    configured.lead_time_forecast.mu * lead_scale,
                    configured.lead_time_forecast.sigma,
                ),
                configured.costs,
            )

    return run_rollout(
        num_envs=2,
        episode_horizon=2,
        device="cpu",
        graph=graph,
        policy=lambda state: torch.zeros(
            state.inventory.shape[0],
            graph.num_actions,
        ),
        cost_module=cost,
        demand_sampler=demand,
        lead_time_module=lead_time,
        num_episodes=3,
        seeds=[123, 124, 125],
        store_trajectories=True,
        policy_input_provider=Provider() if lead_scale is not None else None,
    )


def test_named_stream_seed_contract_and_golden_values() -> None:
    assert derive_named_stream_seed(123, "demand") == 8737960286747311091
    assert derive_named_stream_seed(123, "actual_lead_time") == 3422607105998775249
    first = make_named_generator(123, "demand", "cpu")
    second = make_named_generator(123, "demand", torch.device("cpu"))
    torch.testing.assert_close(
        torch.randn(8, generator=first),
        torch.randn(8, generator=second),
    )
    with pytest.raises(ValueError, match=r"demand.*actual_lead_time"):
        derive_named_stream_seed(123, "forecast_noise")  # type: ignore[arg-type]


def test_version_4_group_seed_canonical_encoding_is_stable_and_sensitive() -> None:
    seeds = [11, 22, 33, 44]
    assert RANDOMNESS_CONTRACT_VERSION == 4
    assert derive_rollout_group_seed(seeds, 4) == 8545343197093870013
    assert derive_rollout_group_seed(seeds, 4) == derive_rollout_group_seed(
        list(seeds), 4
    )
    assert derive_rollout_group_seed(seeds, 4) != derive_rollout_group_seed(
        list(reversed(seeds)), 4
    )
    assert derive_rollout_group_seed(seeds, 4) != derive_rollout_group_seed(seeds, 2)


@pytest.mark.parametrize(
    ("episode_seeds", "batch_size", "error", "match"),
    [
        ([], 1, ValueError, "must not be empty"),
        ([1], 0, ValueError, "at least 1"),
        ([1], 2, ValueError, "must not exceed"),
        ([1.0], 1, TypeError, "only integers"),
        ([1], True, TypeError, "must be an integer"),
    ],
)
def test_version_4_group_seed_rejects_malformed_inputs(
    episode_seeds: list[int],
    batch_size: int,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        derive_rollout_group_seed(episode_seeds, batch_size)


def test_all_treatments_share_named_actual_processes_without_input_trajectories() -> None:
    default = _rollout(None)
    short = _rollout(0.5)
    long = _rollout(2.0)
    assert default.trajectories is not None
    assert short.trajectories is not None
    assert long.trajectories is not None
    for result in (short, long):
        torch.testing.assert_close(
            default.trajectories["demand"],
            result.trajectories["demand"],
        )
        torch.testing.assert_close(
            default.trajectories["lead_times"],
            result.trajectories["lead_times"],
        )
        assert set(result.trajectories).isdisjoint(
            {"lead_time_forecasts", "demand_forecasts", "cost_parameters"}
        )
    assert default.metadata["randomness_contract_version"] == 4
    assert default.metadata["randomness_scope"] == "fixed_execution_topology"
    assert default.metadata["rollout_group_seed"] == 658835755553009540
    assert default.metadata["episode_batch_rows"] == [0, 1, 0]
    assert default.metadata["episode_batch_cycles"] == [0, 0, 1]
    assert default.metadata["random_stream_seeds"] == short.metadata[
        "random_stream_seeds"
    ]


def test_omitted_provider_is_reproducible_with_named_metadata() -> None:
    first = _rollout(None)
    second = _rollout(None)
    assert first.metadata == second.metadata
    assert first.trajectories is not None and second.trajectories is not None
    for key, value in first.trajectories.items():
        torch.testing.assert_close(value, second.trajectories[key])


def test_materialized_initial_inventory_preserves_multicycle_cpu_replay() -> None:
    components = load_test_scenario_components("baseline", device="cpu")
    kwargs = {
        "num_envs": 2,
        "episode_horizon": 2,
        "device": "cpu",
        "graph": components.graph,
        "policy": lambda state: torch.zeros(
            state.inventory.shape[0], components.graph.num_actions
        ),
        "cost_module": components.cost_module,
        "demand_sampler": components.demand_sampler,
        "lead_time_module": components.lead_time_module,
        "num_episodes": 3,
        "seeds": [123, 124, 125],
        "store_trajectories": True,
        "initial_inventory_template": components.initial_inventory_template,
    }

    first = run_rollout(**kwargs)
    second = run_rollout(**kwargs)
    assert first.trajectories is not None and second.trajectories is not None
    for key, value in first.trajectories.items():
        assert torch.equal(value, second.trajectories[key])


@pytest.mark.parametrize(
    ("batch_size", "seeds", "rows", "cycles"),
    [
        (1, [-1, -1, 7], [0, 0, 0], [0, 1, 2]),
        (2, [-(2**63), 17, 17, 2**63 - 1], [0, 1, 0, 1], [0, 0, 1, 1]),
        (2, [99, -1, 33, 42, 7], [0, 1, 0, 1, 0], [0, 0, 1, 1, 2]),
    ],
)
@pytest.mark.parametrize("record", [False, True])
def test_direct_rollout_label_domain_and_cycle_mapping(
    batch_size, seeds, rows, cycles, record, monkeypatch
):
    seeds = list(seeds)
    components = load_test_scenario_components("baseline", device="cpu")
    policy_calls = []
    draw_batch_sizes = {"demand": [], "lead_time": []}
    for name, sampler in (
        ("demand", components.demand_sampler),
        ("lead_time", components.lead_time_module),
    ):
        original = sampler.sample

        def tracked_sample(batch, *args, _name=name, _sample=original, **kwargs):
            draw_batch_sizes[_name].append(batch)
            return _sample(batch, *args, **kwargs)

        monkeypatch.setattr(sampler, "sample", tracked_sample)

    def policy(state):
        policy_calls.append(state.time_step.clone())
        return torch.zeros(state.inventory.shape[0], components.graph.num_actions)

    result = run_rollout(
        num_envs=batch_size, episode_horizon=2, device="cpu",
        graph=components.graph, policy=policy, cost_module=components.cost_module,
        demand_sampler=components.demand_sampler, lead_time_module=components.lead_time_module,
        num_episodes=len(seeds), seeds=seeds, store_trajectories=record,
    )
    assert result.episode_seeds == seeds
    assert result.episode_seeds is not seeds
    assert all(type(seed) is int for seed in result.episode_seeds)
    assert result.metadata["episode_batch_rows"] == rows
    assert result.metadata["episode_batch_cycles"] == cycles
    assert result.metadata["rollout_group_seed"] == derive_rollout_group_seed(seeds, batch_size)
    expected_steps = 2 * (cycles[-1] + 1)
    assert len(policy_calls) == expected_steps
    for index, clock in enumerate(policy_calls):
        assert torch.equal(clock, torch.full_like(clock, index % 2))
    assert draw_batch_sizes == {
        "demand": [batch_size] * expected_steps,
        "lead_time": [batch_size] * expected_steps,
    }
    seeds[0] = 0
    assert result.episode_seeds[0] != seeds[0]


@pytest.mark.parametrize("overflow", [-(2**63) - 1, 2**63])
@pytest.mark.parametrize("position", [0, 2])
def test_direct_rollout_rejects_label_overflow_before_simulation(overflow, position, monkeypatch):
    components = load_test_scenario_components("baseline", device="cpu")
    seeds = [11, 22, 33]
    seeds[position] = overflow

    def unexpected_simulation(*args, **kwargs):
        pytest.fail("Out-of-range episode labels must fail before simulation")

    monkeypatch.setattr(components.demand_sampler, "sample", unexpected_simulation)
    monkeypatch.setattr(components.lead_time_module, "sample", unexpected_simulation)
    with pytest.raises(ValueError, match="signed 64-bit label domain"):
        run_rollout(
            num_envs=2, episode_horizon=2, device="cpu", graph=components.graph,
            policy=unexpected_simulation, cost_module=components.cost_module,
            demand_sampler=components.demand_sampler, lead_time_module=components.lead_time_module,
            num_episodes=3, seeds=seeds,
        )
