"""Common-random-number regression for atomic policy-input treatments."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.config import EvaluationConfig, SimulatorConfig, load_experiment
from inventory_lab.envs import load_experiment_components
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    _build_episode_plan,
    run_monte_carlo_evaluation,
)
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim import ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.policy_inputs import configured_policy_inputs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _small_config():
    config = load_experiment(CONFIGS / "experiments" / "baseline_experiment.yaml")
    simulator = SimulatorConfig(
        **{
            **config.simulator.model_dump(),
            "device": "cpu",
            "device_source": None,
            "num_envs": 2,
            "episode_horizon": 3,
        }
    )
    evaluation = EvaluationConfig(
        **{
            **config.evaluation.model_dump(),
            "num_episodes": 2,
            "seeds": [123],
            "warmup_steps": 0,
            "measurement_steps": 3,
        }
    )
    return config.model_copy(update={"simulator": simulator, "evaluation": evaluation})


def test_providers_are_paired_and_dynamic_policy_is_responsive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.iterdir())
    components = load_experiment_components(_small_config())
    policy = DynamicSSPolicy(components.graph)
    active_mask = policy.active_action_mask

    class Provider:
        def __init__(self, days: float, demand_scale: float = 1.0) -> None:
            self.days = days
            self.demand_scale = demand_scale

        def resolve(self, state: SimState) -> PolicyInputs:
            configured = configured_policy_inputs(
                state,
                components.demand_sampler,
                components.lead_time_module,
                components.cost_module,
            )
            return PolicyInputs(
                ForecastMoments(
                    configured.demand_forecast.mu * self.demand_scale,
                    configured.demand_forecast.sigma * self.demand_scale,
                ),
                ForecastMoments(
                    torch.full_like(configured.lead_time_forecast.mu, self.days),
                    torch.zeros_like(configured.lead_time_forecast.sigma),
                ),
                configured.costs,
            )

    def run(days: float, demand_scale: float = 1.0) -> MonteCarloResult:
        return run_monte_carlo_evaluation(
            components.experiment,
            policy,
            store_trajectories=True,
            graph=components.graph,
            device=components.device,
            policy_input_provider=Provider(days, demand_scale),
            action_metric_mask=active_mask,
        )

    short = run(1.0)
    long = run(8.0)
    high_demand = run(1.0, demand_scale=3.0)
    assert set(tmp_path.iterdir()) == before
    pairing_fields = (
        "episode_id",
        "seed",
        "master_seed",
        "rollout_seed",
        "rollout_group_seed",
        "randomness_contract_version",
        "randomness_scope",
        "rank",
        "world_size",
        "batch_row",
        "batch_cycle",
        "rollout_batch_size",
        "demand_seed",
        "actual_lead_time_seed",
    )
    episode_plan = _build_episode_plan(
        components.experiment.evaluation.seeds,
        components.experiment.evaluation.num_episodes,
    )
    for treatment in (long, high_demand):
        for short_record, treatment_record, spec in zip(
            short.episode_records,
            treatment.episode_records,
            episode_plan,
            strict=True,
        ):
            assert {key: short_record[key] for key in pairing_fields} == {
                key: treatment_record[key] for key in pairing_fields
            }
            assert short_record["rollout_seed"] == float(spec.rollout_seed)

    short_rollout = short.rollout_results[0]
    long_rollout = long.rollout_results[0]
    high_demand_rollout = high_demand.rollout_results[0]
    assert short_rollout.trajectories is not None
    assert long_rollout.trajectories is not None
    assert high_demand_rollout.trajectories is not None
    for treatment_rollout in (long_rollout, high_demand_rollout):
        for key in ("demand", "lead_times"):
            torch.testing.assert_close(
                short_rollout.trajectories[key],
                treatment_rollout.trajectories[key],
            )
    assert not torch.equal(
        short_rollout.trajectories["actions"],
        long_rollout.trajectories["actions"],
    )
    assert not torch.equal(
        short_rollout.trajectories["actions"],
        high_demand_rollout.trajectories["actions"],
    )
    assert set(short_rollout.trajectories).isdisjoint(
        {"lead_time_forecasts", "demand_forecasts", "cost_parameters"}
    )

    active_slots = policy.active_action_count
    assert active_slots > 0
    for episode_index, record in enumerate(short.episode_records):
        positive_requests = int(
            (
                short_rollout.trajectories["actions"][
                    episode_index,
                    :,
                    active_mask,
                ]
                > 0
            )
            .sum()
            .item()
        )
        assert record["requested_order_frequency"] == pytest.approx(
            positive_requests / (3 * active_slots)
        )
