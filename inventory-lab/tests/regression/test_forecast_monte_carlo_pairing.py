"""Common-random-number regression for generic forecast providers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import Tensor

from inventory_lab.config import EvaluationConfig, SimulatorConfig, load_experiment
from inventory_lab.envs import load_experiment_components
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    _build_episode_plan,
    run_monte_carlo_evaluation,
)
from inventory_lab.policies import ForecastSSPolicy
from inventory_lab.sim.state import SimState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def _small_ts1_config():
    config = load_experiment(CONFIGS_DIR / "experiments" / "ts1_experiment.yaml")
    simulator = SimulatorConfig(
        **{
            **config.simulator.model_dump(),
            "device": "cpu",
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
    return config.model_copy(
        update={"simulator": simulator, "evaluation": evaluation}
    )


class ConstantForecaster:
    """Test-only provider with no treatment-specific semantics."""

    def __init__(self, days: float) -> None:
        self.days = days

    def forecast(self, state: SimState) -> Tensor:
        return torch.full(
            (state.inventory.shape[0], state.pipeline.shape[1]),
            self.days,
            dtype=torch.float32,
            device=state.inventory.device,
        )


def test_forecasters_are_paired_and_dynamic_policy_is_responsive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.iterdir())
    components = load_experiment_components(_small_ts1_config())
    policy = ForecastSSPolicy(
        components.graph,
        components.demand_sampler,
        components.cost_module,
    )
    active_mask = policy.active_action_mask

    short = run_monte_carlo_evaluation(
        components.experiment,
        policy,
        store_trajectories=True,
        graph=components.graph,
        device=components.device,
        lead_time_forecaster=ConstantForecaster(1.0),
        action_metric_mask=active_mask,
    )
    long = run_monte_carlo_evaluation(
        components.experiment,
        policy,
        store_trajectories=True,
        graph=components.graph,
        device=components.device,
        lead_time_forecaster=ConstantForecaster(8.0),
        action_metric_mask=active_mask,
    )

    assert isinstance(short, MonteCarloResult)
    assert isinstance(long, MonteCarloResult)
    assert set(tmp_path.iterdir()) == before
    assert len(short.episode_records) == len(long.episode_records) == 2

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
    for short_record, long_record, spec in zip(
        short.episode_records,
        long.episode_records,
        episode_plan,
        strict=True,
    ):
        assert {key: short_record[key] for key in pairing_fields} == {
            key: long_record[key] for key in pairing_fields
        }
        assert short_record["rollout_seed"] == float(spec.rollout_seed)
        assert short_record["randomness_contract_version"] == 3
        assert short_record["randomness_scope"] == "rollout_group"
        assert "forecast_noise_seed" not in short_record

    expected_metric_metadata = {
        "action_metric_scope": "explicit",
        "action_metric_count": policy.active_action_count,
        "action_metric_indices": active_mask.nonzero(
            as_tuple=False
        ).flatten().tolist(),
    }
    for result in (short, long):
        assert {
            key: result.metadata[key]
            for key in expected_metric_metadata
        } == expected_metric_metadata

    short_rollout = short.rollout_results[0]
    long_rollout = long.rollout_results[0]
    assert short_rollout.trajectories is not None
    assert long_rollout.trajectories is not None
    for key in ("demand", "lead_times"):
        torch.testing.assert_close(
            short_rollout.trajectories[key],
            long_rollout.trajectories[key],
        )
    assert not torch.equal(
        short_rollout.trajectories["lead_time_forecasts"],
        long_rollout.trajectories["lead_time_forecasts"],
    )
    assert not torch.equal(
        short_rollout.trajectories["actions"],
        long_rollout.trajectories["actions"],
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
        expected_frequency = positive_requests / (3 * active_slots)
        assert record["requested_order_frequency"] == pytest.approx(
            expected_frequency
        )

    assert "forecast_noise" not in short_rollout.trajectories
    assert "forecast_noise" not in str(short_rollout.metadata)
    assert "forecast_noise" not in str(short.metadata)
