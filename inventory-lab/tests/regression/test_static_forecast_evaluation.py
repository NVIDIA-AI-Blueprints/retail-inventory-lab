"""End-to-end common-random-number regression for static forecast treatments."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.config import (
    EvaluationConfig,
    SimulatorConfig,
    StaticMeanLeadTimeForecastConfig,
    load_experiment,
)
from inventory_lab.envs.factory import _load_env_components
from inventory_lab.evaluation import run_forecast_ss_evaluation
from inventory_lab.evaluation.monte_carlo import MonteCarloResult
from inventory_lab.policies import ForecastSSPolicy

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


def _forecast(bias: float) -> StaticMeanLeadTimeForecastConfig:
    return StaticMeanLeadTimeForecastConfig(
        kind="static_mean",
        bias_fractions={
            "supplier_warehouse": bias,
            "warehouse_dc": bias,
            "dc_retailer": bias,
        },
    )


def test_static_treatments_are_paired_and_policy_responsive(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.iterdir())
    config = _small_ts1_config()

    baseline = run_forecast_ss_evaluation(
        config,
        _forecast(0.0),
        store_trajectories=True,
    )
    biased = run_forecast_ss_evaluation(
        config,
        _forecast(0.5),
        store_trajectories=True,
    )

    assert isinstance(baseline, MonteCarloResult)
    assert isinstance(biased, MonteCarloResult)
    assert set(tmp_path.iterdir()) == before
    assert len(baseline.episode_records) == len(biased.episode_records) == 2

    pairing_fields = (
        "episode_id",
        "seed",
        "master_seed",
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
    for baseline_record, biased_record in zip(
        baseline.episode_records,
        biased.episode_records,
        strict=True,
    ):
        assert {key: baseline_record[key] for key in pairing_fields} == {
            key: biased_record[key] for key in pairing_fields
        }
        assert baseline_record["randomness_contract_version"] == 3
        assert baseline_record["randomness_scope"] == "rollout_group"
        assert "forecast_noise_seed" not in baseline_record

    baseline_rollout = baseline.rollout_results[0]
    biased_rollout = biased.rollout_results[0]
    assert baseline_rollout.trajectories is not None
    assert biased_rollout.trajectories is not None
    for key in ("demand", "lead_times"):
        torch.testing.assert_close(
            baseline_rollout.trajectories[key],
            biased_rollout.trajectories[key],
        )
    assert not torch.equal(
        baseline_rollout.trajectories["lead_time_forecasts"],
        biased_rollout.trajectories["lead_time_forecasts"],
    )
    assert not torch.equal(
        baseline_rollout.trajectories["actions"],
        biased_rollout.trajectories["actions"],
    )

    components = _load_env_components(config)
    active_mask = ForecastSSPolicy(
        components.graph,
        components.demand_sampler,
        components.cost_module,
    ).active_action_mask
    active_slots = int(active_mask.sum().item())
    for episode_index, record in enumerate(baseline.episode_records):
        positive_requests = int(
            (
                baseline_rollout.trajectories["actions"][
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
    assert "forecast_noise" not in baseline_rollout.trajectories
    assert "forecast_noise" not in str(baseline_rollout.metadata)
