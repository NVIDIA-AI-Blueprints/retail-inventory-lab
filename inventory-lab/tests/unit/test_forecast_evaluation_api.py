"""Public forecast-evaluation API contract tests."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from inventory_lab.config import (
    EvaluationConfig,
    SimulatorConfig,
    StaticMeanLeadTimeForecastConfig,
    load_experiment,
)
from inventory_lab.evaluation import forecast as forecast_module
from inventory_lab.evaluation import run_forecast_ss_evaluation
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    run_monte_carlo_evaluation,
)
from inventory_lab.sim.state import SimState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def _forecast_config() -> StaticMeanLeadTimeForecastConfig:
    return StaticMeanLeadTimeForecastConfig(
        kind="static_mean",
        bias_fractions={
            "supplier_warehouse": 0.0,
            "warehouse_dc": 0.0,
            "dc_retailer": 0.0,
        },
    )


def _small_ts1_config():
    config = load_experiment(CONFIGS_DIR / "experiments" / "ts1_experiment.yaml")
    simulator = SimulatorConfig(
        **{
            **config.simulator.model_dump(),
            "device": "cpu",
            "num_envs": 1,
            "episode_horizon": 1,
        }
    )
    evaluation = EvaluationConfig(
        **{
            **config.evaluation.model_dump(),
            "num_episodes": 1,
            "seeds": [123],
            "warmup_steps": 0,
            "measurement_steps": 1,
        }
    )
    return config.model_copy(
        update={"simulator": simulator, "evaluation": evaluation}
    )


def test_public_signatures_are_exact_and_forecaster_is_trailing() -> None:
    convenience = inspect.signature(run_forecast_ss_evaluation)
    assert list(convenience.parameters) == [
        "experiment",
        "forecast_config",
        "store_trajectories",
        "retain_rollout_results",
        "include_node_sku_records",
    ]
    assert convenience.parameters["store_trajectories"].kind is inspect.Parameter.KEYWORD_ONLY
    assert convenience.parameters["store_trajectories"].default is False
    assert convenience.parameters["retain_rollout_results"].default is True
    assert convenience.parameters["include_node_sku_records"].default is True

    low_level = inspect.signature(run_monte_carlo_evaluation)
    assert list(low_level.parameters)[-1] == "lead_time_forecaster"
    assert low_level.parameters["lead_time_forecaster"].default is None


def test_convenience_api_forwards_config_or_path_and_all_options(monkeypatch) -> None:
    loaded: list[object] = []
    calls: list[dict[str, Any]] = []
    components = SimpleNamespace(
        experiment=object(),
        graph=object(),
        demand_sampler=object(),
        cost_module=object(),
        lead_time_module=object(),
        device="cpu",
    )
    policy = SimpleNamespace(active_action_mask=torch.tensor([True]))
    forecaster = object()
    sentinel = object()

    def fake_load(experiment: object):
        loaded.append(experiment)
        return components

    monkeypatch.setattr(forecast_module, "_load_env_components", fake_load)
    monkeypatch.setattr(forecast_module, "ForecastSSPolicy", lambda *args: policy)
    monkeypatch.setattr(
        forecast_module,
        "StaticMeanLeadTimeForecaster",
        lambda *args: forecaster,
    )

    def fake_evaluate(*args: object, **kwargs: Any):
        calls.append({"args": args, **kwargs})
        return sentinel

    monkeypatch.setattr(forecast_module, "run_monte_carlo_evaluation", fake_evaluate)

    config_object = _small_ts1_config()
    consumer_path = Path("/consumer/project/experiment.yaml")
    first = run_forecast_ss_evaluation(
        config_object,
        _forecast_config(),
        store_trajectories=True,
        retain_rollout_results=False,
        include_node_sku_records=False,
    )
    second = run_forecast_ss_evaluation(consumer_path, _forecast_config())

    assert first is sentinel
    assert second is sentinel
    assert loaded == [config_object, consumer_path]
    assert calls[0]["args"] == (components.experiment, policy)
    assert calls[0]["store_trajectories"] is True
    assert calls[0]["retain_rollout_results"] is False
    assert calls[0]["include_node_sku_records"] is False
    assert calls[0]["lead_time_forecaster"] is forecaster
    assert calls[1]["store_trajectories"] is False
    assert calls[1]["retain_rollout_results"] is True
    assert calls[1]["include_node_sku_records"] is True


def test_custom_protocol_provider_reaches_low_level_rollout() -> None:
    config = _small_ts1_config()
    calls = 0

    class CustomForecaster:
        def forecast(self, state: SimState) -> Tensor:
            nonlocal calls
            calls += 1
            return torch.ones(
                state.inventory.shape[0],
                state.pipeline.shape[1],
                dtype=torch.float32,
                device=state.inventory.device,
            )

    result = run_monte_carlo_evaluation(
        config,
        lambda state: torch.zeros(
            state.inventory.shape[0],
            375,
            dtype=torch.float32,
            device=state.inventory.device,
        ),
        include_node_sku_records=False,
        lead_time_forecaster=CustomForecaster(),
    )

    assert isinstance(result, MonteCarloResult)
    assert calls == 1
    assert result.episode_records[0]["randomness_contract_version"] == 3
