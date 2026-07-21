"""Generic forecast-provider coverage through Monte Carlo evaluation."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from inventory_lab.config import EvaluationConfig, SimulatorConfig, load_experiment
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    run_monte_carlo_evaluation,
)
from inventory_lab.sim.state import SimState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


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

    def policy(state: SimState) -> Tensor:
        return torch.zeros(
            state.inventory.shape[0],
            375,
            dtype=torch.float32,
            device=state.inventory.device,
        )

    result = run_monte_carlo_evaluation(
        config,
        policy,
        include_node_sku_records=False,
        lead_time_forecaster=CustomForecaster(),
    )

    assert isinstance(result, MonteCarloResult)
    assert calls == 1
    assert result.episode_records[0]["randomness_contract_version"] == 3
