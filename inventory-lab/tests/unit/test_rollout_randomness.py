"""Named-stream and forecast-aware rollout reproducibility tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import Tensor

from inventory_lab.config import CostConfig, DemandConfig, LeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.randomness import derive_named_stream_seed, make_named_generator
from inventory_lab.sim.rollout import run_rollout
from inventory_lab.sim.state import SimState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
NETWORK_DIR = CONFIGS_DIR / "networks" / "baseline_structure"


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def _rollout(forecast_days: float | None):
    graph = compile_graph(NETWORK_DIR, device="cpu")
    demand = DemandSampler(
        DemandConfig.model_validate(_load(CONFIGS_DIR / "demand" / "normal_iid.yaml")),
        graph,
        device="cpu",
    )
    lead_time = LeadTimeModule(
        LeadTimeConfig.model_validate(_load(CONFIGS_DIR / "lead_times" / "stochastic.yaml")),
        graph,
        device="cpu",
    )
    cost = CostModule(
        CostConfig.model_validate(_load(CONFIGS_DIR / "costs" / "baseline_costs.yaml")),
        graph,
        device="cpu",
    )

    class ConstantForecaster:
        def forecast(self, state: SimState) -> Tensor:
            assert forecast_days is not None
            return torch.full(
                (state.inventory.shape[0], graph.num_edges),
                forecast_days,
                dtype=torch.float32,
                device=state.inventory.device,
            )

    return run_rollout(
        num_envs=2,
        episode_horizon=2,
        device="cpu",
        graph=graph,
        policy=lambda state: torch.zeros(
            state.inventory.shape[0],
            graph.num_actions,
            dtype=torch.float32,
        ),
        cost_module=cost,
        demand_sampler=demand,
        lead_time_module=lead_time,
        num_episodes=3,
        seeds=[123, 124, 125],
        store_trajectories=True,
        lead_time_forecaster=(ConstantForecaster() if forecast_days is not None else None),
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


def test_forecast_treatments_share_only_named_exogenous_streams() -> None:
    short = _rollout(1.0)
    long = _rollout(4.0)
    assert short.trajectories is not None
    assert long.trajectories is not None

    torch.testing.assert_close(short.trajectories["demand"], long.trajectories["demand"])
    torch.testing.assert_close(
        short.trajectories["lead_times"],
        long.trajectories["lead_times"],
    )
    assert not torch.equal(
        short.trajectories["lead_time_forecasts"],
        long.trajectories["lead_time_forecasts"],
    )
    assert "forecast_noise" not in short.trajectories
    assert short.metadata == {
        "num_envs": 2,
        "device": "cpu",
        "randomness_contract_version": 3,
        "randomness_scope": "rollout_group",
        "rollout_group_seed": 123,
        "rollout_batch_size": 2,
        "episode_batch_rows": [0, 1, 0],
        "episode_batch_cycles": [0, 0, 1],
        "random_stream_seeds": {
            "demand": 8737960286747311091,
            "actual_lead_time": 3422607105998775249,
        },
    }


def test_none_forecaster_preserves_legacy_draw_schedule_and_metadata() -> None:
    first = _rollout(None)
    second = _rollout(None)
    assert first.metadata == {"num_envs": 2, "device": "cpu"}
    assert second.metadata == first.metadata
    assert first.trajectories is not None
    assert second.trajectories is not None
    assert "lead_time_forecasts" not in first.trajectories
    for key, value in first.trajectories.items():
        torch.testing.assert_close(value, second.trajectories[key])
