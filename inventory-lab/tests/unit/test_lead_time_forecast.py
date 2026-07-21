"""Tests for the public deterministic lead-time forecast provider."""

from __future__ import annotations

import math

import pytest
import torch
import yaml
from pydantic import ValidationError

from inventory_lab.config.lead_time import LeadTimeConfig
from inventory_lab.config.lead_time_forecast import StaticMeanLeadTimeForecastConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim import LeadTimeForecaster
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.lead_time_forecast import StaticMeanLeadTimeForecaster
from inventory_lab.sim.state import SimState


def _config(**fractions: float) -> StaticMeanLeadTimeForecastConfig:
    values = {
        "supplier_warehouse": 0.0,
        "warehouse_dc": 0.0,
        "dc_retailer": 0.0,
    }
    values.update(fractions)
    return StaticMeanLeadTimeForecastConfig(
        kind="static_mean",
        bias_fractions=values,  # type: ignore[arg-type]
    )


def test_documented_static_config_validates_and_serializes_exactly() -> None:
    config = _config()

    assert config.model_dump() == {
        "kind": "static_mean",
        "bias_fractions": {
            "supplier_warehouse": 0.0,
            "warehouse_dc": 0.0,
            "dc_retailer": 0.0,
        },
    }


@pytest.mark.parametrize(
    "payload",
    [
        {
            "kind": "static_mean",
            "bias_fractions": {"supplier_warehouse": 0.0, "warehouse_dc": 0.0},
        },
        {
            "kind": "static_mean",
            "bias_fractions": {
                "supplier_warehouse": 0.0,
                "warehouse_dc": 0.0,
                "dc_retailer": 0.0,
                "extra": 0.0,
            },
        },
        {
            "kind": "static_mean",
            "bias_fractions": {
                "supplier_warehouse": True,
                "warehouse_dc": 0.0,
                "dc_retailer": 0.0,
            },
        },
        {
            "kind": "static_mean",
            "bias_fractions": {
                "supplier_warehouse": math.inf,
                "warehouse_dc": 0.0,
                "dc_retailer": 0.0,
            },
        },
        {
            "kind": "static_mean",
            "bias_fractions": {
                "supplier_warehouse": -1.0,
                "warehouse_dc": 0.0,
                "dc_retailer": 0.0,
            },
        },
        {
            "kind": "static_mean",
            "bias_fractions": {
                "supplier_warehouse": -1.1,
                "warehouse_dc": 0.0,
                "dc_retailer": 0.0,
            },
        },
        {
            "kind": "static_mean",
            "bias_fractions": {
                "supplier_warehouse": 0.0,
                "warehouse_dc": 0.0,
                "dc_retailer": 0.0,
            },
            "extra": "forbidden",
        },
    ],
)
def test_static_config_rejects_invalid_shapes_and_values(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        StaticMeanLeadTimeForecastConfig.model_validate(payload)


def test_static_provider_rounds_then_clips_every_semantic_echelon(
    ts1_network_dir,
    configs_dir,
) -> None:
    graph = compile_graph(ts1_network_dir, device="cpu")
    with (configs_dir / "lead_times" / "stochastic_ts1.yaml").open() as stream:
        lead_time_config = LeadTimeConfig.model_validate(yaml.safe_load(stream))
    lead_time_module = LeadTimeModule(lead_time_config, graph, device="cpu")
    provider = StaticMeanLeadTimeForecaster(
        _config(supplier_warehouse=0.5, warehouse_dc=0.25, dc_retailer=0.5),
        lead_time_module,
    )
    state = SimState.zeros(2, graph, lead_time_module.L_max, "cpu")

    forecast = provider.forecast(state)

    expected_e = torch.tensor(
        [4, 5, 2, 2, 2, 2, 5] + [2] * 12 + [4] * 6,
        dtype=torch.float32,
    )
    torch.testing.assert_close(forecast, expected_e.unsqueeze(0).expand(2, -1))
    assert forecast.dtype == torch.float32
    assert forecast.device == state.inventory.device
    assert forecast.shape == (2, graph.num_edges)
    assert set(lead_time_module.echelon_indices_e.tolist()) == {0, 1, 2}

    state.lead_time_forecast = forecast
    state.reset(torch.tensor([True, False]))
    torch.testing.assert_close(state.lead_time_forecast[0], torch.zeros(graph.num_edges))
    torch.testing.assert_close(state.lead_time_forecast[1], expected_e)


def test_static_provider_is_structurally_compatible_with_public_protocol(
    ts1_network_dir,
    configs_dir,
) -> None:
    graph = compile_graph(ts1_network_dir, device="cpu")
    with (configs_dir / "lead_times" / "fixed_ts1.yaml").open() as stream:
        lead_time_config = LeadTimeConfig.model_validate(yaml.safe_load(stream))
    provider: LeadTimeForecaster = StaticMeanLeadTimeForecaster(
        _config(),
        LeadTimeModule(lead_time_config, graph, device="cpu"),
    )

    assert callable(provider.forecast)


def test_static_provider_rejects_edges_without_a_semantic_echelon(
    baseline_network_dir,
    configs_dir,
) -> None:
    graph = compile_graph(baseline_network_dir, device="cpu")
    with (configs_dir / "lead_times" / "fixed.yaml").open() as stream:
        lead_time_config = LeadTimeConfig.model_validate(yaml.safe_load(stream))

    with pytest.raises(ValueError, match="semantic echelon"):
        StaticMeanLeadTimeForecaster(
            _config(),
            LeadTimeModule(lead_time_config, graph, device="cpu"),
        )
