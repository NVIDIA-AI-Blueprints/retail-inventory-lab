# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contracts for configured experiment metric definitions."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from inventory_agent.config import MetricCatalog, MetricDefinition


def _definition(**overrides: object) -> dict[str, object]:
    return {
        "key": "reward",
        "label": "Reward",
        "format": "number",
        "direction": "maximize",
        "display_order": 0,
        "leaderboard_priority": 1,
        **overrides,
    }


def test_metric_catalog_defaults_and_isolation() -> None:
    """Default definitions are complete, isolated, and explicitly disableable."""
    catalog = MetricCatalog()
    assert [
        (
            metric.key,
            metric.direction,
            metric.format,
            metric.display_order,
            metric.leaderboard_priority,
            metric.minimum,
            metric.maximum,
        )
        for metric in catalog.metrics
    ] == [
        ("mean_total_cost", "minimize", "number", 0, 1, 0, None),
        ("mean_fill_rate_percentage", "maximize", "percentage", 1, 2, 0, 100),
        ("mean_service_level_percentage", "maximize", "percentage", 2, 3, 0, 100),
        ("total_cost_std", "minimize", "number", 3, None, 0, None),
        ("cvar_95_total_cost", "minimize", "number", 4, None, 0, None),
    ]
    assert all(metric.unit is None and metric.label.strip() for metric in catalog.metrics)
    catalog.metrics[0].label = "Changed"
    catalog.metrics.clear()
    assert MetricCatalog().metrics[0].label == "Mean total cost"
    assert MetricCatalog(metrics=[]).metrics == []


@pytest.mark.parametrize(
    "override",
    [
        {"key": "Bad-Key"},
        {"key": "1value"},
        {"label": " "},
        {"description": "\n"},
        {"unit": " "},
        {"unexpected": 1},
        {"format": "currency"},
        {"direction": "up"},
        {"minimum": float("nan")},
        {"maximum": float("inf")},
        {"minimum": float("-inf")},
        {"minimum": 2, "maximum": 1},
        {"minimum": True},
        {"maximum": "1"},
        {"display_order": -1},
        {"display_order": 0.5},
        {"display_order": True},
        {"display_order": "1"},
        {"leaderboard_priority": 0},
        {"leaderboard_priority": True},
        {"leaderboard_priority": 1.5},
        {"direction": "none"},
        {"format": "percentage"},
        {"format": "percentage", "minimum": 0},
        {"format": "percentage", "minimum": -1, "maximum": 100},
        {"format": "percentage", "minimum": 0, "maximum": 101},
        {"format": "percentage", "minimum": 0, "maximum": 100, "unit": "%"},
    ],
)
def test_metric_catalog_rejects_invalid_definition(override: dict[str, object]) -> None:
    """Metric definitions reject invalid metadata."""
    with pytest.raises(ValidationError):
        MetricDefinition.model_validate(_definition(**override))


@pytest.mark.parametrize(
    ("metrics", "message"),
    [
        ([_definition(leaderboard_priority=None)], "priority-1"),
        ([_definition(), _definition(display_order=1, leaderboard_priority=2)], "duplicate metric key"),
        ([_definition(), _definition(key="latency", leaderboard_priority=2)], "duplicate metric display_order"),
        ([_definition(), _definition(key="latency", display_order=1)], "duplicate metric leaderboard_priority"),
    ],
)
def test_metric_catalog_rejects_invalid_combinations(metrics: list[dict[str, object]], message: str) -> None:
    """Metric catalogs reject conflicting definitions."""
    with pytest.raises(ValidationError, match=message):
        MetricCatalog.model_validate({"metrics": metrics})


def test_metric_catalog_display_order_is_independent_of_ranking() -> None:
    """Display order and leaderboard priority remain independent."""
    catalog = MetricCatalog.model_validate(
        {
            "metrics": [
                _definition(display_order=8),
                _definition(
                    key="latency",
                    display_order=2,
                    leaderboard_priority=4,
                    direction="minimize",
                    unit="ms",
                ),
                _definition(
                    key="coverage",
                    display_order=0,
                    leaderboard_priority=None,
                    direction="none",
                    format="percentage",
                    minimum=0,
                    maximum=100,
                ),
            ]
        }
    )
    assert [metric.key for metric in catalog.metrics] == ["reward", "latency", "coverage"]
    assert catalog.metrics[2].maximum == 100
    with pytest.raises(ValidationError, match="extra_forbidden"):
        MetricCatalog.model_validate({"metrics": [], "primary": "reward"})
