# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copyable treatment driver for time-indexed dynamic policy inputs.

The worker owns policy construction.  This trusted-local driver only supplies
complete decision-time snapshots, an optional ordering-metric mask, and JSON
metadata.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

from inventory_lab.config import ScenarioComponents
from inventory_lab.sim import CostParameters, ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.policy_inputs import configured_policy_inputs

_SCHEDULE_NAMES = (
    "demand_mu_scale_by_step",
    "demand_sigma_scale_by_step",
    "lead_time_mu_scale_by_step",
    "lead_time_sigma_scale_by_step",
    "holding_scale_by_step",
    "lost_sales_penalty_scale_by_step",
    "fixed_order_scale_by_step",
    "variable_order_scale_by_step",
    "shipping_scale_by_step",
)


def _parse_schedules(parameters: Mapping[str, Any]) -> dict[str, tuple[float, ...]]:
    unknown = set(parameters) - set(_SCHEDULE_NAMES)
    if unknown:
        raise ValueError(f"unsupported schedule parameters: {sorted(unknown)!r}")

    schedules: dict[str, tuple[float, ...]] = {}
    for name in _SCHEDULE_NAMES:
        raw = parameters.get(name, [1.0])
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or not raw:
            raise ValueError(f"{name!r} must be a nonempty JSON array")
        values: list[float] = []
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name!r} entries must be numeric")
            scale = float(value)
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"{name!r} entries must be finite and positive")
            values.append(scale)
        schedules[name] = tuple(values)
    return schedules


def _at_step(schedule: tuple[float, ...], step: int) -> float:
    return schedule[min(step, len(schedule) - 1)]


class ScheduledPolicyInputProvider:
    """Scale configured snapshot fields with piecewise-constant schedules."""

    def __init__(
        self,
        components: ScenarioComponents,
        schedules: Mapping[str, tuple[float, ...]],
    ) -> None:
        self._demand_sampler = components.demand_sampler
        self._lead_time_module = components.lead_time_module
        self._cost_module = components.cost_module
        self._schedules = dict(schedules)

    def resolve(self, state: SimState) -> PolicyInputs:
        defaults = configured_policy_inputs(
            state,
            self._demand_sampler,
            self._lead_time_module,
            self._cost_module,
        )
        step = (
            0
            if state.time_step.numel() == 0
            else int(state.time_step[0].item())
        )

        def scale(name: str) -> float:
            return _at_step(self._schedules[name], step)

        return PolicyInputs(
            demand_forecast=ForecastMoments(
                mu=defaults.demand_forecast.mu * scale("demand_mu_scale_by_step"),
                sigma=defaults.demand_forecast.sigma
                * scale("demand_sigma_scale_by_step"),
            ),
            lead_time_forecast=ForecastMoments(
                mu=defaults.lead_time_forecast.mu
                * scale("lead_time_mu_scale_by_step"),
                sigma=defaults.lead_time_forecast.sigma
                * scale("lead_time_sigma_scale_by_step"),
            ),
            costs=CostParameters(
                holding=defaults.costs.holding * scale("holding_scale_by_step"),
                lost_sales_penalty=defaults.costs.lost_sales_penalty
                * scale("lost_sales_penalty_scale_by_step"),
                fixed_order=defaults.costs.fixed_order
                * scale("fixed_order_scale_by_step"),
                variable_order=defaults.costs.variable_order
                * scale("variable_order_scale_by_step"),
                shipping=defaults.costs.shipping * scale("shipping_scale_by_step"),
            ),
        )


def build_treatment(
    components: ScenarioComponents,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the immutable-claim treatment-worker result mapping.

    Omitted schedules reuse configured values.  After a schedule's final
    element, its last value remains active.
    """
    schedules = _parse_schedules(parameters)
    return {
        "policy_input_provider": ScheduledPolicyInputProvider(components, schedules),
        "action_metric_mask": None,
        "metadata": {
            "schedule_semantics": "zero_based_hold_last",
            "resolved_scale_schedules": {
                name: list(values) for name, values in schedules.items()
            },
        },
    }


__all__ = ["ScheduledPolicyInputProvider", "build_treatment"]
