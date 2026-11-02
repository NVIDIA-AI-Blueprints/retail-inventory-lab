# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit historical and service-repair qualification rules for frozen PPO.

These rules consume matched evaluation evidence; they never alter a policy.
The service-repair rule is the preregistered retail2000 contract, not a tunable
set of CLI thresholds. Confidence intervals are reported separately.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

QualificationRule = Literal["historical", "service-repair"]


@dataclass(frozen=True)
class ServiceWindow:
    """Episode-mean service statistics over the complete demanded-pair axis."""

    pair_count: int
    fill_delta_pp: float
    service_delta_pp: float
    minimum_pair_fill: float
    worst_pair_fill_delta_pp: float
    zero_pair_count: int


def qualify(
    cost_reduction: float,
    windows: dict[str, ServiceWindow],
    rule: QualificationRule,
) -> dict[str, object]:
    """Apply fixed thresholds, returning all failures rather than hiding subgroups.

    Fill is a fraction, deltas are percentage points, and cost reduction is
    positive for savings. Invalid or incomplete evidence raises ValueError.
    A valid but unsuccessful policy returns qualified=False.
    """
    if rule not in ("historical", "service-repair"):
        raise ValueError(f"Unknown qualification rule: {rule}")
    if set(windows) != {"measurement", "late"} or not isfinite(cost_reduction):
        raise ValueError("Qualification needs finite cost and both service windows")
    checks = {}
    for name, window in windows.items():
        values = asdict(window)
        if not all(isfinite(value) for value in values.values()):
            raise ValueError(f"Nonfinite service evidence: {name}")
        if (
            window.pair_count <= 0
            or not 0 <= window.minimum_pair_fill <= 1
            or not 0 <= window.zero_pair_count <= window.pair_count
            or (window.zero_pair_count > 0) != (window.minimum_pair_fill == 0)
        ):
            raise ValueError(f"Inconsistent pair evidence: {name}")
        checks[f"{name}_aggregate_fill"] = window.fill_delta_pp >= -0.5
        checks[f"{name}_aggregate_service"] = window.service_delta_pp >= -0.5
        checks[f"{name}_no_zero_pair_means"] = window.minimum_pair_fill > 0
        if rule == "service-repair":
            if window.pair_count != 8000:
                raise ValueError(f"Service repair requires all 8,000 pairs: {name}")
            checks[f"{name}_minimum_pair_fill"] = window.minimum_pair_fill >= 0.90
            checks[f"{name}_pair_fill_loss"] = window.worst_pair_fill_delta_pp >= -5.0
    if rule == "service-repair":
        checks["measurement_cost_reduction"] = cost_reduction >= 0.05
    return {
        "rule": rule,
        "qualified": all(checks.values()),
        "checks": checks,
        "failures": [name for name, passed in checks.items() if not passed],
        "cost_reduction_fraction": cost_reduction,
        "windows": {name: asdict(window) for name, window in windows.items()},
        "thresholds": {
            "aggregate_fill_service_delta_pp_min": -0.5,
            "pair_mean_fill_strictly_positive": True,
            "minimum_pair_mean_fill": 0.9 if rule == "service-repair" else None,
            "minimum_pair_fill_delta_pp": -5.0 if rule == "service-repair" else None,
            "minimum_cost_reduction": 0.05 if rule == "service-repair" else None,
            "expected_pair_count": 8000 if rule == "service-repair" else None,
        },
    }
