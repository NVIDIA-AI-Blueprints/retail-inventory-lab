# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise qualification failures that acceptable aggregate service can conceal."""

import json
from dataclasses import replace

from qualification import ServiceWindow, qualify


def main() -> None:
    """Check thresholds, both windows, invalid coverage, and historical behavior."""
    healthy = ServiceWindow(8000, 1.0, 1.0, 0.94, -2.0, 0)
    windows = {"measurement": healthy, "late": healthy}
    if not qualify(0.08, windows, "service-repair")["qualified"]:
        raise AssertionError("Healthy repair evidence was rejected")
    checks = ["healthy_pass"]
    for name in windows:
        failures = {
            "zero_fill": replace(healthy, minimum_pair_fill=0.0, zero_pair_count=1),
            "below90": replace(healthy, minimum_pair_fill=0.89999),
            "pair_loss": replace(healthy, worst_pair_fill_delta_pp=-5.0001),
            "aggregate_fill": replace(healthy, fill_delta_pp=-0.5001),
            "aggregate_service": replace(healthy, service_delta_pp=-0.5001),
        }
        for label, failed in failures.items():
            altered = {**windows, name: failed}
            if qualify(0.08, altered, "service-repair")["qualified"]:
                raise AssertionError(f"Failed to reject {name}: {label}")
            checks.append(f"{name}_{label}_rejected")
    boundary = ServiceWindow(8000, -0.5, -0.5, 0.9, -5.0, 0)
    if not qualify(0.05, dict.fromkeys(windows, boundary), "service-repair")[
        "qualified"
    ]:
        raise AssertionError("Inclusive preregistered boundaries changed")
    if qualify(0.04999, windows, "service-repair")["qualified"]:
        raise AssertionError("Insufficient cost savings passed")
    weak = replace(healthy, minimum_pair_fill=0.6, worst_pair_fill_delta_pp=-35.0)
    if not qualify(-0.1, dict.fromkeys(windows, weak), "historical")["qualified"]:
        raise AssertionError("Historical service-only behavior changed")
    invalid = [
        {"measurement": healthy},
        {**windows, "late": replace(healthy, pair_count=7999)},
        {**windows, "late": replace(healthy, minimum_pair_fill=float("nan"))},
    ]
    for case in invalid:
        try:
            qualify(0.08, case, "service-repair")
        except ValueError:
            continue
        raise AssertionError("Incomplete or nonfinite evidence passed")
    checks += [
        "inclusive_boundaries",
        "insufficient_cost_rejected",
        "historical_behavior",
        "incomplete_nonfinite_evidence_rejected",
    ]
    print(json.dumps({"passed": True, "checks": checks}))


if __name__ == "__main__":
    main()
