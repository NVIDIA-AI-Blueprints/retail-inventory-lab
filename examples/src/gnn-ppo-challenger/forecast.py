# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conservative feasibility gates; never silently shorten required experiment work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reference.artifacts import write_json


def forecast(
    profiles: list[dict[str, object]],
    evaluation_wave_seconds: float,
    used_gpu_hours: float,
    distillation_seconds: float | None = None,
    parent_validation_seconds: float | None = None,
) -> dict[str, object]:
    """Evaluate measured pilot/continuation costs with 25% overhead.

    Missing parent-fit timing prevents a complete-plan approval. A necessary
    condition can nevertheless prove infeasibility using PPO work alone. These
    forecasts assume all four passes, without speculative future KL savings.
    """
    by_batch = {
        int(row["global_minibatch"]): float(row["rollout_update_seconds"])
        for row in profiles
    }
    if set(by_batch) != {8192, 32768, 65536}:
        raise ValueError(
            "Complete rollout/update timings are required for all three shapes"
        )
    if any(value <= 0 for value in by_batch.values()) or evaluation_wave_seconds <= 0:
        raise ValueError("Measured durations must be positive")
    pilot_b = min((32768, 65536), key=by_batch.__getitem__)
    development = 2 * evaluation_wave_seconds
    # Two pilots, each with twenty actor rollouts and two 512-episode evaluations.
    pilot_seconds = 20 * (by_batch[8192] + by_batch[pilot_b]) + 4 * development
    pilot_forecast = 1.25 * pilot_seconds
    # Reserve final candidate, two incumbents, baseline, parent, plus relocated
    # candidate replay: six policies, four waves each, 32 environments per GPU.
    final_seconds = max(3600, 1.25 * 24 * evaluation_wave_seconds)
    fastest_seconds = min(by_batch.values())
    continuation = 382 * fastest_seconds
    # Schedule contains 23 post-pilot development checkpoints through 404.
    checkpoint_evaluation = 23 * development
    independent_selection = 3 * development
    # Critic-only warmup upper bound uses two complete A updates.
    warmup = 2 * by_batch[8192]
    minimum = (
        used_gpu_hours * 3600 / 8
        + final_seconds
        + 1.25
        * (
            pilot_seconds
            + continuation
            + checkpoint_evaluation
            + independent_selection
            + warmup
        )
    )
    reasons = []
    if pilot_forecast > 7200:
        reasons.append(
            "Two required complete pilots and their evaluations exceed the fixed two-node-hour tuning allowance with 25% overhead"
        )
    if minimum > 16 * 3600:
        reasons.append(
            "Even the fastest continuation plus required pilots/evaluations exceeds the total cap before parent collection/distillation/qualification"
        )
    complete = (
        distillation_seconds is not None and parent_validation_seconds is not None
    )
    complete_seconds = (
        minimum + 1.25 * (distillation_seconds + parent_validation_seconds)
        if complete
        else None
    )
    if complete and complete_seconds > 16 * 3600:
        reasons.append(
            "Complete required-work forecast exceeds the sixteen-node-hour ceiling"
        )
    return {
        "forecast_overhead": 1.25,
        "pilot_b_profile_choice": pilot_b,
        "rollout_update_seconds": by_batch,
        "development_512_seconds": development,
        "required_pilots_seconds_raw": pilot_seconds,
        "required_pilots_seconds_with_overhead": pilot_forecast,
        "pilot_limit_seconds": 7200,
        "final_reserved_node_seconds": final_seconds,
        "ppo_and_evaluation_necessary_condition_node_hours": minimum / 3600,
        "complete_plan_forecast_available": complete,
        "complete_plan_node_hours": complete_seconds / 3600 if complete else None,
        "reasons": reasons,
        "decision": "infeasible"
        if reasons
        else "eligible_for_full_forecast"
        if not complete
        else "fits",
        "no_policy_quality_claim": True,
    }


def main() -> None:
    """Read measured completion evidence and emit an auditable feasibility decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion", type=Path, required=True)
    parser.add_argument("--used-gpu-hours", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = json.loads(args.completion.read_text())
    result = forecast(
        data["full_updates"], data["evaluation_one_wave_seconds"], args.used_gpu_hours
    )
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
