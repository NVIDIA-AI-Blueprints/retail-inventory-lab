# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify saved evaluation evidence and check that policy runs are comparable.

Each input directory must contain the handoff.json and native_kpis.pt files
written by common.evaluation, plus the native results and trajectory
files referenced by that handoff. Validation checks episode coverage and seed
order, then reconciles saved trajectories with simulator-owned KPI counters.

When a candidate is supplied, compare execution identity, runtime, evaluation
windows, and actual demand and lead-time tensors. Matching seed labels alone is
not sufficient to establish paired random streams. With --identical, require
all reference-listed trajectory tensors to match as well. A candidate may cover
a complete rollout-group prefix of the reference episodes.

CLI usage (from the repository root)::

    uv run python -m common.verify runs/reference runs/candidate \
        --output runs/verification.json

Omit the candidate to validate a single run. Add --identical for exact trajectory
replay checks. The CLI writes a JSON verification report and prints it to stdout;
invalid evidence raises an error and exits unsuccessfully.

This module is also imported: comparison.py uses compare() to check stream
pairing and native_path() to locate results. compare() checks pairing only;
call validate() separately to reconcile a run's counters and trajectories.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import Tensor

from common.evaluation import write_json


def native_path(root: Path) -> Path:
    """Locate Inventory Lab's results using the evaluation handoff."""
    handoff = json.loads((root / "handoff.json").read_text())
    return root / handoff["native_output"]


def validate_counters(counters: dict[str, Tensor], measurement_steps: int) -> None:
    """Check native counter values and preserve integer counter types."""
    for name, tensor in counters.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite native counter: {name}")

    integer_counters = (
        "measured_step_count",
        "positive_requested_action_lines",
        "positive_accepted_action_lines",
        "constraint_binding_action_lines",
    )
    for name in integer_counters:
        if counters[name].dtype != torch.int64:
            raise ValueError(f"Native counter must have int64 dtype: {name}")

    if not (counters["measured_step_count"] == measurement_steps).all():
        raise ValueError("Native measured step counts differ from the protocol")
    if not (
        counters["total_requested_quantity"] >= counters["total_accepted_quantity"]
    ).all():
        raise ValueError("Accepted quantity exceeds requested quantity")


def reconcile_trajectories(
    trajectory_dir: Path, counters: dict[str, Tensor], warmup_steps: int
) -> None:
    """Reconcile measured trajectory totals with simulator-owned counters."""
    actions = torch.load(trajectory_dir / "actions.pt", weights_only=True)[
        :, warmup_steps:
    ]
    accepted = torch.load(
        trajectory_dir / "realized_inbound_shipments_by_node_sku.pt", weights_only=True
    )[:, warmup_steps:]
    demand = torch.load(trajectory_dir / "demand.pt", weights_only=True)[
        :, warmup_steps:
    ]
    lost_sales = torch.load(trajectory_dir / "lost_sales.pt", weights_only=True)[
        :, warmup_steps:
    ]
    costs = torch.load(trajectory_dir / "costs.pt", weights_only=True)[:, warmup_steps:]

    if not torch.isfinite(actions).all() or (actions < 0).any():
        raise ValueError("Saved requested actions must be finite and nonnegative")

    # Keep tolerances explicit: float counters accumulate in simulator order.
    torch.testing.assert_close(
        actions.sum((1, 2)), counters["total_requested_quantity"], rtol=2e-5, atol=0.1
    )
    torch.testing.assert_close(
        (actions > 0).sum((1, 2)), counters["positive_requested_action_lines"]
    )
    torch.testing.assert_close(
        accepted.sum((1, 2, 3)),
        counters["total_accepted_quantity"],
        rtol=2e-5,
        atol=0.1,
    )
    torch.testing.assert_close(
        demand.sum(1), counters["cumulative_demand_by_node_sku"], rtol=2e-5, atol=0.1
    )
    torch.testing.assert_close(
        lost_sales.sum(1),
        counters["cumulative_lost_sales_by_node_sku"],
        rtol=2e-5,
        atol=0.1,
    )
    torch.testing.assert_close(
        costs.sum((1, 2)), counters["total_cost"], rtol=2e-5, atol=1.0
    )


def validate(root: Path) -> dict[str, Any]:
    """Validate one evaluation's episode coverage, counters, and trajectories."""
    handoff = json.loads((root / "handoff.json").read_text())
    protocol = handoff["protocol"]
    native = root / handoff["native_output"]
    records = pd.read_parquet(native / "episodes.parquet")
    groups = torch.load(root / "native_kpis.pt", weights_only=True)

    if records.master_seed.tolist() != protocol["episode_seeds"]:
        raise ValueError("Saved episode seed order differs from the protocol")
    if len(records) != protocol["num_episodes"]:
        raise ValueError("Saved episode count differs from the protocol")
    if not groups or not all(
        0 < len(group["episode_seeds"]) <= handoff["runtime"]["num_envs"]
        for group in groups
    ):
        raise ValueError(
            "Native rollout groups are empty or exceed the environment batch"
        )

    counters = {
        name: torch.cat([group["kpis"][name] for group in groups])
        for name in groups[0]["kpis"]
    }
    validate_counters(counters, protocol["measurement_steps"])
    reconcile_trajectories(native / "trajectories", counters, protocol["warmup_steps"])
    return {
        "episodes": len(records),
        "native_counter_and_trajectory_reconciliation": True,
    }


def compare(reference: Path, candidate: Path, identical: bool) -> dict[str, Any]:
    """Require paired streams, allowing a complete rollout-group prefix."""
    reference_handoff = json.loads((reference / "handoff.json").read_text())
    candidate_handoff = json.loads((candidate / "handoff.json").read_text())
    for name in ("execution_identity", "inventory_lab_revision", "runtime", "horizon"):
        if reference_handoff[name] != candidate_handoff[name]:
            raise ValueError(f"Evaluation context differs: {name}")
    for name in ("warmup_steps", "measurement_steps"):
        if reference_handoff["protocol"][name] != candidate_handoff["protocol"][name]:
            raise ValueError(f"Evaluation protocol differs: {name}")

    episode_count = candidate_handoff["protocol"]["num_episodes"]
    if (
        reference_handoff["protocol"]["episode_seeds"][:episode_count]
        != candidate_handoff["protocol"]["episode_seeds"]
    ):
        raise ValueError("Candidate seeds are not an ordered prefix of reference seeds")

    fields = (
        list(reference_handoff["trajectory_sha256"])
        if identical
        else ["demand.pt", "lead_times.pt"]
    )
    reference_dir = reference / reference_handoff["native_output"] / "trajectories"
    candidate_dir = candidate / candidate_handoff["native_output"] / "trajectories"
    for name in fields:
        reference_tensor = torch.load(reference_dir / name, weights_only=True)[
            :episode_count
        ]
        candidate_tensor = torch.load(candidate_dir / name, weights_only=True)
        if not torch.equal(reference_tensor, candidate_tensor):
            raise ValueError(f"Saved trajectories differ: {name}")
    return {"compared_episodes": episode_count, "exactly_equal_tensors": fields}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--identical", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {"reference": validate(args.reference)}
    if args.candidate:
        report["candidate"] = validate(args.candidate)
        report["comparison"] = compare(args.reference, args.candidate, args.identical)
    write_json(args.output, report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
