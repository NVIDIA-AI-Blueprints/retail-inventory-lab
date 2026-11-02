# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify whole native rollout groups, then replay their actions for native aggregation.

This is an evaluation artifact utility, not a deployable policy. Every shard
must contain consecutive two-environment groups. Demand and lead-time tensors
and native RNG grouping must match an existing full comparator before replay.
After replay, all native trajectories must equal their shard originals exactly.
Inventory Lab calculates the full-sample statistics; shard averages are unused.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from inventory_lab.config import load_scenario_components

from common.evaluation import evaluate, read_protocol, write_json
from common.verify import native_path, validate


def audit_shards(
    reference: Path,
    shards: list[Path],
    *,
    require_complete: bool = True,
    identical_reference: bool = False,
) -> dict:
    reference_handoff = json.loads((reference / "handoff.json").read_text())
    expected_seeds = reference_handoff["protocol"]["episode_seeds"]
    reference_records = pd.read_parquet(native_path(reference) / "episodes.parquet")
    fields = (
        list(reference_handoff["trajectory_sha256"])
        if identical_reference
        else ["demand.pt", "lead_times.pt"]
    )
    reference_streams = {
        name: torch.load(
            native_path(reference) / "trajectories" / name, weights_only=True, mmap=True
        )
        for name in fields
    }
    offset = 0
    reports = []
    first_policy = None
    for shard in shards:
        validate(shard)
        handoff = json.loads((shard / "handoff.json").read_text())
        for field in (
            "execution_identity",
            "inventory_lab_revision",
            "runtime",
            "horizon",
        ):
            if handoff[field] != reference_handoff[field]:
                raise ValueError(f"Shard context differs: {field}")
        for field in ("warmup_steps", "measurement_steps"):
            if handoff["protocol"][field] != reference_handoff["protocol"][field]:
                raise ValueError(f"Shard protocol differs: {field}")
        if first_policy is None:
            first_policy = handoff["policy"]
        if handoff["policy"] != first_policy:
            raise ValueError("Shards use different frozen policies")
        count = handoff["protocol"]["num_episodes"]
        if (
            count % 2
            or handoff["protocol"]["episode_seeds"]
            != expected_seeds[offset : offset + count]
        ):
            raise ValueError(
                "Shard split changes whole consecutive two-environment groups"
            )
        records = pd.read_parquet(native_path(shard) / "episodes.parquet")
        stream_columns = [
            "master_seed",
            "rollout_seed",
            "rollout_group_seed",
            "batch_row",
            "batch_cycle",
            "rollout_batch_size",
            "demand_seed",
            "actual_lead_time_seed",
            "world_size",
            "rank",
        ]
        pd.testing.assert_frame_equal(
            records[stream_columns].reset_index(drop=True),
            reference_records.iloc[offset : offset + count][stream_columns].reset_index(
                drop=True
            ),
        )
        for name, tensor in reference_streams.items():
            observed = torch.load(
                native_path(shard) / "trajectories" / name, weights_only=True, mmap=True
            )
            if not torch.equal(observed, tensor[offset : offset + count]):
                raise ValueError(f"Actual exogenous tensors differ: {name}")
        reports.append(
            {"shard": str(shard), "episode_offset": offset, "episodes": count}
        )
        offset += count
    if require_complete and offset != len(expected_seeds):
        raise ValueError("Shards do not cover the full declared evaluation")
    return {
        "episodes": offset,
        "two_environment_groups_preserved": True,
        "actual_demand_and_lead_times_bitwise_equal": True,
        "matched_trajectory_fields": fields,
        "complete_protocol": offset == len(expected_seeds),
        "shards": reports,
    }


class ActionReplay:
    def __init__(self, actions: torch.Tensor):
        self.actions = actions
        self.calls = 0

    def __call__(self, state) -> torch.Tensor:
        horizon = self.actions.shape[1]
        group, day = divmod(self.calls, horizon)
        if len(state.inventory) != 2 or not bool((state.time_step == day).all()):
            raise ValueError("Replay native batch/time contract differs")
        self.calls += 1
        return self.actions[2 * group : 2 * group + 2, day].clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", default="baseline")
    parser.add_argument("--audit-prefix", action="store_true")
    parser.add_argument("--identical-reference", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    audit = audit_shards(
        args.reference,
        args.shards,
        require_complete=not args.audit_prefix,
        identical_reference=args.identical_reference,
    )
    if args.audit_prefix:
        write_json(args.output, audit)
        return
    protocol = read_protocol(args.evaluation)
    reference_protocol = json.loads((args.reference / "handoff.json").read_text())[
        "protocol"
    ]
    if protocol.model_dump(mode="json") != reference_protocol:
        raise ValueError("Full replay protocol differs from its audited reference")
    actions = torch.cat(
        [
            torch.load(
                native_path(shard) / "trajectories/actions.pt", weights_only=True
            )
            for shard in args.shards
        ]
    )
    identity = json.loads((args.shards[0] / "handoff.json").read_text())["policy"]
    components = load_scenario_components(
        args.scenario, catalog_root="configs/scenarios", device="cpu"
    )
    evaluate(
        components=components,
        policy=ActionReplay(actions),
        protocol=protocol,
        output=args.output,
        identity=identity,
        input_paths=tuple(shard / "handoff.json" for shard in args.shards),
    )
    # Replaying must reproduce every native trajectory, not merely the exogenous tensors.
    final_handoff = json.loads((args.output / "handoff.json").read_text())
    for name in final_handoff["trajectory_sha256"]:
        replayed = torch.load(
            native_path(args.output) / "trajectories" / name,
            weights_only=True,
            mmap=True,
        )
        offset = 0
        for shard in args.shards:
            original = torch.load(
                native_path(shard) / "trajectories" / name,
                weights_only=True,
                mmap=True,
            )
            if not torch.equal(original, replayed[offset : offset + len(original)]):
                raise ValueError(f"Replay differs from shard trajectory: {name}")
            offset += len(original)
        if offset != len(replayed):
            raise ValueError(f"Replay trajectory length differs: {name}")
    audit["all_native_replay_trajectories_bitwise_equal"] = True
    audit["native_result_validation"] = validate(args.output)
    write_json(args.output / "sharding-audit.json", audit)
    if all((shard / "solve-timings.npz").exists() for shard in args.shards):
        samples = [dict(np.load(shard / "solve-timings.npz")) for shard in args.shards]
        combined = {
            key: np.concatenate([sample[key] for sample in samples])
            for key in samples[0]
        }
        np.savez_compressed(args.output / "solve-timings.npz", **combined)
        diagnostics = [
            json.loads((shard / "solver-diagnostics.json").read_text())
            for shard in args.shards
        ]
        summary = diagnostics[0].copy()
        summary["solves"] = sum(item["solves"] for item in diagnostics)
        summary["failed_solves"] = sum(item["failed_solves"] for item in diagnostics)
        statuses = Counter()
        for item in diagnostics:
            statuses.update(item["statuses"])
        summary["statuses"] = dict(statuses)
        summary["recovered_solves"] = sum(
            item.get("recovered_solves", 0) for item in diagnostics
        )
        summary["initialized_solves"] = sum(
            item.get("initialized_solves", 0) for item in diagnostics
        )
        summary["worker_restarts"] = sum(
            item.get("worker_restarts", 0) for item in diagnostics
        )
        for field in ("solver_attempt_statuses", "accepted_solver_methods"):
            counts = Counter()
            for item in diagnostics:
                counts.update(item.get(field, {}))
            summary[field] = dict(counts)
        summary["recovery_events"] = [
            {"shard": str(shard), **event}
            for shard, item in zip(args.shards, diagnostics, strict=True)
            for event in item.get("recovery_events", [])
        ]
        summary["observation_roundoff_events"] = [
            {"shard": str(shard), **event}
            for shard, item in zip(args.shards, diagnostics, strict=True)
            for event in item.get("observation_roundoff_events", [])
        ]
        summary["failures"] = [
            failure for item in diagnostics for failure in item["failures"]
        ]
        summary["max_primal_absolute"] = float(combined["primal_absolute"].max())
        summary["max_primal_scaled"] = float(combined["primal_scaled"].max())
        for field in ("max_solver_dual_residual", "max_solver_relative_gap"):
            if all(field in item for item in diagnostics):
                summary[field] = max(item[field] for item in diagnostics)
        if all("numerical_cleanup" in item for item in diagnostics):
            cleanups = [item["numerical_cleanup"] for item in diagnostics]
            if len({item["tolerance"] for item in cleanups}) != 1:
                raise ValueError("Shard numerical cleanup tolerances differ")
            summary["numerical_cleanup"] = {
                "tolerance": cleanups[0]["tolerance"],
                "first_day_lines": sum(item["first_day_lines"] for item in cleanups),
                "first_day_units": sum(item["first_day_units"] for item in cleanups),
                "max_absolute_objective_perturbation": max(
                    item["max_absolute_objective_perturbation"] for item in cleanups
                ),
                "original_changed_requests": [
                    str(shard / "numerical-cleanup.npz") for shard in args.shards
                ],
            }
        summary["timing_seconds"] = {
            key: {
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "max": float(values.max()),
                "total": float(values.sum()),
            }
            for key, values in combined.items()
            if key.endswith("seconds")
        }
        summary["aggregation"] = (
            "All actual LP solves in shards; whole evaluation replayed only for native aggregation and verified bitwise against shard trajectories."
        )
        write_json(args.output / "solver-diagnostics.json", summary)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
