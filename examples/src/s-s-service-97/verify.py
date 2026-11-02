# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconcile CUDA-produced evidence using unchanged native counter tolerances.

Native CUDA counters are saved on CUDA while retained trajectories are saved on
CPU. Load counters onto CPU only for offline verification; never alter archives
or simulation tensors. Reuse the shared reconciliation and pairing functions.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common.evaluation import write_json
from common.verify import (
    compare,
    native_path,
    reconcile_trajectories,
    validate_counters,
)


def _validate(root: Path) -> dict[str, object]:
    """Validate coverage, counter dtypes and native sums on one offline device."""
    handoff = json.loads((root / "handoff.json").read_text())
    protocol = handoff["protocol"]
    native = native_path(root)
    records = pd.read_parquet(native / "episodes.parquet")
    groups = torch.load(root / "native_kpis.pt", map_location="cpu", weights_only=True)
    if records.master_seed.tolist() != protocol["episode_seeds"]:
        raise ValueError("Episode seed order differs from the protocol")
    if len(records) != protocol["num_episodes"]:
        raise ValueError("Episode count differs from the protocol")
    if not groups or not all(
        0 < len(group["episode_seeds"]) <= handoff["runtime"]["num_envs"]
        for group in groups
    ):
        raise ValueError("Invalid rollout group sizes")
    if [seed for group in groups for seed in group["episode_seeds"]] != protocol[
        "episode_seeds"
    ]:
        raise ValueError("Counter group order differs from the protocol")
    counters = {
        name: torch.cat([group["kpis"][name] for group in groups])
        for name in groups[0]["kpis"]
    }
    validate_counters(counters, protocol["measurement_steps"])
    reconcile_trajectories(native / "trajectories", counters, protocol["warmup_steps"])
    audit = json.loads((root / "device-audit.json").read_text())
    expected_calls = len(groups) * handoff["horizon"]
    if (
        audit["requested_device"] != "cuda"
        or not audit["all_calls_device_check_passed"]
        or audit["policy_calls_checked"] != expected_calls
    ):
        raise ValueError("Incomplete CUDA execution audit")
    return {
        "episodes": len(records),
        "native_counter_and_trajectory_reconciliation": True,
        "cuda_calls_checked": expected_calls,
        "offline_verification_device": "cpu",
    }


def main() -> None:
    """Validate CUDA evidence and optionally require exact paired/replayed tensors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--identical", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"reference": _validate(args.reference)}
    if args.candidate:
        report["candidate"] = _validate(args.candidate)
        report["comparison"] = compare(args.reference, args.candidate, args.identical)
    write_json(args.output, report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
