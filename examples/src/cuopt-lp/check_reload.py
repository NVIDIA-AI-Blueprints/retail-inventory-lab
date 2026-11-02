# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load a portable bundle in a fresh process and evaluate saved causal states."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from benchmark import restore
from inventory_lab.config import load_scenario_components
from policy import RollingLPPolicy

from common.evaluation import sha256, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--scenario", default="baseline")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    components = load_scenario_components(
        args.scenario, catalog_root="configs/scenarios", device="cpu"
    )
    snapshots = torch.load(args.states, weights_only=True)
    policy = RollingLPPolicy.load(args.bundle, components, args.solver_python)
    try:
        actions = torch.stack(
            [policy(restore(snapshot, components)) for snapshot in snapshots.values()]
        )
    finally:
        policy.save_diagnostics(args.output)
        policy.solver.close()
    torch.save(actions, args.output / "actions.pt")
    report = {
        "bundle_sha256": sha256(args.bundle),
        "states_sha256": sha256(args.states),
        "days": list(snapshots),
        "action_shape": list(actions.shape),
        "rtol": 1e-4,
        "atol": 1e-3,
    }
    if args.reference:
        previous = json.loads((args.reference / "reload.json").read_text())
        for key in ("bundle_sha256", "states_sha256", "days", "action_shape"):
            if previous[key] != report[key]:
                raise ValueError(f"Reload comparison context differs: {key}")
        expected = torch.load(args.reference / "actions.pt", weights_only=True)
        np.testing.assert_allclose(
            actions.numpy(), expected.numpy(), rtol=report["rtol"], atol=report["atol"]
        )
        report.update(
            reference=str(args.reference),
            actions_within_declared_tolerance=True,
            actions_bitwise_equal=torch.equal(actions, expected),
            max_absolute_action_difference=float((actions - expected).abs().max()),
        )
    write_json(args.output / "reload.json", report)


if __name__ == "__main__":
    main()
