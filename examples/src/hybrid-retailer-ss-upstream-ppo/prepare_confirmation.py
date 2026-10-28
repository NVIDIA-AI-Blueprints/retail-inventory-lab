# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze portable deployment and matched comparison inputs before confirmation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from continuation import file_hash
from simulation import write_json


def main() -> None:
    """Build immutable comparison tasks from a completed cost-only selection audit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent-bundle", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    selection = json.loads((args.root / "deployment-selection.json").read_text())
    if (args.root / "confirmation").exists():
        raise ValueError(
            "Confirmation already exists; do not recollect after selection"
        )
    source = Path(selection["selected"]["bundle"])
    deployment = args.root / "deployment"
    deployment.mkdir(exist_ok=False)
    names = [
        "policy.pt",
        "policy.py",
        "bundle_reload.py",
        "policy.sha256",
        "source.sha256",
        "retailers.yaml",
    ]
    for name in names:
        shutil.copy2(source / name, deployment / name)
    if (
        file_hash(deployment / "policy.pt") != selection["selected_weights_sha256"]
        or file_hash(deployment / "retailers.yaml") != manifest["retailer_sha256"]
    ):
        raise ValueError("Deployment copy identity mismatch")
    policies = [
        ("B0", []),
        ("B1", ["--policy", "configs/policies/hybrid_frozen_retailers.yaml"]),
        ("B2", ["--policy", "configs/policies/hybrid_frozen_upstream_ss.yaml"]),
        (
            "parent",
            [
                "--parent-source",
                str(args.parent_bundle / "policy.py"),
                "--parent-policy",
                str(args.parent_bundle / "parameters.yaml"),
            ],
        ),
        ("H", ["--bundle", str(deployment)]),
    ]
    if selection["continuation_improved_validation"]:
        policies.append(("starting-policy", ["--bundle", manifest["source"]["bundle"]]))
    seed_aliases = {}
    known = {selection["selected_weights_sha256"]: "H"}
    if selection["continuation_improved_validation"]:
        known[manifest["source"]["policy_sha256"]] = "starting-policy"
    for row in selection["winning_setting_seed_selections"]:
        digest = file_hash(Path(row["bundle"]) / "policy.pt")
        if digest not in known:
            name = f"continuation-seed-{row['seed']}"
            policies.append((name, ["--bundle", row["bundle"]]))
            known[digest] = name
        seed_aliases[str(row["seed"])] = known[digest]
    tasks = []
    for name, policy_args in policies:
        inputs = [
            Path(manifest["confirmation_protocol"]),
            args.manifest,
            args.root / "deployment-selection.json",
        ]
        if policy_args:
            policy_path = Path(policy_args[1])
            inputs += (
                [policy_path / key for key in names]
                if policy_args[0] == "--bundle"
                else [policy_path, Path(policy_args[3])]
                if policy_args[0] == "--parent-source"
                else [policy_path]
            )
        inputs += sorted(
            Path("configs/scenarios/retail_10n_2000sku_v1").rglob("*.yaml")
        )
        inputs += sorted(Path("configs/scenarios/retail_10n_2000sku_v1").rglob("*.csv"))
        tasks.append(
            {
                "name": name,
                "policy_args": policy_args,
                "input_hashes": {
                    str(path.resolve()): file_hash(path) for path in inputs
                },
            }
        )
    write_json(args.root / "confirmation-tasks.json", tasks)
    write_json(
        args.root / "confirmation-freeze.json",
        {
            "deployment_weights_sha256": file_hash(deployment / "policy.pt"),
            "selection_sha256": file_hash(args.root / "deployment-selection.json"),
            "tasks_sha256": file_hash(args.root / "confirmation-tasks.json"),
            "episode_protocol_sha256": file_hash(
                Path(manifest["confirmation_protocol"])
            ),
            "confirmation_unopened_at_freeze": True,
            "policies": [row["name"] for row in tasks],
            "winning_setting_seed_aliases": seed_aliases,
            "training_seed_replications": 4,
            "seed_scope": "Conditional on a common pretrained source",
        },
    )


if __name__ == "__main__":
    main()
