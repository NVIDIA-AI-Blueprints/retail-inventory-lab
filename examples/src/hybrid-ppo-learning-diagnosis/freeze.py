# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze only development evidence; never traverse confirmation artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main() -> None:
    """Copy stable allowlisted inputs and record byte identities."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.subject
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    records = []

    def freeze(source: Path, destination: Path) -> None:
        """Read twice and reject changing files before saving evidence."""
        data = source.read_bytes()
        if data != source.read_bytes():
            raise RuntimeError(f"Input changed during read: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        records.append(
            {
                "source": str(source),
                "copy": str(destination),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        )

    code = root / "project-parallel-continuation/src/hybrid-retailer-ss-upstream-ppo"
    for name in [
        "policy.py",
        "simulation.py",
        "training.py",
        "continuation.py",
        "bundle_reload.py",
    ]:
        freeze(code / name, Path(__file__).parent / name)
    common = root / "continuation-results/learner/checkpoint-0004"
    checkpoints = {"source": common}
    branches = root / "parallel-continuation-results/main"
    for label, setting, update in [
        ("early", 0, 4),
        ("low_early", 2, 16),
        ("low_late", 2, 112),
        ("high_late", 1, 112),
    ]:
        checkpoints[label] = (
            branches / f"config-{setting}-seed-42/checkpoint-{update:04d}"
        )
    for label, path in checkpoints.items():
        for file in path.iterdir():
            if file.is_file() and file.suffix != ".tmp":
                freeze(file, out / "checkpoints" / label / file.name)
    for branch in sorted(branches.glob("config-*-seed-*")):
        for name in [
            "history.json",
            "initial-state.json",
            "effective-recipe.json",
            "manifest.json",
        ]:
            freeze(branch / name, out / "development" / branch.name / name)
        for validation in sorted(branch.glob("validation-*")):
            if not (validation / "completion.json").exists():
                continue
            for name in [
                "metrics.json",
                "completion.json",
                "groups.json",
                "episodes.json",
            ]:
                freeze(
                    validation / name,
                    out / "development" / branch.name / validation.name / name,
                )
    for name in [
        "actual-branch-initialization-audit.json",
        "source-replay-gates.json",
        "cuda-branching.json",
    ]:
        freeze(
            root / "parallel-continuation-results" / name,
            out / "existing-audits" / name,
        )
    freeze(Path("uv.lock"), out / "uv.lock")
    shutil.copytree("configs/scenarios", out / "scenario", dirs_exist_ok=True)
    declaration = {
        "job": "subagent-run-ad2cefe0-1fa3-4a41-aeed-08e305aed7f5",
        "diagnostic_labels": [
            946000000,
            946000001,
            946000002,
            946000003,
            946000004,
            946000005,
            946000006,
            946000007,
        ],
        "action_seeds": [946100001, 946100002, 946100003, 946100004],
        "intervention_training_labels": [946200000, 946200001],
        "horizon": 425,
        "warmup": 60,
        "measurement": 365,
        "maximum_gpu_hours": 4,
        "maximum_concurrent_gpus": 1,
        "final_reserve_gpu_hours": 12,
        "artifacts": records,
    }
    (out / "manifest.json").write_text(json.dumps(declaration, indent=2) + "\n")
    print(json.dumps({"frozen_files": len(records), "output": str(out)}))


if __name__ == "__main__":
    main()
