# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze both completed subjects and preregister unopened diagnostic streams."""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import shutil
from pathlib import Path

from audit_io import sha256, write_json


def _copy(source: Path, destination: Path, records: list[dict[str, object]]) -> None:
    """Copy immutable evidence and verify source stability and byte identity."""
    before = sha256(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if before != sha256(source) or before != sha256(destination):
        raise RuntimeError(f"Changing source: {source}")
    records.append(
        {
            "source": str(source),
            "copy": str(destination),
            "sha256": before,
            "bytes": source.stat().st_size,
        }
    )


def main() -> None:
    """Register complete groups, checkpoint choices and resource stopping rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    (root / "frozen").mkdir(parents=True, exist_ok=False)
    mlp = Path(
        "runs/baseline-ppo/20261017-techblog-reproduction/cluster-results/training"
    )
    gnn = Path("runs/gnn-ppo-challenger/20261021-preflight")
    choices = {
        "mlp": {
            "initial": mlp / "checkpoints/initial",
            "early": mlp / "checkpoints/iteration-3",
            "selected": mlp / "frozen",
        },
        "gnn": {
            "initial": gnn / "pilots-v1/pilots/common/iteration-002/bundle",
            "early": gnn / "pilots-v1/pilots/C/iteration-022/bundle",
            "selected": gnn / "recovery-v1/training/iteration-356/bundle",
            "late": gnn / "recovery-v1/training/iteration-404/bundle",
        },
    }
    records: list[dict[str, object]] = []
    checkpoints = {}
    for subject, names in choices.items():
        checkpoints[subject] = {}
        for name, bundle in names.items():
            destination = root / "frozen" / subject / name
            for source in sorted(bundle.rglob("*")):
                if source.is_file() and "__pycache__" not in source.parts:
                    _copy(
                        source,
                        destination / "bundle" / source.relative_to(bundle),
                        records,
                    )
            if subject == "mlp":
                state = (
                    mlp
                    / "checkpoints"
                    / (
                        "iteration-404.trainer.pt.gz"
                        if name == "selected"
                        else bundle.name + ".trainer.pt.gz"
                    )
                )
                state_name = "state.pt.gz"
            else:
                state = bundle.parent / "rank-0.pt"
                state_name = "state.pt"
            _copy(state, destination / state_name, records)
            checkpoints[subject][name] = {
                "bundle": str(bundle),
                "state": str(state),
                "policy_sha256": sha256(bundle / "policy.pt"),
                "state_sha256": sha256(state),
            }
        source_root = Path(
            "src/ppo/techblog" if subject == "mlp" else "src/gnn-ppo-challenger"
        )
        for source in sorted(source_root.rglob("*.py")):
            _copy(
                source,
                root / "frozen" / subject / "source" / source.relative_to(source_root),
                records,
            )
    for source in (
        mlp / "learning_curves.json",
        mlp / "kl_rejections.json",
        mlp / "selection.json",
        gnn / "recovery-v1/training/curves.json",
        Path("plans/ppo-retraining-value-audit.md"),
        Path("uv.lock"),
    ):
        _copy(
            source,
            root
            / "frozen/history"
            / ("gnn-curves.json" if source.name == "curves.json" else source.name),
            records,
        )
    reference = {}
    for name in ("features", "model"):
        left = ast.parse((Path("src/ppo/techblog") / f"{name}.py").read_text())
        right = ast.parse(
            (Path("src/gnn-ppo-challenger/reference") / f"{name}.py").read_text()
        )
        for tree in (left, right):
            tree.body = [
                node
                for node in tree.body
                if not isinstance(node, (ast.Import, ast.ImportFrom))
            ]
        reference[name + "_nonimport_ast_equal"] = ast.dump(left) == ast.dump(right)
    registration = {
        "registered_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "arena_job_id": "subagent-run-71c7c6d7-eb5a-489f-8d16-d25081988611",
        "checkpoints": checkpoints,
        "mlp_final_equals_selected": True,
        "warmup_days": 180,
        "measurement_days": 365,
        "native_group_size": 32,
        "partitions": {},
        "action_repeats": 3,
        "primary_pairs": {
            "mlp": [["initial", "selected"], ["early", "selected"]],
            "gnn": [
                ["initial", "selected"],
                ["early", "selected"],
                ["selected", "late"],
            ],
        },
        "swaps": "Reciprocal gate/quantity swaps: early-selected for MLP and selected-late for GNN; deterministic full trajectories; self swaps must match.",
        "confirmation_rule": "Repeat early-selected MLP and selected-late GNN, both modes and reciprocal deterministic swaps, on exactly two unopened 32-environment groups regardless of screening sign.",
        "uncertainty": "Complete exogenous groups are independent units. Three action seeds are nested. Screening has one group and no population CI. Confirmation has two groups: report individual paired effects and explicitly fragile group bootstrap intervals; no episode-as-independent CI.",
        "value_diagnostic": "Sampled policies: independent rewards, Bellman residual and rollout-block GAE. Selected policies additionally 2048 continuous days on new groups, no physical reset at 545; report stationary tail approximation and sensitivity, not finite terminal truth.",
        "gpu_budget": {
            "total_hours": 16,
            "confirmation_reserve_hours": 4,
            "max_concurrent": 4,
        },
        "cpu_budget": {
            "max_threads_per_process": 1,
            "max_processes": 4,
            "ceiling_core_hours": 32,
            "profile_before_scale": True,
        },
        "pilot": "Conditional only; requires established actionable training mechanism and fair two-seed control/repair within budget; never phase corrections.",
        "reference_audit": reference,
    }
    for pindex, (partition, count) in enumerate(
        (("screen", 1), ("confirm", 2), ("value", 1), ("smoke", 1))
    ):
        registration["partitions"][partition] = {}
        for sindex, subject in enumerate(("mlp", "gnn")):
            base = 958700000 + pindex * 10000 + sindex * 1000
            registration["partitions"][partition][subject] = [
                {
                    "labels": list(range(base + group * 32, base + (group + 1) * 32)),
                    "action_seeds": [
                        958800000 + pindex * 10000 + sindex * 1000 + group * 10 + repeat
                        for repeat in (1, 2, 3)
                    ],
                }
                for group in range(count)
            ]
    write_json(root / "frozen/manifest.json", records)
    write_json(root / "registration.json", registration)
    print(
        json.dumps(
            {
                "frozen_files": len(records),
                "registration_sha256": sha256(root / "registration.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
