# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify relocated calibration artifacts, exact actions, and rejected overrides."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components

from common.evaluation import sha256, write_json
from common.policy_bundle import GatedPolicy, validate_policy_bundle_for_scenario
from ppo.collection import NativeSimulator
from ppo.deployment import DeploymentPolicy
from ppo.deployment_bundle import export_deployment_bundle, load_deployment_bundle


def main() -> None:
    """Check a test artifact using eight simulated days, without selecting it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    exported = export_deployment_bundle(
        args.checkpoint, upstream_threshold=0.1, output=args.output / "exported"
    )
    relocated = args.output / "relocated"
    shutil.move(exported, relocated)
    checkpoint_hash = sha256(args.checkpoint)
    if sha256(relocated / "policy.pt") != checkpoint_hash or exported.exists():
        raise AssertionError("Artifact relocation or unchanged checkpoint proof failed")
    original = DeploymentPolicy(
        GatedPolicy.from_checkpoint(args.checkpoint).model,
        "upstream_threshold",
        action_seed=0,
        upstream_threshold=0.1,
    )
    rng_before = torch.get_rng_state().clone()
    reloaded = load_deployment_bundle(relocated)
    torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    validate_policy_bundle_for_scenario(
        relocated / "policy.pt", scenario_components=components
    )
    simulator = NativeSimulator(components, 2, 8, [40001, 40002])
    for _ in range(8):
        expected = original(simulator.state)
        actual = reloaded(simulator.state)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        simulator.step(actual)
    manifest_path = relocated / "deployment.json"
    original_manifest = json.loads(manifest_path.read_text())
    corruptions = {
        "schema_version": 2,
        "policy_file": "../policy.pt",
        "mode": "gates",
        "upstream_threshold": 0.0,
        "decoder_version": "unknown",
        "decoder_source_sha256": "0" * 64,
        "checkpoint_sha256": "0" * 64,
        "unexpected_field": True,
    }
    for key, value in corruptions.items():
        write_json(manifest_path, {**original_manifest, key: value})
        try:
            load_deployment_bundle(relocated)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Corrupt deployment manifest accepted: {key}")
        finally:
            write_json(manifest_path, original_manifest)
    with (relocated / "policy.pt").open("ab") as stream:
        stream.write(b"changed")
    try:
        load_deployment_bundle(relocated)
    except ValueError:
        pass
    else:
        raise AssertionError("Modified checkpoint bytes were accepted")
    finally:
        shutil.copyfile(args.checkpoint, relocated / "policy.pt")

    base = [
        sys.executable,
        "src/ppo/evaluate_deployment.py",
        "--bundle",
        str(relocated),
        "--reference",
        str(args.reference),
    ]
    for name, options in (
        ("mode", ["--mode", "upstream_threshold"]),
        ("threshold", ["--upstream-threshold", "0.5"]),
        ("source", ["--checkpoint", str(args.checkpoint)]),
    ):
        output = args.output / f"rejected-{name}"
        result = subprocess.run(
            [*base, "--output", str(output), *options],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 2 or output.exists():
            raise AssertionError(f"Evaluator did not reject bundle override: {name}")
        (args.output / f"rejected-{name}.txt").write_text(result.stderr)
    smoke = subprocess.run(
        [
            *base,
            "--output",
            str(args.output / "evaluator-smoke"),
            "--smoke",
            "--episodes",
            "2",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    (args.output / "evaluator-smoke.stdout.txt").write_text(smoke.stdout)
    (args.output / "evaluator-smoke.stderr.txt").write_text(smoke.stderr)
    write_json(
        args.output / "checks.json",
        {
            "purpose": "Test artifact only; no development selection or performance claim.",
            "command": sys.argv,
            "checkpoint_sha256": checkpoint_hash,
            "deployment_manifest_sha256": sha256(manifest_path),
            "upstream_threshold": 0.1,
            "num_envs": 2,
            "simulated_days_per_check": 8,
            "checkpoint_bytes_unchanged": True,
            "relocated_reload_exact_action_parity": True,
            "deterministic_callback_requires_no_group_reset": True,
            "loader_preserves_global_rng": True,
            "rejected_manifest_fields": list(corruptions),
            "modified_checkpoint_rejected": True,
            "cli_mode_threshold_and_source_overrides_rejected": True,
            "native_evaluator_bundle_smoke": True,
        },
    )


if __name__ == "__main__":
    main()
