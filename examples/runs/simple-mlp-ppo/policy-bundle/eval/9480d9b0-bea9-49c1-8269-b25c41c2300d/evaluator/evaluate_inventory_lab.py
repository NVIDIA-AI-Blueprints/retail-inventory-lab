# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt Arena's tool-independent evaluation contract to Inventory Lab's CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inventory_arena.project_template.evaluation.evaluation_contract import (
        EvaluationRequest,
        load_run,
        publish_result,
        verify_inputs,
    )
else:
    # Initialized projects need only their own environment and evaluator folder.
    from evaluation_contract import (
        EvaluationRequest,
        load_run,
        publish_result,
        verify_inputs,
    )


def _validate_settings(settings: dict[str, str | int]) -> None:
    """Validate fixed settings supplied by the project's runner script."""
    for name in ("scenario", "device"):
        value = settings.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
    for name in ("horizon", "num_envs", "policy_seed"):
        value = settings.get(name)
        minimum = 0 if name == "policy_seed" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
        if name == "policy_seed" and value > 2**63 - 1:
            raise ValueError(
                "policy_seed must fit in a nonnegative signed 64-bit integer"
            )


def _bundle_identity(request: EvaluationRequest) -> str:
    """Match Inventory Lab's identity for a manifest or a plain policy.py folder."""
    bundle = request.policy_bundle
    manifest_path = bundle / "bundle.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Policy manifest must contain a JSON object")
    else:
        if not (bundle / "policy.py").is_file():
            raise ValueError(
                "Final policy folder must contain policy.py with load_policy(bundle_dir)"
            )
        prefix = bundle.relative_to(request.project_root).as_posix() + "/"
        manifest = {
            "format": "staged-policy-v1",
            "adapter": "child",
            "entrypoint": "policy.py",
            "files": {
                path[len(prefix) :]: digest
                for path, digest in request.input_hashes.items()
                if path.startswith(prefix)
            },
            "contract": "inventory-lab-public-v1",
        }
    canonical = json.dumps(
        {key: value for key, value in manifest.items() if value is not None},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _native_command(
    request: EvaluationRequest, protocol_path: Path, settings: dict[str, str | int]
) -> list[str]:
    """Build native arguments while keeping simulator-specific options here."""
    if not protocol_path.is_file() or not protocol_path.is_relative_to(
        request.evaluation_path.resolve()
    ):
        raise ValueError("Protocol must be a file within the evaluator directory")
    command = [
        "uv",
        "run",
        "python",
        "-m",
        "inventory_lab.evaluation",
        "--bundle",
        str(request.policy_bundle),
        "--project-root",
        str(request.project_root),
        "--protocol",
        str(protocol_path),
        "--output",
        str(request.output_directory / "native"),
        "--request-id",
        request.request_id,
    ]
    for name, value in settings.items():
        command.extend([f"--{name.replace('_', '-')}", str(value)])
    return command


def evaluate(
    run_directory: Path,
    *,
    protocol_path: Path,
    settings: dict[str, str | int],
) -> None:
    """Run the native evaluator and publish verified numeric metrics and artifacts."""
    request = load_run(run_directory)
    _validate_settings(settings)
    protocol_path = protocol_path.resolve()
    command = _native_command(request, protocol_path, settings)
    bundle_hash = _bundle_identity(request)
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    # Recheck after loading configuration and provenance so a changed input can
    # never silently become the basis for a new request identity.
    verify_inputs(request)
    request.output_directory.mkdir(parents=True, exist_ok=False)
    recorded_settings = {
        **settings,
        "protocol": protocol_path.relative_to(request.project_root).as_posix(),
        "protocol_sha256": protocol_hash,
    }
    (request.output_directory / "settings.json").write_text(
        json.dumps(recorded_settings, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Keep the actual launcher and protocol alongside the effective CLI values,
    # including any site-specific constants added later for SSH or Slurm.
    evaluator_prefix = (
        request.evaluation_path.relative_to(request.project_root).as_posix() + "/"
    )
    for name, expected_hash in request.input_hashes.items():
        if not name.startswith(evaluator_prefix):
            continue
        target = request.output_directory / "evaluator" / name[len(evaluator_prefix) :]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(request.project_root / name, target)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(
                    "Evaluator changed while recording its source snapshot"
                )
    verify_inputs(request)
    subprocess.run(command, check=True)

    native_directory = (request.output_directory / "native").resolve()
    receipt = json.loads(
        (native_directory / "evaluation.json").read_text(encoding="utf-8")
    )
    expected_execution = {
        name: settings[name]
        for name in ("horizon", "device", "num_envs", "policy_seed")
    }
    if (
        not isinstance(receipt, dict)
        or receipt.get("status") != "complete"
        or receipt.get("request_id") != request.request_id
        or receipt.get("bundle_hash") != bundle_hash
        or receipt.get("protocol_sha256") != protocol_hash
        or receipt.get("scenario_reference") != settings["scenario"]
        or receipt.get("execution") != expected_execution
    ):
        raise ValueError(
            "Native receipt does not match the evaluated request and inputs"
        )
    metrics = receipt.get("metrics")
    native_artifacts = receipt.get("artifacts")
    if not isinstance(metrics, dict) or not isinstance(native_artifacts, dict):
        raise ValueError("Native receipt must contain metrics and artifact mappings")
    for value in native_artifacts.values():
        if not isinstance(value, str):
            raise ValueError("Native artifact paths must be strings")
        relative = Path(value)
        artifact = (native_directory / relative).resolve()
        if (
            relative.is_absolute()
            or not artifact.is_relative_to(native_directory)
            or not artifact.exists()
        ):
            raise ValueError(
                f"Native artifact is missing or outside its output directory: {value}"
            )

    publish_result(
        request,
        metrics=metrics,
        artifacts={
            "native_receipt": "native/evaluation.json",
            "native_outputs": "native",
            "settings": "settings.json",
            "evaluator": "evaluator",
        },
        metadata={
            "evaluator": "inventory-lab",
            "bundle_hash": bundle_hash,
            "settings": recorded_settings,
        },
    )


def main(argv: list[str] | None = None) -> None:
    """Read fixed runner settings and the experiment run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("run_directory", type=Path)
    arguments = parser.parse_args(argv)
    evaluate(
        arguments.run_directory,
        protocol_path=arguments.protocol,
        settings={
            "scenario": arguments.scenario,
            "horizon": arguments.horizon,
            "device": arguments.device,
            "num_envs": arguments.num_envs,
            "policy_seed": arguments.policy_seed,
        },
    )


if __name__ == "__main__":
    main()
