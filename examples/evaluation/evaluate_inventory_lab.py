# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt Arena's tool-independent evaluation contract to Inventory Lab's CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inventory_arena.project_template.evaluation.evaluation_contract import (
        EvaluationRequest,
        load_request,
        publish_result,
        verify_inputs,
    )
else:
    # Initialized projects need only their own environment and evaluator folder.
    from evaluation_contract import (
        EvaluationRequest,
        load_request,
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


def _bundle_identity(bundle: Path) -> str:
    """Compute the native staged-policy manifest identity before execution."""
    manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(
            "Inventory Lab policy bundle must contain a JSON object manifest"
        )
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
    required = {"policy_bundle"}
    if not required <= request.inputs.keys() or request.inputs.keys() - required - {
        "catalog"
    }:
        raise ValueError(
            "Inventory Lab inputs require policy_bundle, with optional catalog"
        )
    if not request.inputs["policy_bundle"].is_dir():
        raise ValueError("policy_bundle must be a directory")
    if not protocol_path.is_file() or not protocol_path.is_relative_to(
        request.evaluation_path
    ):
        raise ValueError("Protocol must be a file within the evaluator directory")
    if "catalog" in request.inputs and not request.inputs["catalog"].is_dir():
        raise ValueError("catalog must be a directory")
    command = [
        "uv",
        "run",
        "python",
        "-m",
        "inventory_lab.evaluation",
        "--bundle",
        str(request.inputs["policy_bundle"]),
        "--protocol",
        str(protocol_path),
        "--output",
        str(request.output_directory / "native"),
        "--request-id",
        request.request_id,
    ]
    for name, value in settings.items():
        command.extend([f"--{name.replace('_', '-')}", str(value)])
    if "catalog" in request.inputs:
        command.extend(["--catalog", str(request.inputs["catalog"])])
    return command


def evaluate(
    request_path: Path,
    output_directory: Path,
    *,
    protocol_path: Path,
    settings: dict[str, str | int],
) -> None:
    """Run the native evaluator and publish verified numeric metrics and artifacts."""
    request = load_request(request_path, output_directory)
    _validate_settings(settings)
    protocol_path = protocol_path.resolve()
    command = _native_command(request, protocol_path, settings)
    bundle_hash = _bundle_identity(request.inputs["policy_bundle"])
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    # Recheck after loading configuration and provenance so a changed input can
    # never silently become the basis for a new request identity.
    verify_inputs(request)
    request.output_directory.mkdir(parents=True, exist_ok=False)
    subprocess.run(command, check=True)

    native_directory = request.output_directory / "native"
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
        },
        metadata={"evaluator": "inventory-lab", "bundle_hash": bundle_hash},
    )


def main(argv: list[str] | None = None) -> None:
    """Read fixed runner settings and Arena's positional request/output arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("request_path", type=Path)
    parser.add_argument("output_directory", type=Path)
    arguments = parser.parse_args(argv)
    evaluate(
        arguments.request_path,
        arguments.output_directory,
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
