# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt Arena's tool-independent evaluation contract to Inventory Lab's CLI."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from inventory_arena.project_template.scripts.evaluation_contract import (
        EvaluationRequest,
        load_request,
        publish_result,
        verify_inputs,
    )
else:
    # Initialized projects need only their own environment and scripts directory.
    from evaluation_contract import EvaluationRequest, load_request, publish_result, verify_inputs


def _settings(config_path: Path) -> dict[str, str | int]:
    """Validate the adapter's small, explicit set of native evaluator settings."""
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    allowed = {"scenario", "horizon", "device", "num_envs", "policy_seed"}
    if not isinstance(payload, dict) or payload.keys() - allowed:
        raise ValueError(f"Inventory Lab configuration accepts only: {', '.join(sorted(allowed))}")
    settings = {"device": "cpu", "num_envs": 1, "policy_seed": 0, **payload}
    for name in ("scenario", "device"):
        if not isinstance(settings.get(name), str) or not settings[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    for name in ("horizon", "num_envs", "policy_seed"):
        value = settings.get(name)
        minimum = 0 if name == "policy_seed" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if settings["policy_seed"] > 2**63 - 1:
        raise ValueError("policy_seed must fit in a nonnegative signed 64-bit integer")
    return settings


def _bundle_identity(bundle: Path) -> str:
    """Compute the native staged-policy manifest identity before execution."""
    manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Inventory Lab policy bundle must contain a JSON object manifest")
    canonical = json.dumps(
        {key: value for key, value in manifest.items() if value is not None},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _native_command(request: EvaluationRequest, settings: dict[str, str | int]) -> list[str]:
    """Build native arguments while keeping simulator-specific options here."""
    required = {"policy_bundle", "protocol"}
    if not required <= request.inputs.keys() or request.inputs.keys() - required - {"catalog"}:
        raise ValueError("Inventory Lab inputs require policy_bundle and protocol, with optional catalog")
    if not request.inputs["policy_bundle"].is_dir() or not request.inputs["protocol"].is_file():
        raise ValueError("policy_bundle must be a directory and protocol must be a file")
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
        str(request.inputs["protocol"]),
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


def evaluate(request_path: Path, output_directory: Path) -> None:
    """Run the native evaluator and publish verified numeric metrics and artifacts."""
    request = load_request(request_path, output_directory)
    settings = _settings(request.config_path)
    command = _native_command(request, settings)
    bundle_hash = _bundle_identity(request.inputs["policy_bundle"])
    protocol_hash = hashlib.sha256(request.inputs["protocol"].read_bytes()).hexdigest()
    # Recheck after loading configuration and provenance so a changed input can
    # never silently become the basis for a new request identity.
    verify_inputs(request)
    request.output_directory.mkdir(parents=True, exist_ok=False)
    subprocess.run(command, check=True)

    native_directory = request.output_directory / "native"
    receipt = json.loads((native_directory / "evaluation.json").read_text(encoding="utf-8"))
    expected_execution = {name: settings[name] for name in ("horizon", "device", "num_envs", "policy_seed")}
    if (
        not isinstance(receipt, dict)
        or receipt.get("status") != "complete"
        or receipt.get("request_id") != request.request_id
        or receipt.get("bundle_hash") != bundle_hash
        or receipt.get("protocol_sha256") != protocol_hash
        or receipt.get("scenario_reference") != settings["scenario"]
        or receipt.get("execution") != expected_execution
    ):
        raise ValueError("Native receipt does not match the evaluated request and inputs")
    metrics = receipt.get("metrics")
    native_artifacts = receipt.get("artifacts")
    if not isinstance(metrics, dict) or not isinstance(native_artifacts, dict):
        raise ValueError("Native receipt must contain metrics and artifact mappings")
    for value in native_artifacts.values():
        if not isinstance(value, str):
            raise ValueError("Native artifact paths must be strings")
        relative = Path(value)
        artifact = (native_directory / relative).resolve()
        if relative.is_absolute() or not artifact.is_relative_to(native_directory) or not artifact.exists():
            raise ValueError(f"Native artifact is missing or outside its output directory: {value}")

    publish_result(
        request,
        metrics=metrics,
        artifacts={"native_receipt": "native/evaluation.json", "native_outputs": "native"},
        metadata={"evaluator": "inventory-lab", "bundle_hash": bundle_hash},
    )


def main() -> None:
    """Accept Arena's two positional runner arguments and execute the adapter."""
    if len(sys.argv) != 3:
        raise SystemExit("Usage: evaluate_inventory_lab.py REQUEST_JSON OUTPUT_DIRECTORY")
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    main()
