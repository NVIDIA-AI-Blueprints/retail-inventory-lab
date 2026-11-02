# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export and load an unchanged PPO checkpoint with its calibrated action rule."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from common.evaluation import sha256, write_json
from common.gated_mlp_policy.policy import GatedPolicy
from ppo import deployment
from ppo.deployment import DeploymentPolicy


class _DeploymentManifest(BaseModel):
    """Strict version-one declaration for deterministic upstream calibration."""

    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    policy_file: Literal["policy.pt"]
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: Literal["upstream_threshold"]
    upstream_threshold: float = Field(gt=0, lt=1, allow_inf_nan=False)
    decoder_version: Literal["upstream-threshold-v1"]
    decoder_source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _decoder_hash() -> str:
    """Identify the exact decoder implementation used by this artifact."""
    return sha256(Path(deployment.__file__))


def export_deployment_bundle(
    checkpoint: Path, *, upstream_threshold: float, output: Path
) -> Path:
    """Copy validated weights unchanged and write a relative deployment manifest."""
    source_hash = sha256(checkpoint)
    model = GatedPolicy.from_checkpoint(checkpoint).model
    policy = DeploymentPolicy(
        model,
        "upstream_threshold",
        action_seed=0,
        upstream_threshold=upstream_threshold,
    )
    manifest = _DeploymentManifest(
        schema_version=1,
        policy_file="policy.pt",
        checkpoint_sha256=source_hash,
        mode="upstream_threshold",
        upstream_threshold=policy.upstream_threshold,
        decoder_version="upstream-threshold-v1",
        decoder_source_sha256=_decoder_hash(),
    )
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(checkpoint, output / manifest.policy_file)
    if sha256(output / manifest.policy_file) != source_hash:
        raise ValueError("Checkpoint bytes changed while exporting the deployment")
    write_json(output / "deployment.json", manifest.model_dump(mode="json"))
    return output


def load_deployment_bundle(
    directory: Path,
    *,
    device: torch.device | str = "cpu",
    action_seed: int = 0,
) -> DeploymentPolicy:
    """Load the exact stored deterministic rule; the evaluator validates scenario.

    A changed decoder implementation requires deliberate re-export. Policy
    reconstruction preserves the caller's CPU and selected CUDA random states.
    The returned policy can be called directly without group RNG initialization.
    """
    manifest = _DeploymentManifest.model_validate_json(
        (directory / "deployment.json").read_text()
    )
    checkpoint = directory / manifest.policy_file
    if sha256(checkpoint) != manifest.checkpoint_sha256:
        raise ValueError("Deployment checkpoint SHA256 differs from its manifest")
    if _decoder_hash() != manifest.decoder_source_sha256:
        raise ValueError("Deployment decoder source SHA256 differs from its manifest")
    target = torch.device(device)
    devices = (
        [target.index if target.index is not None else torch.cuda.current_device()]
        if target.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        model = GatedPolicy.from_checkpoint(checkpoint, device=target).model
    return DeploymentPolicy(
        model,
        mode=manifest.mode,
        action_seed=action_seed,
        upstream_threshold=manifest.upstream_threshold,
    )


def main() -> None:
    """Export a version-one calibrated PPO artifact without modifying weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Freeze the explicit calibrated rule")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--upstream-threshold", type=float, required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_deployment_bundle(
        args.checkpoint,
        upstream_threshold=args.upstream_threshold,
        output=args.output,
    )


if __name__ == "__main__":
    main()
