# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct the byte-identical original imitation from immutable reference tensors."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from artifacts import INITIAL_ACTOR_SHA256, UPLOADED_POLICY_SHA256, sha256, write_json
from features import Actor
from torch import nn


def _original_cuda_tag(storage: torch.UntypedStorage) -> str:
    """Restore a fresh cuda:0 tag per storage, preserving original pickle memoization."""
    return "".join(["cuda", ":0"])


def _cpu_storage(storage: torch.UntypedStorage, location: str) -> torch.UntypedStorage:
    """Keep CPU storage during this CPU-only reconstruction process."""
    return storage


def main() -> None:
    """Extract reference weights only and refuse any nonidentical result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uploaded-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.uploaded_bundle / "policy.pt") != UPLOADED_POLICY_SHA256:
        raise ValueError("Expected the authoritative uploaded scheduled-390 bundle")
    identity = json.loads((args.uploaded_bundle / "identity.json").read_text())
    for name, expected in identity["files"].items():
        if sha256(args.uploaded_bundle / name) != expected:
            raise ValueError(f"Uploaded file identity failed: {name}")
    data = torch.load(
        args.uploaded_bundle / "policy.pt", map_location="cpu", weights_only=True
    )
    actor = Actor(635)
    actor.load_state_dict(
        {
            key.removeprefix("reference."): value
            for key, value in data["distribution"].items()
            if key.startswith("reference.")
        }
    )
    projection = nn.Module()
    for name in ["nodes", "mapping", "inverse", "routes", "q_scale", "static"]:
        projection.register_buffer(name, data["projection"][name])
    args.output.mkdir(parents=True, exist_ok=False)
    # Scoped to this CLI process: values remain CPU bytes, tags match original export.
    torch.serialization.register_package(0, _original_cuda_tag, _cpu_storage)
    torch.save(
        {
            "actor": actor.state_dict(),
            "projection": projection.state_dict(),
            "F": 635,
            "seed": 1103,
        },
        args.output / "actor.pt",
    )
    digest = sha256(args.output / "actor.pt")
    write_json(
        args.output / "reconstruction.json",
        {
            "expected_sha256": INITIAL_ACTOR_SHA256,
            "actual_sha256": digest,
            "exact_file_identity": digest == INITIAL_ACTOR_SHA256,
            "source_policy_sha256": UPLOADED_POLICY_SHA256,
            "source_tensors": "distribution.reference.* and projection",
            "trained_ppo_actor_used": False,
            "imitation_seed": 1103,
            "imitation_features": 635,
        },
    )
    if digest != INITIAL_ACTOR_SHA256:
        raise RuntimeError(
            "Reconstructed initialization failed exact original file identity"
        )
    shutil.copy2(
        args.uploaded_bundle / "initial_identity.json", args.output / "identity.json"
    )
    print(f"Exact original imitation reconstructed: {digest}")


if __name__ == "__main__":
    main()
