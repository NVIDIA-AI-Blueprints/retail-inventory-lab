# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify saved synchronized weights and optimizer states across the eight ranks."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from reference.artifacts import sha256, write_json


def _digest(value: object, digest) -> None:
    """Hash nested optimizer/model values without depending on pickle byte layout."""
    if isinstance(value, torch.Tensor):
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.contiguous().numpy().tobytes())
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            digest.update(str(key).encode())
            _digest(value[key], digest)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _digest(item, digest)
    else:
        digest.update(repr(value).encode())


def main() -> None:
    """Audit actual checkpoints; rank-local native/RNG state is expected to differ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = []
    for checkpoint in args.checkpoints:
        ranks = []
        for rank in range(8):
            path = checkpoint / f"rank-{rank}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            hashes = {}
            for key in ("model", "optimizer", "shuffle_rng"):
                digest = hashlib.sha256()
                _digest(state[key], digest)
                hashes[key] = digest.hexdigest()
            ranks.append(
                {
                    "rank": rank,
                    "state_sha256": sha256(path),
                    "hashes": hashes,
                    "iteration": state["iteration"],
                    "optimizer_steps": state["updates"],
                    "global_minibatch": state["global_minibatch"],
                    "actor_lr": state["actor_lr"],
                    "parent_bundle_sha256": state["parent_bundle_sha256"],
                }
            )
        for row in ranks[1:]:
            if row["hashes"] != ranks[0]["hashes"]:
                raise ValueError(
                    f"Rank disagreement at {checkpoint}: rank {row['rank']}"
                )
        results.append(
            {
                "checkpoint": str(checkpoint),
                "ranks": ranks,
                "synchronized_bitwise": True,
            }
        )
    write_json(args.output, {"passed": True, "checkpoints": results})


if __name__ == "__main__":
    main()
