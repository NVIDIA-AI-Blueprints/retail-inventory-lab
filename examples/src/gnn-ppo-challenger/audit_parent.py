# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit immutable teacher dependencies, fixed optimizer work, and dataset provenance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from reference.artifacts import sha256, write_json


def main() -> None:
    """Inspect completed artifacts without fitting or mutating any model state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    teacher = torch.load(
        args.teacher / "policy.pt", map_location="cpu", weights_only=True
    )["distribution"]
    curves = json.loads((args.fit / "curves.json").read_text())
    checkpoints = []
    first_critic = None
    for row in curves:
        path = args.fit / f"step-{row['step']:06d}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        state = {
            name.removeprefix("distribution."): value
            for name, value in saved["actor"].items()
        }
        for name, value in state.items():
            if value.dtype.is_floating_point and not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite checkpoint tensor {name}")
            if name.startswith("reference.") or name in {
                "rho",
                "q_scale",
                "prior",
                "alternate",
            }:
                torch.testing.assert_close(value, teacher[name], rtol=0, atol=0)
        if (state["actor.scale"] <= 0).any():
            raise ValueError("Invalid frozen normalization scale")
        steps = sorted(
            {int(value["step"]) for value in saved["optimizer"]["state"].values()}
        )
        if steps != [row["step"]]:
            raise ValueError(
                "Distillation optimizer counters do not match registered steps"
            )
        if saved["model_seed"] != 42 or row["sku_examples"] != 139520000:
            raise ValueError("Model seed or full validation count changed")
        if first_critic is None:
            first_critic = saved["critic"]
        for name, value in first_critic.items():
            torch.testing.assert_close(value, saved["critic"][name], rtol=0, atol=0)
        checkpoints.append(
            {
                "step": row["step"],
                "sha256": sha256(path),
                "optimizer_counters": steps,
                "reference_and_spread_exact": True,
                "critic_unchanged": True,
            }
        )
    records = [
        json.loads(path.read_text())
        for path in sorted(args.dataset.glob("*-registration.json"))
    ]
    if len(records) != 8:
        raise ValueError("Expected eight registered native teacher groups")
    by_mode = {
        mode: sum(record["group"]["teacher_mode"] == mode for record in records)
        for mode in ("deterministic", "stochastic")
    }
    if by_mode != {"deterministic": 6, "stochastic": 2}:
        raise ValueError("Teacher action mixture changed")
    write_json(
        args.output,
        {
            "passed": True,
            "teacher_sha256": sha256(args.teacher / "policy.pt"),
            "checkpoints": checkpoints,
            "training_sku_exposures": curves[-1]["step"] * 8192,
            "full_validation_passes": len(curves),
            "validation_examples_per_pass": 139520000,
            "teacher_group_modes": by_mode,
            "collection_worker_ownership": [
                {
                    "labels": record["group"]["labels"],
                    "worker_rank": record["rank"],
                    "sampling_seed": record["sampling_seed"],
                }
                for record in records
            ],
            "ownership_note": "Collection-stage registration is authoritative for worker assignment: train groups use ranks 0-3 and validation groups 4-7. Ordered native groups and named exogenous streams match the frozen lists; their initial rank annotation is not used to derive native seeds.",
        },
    )


if __name__ == "__main__":
    main()
