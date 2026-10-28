# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run inside a copied bundle to verify its own inference code in a fresh process."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import bundle
import torch
from inventory_lab.config import load_scenario_components
from reference.artifacts import write_json
from reference.evaluation import evaluate


def main() -> None:
    """Hash every deterministic action and native observable state during one group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--partition", choices=["development", "final"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if Path(bundle.__file__).resolve().parent != args.bundle.resolve():
        raise ValueError("Probe must execute the relocated bundle's own source")
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.catalog_root, device="cuda:0"
    )
    policy = bundle.load(args.bundle, c)
    groups = json.loads((args.registration / "groups.json").read_text())[args.partition]
    hashes = {
        key: hashlib.sha256()
        for key in ("actions", "inventory", "pipeline", "time_step")
    }
    days = 0

    @torch.no_grad()
    def traced(state) -> torch.Tensor:
        """Hash full pre-transition physical state and decoded requests without mutation."""
        nonlocal days
        action = policy(state)
        hashes["actions"].update(action.contiguous().cpu().numpy().tobytes())
        for key in ("inventory", "pipeline", "time_step"):
            hashes[key].update(getattr(state, key).contiguous().cpu().numpy().tobytes())
        days += 1
        return action

    evaluate(c, policy.projection, traced, groups[0]["labels"], args.output)
    write_json(
        args.output / "reload-trace.json",
        {
            "loaded_source": str(Path(bundle.__file__).resolve()),
            "days": days,
            "group": groups[0],
            "partition": args.partition,
            "sha256": {key: value.hexdigest() for key, value in hashes.items()},
            "scope": "Every pre-transition native physical state and deterministic action over 545 days; native metrics and stream hashes retained separately",
        },
    )


if __name__ == "__main__":
    main()
