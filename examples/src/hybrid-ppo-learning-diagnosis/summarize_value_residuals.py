# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report full-return residuals by individual SKU and sampled route activation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from simulation import write_json


def main() -> None:
    """Condition existing independent-return evidence without new simulation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = torch.load(args.training, weights_only=True)
    calibration = torch.load(args.calibration, weights_only=True)
    error = train["value"] - train["mc"]
    offset = (calibration["mc"] - calibration["value"]).mean(1, keepdim=True)
    corrected = error + offset
    routes = {}
    for route in range(4):
        for active in [False, True]:
            mask = train["gate"][..., route] == active
            routes[f"route_{route}_active_{active}"] = {
                "rows": int(mask.sum()),
                "original_bias": float(error[mask].mean()),
                "original_rmse": float(error[mask].square().mean().sqrt()),
                "corrected_bias": float(corrected[mask].mean()),
                "corrected_rmse": float(corrected[mask].square().mean().sqrt()),
            }
    write_json(
        args.output,
        {
            "route_conditioned": routes,
            "per_sku": {
                "sku": list(range(error.shape[-1])),
                "original_bias": error.mean((0, 1)).tolist(),
                "original_rmse": error.square().mean((0, 1)).sqrt().tolist(),
                "corrected_bias": corrected.mean((0, 1)).tolist(),
                "corrected_rmse": corrected.square().mean((0, 1)).sqrt().tolist(),
            },
            "note": "Conditioned association, not an action intervention or route-specific value function.",
        },
    )


if __name__ == "__main__":
    main()
