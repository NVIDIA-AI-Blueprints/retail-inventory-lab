# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify exact CUDA reload and CPU loading of a CUDA-trained actor."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import export_bundle, initial_state, load_bundle
from simulation import write_json


def main() -> None:
    """Require exact CUDA decisions and saved buffers across portable reload."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cuda = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cuda"
    )
    original = load_bundle(args.bundle, cuda)
    exported = args.output / "bundle"
    export_bundle(exported, original, args.bundle / "retailers.yaml")
    reloaded = load_bundle(exported, cuda)
    state = initial_state(cuda, 2)
    torch.testing.assert_close(original(state), reloaded(state), rtol=0, atol=0)
    cpu = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    portable = load_bundle(exported, cpu)
    for key, value in original.projection.state_dict().items():
        torch.testing.assert_close(
            value.cpu(), portable.projection.state_dict()[key], rtol=0, atol=0
        )
    for key, value in original.actor.state_dict().items():
        torch.testing.assert_close(
            value.cpu(), portable.actor.state_dict()[key], rtol=0, atol=0
        )
    request = portable(initial_state(cpu, 2))
    if not torch.isfinite(request).all() or (request < 0).any():
        raise ValueError("Invalid CPU inference")
    write_json(
        args.output / "checks.json",
        {
            "cuda_actions_exact": True,
            "saved_normalization_exact_on_cpu": True,
            "weights_exact_on_cpu": True,
            "cpu_inference_finite": True,
            "native_scenario_identity_matched": True,
            "note": "No cross-device trajectory equality is claimed; scored evaluation remains CUDA.",
        },
    )


if __name__ == "__main__":
    main()
