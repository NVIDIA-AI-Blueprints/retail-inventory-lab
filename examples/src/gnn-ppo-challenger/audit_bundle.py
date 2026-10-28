# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify a frozen GNN's immutable reference and transform dependencies before final use."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from bundle import load
from inventory_lab.config import load_scenario_components
from reference.artifacts import load_bundle, sha256, write_json


def main() -> None:
    """Permit learned actor/spread changes while requiring exact frozen dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    selected, parent = load(args.selected, components), load(args.parent, components)
    _, teacher, _ = load_bundle(args.teacher, components)
    selected_state = selected.distribution.state_dict()
    teacher_state = teacher.state_dict()
    checked = []
    for name, value in selected_state.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite inference tensor: {name}")
        if not name.startswith("actor.") and name != "rho":
            torch.testing.assert_close(value, teacher_state[name], rtol=0, atol=0)
            checked.append(name)
    parent_buffers = dict(parent.distribution.actor.named_buffers())
    for name, value in selected.distribution.actor.named_buffers():
        torch.testing.assert_close(value, parent_buffers[name], rtol=0, atol=0)
    for name, value in selected.projection.state_dict().items():
        torch.testing.assert_close(
            value, parent.projection.state_dict()[name], rtol=0, atol=0
        )
    write_json(
        args.output,
        {
            "passed": True,
            "selected_policy_sha256": sha256(args.selected / "policy.pt"),
            "selected_identity_sha256": sha256(args.selected / "identity.json"),
            "teacher_policy_sha256": sha256(args.teacher / "policy.pt"),
            "parent_policy_sha256": sha256(args.parent / "policy.pt"),
            "immutable_distribution_tensors_checked": checked,
            "actor_normalization_and_graph_buffers_unchanged": True,
            "projection_unchanged": True,
            "all_inference_tensors_finite": True,
            "learned_sigma": selected.distribution.sigma().tolist(),
        },
    )


if __name__ == "__main__":
    main()
