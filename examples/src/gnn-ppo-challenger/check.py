# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused graph, likelihood, gradient, masking, bootstrap, and resume checks."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from numerics import initialize, joint_kl
from reference.artifacts import write_json
from reference.collector import NativeCollector
from reference.model import gae


def check(teacher: Path, output: Path, device: str = "cpu") -> None:
    """Exercise arbitrary duplicate SKU examples against complete-row execution."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=device
    )
    p, teacher_dist, model = initialize(teacher, components, "dense")
    collector = NativeCollector(components, p, [51_000_000, 51_000_001])
    x = p(collector.state)
    model.distribution.actor.fit_normalization(x)
    index = torch.tensor([0, 1999, 42, 42, 2001, 3112], device=device)
    sku = index % 2000
    flat = x.flatten(0, 1)
    full = model.distribution.parameters_at(x)
    selected = model(flat[index], sku)
    for actual, reference in zip(selected[:3], full[:3]):
        torch.testing.assert_close(
            actual, reference.flatten(0, 1)[index], rtol=3e-5, atol=3e-6
        )
    dense = model.distribution.actor
    pyg = copy.deepcopy(dense)
    pyg.backend = "pyg"
    left = dense(flat[index])
    right = pyg(flat[index])
    for a, b in zip(left, right):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-6)
    sum(t.square().mean() for t in left).backward()
    sum(t.square().mean() for t in right).backward()
    errors = {}
    for (name, a), (_, b) in zip(dense.named_parameters(), pyg.named_parameters()):
        if a.grad is None or b.grad is None:
            raise RuntimeError(f"Missing actor gradient: {name}")
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-5)
        errors[name] = float((a.grad - b.grad).abs().max())
    altered = flat[index].clone()
    altered[1, :12] += 100
    after = dense(altered)
    for before, changed in zip(left, after):
        torch.testing.assert_close(before[0], changed[0], rtol=0, atol=0)
    mask_col = dense.eligibility_column
    masked = flat[index].clone()
    masked[:, mask_col] = 0
    if not (dense(masked)[0][:, 0] == -80).all():
        raise RuntimeError("Ineligible route was not masked")
    reward = torch.ones(3, 2, 1, device=device)
    reset = torch.tensor([[False, False], [True, False], [False, False]], device=device)
    absorbing = torch.zeros_like(reset)
    advantage, _ = gae(
        reward, torch.zeros_like(reward), torch.ones_like(reward) * 2, reset, absorbing
    )
    torch.testing.assert_close(advantage[1, 0], torch.tensor([2.998], device=device))
    snapshot = collector.snapshot()
    action = p.native(teacher_dist.decode(x))
    first = collector.advance(action)[0].clone()
    state = collector.snapshot()
    collector.restore(snapshot)
    second = collector.advance(action)[0]
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    resumed = collector.snapshot()
    for key in ("demand_rng", "lead_rng"):
        torch.testing.assert_close(state[key], resumed[key], rtol=0, atol=0)
    for key in state["state"]:
        torch.testing.assert_close(
            state["state"][key], resumed["state"][key], rtol=0, atol=0
        )
    zero = joint_kl(selected, selected)
    torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=1e-6)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "graph-manifest.json", dense.manifest)
    write_json(
        output / "checks.json",
        {
            "passed": True,
            "device": device,
            "arbitrary_skus": sku.tolist(),
            "backends": ["dense", "pyg"],
            "gradient_max_errors": errors,
            "output_rtol": 3e-5,
            "output_atol": 3e-6,
            "gradient_rtol": 2e-4,
            "gradient_atol": 2e-5,
            "normalization": "correctness fixture only; not training statistics",
            "pre_reset_gae": True,
            "native_resume_exact": True,
            "not_policy_quality": True,
        },
    )
    print("Focused graph and native numerical checks passed", flush=True)


def main() -> None:
    """Run focused checks on CPU or an explicitly allocated accelerator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    check(args.teacher, args.output, args.device)


if __name__ == "__main__":
    main()
