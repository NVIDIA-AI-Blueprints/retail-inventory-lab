# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a trained bundle against GPU PyG on held-out teacher observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common.evaluation import sha256
from common.policy_bundle import load_policy_bundle


def main() -> None:
    """Compare a trained CPU reload with CUDA outputs, gates and gradients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--features", type=Path, required=True, help="A validation teacher shard"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-rows", type=int, help="Bound a large-scenario parity check explicitly"
    )
    parser.add_argument("--batch-rows", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    raw = torch.load(args.features, map_location="cpu", weights_only=True)["features"]
    available_rows = len(raw)
    if args.batch_rows <= 0 or (args.max_rows is not None and args.max_rows <= 0):
        raise ValueError("Parity row counts must be positive")
    if args.max_rows is not None:
        raw = raw[: args.max_rows]
    cpu, _ = load_policy_bundle(args.checkpoint)
    gpu, _ = load_policy_bundle(args.checkpoint, device="cuda")
    max_output_error, near_threshold, changed_gates = 0.0, 0, 0
    minimum_gate_margin = float("inf")
    with torch.no_grad():
        for batch in raw.split(args.batch_rows):
            reference, actual = cpu(batch), gpu(batch.cuda())
            for a, b in zip(reference, actual):
                torch.testing.assert_close(a, b.cpu(), rtol=5e-4, atol=2e-4)
                max_output_error = max(
                    max_output_error, float((a - b.cpu()).abs().max())
                )
            difference = (reference[0] >= 0) != (actual[0].cpu() >= 0)
            changed_gates += int((difference & cpu.eligible_mask).sum())
            near_threshold += int(
                ((reference[0].abs() < 2e-4) & cpu.eligible_mask).sum()
            )
            minimum_gate_margin = min(
                minimum_gate_margin,
                float(reference[0][:, cpu.eligible_mask].abs().min()),
            )
    cpu.zero_grad(set_to_none=True)
    gpu.zero_grad(set_to_none=True)
    reference = cpu(raw[:16].clone().requires_grad_(True))
    actual = gpu(raw[:16].cuda().requires_grad_(True))
    sum(x.square().mean() for x in reference).backward()
    sum(x.square().mean() for x in actual).backward()
    for (name, p), (other, q) in zip(cpu.named_parameters(), gpu.named_parameters()):
        if name != other or p.grad is None or q.grad is None:
            raise RuntimeError(f"Missing gradient at trained bundle component: {name}")
        torch.testing.assert_close(p.grad, q.grad.cpu(), rtol=1e-3, atol=2e-3)
    report = {
        "policy_sha256": sha256(args.checkpoint),
        "validation_rows": len(raw),
        "available_validation_rows": available_rows,
        "batch_rows": args.batch_rows,
        "forward_max_abs": max_output_error,
        "output_tolerance": {"rtol": 5e-4, "atol": 2e-4},
        "gradient_tolerance": {"rtol": 1e-3, "atol": 2e-3},
        "gradients_match": True,
        "changed_eligible_gate_decisions": changed_gates,
        "eligible_logits_within_2e_minus_4": near_threshold,
        "minimum_eligible_gate_margin": minimum_gate_margin,
        "cpu_backend": cpu.actor.backend,
        "gpu_backend": gpu.actor.backend,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if changed_gates:
        raise RuntimeError(
            f"{changed_gates} gate decisions changed across backends; see saved margins"
        )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
