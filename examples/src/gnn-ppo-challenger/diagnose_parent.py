# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-wrapper versus raw-location fidelity audit on held-out distillation observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from bundle import from_checkpoint
from inventory_lab.config import load_scenario_components
from numerics import joint_kl
from reference.artifacts import load_bundle, write_json


def main() -> None:
    """Audit a fixed, non-training validation sample without changing any weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=args.device
    )
    p, teacher, _ = load_bundle(args.teacher, c)
    candidate = from_checkpoint(args.checkpoint, c)
    data = torch.load(
        args.validation_shard, map_location="cpu", weights_only=True
    ).reshape(-1, 12)
    generator = torch.Generator().manual_seed(42_302)
    index = torch.randint(len(data), (65536,), generator=generator)
    total = torch.zeros(12, 7, device=args.device, dtype=torch.float64)
    with torch.no_grad():
        for ids in index.split(1024):
            sku = (ids % 2000).to(args.device)
            x = p.features(data[ids].to(args.device), sku)
            tz, raw_teacher = teacher.actor(x)
            sz, raw_student = candidate.distribution.actor(x)
            tlp, tlq, tmu, tsd = teacher.parameters_at(x, sku)
            slp, slq, smu, ssd = candidate.distribution.parameters_at(x, sku)
            _, reference = teacher.reference(x)
            target_request = torch.where(
                tlp >= tlq, tmu.exp() * p.q_scale[sku, None], 0
            )
            student_request = torch.where(
                slp >= slq, smu.exp() * p.q_scale[sku, None], 0
            )
            normal = (
                (ssd / tsd).log()
                + (tsd.square() + (tmu - smu).square()) / (2 * ssd.square())
                - 0.5
            )
            route_kl = (
                tlp.exp() * (tlp - slp) + tlq.exp() * (tlq - slq) + tlp.exp() * normal
            )
            total += (
                torch.stack(
                    (
                        (raw_teacher - raw_student).abs(),
                        (tmu - smu).abs(),
                        ((tlp >= tlq) != (slp >= slq)).float(),
                        (target_request - student_request).abs(),
                        route_kl,
                        (
                            (raw_teacher - reference).abs()
                            > 3 * torch.log(torch.tensor(4.0, device=x.device))
                        ).float(),
                        (
                            (raw_student - reference).abs()
                            > 3 * torch.log(torch.tensor(4.0, device=x.device))
                        ).float(),
                    ),
                    -1,
                )
                .double()
                .sum(0)
            )
            torch.testing.assert_close(
                route_kl.sum(-1),
                joint_kl((tlp, tlq, tmu, tsd), (slp, slq, smu, ssd)),
                rtol=2e-6,
                atol=1e-6,
            )
    write_json(
        args.output,
        {
            "samples": len(index),
            "sampling_seed": 42_302,
            "source": "held-out distillation validation; not development/final policy quality",
            "columns": [
                "raw_location_mae",
                "post_wrapper_location_mae",
                "gate_disagreement_fraction",
                "requested_quantity_mae_units",
                "effective_joint_kl_route_contribution",
                "teacher_residual_saturation_fraction",
                "student_residual_saturation_fraction",
            ],
            "route_means": (total / len(index)).tolist(),
        },
    )


if __name__ == "__main__":
    main()
