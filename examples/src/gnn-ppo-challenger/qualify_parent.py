# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the lowest-validation-KL parent that passes all registered development gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from bundle import GNNPolicy, export, from_checkpoint, load
from inventory_lab.config import (
    BaselineSSPolicyConfig,
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import broadcast_object, init_resolved_runtime
from inventory_lab.policies import build_policy
from qualification import compare
from reference.artifacts import load_bundle, sha256, write_json
from reference.evaluation import evaluate
from reference.features import Projection


def _evaluate(
    policy,
    components,
    projection,
    groups: list[dict[str, object]],
    output: Path,
    rank: int,
    partition: str = "development",
) -> None:
    """Evaluate only complete registered groups, using an explicitly loaded policy."""
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    for group in groups[rank::8]:
        evaluate(
            components,
            projection,
            policy,
            group["labels"],
            output / f"group-{group['index']:03d}",
        )
    dist.barrier()
    if rank == 0:
        write_json(
            output / "complete.json",
            {
                "groups": groups,
                "episodes": len(groups) * 32,
                "group_size": 32,
                "warmup_days": 180,
                "measurement_days": 365,
                "partition": partition,
            },
        )
    dist.barrier()


def main() -> None:
    """Reevaluate both incumbents and baseline, then qualify sorted parent checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = resolve_launcher_runtime(
        RuntimeConfig(device="cuda", num_envs=256, world_size=8)
    )
    info = init_resolved_runtime(runtime)
    rank = info.rank
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=runtime.device
    )
    p = Projection(c)
    groups = json.loads((args.registration / "groups.json").read_text())["development"]
    # Demand classes are frozen from the training scenario, before any evaluation.
    ordering = p.q_scale.argsort(stable=True).cpu()
    cohorts = {
        "slow": ordering[:600].tolist(),
        **{
            f"quartile-{i + 1}": ordering[i * 500 : (i + 1) * 500].tolist()
            for i in range(4)
        },
    }
    if rank == 0:
        write_json(
            args.output / "cohorts.json",
            {
                "cohorts": cohorts,
                "source": "training scenario quantity_scale = configured demand sum, stable ascending SKU order for ties",
                "slow_rule": "lowest 600 of 2000 configured total-demand SKUs",
                "quartiles": "four disjoint equal-count training-demand groups; no evaluation information",
            },
        )
    references = args.reference_cache or args.output / "references"
    if args.reference_cache is None:
        for name, path in (("teacher", args.teacher), ("incumbent", args.incumbent)):
            proj, distribution, _ = load_bundle(path, c)
            _evaluate(
                GNNPolicy(proj, distribution), c, proj, groups, references / name, rank
            )
        config = BaselineSSPolicyConfig.model_validate(
            yaml.safe_load(Path("configs/policies/baseline_ss.yaml").read_text())
        )
        _evaluate(
            build_policy(config, c.graph), c, p, groups, references / "baseline", rank
        )
    curves = json.loads((args.fit / "curves.json").read_text())
    candidates = sorted(
        curves, key=lambda row: (row["joint_teacher_student_kl"], row["step"])
    )
    results = []
    winner = None
    for row in candidates:
        checkpoint = args.fit / f"step-{row['step']:06d}.pt"
        policy = from_checkpoint(checkpoint, c)
        bundle_path = args.output / f"bundle-{row['step']:06d}"
        if rank == 0:
            export(
                bundle_path,
                policy,
                c,
                {
                    "stage": "unqualified parent candidate",
                    "step": row["step"],
                    "checkpoint_sha256": sha256(checkpoint),
                    "teacher_sha256": sha256(args.teacher / "policy.pt"),
                    "seed": 42,
                },
            )
        dist.barrier()
        policy = load(bundle_path, c)
        evaluation = args.output / f"development-{row['step']:06d}"
        _evaluate(policy, c, policy.projection, groups, evaluation, rank)
        record = None
        if rank == 0:
            teacher = compare(evaluation, references / "teacher", cohorts)
            incumbent = compare(evaluation, references / "incumbent", cohorts)
            baseline = compare(
                evaluation,
                references / "baseline",
                cohorts,
                aggregate_margin=0.5,
                subgroup_gates=False,
            )
            qualified = (
                teacher["service_pass"]
                and baseline["service_pass"]
                and teacher["relative_cost_percent"] <= 1.0
            )
            record = {
                "step": row["step"],
                "validation_joint_kl": row["joint_teacher_student_kl"],
                "qualified": qualified,
                "teacher": teacher,
                "incumbent_record_only": incumbent,
                "baseline": baseline,
                "bundle": str(bundle_path),
                "evaluation": str(evaluation),
                "stage": "parent qualification; development only",
            }
            results.append(record)
            write_json(args.output / "qualification.json", results)
            print(
                json.dumps(
                    {
                        "step": row["step"],
                        "qualified": qualified,
                        "cost_gap_percent": teacher["relative_cost_percent"],
                        "teacher_failures": teacher["service_failures"],
                        "baseline_failures": baseline["service_failures"],
                    }
                ),
                flush=True,
            )
        record = broadcast_object(record)
        if record["qualified"]:
            winner = record
            break
    if rank == 0:
        write_json(
            args.output / "selection.json",
            {
                "stage": "pre-PPO parent",
                "qualified": winner is not None,
                "selected": winner,
                "selection_rule": "lowest full-validation KL among development-qualified checkpoints",
                "evaluated_steps": [row["step"] for row in results],
                "references": str(references),
                "final_metrics_available": False,
            },
        )
    dist.barrier()


if __name__ == "__main__":
    main()
