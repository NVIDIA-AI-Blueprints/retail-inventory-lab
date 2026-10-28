# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate scheduled checkpoints on development episodes and freeze the best qualified bundle."""

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from inventory_lab.config import load_scenario_components
from qualify import audit_evaluation, compare_evaluations

from common.comparison import summarize
from common.evaluation import evaluate, read_protocol, sha256, write_json
from common.policy_bundle import (
    GatedPolicy,
    family,
    validate_policy_bundle_for_scenario,
)
from common.verify import validate as validate_evaluation


def main() -> None:
    """Validate matched development evidence and freeze a service-qualified checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Native baseline development evaluation",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=Path("configs/evaluation/baseline_validation.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--qualification",
        choices=("historical", "service-repair"),
        required=True,
        help="Explicit historical service-only rule or preregistered retail2000 repair rule",
    )
    parser.add_argument(
        "--evaluations",
        type=Path,
        help="Reuse completed update-NNNNNN evaluations after exact bundle/protocol checks",
    )
    parser.add_argument(
        "--reserved-evaluation",
        type=Path,
        help="Additional final protocol whose labels must never select checkpoints",
    )
    parser.add_argument("--catalog", type=Path, default=Path("configs/scenarios"))
    args = parser.parse_args()
    if args.qualification == "service-repair" and args.reserved_evaluation is None:
        parser.error("--qualification service-repair requires --reserved-evaluation")
    metadata = json.loads((args.training / "run-metadata.json").read_text())
    if "protocol" in metadata["config"]:
        from config import PPOConfig

        config = PPOConfig.model_validate(metadata["config"])
        updates, interval = config.updates, config.protocol.checkpoint_every_updates
    else:  # Historical run metadata remains selectable.
        settings = metadata["config"]["ppo"]
        updates, interval = settings["updates"], settings["checkpoint_every"]
    expected = list(range(interval, updates + 1, interval))
    if updates not in expected:
        expected.append(updates)
    protocol = read_protocol(args.evaluation)
    if any(80001 <= label <= 81000 for label in protocol.episode_seeds):
        raise ValueError("Reserved final episodes cannot select checkpoints")
    if args.reserved_evaluation is not None:
        reserved = read_protocol(args.reserved_evaluation)
        if set(protocol.episode_seeds) & set(reserved.episode_seeds):
            raise ValueError("Development overlaps the reserved final evaluation")
    reference_protocol = json.loads((args.reference / "handoff.json").read_text())[
        "protocol"
    ]
    if protocol.model_dump(mode="json") != reference_protocol:
        raise ValueError(
            "Selection protocol must match the explicit development reference"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    qualified_reference = None
    if args.qualification == "service-repair":
        import torch

        torch.set_num_threads(1)
        qualified_reference = audit_evaluation(
            args.reference,
            args.evaluation,
            metadata["config"]["scenario"],
            args.catalog,
        )
    if args.evaluations is not None:
        write_json(
            args.output / "reference-validation.json",
            validate_evaluation(args.reference),
        )
    records = []
    for update in expected:
        checkpoint = args.training / f"policy_update_{update:06d}.pt"
        comparison_output = args.output / f"update-{update:06d}"
        folder = (args.evaluations or args.output) / f"update-{update:06d}"
        checkpoint_hash = sha256(checkpoint)
        components = load_scenario_components(
            metadata["config"]["scenario"], catalog_root=args.catalog, device="cpu"
        )
        validate_policy_bundle_for_scenario(checkpoint, scenario_components=components)
        if args.evaluations is not None:
            handoff = json.loads((folder / "handoff.json").read_text())
            completion = json.loads((folder / "completion.json").read_text())
            if (
                completion["exit_status"] != 0
                or handoff["policy"]["checkpoint_sha256"] != checkpoint_hash
                or handoff["protocol"] != protocol.model_dump(mode="json")
                or handoff["runtime"]
                != {"device": "cpu", "num_envs": 2, "world_size": 1}
            ):
                raise ValueError(f"Cached checkpoint evaluation differs: {folder}")
            cached_validation = validate_evaluation(folder)
        else:
            policy = GatedPolicy.from_checkpoint(checkpoint)
            evaluate(
                components=components,
                policy=policy,
                protocol=protocol,
                output=folder,
                device="cpu",
                num_envs=2,
                identity={
                    "family": family(policy.model),
                    "checkpoint_sha256": checkpoint_hash,
                    "update": update,
                },
                input_paths=(
                    checkpoint,
                    args.evaluation,
                    Path("uv.lock"),
                    Path("pyproject.toml"),
                ),
            )
        # summarize() checks actual native streams even when evaluations were
        # collected independently; labels alone are insufficient.
        comparison = summarize(args.reference, folder, output=comparison_output)
        write_json(comparison_output / "comparison.json", comparison)
        if args.evaluations is not None:
            write_json(comparison_output / "native-validation.json", cached_validation)
        metrics = json.loads((folder / "metrics.json").read_text())
        if args.qualification == "historical":
            # Preserve the original service-only selection behavior explicitly.
            qualification = {
                "rule": "historical",
                "qualified": (
                    comparison["fill_delta_pp"] >= -0.5
                    and comparison["service_delta_pp"] >= -0.5
                    and comparison["late_fill_delta_pp"] >= -0.5
                    and comparison["late_service_delta_pp"] >= -0.5
                    and comparison["candidate_worst_pair_fill_rate"] > 0
                ),
            }
        else:
            candidate_evidence = audit_evaluation(
                folder, args.evaluation, metadata["config"]["scenario"], args.catalog
            )
            strict_comparison = compare_evaluations(
                qualified_reference,
                candidate_evidence,
                comparison_output / "qualification",
                "service-repair",
            )
            qualification = strict_comparison["qualification"]
        records.append(
            {
                "update": update,
                "checkpoint_sha256": checkpoint_hash,
                "metrics": metrics,
                "qualified": qualification["qualified"],
                "qualification": qualification,
                "comparison": comparison,
                "evaluation": str(folder),
            }
        )
        write_json(args.output / "development-curve.json", records)
    eligible = [r for r in records if r["qualified"]]
    if not eligible:
        raise RuntimeError(
            "No development checkpoint satisfies service and late-window constraints; final set remains unused"
        )
    selected = min(eligible, key=lambda r: r["metrics"]["mean_total_cost"])
    source = args.training / f"policy_update_{selected['update']:06d}.pt"
    shutil.copyfile(source, args.output / "policy.pt")
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "selection": "minimum development cost among service-qualified checkpoints",
        "qualification_rule": args.qualification,
        "seed": metadata["config"]["seed"],
        "parent_sha256": metadata["parent_bundle_sha256"],
        "scheduled_checkpoints_evaluated": len(records),
        "completed_evaluations_reused": args.evaluations is not None,
        "selected": selected,
        "policy": "policy.pt",
        "policy_sha256": sha256(args.output / "policy.pt"),
    }
    with (args.output / "selection.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "selected_update": selected["update"],
                "mean_cost": selected["metrics"]["mean_total_cost"],
            }
        )
    )


if __name__ == "__main__":
    main()
