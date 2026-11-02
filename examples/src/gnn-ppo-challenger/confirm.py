# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen-lineage checkpoint selection and one-time native final confirmation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from bundle import GNNPolicy, load
from inventory_lab.config import (
    BaselineSSPolicyConfig,
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import broadcast_object, init_resolved_runtime
from inventory_lab.policies import build_policy
from qualification import compare
from qualify_parent import _evaluate
from reference.artifacts import load_bundle, sha256, write_json
from reference.features import Projection


def _package_environment(path: Path, components) -> None:
    """Embed the unchanged scenario and locked dependency specifications before freeze."""
    environment = path / "environment"
    environment.mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(name, environment / name)
    scenario = components.scenario.bundle_root
    shutil.copytree(scenario, path / "catalog" / scenario.name)
    (path / "catalog/catalog.yaml").write_text(
        yaml.safe_dump(
            {"schema_version": 1, "scenarios": {"retail_10n_2000sku_v1": scenario.name}}
        )
    )
    identity = json.loads((path / "identity.json").read_text())
    for directory in (environment, path / "catalog"):
        for file in sorted(directory.rglob("*")):
            if file.is_file():
                identity["files"][str(file.relative_to(path))] = sha256(file)
    identity["deployment"] = {
        "catalog_root": "catalog",
        "locked_environment": "environment",
        "installation": "uv sync --frozen --no-install-project --project environment",
        "original_imitation_reference": "embedded immutable distribution.reference tensors",
    }
    write_json(path / "identity.json", identity)


def _identity(path: Path) -> dict[str, str]:
    """Identify immutable policy tensors and the complete executable bundle manifest."""
    return {
        "path": str(path.resolve()),
        "policy_sha256": sha256(path / "policy.pt"),
        "identity_sha256": sha256(path / "identity.json"),
    }


def _check_identity(record: dict[str, str]) -> Path:
    """Reject changed frozen inputs before reading a new evaluation partition."""
    path = Path(record["path"])
    if _identity(path) != record:
        raise ValueError(f"Frozen bundle identity changed: {path}")
    return path


def main() -> None:
    """Open selection only after completed training, and final only after bundle freeze."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["selection", "final"], required=True)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--pilot-selection", type=Path)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--cohorts", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--frozen-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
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
    registered = json.loads((args.registration / "groups.json").read_text())
    cohorts = json.loads(args.cohorts.read_text())["cohorts"]
    identities = {
        name: _identity(path)
        for name, path in (
            ("teacher", args.teacher),
            ("incumbent", args.incumbent),
            ("parent", args.parent),
        )
    }
    registration_hash = sha256(args.registration / "groups.json")
    cohorts_hash = sha256(args.cohorts)
    baseline_hash = sha256(Path("configs/policies/baseline_ss.yaml"))
    candidates = None
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        if args.stage == "selection":
            completion = json.loads((args.training / "completion.json").read_text())
            pilot = json.loads(args.pilot_selection.read_text())["selected"]
            if (
                pilot is None
                or completion["status"] != "complete"
                or completion["iteration"] not in (404, 804)
            ):
                raise ValueError(
                    "Selection requires a selected pilot and completed serious lineage"
                )
            pilot_path = Path(pilot["path"])
            if not pilot_path.is_absolute():
                pilot_path = args.pilot_selection.resolve().parent.parent / pilot_path
            base_training = None
            recovered_training = None
            base_completion = completion
            if completion["iteration"] == 804:
                base_checkpoint = Path(completion["resume"])
                base_training = base_checkpoint.parent
                base_completion = json.loads(
                    (base_training / "completion.json").read_text()
                )
                if (
                    base_checkpoint.name != "iteration-404"
                    or base_completion["status"] != "complete"
                    or base_completion["iteration"] != 404
                ):
                    raise ValueError(
                        "Optional extension does not continue a completed base run"
                    )
            if base_completion.get("recovery_of") is not None:
                recovered_training = Path(base_completion["recovery_of"])
                interrupted = json.loads(
                    (recovered_training / "completion.json").read_text()
                )
                expected_checkpoint = (
                    recovered_training / f"iteration-{interrupted['iteration']:03d}"
                )
                if (
                    interrupted["status"] != "rejected_three_consecutive_kl_stops"
                    or Path(base_completion["resume"]).resolve()
                    != expected_checkpoint.resolve()
                ):
                    raise ValueError(
                        "Recovered base run does not preserve its documented interrupted state"
                    )
                base_completion = interrupted
            if (
                Path(base_completion["resume"]).resolve()
                != (pilot_path / "iteration-022").resolve()
            ):
                raise ValueError("Training does not continue the selected pilot")
            qualified = []
            checkpoint_records = list(
                args.training.glob("iteration-*/qualification.json")
            )
            if base_training is not None:
                checkpoint_records.extend(
                    base_training.glob("iteration-*/qualification.json")
                )
            if recovered_training is not None:
                checkpoint_records.extend(
                    recovered_training.glob("iteration-*/qualification.json")
                )
            checkpoint_records.extend(pilot_path.glob("iteration-*/qualification.json"))
            for path in checkpoint_records:
                record = json.loads(path.read_text())
                production_service = all(
                    record[name]["service_pass"]
                    for name in ("teacher", "incumbent", "baseline")
                )
                if production_service:
                    qualified.append(
                        {
                            "iteration": record["iteration"],
                            "development_cost": record["teacher"]["candidate_metrics"][
                                "mean_total_cost"
                            ],
                            **_identity(path.parent / "bundle"),
                        }
                    )
            candidates = sorted(
                qualified, key=lambda row: (row["development_cost"], row["iteration"])
            )[:3]
            write_json(
                args.output / "preregistered-candidates.json",
                {
                    "candidates": candidates,
                    "references": identities,
                    "registration_sha256": registration_hash,
                    "cohorts_sha256": cohorts_hash,
                    "baseline_config_sha256": baseline_hash,
                    "training_completion_sha256": sha256(
                        args.training / "completion.json"
                    ),
                    "pilot_selection_sha256": sha256(args.pilot_selection),
                    "partition": "selection",
                    "episodes": 512,
                },
            )
            if not candidates:
                write_json(
                    args.output / "selection.json",
                    {
                        "qualified": False,
                        "reason": "No production-service-qualified main checkpoint",
                        "final_metrics_available": False,
                    },
                )
        else:
            frozen = json.loads(args.frozen_selection.read_text())
            if (
                not frozen["qualified"]
                or frozen["references"] != identities
                or frozen["registration_sha256"] != registration_hash
                or frozen["cohorts_sha256"] != cohorts_hash
                or frozen["baseline_config_sha256"] != baseline_hash
            ):
                raise ValueError(
                    "Final confirmation requires an unchanged frozen selection"
                )
            path = _check_identity(frozen["selected"])
            candidates = [{**frozen["selected"], "iteration": frozen["iteration"]}]
            write_json(
                args.output / "frozen-before-final.json",
                {
                    "selected": _identity(path),
                    "references": identities,
                    "selection_sha256": sha256(args.frozen_selection),
                    "registration_sha256": registration_hash,
                    "cohorts_sha256": cohorts_hash,
                    "baseline_config_sha256": baseline_hash,
                    "partition": "final",
                    "episodes": 1024,
                },
            )
    candidates = broadcast_object(candidates)
    if not candidates:
        dist.barrier()
        return
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=runtime.device
    )
    groups = registered[args.stage]
    p = Projection(c)
    for name, path in (("teacher", args.teacher), ("incumbent", args.incumbent)):
        projection, distribution, _ = load_bundle(path, c)
        _evaluate(
            GNNPolicy(projection, distribution),
            c,
            projection,
            groups,
            args.output / name,
            rank,
            args.stage,
        )
    baseline = BaselineSSPolicyConfig.model_validate(
        yaml.safe_load(Path("configs/policies/baseline_ss.yaml").read_text())
    )
    _evaluate(
        build_policy(baseline, c.graph),
        c,
        p,
        groups,
        args.output / "baseline",
        rank,
        args.stage,
    )
    if args.stage == "final":
        parent = load(args.parent, c)
        _evaluate(
            parent,
            c,
            parent.projection,
            groups,
            args.output / "parent",
            rank,
            args.stage,
        )
    results = []
    for candidate in candidates:
        path = _check_identity(
            {
                key: candidate[key]
                for key in ("path", "policy_sha256", "identity_sha256")
            }
        )
        policy = load(path, c)
        destination = args.output / (
            f"iteration-{candidate['iteration']:03d}"
            if args.stage == "selection"
            else "selected"
        )
        _evaluate(policy, c, policy.projection, groups, destination, rank, args.stage)
        if rank == 0:
            comparisons = {
                name: compare(destination, args.output / name, cohorts)
                for name in ("teacher", "incumbent")
            }
            comparisons["baseline"] = compare(
                destination,
                args.output / "baseline",
                cohorts,
                aggregate_margin=0.5,
                subgroup_gates=False,
            )
            if args.stage == "final":
                comparisons["parent"] = compare(
                    destination, args.output / "parent", cohorts
                )
            result = {
                "candidate": candidate,
                "evaluation": str(destination),
                "service_qualified": all(
                    comparisons[name]["service_pass"]
                    for name in ("teacher", "incumbent", "baseline")
                ),
                "comparisons": comparisons,
                "cost": comparisons["teacher"]["candidate_metrics"]["mean_total_cost"],
            }
            results.append(result)
            write_json(args.output / "comparisons.json", results)
        dist.barrier()
    if rank == 0 and args.stage == "selection":
        eligible = [row for row in results if row["service_qualified"]]
        frozen = {
            "qualified": bool(eligible),
            "references": identities,
            "registration_sha256": registration_hash,
            "cohorts_sha256": cohorts_hash,
            "baseline_config_sha256": baseline_hash,
            "final_metrics_available": False,
        }
        if eligible:
            winner = min(
                eligible, key=lambda row: (row["cost"], row["candidate"]["iteration"])
            )
            shutil.copytree(
                winner["candidate"]["path"], args.output / "selected-bundle"
            )
            _package_environment(args.output / "selected-bundle", c)
            frozen.update(
                selected=_identity(args.output / "selected-bundle"),
                iteration=winner["candidate"]["iteration"],
                selection_cost=winner["cost"],
            )
        write_json(args.output / "selection.json", frozen)
    dist.barrier()


if __name__ == "__main__":
    main()
