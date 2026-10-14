# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate one trusted local Python policy against an Inventory Lab scenario."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from inventory_lab.config import (
    EvaluationProtocol,
    LocalPythonPolicyConfig,
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
    scenario_components_digest,
)
from inventory_lab.distributed import DistInfo, all_gather_object, init_resolved_runtime
from inventory_lab.evaluation import (
    build_scenario_manifest,
    print_summary_table,
    run_scenario_evaluation,
    save_results,
)
from inventory_lab.policies import ValidatedPolicy, build_evaluation_policy

ModelT = TypeVar("ModelT", bound=BaseModel)


def _load_model(path: Path, model: type[ModelT]) -> ModelT:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    return model.model_validate(value)


def _collective_verified_policy_provenance(
    policy: ValidatedPolicy,
    *,
    dist_info: DistInfo,
) -> dict[str, Any]:
    """Require every rank to verify and agree on sanitized policy provenance."""
    try:
        local_status: dict[str, Any] = {
            "rank": dist_info.rank,
            "ok": True,
            "metadata": policy.verified_provenance(),
        }
    except Exception as exc:
        local_status = {
            "rank": dist_info.rank,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    gathered = all_gather_object(local_status)
    statuses_by_rank: dict[int, Mapping[str, Any]] = {}
    for status in gathered:
        if not isinstance(status, Mapping):
            raise ValueError("local policy provenance collective returned invalid status")
        rank = status.get("rank")
        if type(rank) is not int or rank in statuses_by_rank:
            raise ValueError("local policy provenance collective returned invalid ranks")
        statuses_by_rank[rank] = status
    if set(statuses_by_rank) != set(range(dist_info.world_size)):
        raise ValueError("local policy provenance collective did not include every rank")

    failures = [
        f"rank {rank}: {status.get('error', 'unknown verification failure')}"
        for rank, status in sorted(statuses_by_rank.items())
        if status.get("ok") is not True
    ]
    if failures:
        raise ValueError(
            "local policy provenance verification failed across ranks: "
            + "; ".join(failures)
        )

    reference = statuses_by_rank[0].get("metadata")
    if not isinstance(reference, dict) or any(
        status.get("metadata") != reference for status in statuses_by_rank.values()
    ):
        raise ValueError("local policy provenance differs across ranks")
    return reference


def evaluate_local_policy(
    *,
    scenario: str,
    policy_config_path: str | Path,
    runtime: RuntimeConfig,
    horizon: int,
    base_seed: int,
    evaluation_protocol_path: str | Path,
    output_dir: str | Path,
    store_trajectories: bool = False,
    validate_only: bool = False,
) -> Path | None:
    """Validate and optionally execute one standalone local-policy evaluation."""
    resolved = resolve_launcher_runtime(runtime)
    policy_config_file = Path(policy_config_path).resolve()
    policy_root = policy_config_file.parent
    policy_config = _load_model(policy_config_file, LocalPythonPolicyConfig)
    protocol = _load_model(Path(evaluation_protocol_path), EvaluationProtocol)
    protocol.validate_for_execution(horizon=horizon, world_size=runtime.world_size)

    execution_components = load_scenario_components(scenario, device=resolved.device)
    policy_components = load_scenario_components(scenario, device=resolved.device)
    if execution_components.scenario.digest != policy_components.scenario.digest:
        raise ValueError("scenario source changed between execution and policy component loads")
    if execution_components.device != resolved.device or policy_components.device != resolved.device:
        raise ValueError("scenario components do not match the resolved runtime device")
    if scenario_components_digest(execution_components) != scenario_components_digest(policy_components):
        raise ValueError("resolved scenario components changed between execution and policy component loads")
    policy = build_evaluation_policy(
        policy_config,
        policy_components.graph,
        scenario_digest=policy_components.scenario.digest,
        device=resolved.device,
        policy_root=policy_root,
    )
    if not isinstance(policy, ValidatedPolicy):
        raise TypeError("local Python policy construction returned an invalid policy")
    if validate_only:
        policy.verified_provenance()
        return None

    dist_info = init_resolved_runtime(resolved)
    result = run_scenario_evaluation(
        scenario_components=execution_components,
        policy=policy,
        runtime=runtime,
        resolved_runtime=resolved,
        evaluation_protocol=protocol,
        horizon=horizon,
        dist_info=dist_info,
        store_trajectories=store_trajectories,
    )
    local_policy_metadata = _collective_verified_policy_provenance(
        policy,
        dist_info=dist_info,
    )
    if not resolved.is_rank_zero:
        return None

    print_summary_table(result)
    manifest = build_scenario_manifest(
        scenario_components=execution_components,
        execution_identity=result.metadata["execution_identity"],
        runtime=runtime,
        evaluation_protocol=protocol,
        base_seed=base_seed,
        horizon=horizon,
        extra={"local_policy": local_policy_metadata},
    )
    return save_results(result, output_dir=output_dir, manifest=manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trusted local policy using explicit Inventory Lab inputs.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--policy-config", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--num-envs", required=True, type=int)
    parser.add_argument("--world-size", required=True, type=int)
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--base-seed", required=True, type=int)
    parser.add_argument("--evaluation-protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--trajectories", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluate_local_policy(
        scenario=args.scenario,
        policy_config_path=args.policy_config,
        runtime=RuntimeConfig(
            device=args.device,
            num_envs=args.num_envs,
            world_size=args.world_size,
        ),
        horizon=args.horizon,
        base_seed=args.base_seed,
        evaluation_protocol_path=args.evaluation_protocol,
        output_dir=args.output_dir,
        store_trajectories=args.trajectories,
        validate_only=args.validate_only,
    )


if __name__ == "__main__":
    main()
