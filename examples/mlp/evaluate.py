# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a serialized MLP policy bundle against a scenario."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, TypeVar

import torch
import yaml
from policy.bundle import (
    BUNDLE_DIGEST_ALGORITHM,
    BUNDLE_DIGEST_SCHEMA_VERSION,
    POLICY_BUNDLE_SCHEMA_VERSION,
    POLICY_FAMILY,
    load_checkpoint,
    policy_bundle_digest,
    validate_policy_bundle_for_scenario,
)
from pydantic import BaseModel

from inventory_lab.config import (
    EvaluationProtocol,
    ResolvedRuntime,
    RuntimeConfig,
    ScenarioComponents,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import SEED_STRIDE, DistInfo, init_resolved_runtime
from inventory_lab.evaluation import (
    MonteCarloResult,
    build_scenario_manifest,
    print_summary_table,
    run_scenario_evaluation,
    save_results,
)
from policy import NativeMLPPolicy

ModelT = TypeVar("ModelT", bound=BaseModel)


def _load_model(path: str, model: type[ModelT]) -> ModelT:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return model.model_validate(value)


def evaluate_serialized_policy(
    *,
    scenario_components: ScenarioComponents,
    runtime: RuntimeConfig,
    resolved_runtime: ResolvedRuntime,
    evaluation_protocol: EvaluationProtocol,
    horizon: int,
    policy_bundle: str | Path | dict[str, Any],
    base_seed: int = 0,
    dist_info: DistInfo | None = None,
    output_dir: str | Path | None = None,
    store_trajectories: bool = False,
    stochastic: bool = True,
) -> MonteCarloResult:
    """Validate a self-contained bundle before any rollout environment allocation."""
    effective_dist_info = dist_info or DistInfo(
        rank=resolved_runtime.rank,
        world_size=resolved_runtime.world_size,
        local_rank=resolved_runtime.local_rank,
        is_distributed=resolved_runtime.is_distributed,
    )
    if (
        effective_dist_info.rank != resolved_runtime.rank
        or effective_dist_info.world_size != resolved_runtime.world_size
        or effective_dist_info.local_rank != resolved_runtime.local_rank
        or effective_dist_info.is_distributed != resolved_runtime.is_distributed
    ):
        raise ValueError("dist_info does not match resolved_runtime")
    bundle = load_checkpoint(policy_bundle)
    validate_policy_bundle_for_scenario(
        bundle,
        scenario_components=scenario_components,
    )
    policy_evaluation = {
        "schema_version": 1,
        "policy_family": POLICY_FAMILY,
        "bundle_schema_version": POLICY_BUNDLE_SCHEMA_VERSION,
        "bundle_digest_algorithm": BUNDLE_DIGEST_ALGORITHM,
        "bundle_digest_schema_version": BUNDLE_DIGEST_SCHEMA_VERSION,
        "bundle_digest": policy_bundle_digest(bundle),
        "stochastic": stochastic,
        "base_seed": base_seed,
        "rank_seed_stride": SEED_STRIDE,
    }
    policy = NativeMLPPolicy.from_checkpoint(
        bundle,
        device=resolved_runtime.device,
        stochastic=stochastic,
    )
    if stochastic:
        torch.manual_seed(base_seed + effective_dist_info.rank * SEED_STRIDE)
    result = run_scenario_evaluation(
        scenario_components=scenario_components,
        policy=policy,
        runtime=runtime,
        resolved_runtime=resolved_runtime,
        evaluation_protocol=evaluation_protocol,
        horizon=horizon,
        dist_info=effective_dist_info,
        store_trajectories=store_trajectories,
        retain_rollout_results=store_trajectories,
    )
    if resolved_runtime.is_rank_zero:
        print_summary_table(result)
        save_results(
            result,
            output_dir=output_dir,
            manifest=build_scenario_manifest(
                scenario_components=scenario_components,
                execution_identity=result.metadata["execution_identity"],
                runtime=runtime,
                evaluation_protocol=evaluation_protocol,
                base_seed=base_seed,
                horizon=horizon,
                extra={"policy_evaluation": policy_evaluation},
            ),
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate an MLP bundle using explicit Inventory Lab inputs."
    )
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--num-envs", required=True, type=int)
    parser.add_argument("--world-size", required=True, type=int)
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--base-seed", required=True, type=int)
    parser.add_argument("--evaluation-protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--trajectories", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stochastic", action="store_true")
    mode.add_argument("--deterministic", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runtime = RuntimeConfig(
        device=args.device, num_envs=args.num_envs, world_size=args.world_size
    )
    resolved = resolve_launcher_runtime(runtime)
    dist_info = None if args.validate_only else init_resolved_runtime(resolved)
    protocol = _load_model(args.evaluation_protocol, EvaluationProtocol)
    protocol.validate_for_execution(horizon=args.horizon, world_size=runtime.world_size)
    components = load_scenario_components(args.scenario, device=resolved.device)
    bundle = load_checkpoint(args.checkpoint)
    validate_policy_bundle_for_scenario(bundle, scenario_components=components)
    if args.validate_only:
        return
    evaluate_serialized_policy(
        scenario_components=components,
        runtime=runtime,
        resolved_runtime=resolved,
        evaluation_protocol=protocol,
        horizon=args.horizon,
        base_seed=args.base_seed,
        dist_info=dist_info,
        policy_bundle=bundle,
        output_dir=args.output_dir,
        store_trajectories=args.trajectories,
        stochastic=not args.deterministic,
    )


if __name__ == "__main__":
    main()
