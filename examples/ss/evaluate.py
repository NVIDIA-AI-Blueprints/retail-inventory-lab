# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a caller-configured baseline SS policy against a scenario."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

from inventory_lab.config import (
    BaselineSSPolicyConfig,
    EvaluationProtocol,
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import init_resolved_runtime
from inventory_lab.evaluation import (
    build_scenario_manifest,
    print_summary_table,
    run_scenario_evaluation,
    save_results,
)
from inventory_lab.policies import build_policy

ModelT = TypeVar("ModelT", bound=BaseModel)


def _load_model(path: str, model: type[ModelT]) -> ModelT:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return model.model_validate(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline SS using explicit Inventory Lab inputs."
    )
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
    runtime = RuntimeConfig(
        device=args.device, num_envs=args.num_envs, world_size=args.world_size
    )
    resolved = resolve_launcher_runtime(runtime)
    dist_info = None if args.validate_only else init_resolved_runtime(resolved)
    policy_config = _load_model(args.policy_config, BaselineSSPolicyConfig)
    protocol = _load_model(args.evaluation_protocol, EvaluationProtocol)
    protocol.validate_for_execution(horizon=args.horizon, world_size=runtime.world_size)
    components = load_scenario_components(args.scenario, device=resolved.device)
    if args.validate_only:
        return

    result = run_scenario_evaluation(
        scenario_components=components,
        policy=build_policy(policy_config, components.graph),
        runtime=runtime,
        resolved_runtime=resolved,
        evaluation_protocol=protocol,
        horizon=args.horizon,
        dist_info=dist_info,
        store_trajectories=args.trajectories,
    )
    if resolved.is_rank_zero:
        print_summary_table(result)
        save_results(
            result,
            output_dir=args.output_dir,
            manifest=build_scenario_manifest(
                scenario_components=components,
                execution_identity=result.metadata["execution_identity"],
                runtime=runtime,
                evaluation_protocol=protocol,
                base_seed=args.base_seed,
                horizon=args.horizon,
            ),
        )


if __name__ == "__main__":
    main()
