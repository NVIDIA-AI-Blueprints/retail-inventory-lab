# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an explicitly selected stochastic policy with the native CPU evaluator.

This entry point retains native summaries and trajectories. It never creates
Arena final-metrics.json or handoff.json from smoke or development episodes.
"""

import argparse
import datetime
import json
import signal
import time
from pathlib import Path

import torch
import yaml
from config import StochasticConfig
from inventory_lab.config import (
    DEFAULT_SCENARIO_ID,
    EvaluationProtocol,
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import init_resolved_runtime
from inventory_lab.evaluation import (
    build_scenario_manifest,
    run_scenario_evaluation,
    save_results,
)

from policy import StochasticLPPolicy, export_bundle


def _cancel(signum: int, frame: object) -> None:
    """Stop owned solver processes through the evaluator's finally block."""
    raise TimeoutError("Campaign deadline or explicit cancellation")


def main() -> None:
    """Export/reload a selected bundle and retain whole native rollout groups."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--deadline-utc", help="Optional ISO 8601 deadline")
    args = parser.parse_args()
    if args.deadline_utc is not None:
        remaining = (
            datetime.datetime.fromisoformat(args.deadline_utc).timestamp() - time.time()
        )
        if remaining <= 0:
            raise TimeoutError("Evaluation deadline has passed")
        signal.signal(signal.SIGALRM, _cancel)
        signal.signal(signal.SIGTERM, _cancel)
        signal.setitimer(signal.ITIMER_REAL, remaining)
    if args.output.exists():
        raise FileExistsError(args.output)
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device="cpu"
    )
    protocol = EvaluationProtocol.model_validate(
        yaml.safe_load(args.protocol.read_text())
    )
    if protocol.measurement_steps is None:
        raise ValueError("Explicit measurement days required")
    horizon = protocol.warmup_steps + protocol.measurement_steps
    protocol.validate_for_execution(horizon=horizon, world_size=1)
    runtime = RuntimeConfig(device="cpu", num_envs=args.num_envs, world_size=1)
    if protocol.num_episodes % runtime.num_envs:
        raise ValueError("Stochastic evaluation requires complete environment groups")
    resolved = resolve_launcher_runtime(runtime)
    torch.set_num_threads(1)
    bundle = args.bundle
    if args.config is not None:
        config = StochasticConfig.read(args.config)
        if config.method is None:
            raise ValueError("An explicitly qualified method is required")
        args.output.mkdir(parents=True)
        bundle = args.output / "policy.json"
        export_bundle(bundle, config, components)
    else:
        args.output.mkdir(parents=True)
    policy = StochasticLPPolicy.load(
        bundle, components, args.solver_python, args.episode_offset
    )
    try:
        result = run_scenario_evaluation(
            scenario_components=components,
            policy=policy,
            runtime=runtime,
            resolved_runtime=resolved,
            evaluation_protocol=protocol,
            horizon=horizon,
            dist_info=init_resolved_runtime(resolved),
            store_trajectories=True,
            retain_rollout_results=True,
        )
        manifest = build_scenario_manifest(
            scenario_components=components,
            execution_identity=result.execution_identity,
            runtime=runtime,
            evaluation_protocol=protocol,
            base_seed=42,
            horizon=horizon,
            extra={
                "policy_config": policy.config.model_dump(),
                "planning_episode_offset": args.episode_offset,
            },
        )
        manifest.finalize(result.wall_clock_seconds)
        save_results(result, output_dir=args.output, manifest=manifest)
        torch.save(
            [
                {
                    "episode_seeds": rr.episode_seeds,
                    "metadata": rr.metadata,
                    "kpis": rr.batched_kpis,
                }
                for rr in result.rollout_results
            ],
            args.output / "native_kpis.pt",
        )
        (args.output / "native-summary.json").write_text(
            json.dumps(result.summary, indent=2, allow_nan=False) + "\n"
        )
        (args.output / "completion.json").write_text(
            json.dumps(
                {
                    "completed_episodes": len(result.episode_records),
                    "warmup_days": protocol.warmup_steps,
                    "measurement_days": protocol.measurement_steps,
                    "total_days": horizon,
                    "wall_seconds": result.wall_clock_seconds,
                    "final_metric_handoff": False,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        policy.save_diagnostics(args.output / "solver-diagnostics.json")
        policy.close()


if __name__ == "__main__":
    main()
