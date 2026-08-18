"""Evaluate a TorchRL-native MLP policy bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from policy import NativeMLPPolicy
from policy.bundle import load_checkpoint, validate_policy_bundle_for_scenario

from inventory_lab.config.evaluation import EvaluationProtocol
from inventory_lab.config.runtime import ResolvedRuntime, RuntimeConfig
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.distributed import DistInfo
from inventory_lab.envs import make_training_observation_config
from inventory_lab.evaluation import (
    MonteCarloResult,
    PolicyEvaluationConfig,
    add_policy_evaluation_args,
    policy_evaluation_config_from_args,
    run_policy_evaluation,
    run_scenario_evaluation,
    save_results,
)


def evaluate(config: PolicyEvaluationConfig, *, stochastic: bool = True) -> None:
    """Load a native TorchRL MLP policy bundle and run Monte Carlo evaluation."""
    run_policy_evaluation(
        config,
        policy_factory=lambda env, checkpoint: _load_policy(
            env,
            checkpoint,
            stochastic=stochastic,
        ),
        checkpoint_required=True,
        obs_config_factory=lambda experiment, _train_config: make_training_observation_config(
            experiment
        ),
        policy_metadata={
            "policy_family": "torchrl_native_mlp",
            "checkpoint_format": "native_mlp_policy_bundle",
            "evaluation_mode": "stochastic" if stochastic else "deterministic",
        },
    )


def evaluate_serialized_policy(
    *,
    scenario_components: ScenarioComponents,
    runtime: RuntimeConfig,
    resolved_runtime: ResolvedRuntime,
    evaluation_protocol: EvaluationProtocol,
    horizon: int,
    policy_bundle: str | Path | dict[str, Any],
    dist_info: DistInfo | None = None,
    output_dir: str | Path | None = None,
    store_trajectories: bool = False,
    stochastic: bool = True,
) -> MonteCarloResult:
    """Validate a self-contained bundle before any rollout environment allocation."""
    bundle = load_checkpoint(policy_bundle)
    validate_policy_bundle_for_scenario(
        bundle,
        scenario_components=scenario_components,
    )
    # Construction validates model state and normalization state while still
    # allocation-free with respect to the simulator rollout environment.
    policy = NativeMLPPolicy.from_checkpoint(
        bundle,
        device=resolved_runtime.device,
        stochastic=stochastic,
    )
    result = run_scenario_evaluation(
        scenario_components=scenario_components,
        policy=policy,
        runtime=runtime,
        resolved_runtime=resolved_runtime,
        evaluation_protocol=evaluation_protocol,
        horizon=horizon,
        dist_info=dist_info,
        store_trajectories=store_trajectories,
        retain_rollout_results=store_trajectories,
    )
    if resolved_runtime.owns_filesystem_writes:
        save_results(result, output_dir=output_dir)
    return result


def _load_policy(
    env: object,
    checkpoint: dict[str, Any] | None,
    *,
    stochastic: bool,
) -> object:
    if checkpoint is None:
        raise ValueError("checkpoint is required for native TorchRL MLP evaluation.")
    return NativeMLPPolicy.from_checkpoint(
        checkpoint,
        device=getattr(env, "device", None),
        stochastic=stochastic,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_policy_evaluation_args(parser, checkpoint=True)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help=(
            "Evaluate by sampling from the trained Gaussian policy. This is the "
            "default for native MLP policy bundles and is kept for explicit commands."
        ),
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Evaluate the Gaussian mean action instead of sampling.",
    )
    args = parser.parse_args()
    evaluate(
        policy_evaluation_config_from_args(args),
        stochastic=not args.deterministic,
    )


if __name__ == "__main__":
    main()
