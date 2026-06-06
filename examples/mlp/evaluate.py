"""Evaluate a TorchRL-native MLP policy bundle."""

from __future__ import annotations

import argparse
from typing import Any

from inference import NativeMLPPolicyInference

from inventory_lab.envs import make_training_observation_config
from inventory_lab.evaluation import (
    PolicyEvaluationConfig,
    add_policy_evaluation_args,
    policy_evaluation_config_from_args,
    run_policy_evaluation,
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


def _load_policy(
    env: object,
    checkpoint: dict[str, Any] | None,
    *,
    stochastic: bool,
) -> object:
    if checkpoint is None:
        raise ValueError("checkpoint is required for native TorchRL MLP evaluation.")
    return NativeMLPPolicyInference.from_checkpoint(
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
