"""Evaluate a TorchRL MLP actor checkpoint with Monte Carlo KPI reporting."""

from __future__ import annotations

import argparse
from typing import Any

from policy import TorchMLPPolicy

from inventory_lab.config.experiment import ExperimentConfig
from inventory_lab.envs import ObservationConfig
from inventory_lab.evaluation import (
    PolicyEvaluationConfig,
    add_policy_evaluation_args,
    policy_evaluation_config_from_args,
    run_policy_evaluation,
)

OBSERVATION_NORMALIZATION_SCALE = 1_000.0


def evaluate(config: PolicyEvaluationConfig, *, stochastic: bool = True) -> None:
    """Load a TorchRL actor checkpoint and run Monte Carlo evaluation."""
    run_policy_evaluation(
        config,
        policy_factory=lambda env, checkpoint: _load_policy(
            env,
            checkpoint,
            stochastic=stochastic,
        ),
        checkpoint_required=True,
        obs_config_factory=_checkpoint_obs_config,
        policy_metadata={
            "policy_family": "mlp",
            "evaluation_mode": "stochastic" if stochastic else "deterministic",
        },
    )


def _load_policy(
    env: object,
    checkpoint: dict[str, Any] | None,
    *,
    stochastic: bool,
) -> TorchMLPPolicy:
    if checkpoint is None:
        raise ValueError("checkpoint is required for MLP evaluation.")
    return TorchMLPPolicy.load(checkpoint, env=env, stochastic=stochastic)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_policy_evaluation_args(parser, checkpoint=True)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help=(
            "Evaluate by sampling from the trained Gaussian policy. This is the "
            "default for MLP checkpoints and is kept for explicit commands."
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


def _checkpoint_obs_config(
    experiment: ExperimentConfig,
    train_config: dict[str, Any],
) -> ObservationConfig:
    saved_obs_config = train_config.get("obs_config")
    if isinstance(saved_obs_config, dict):
        return ObservationConfig(**saved_obs_config)
    training = experiment.training.training
    if training.normalize_observations:
        return ObservationConfig(
            inventory_scale=OBSERVATION_NORMALIZATION_SCALE,
            pipeline_scale=OBSERVATION_NORMALIZATION_SCALE,
            lost_sales_scale=OBSERVATION_NORMALIZATION_SCALE,
            episode_length=experiment.simulator.episode_horizon,
        )
    return ObservationConfig(episode_length=experiment.simulator.episode_horizon)


if __name__ == "__main__":
    main()
