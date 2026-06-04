"""Evaluate an aggregated-observation actor-critic checkpoint."""

from __future__ import annotations

import argparse
from typing import Any

from policy import TorchAggregatedObservationPolicy

from inventory_lab.evaluation import (
    PolicyEvaluationConfig,
    add_policy_evaluation_args,
    policy_evaluation_config_from_args,
    run_policy_evaluation,
)


def evaluate(config: PolicyEvaluationConfig, *, stochastic: bool = False) -> None:
    """Load an aggregated-observation checkpoint and run Monte Carlo evaluation."""
    run_policy_evaluation(
        config,
        policy_factory=lambda env, checkpoint: _load_policy(
            env,
            checkpoint,
            stochastic=stochastic,
        ),
        checkpoint_required=True,
    )


def _load_policy(
    env: object,
    checkpoint: dict[str, Any] | None,
    *,
    stochastic: bool,
) -> TorchAggregatedObservationPolicy:
    if checkpoint is None:
        raise ValueError("checkpoint is required for aggregated-observation evaluation.")
    return TorchAggregatedObservationPolicy.load(checkpoint, env=env, stochastic=stochastic)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_policy_evaluation_args(parser, checkpoint=True)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    evaluate(
        policy_evaluation_config_from_args(args),
        stochastic=args.stochastic,
    )


if __name__ == "__main__":
    main()
