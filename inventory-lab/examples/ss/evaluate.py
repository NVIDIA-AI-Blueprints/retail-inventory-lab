"""Evaluate a config-defined (s, S) policy with Monte Carlo KPI reporting."""

from __future__ import annotations

import argparse

from policy import SSPolicy

from inventory_lab.evaluation import (
    PolicyEvaluationConfig,
    add_policy_evaluation_args,
    policy_evaluation_config_from_args,
    run_policy_evaluation,
)


def evaluate(config: PolicyEvaluationConfig) -> None:
    """Run the config-defined (s, S) policy through simulator Monte Carlo."""
    run_policy_evaluation(
        config,
        policy_factory=lambda env, _checkpoint: SSPolicy(env.experiment.policy, env.graph),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    add_policy_evaluation_args(parser, checkpoint=False)
    args = parser.parse_args()
    evaluate(policy_evaluation_config_from_args(args))


if __name__ == "__main__":
    main()
