"""Shared helpers for example-style policy evaluation scripts."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from inventory_lab.config.experiment import ExperimentConfig, load_experiment
from inventory_lab.distributed import barrier, init_distributed
from inventory_lab.envs import ObservationConfig, make_vec_env
from inventory_lab.evaluation.monte_carlo import MonteCarloResult, run_monte_carlo_evaluation
from inventory_lab.evaluation.reporting import print_summary_table, save_results
from inventory_lab.sim.policy_inputs import PolicyInputProvider

PolicyFactory = Callable[[Any, dict[str, Any] | None], Any]
ObservationConfigFactory = Callable[[ExperimentConfig, dict[str, Any]], ObservationConfig | None]


@dataclass(frozen=True)
class PolicyEvaluationConfig:
    """Common CLI/runtime options for evaluating a rollout policy."""

    experiment: str | Path | ExperimentConfig
    checkpoint: str | Path | dict[str, Any] | None = None
    output_dir: str | Path | None = None
    device: str | None = None
    num_envs: int | None = None
    store_trajectories: bool = False


def add_policy_evaluation_args(
    parser: argparse.ArgumentParser,
    *,
    checkpoint: bool,
    trajectories: bool = True,
    num_envs: bool = True,
) -> None:
    """Add standard policy-evaluation arguments to an argparse parser."""
    parser.add_argument("--experiment", required=True)
    if checkpoint:
        parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    if num_envs:
        parser.add_argument("--num-envs", type=int)
    if trajectories:
        parser.add_argument("--trajectories", action="store_true")


def policy_evaluation_config_from_args(args: argparse.Namespace) -> PolicyEvaluationConfig:
    """Convert parsed standard evaluation args into a config dataclass."""
    return PolicyEvaluationConfig(
        experiment=args.experiment,
        checkpoint=getattr(args, "checkpoint", None),
        output_dir=args.output_dir,
        device=args.device,
        num_envs=getattr(args, "num_envs", None),
        store_trajectories=bool(getattr(args, "trajectories", False)),
    )


def run_policy_evaluation(
    config: PolicyEvaluationConfig,
    *,
    policy_factory: PolicyFactory,
    checkpoint_required: bool = False,
    obs_config_factory: ObservationConfigFactory | None = None,
    retain_rollout_results: bool | None = None,
    include_node_sku_records: bool = True,
    policy_metadata: Mapping[str, Any] | None = None,
    policy_input_provider: PolicyInputProvider | None = None,
) -> MonteCarloResult:
    """Evaluate a policy factory with the standard example-script workflow."""
    experiment = _load_experiment_config(config.experiment)
    checkpoint = _load_checkpoint(config.checkpoint)
    if checkpoint_required and checkpoint is None:
        raise ValueError("checkpoint is required for this policy evaluation.")
    train_config = _train_config_from_checkpoint(checkpoint)
    obs_config = (
        obs_config_factory(experiment, train_config)
        if obs_config_factory is not None
        else None
    )

    requested_device = config.device or experiment.simulator.device
    if requested_device is None:
        raise ValueError("The experiment did not resolve a simulator device.")
    dist_info, device = init_distributed(requested_device)

    global_num_envs = config.num_envs or experiment.simulator.num_envs
    if dist_info.is_distributed and global_num_envs % dist_info.world_size != 0:
        raise ValueError("num_envs must be divisible by WORLD_SIZE for distributed evaluation.")
    local_num_envs = (
        global_num_envs // dist_info.world_size if dist_info.is_distributed else global_num_envs
    )

    env = make_vec_env(
        experiment=config.experiment,
        num_envs=local_num_envs,
        device=device,
        seed=experiment.metadata.seed,
        obs_config=obs_config,
        policy_input_provider=policy_input_provider,
        action_scale=float(train_config.get("action_scale", experiment.training.action.scale)),
        action_round_to_int=bool(
            train_config.get("round_actions", experiment.training.action.round_to_int)
        ),
    )
    try:
        policy = policy_factory(env, checkpoint)
        evaluation_provider = (
            policy_input_provider
            if policy_input_provider is not None
            else getattr(policy, "policy_input_provider", None)
        )
        env_experiment = env.experiment
        if env_experiment is None:
            raise RuntimeError("The evaluation environment has no experiment config.")
        keep_rollouts = (
            config.store_trajectories
            if retain_rollout_results is None
            else retain_rollout_results
        )
        result = run_monte_carlo_evaluation(
            experiment_config=env_experiment,
            policy=policy,
            store_trajectories=config.store_trajectories,
            graph=env.graph,
            device=str(env.device),
            num_envs_override=local_num_envs,
            dist_info=dist_info,
            retain_rollout_results=keep_rollouts,
            include_node_sku_records=include_node_sku_records,
            policy_input_provider=evaluation_provider,
        )
        result.metadata["policy_evaluation"] = _policy_evaluation_metadata(
            config=config,
            checkpoint=checkpoint,
            train_config=train_config,
            global_num_envs=global_num_envs,
            local_num_envs=local_num_envs,
            extra=policy_metadata,
        )
        if dist_info.rank == 0:
            print_summary_table(result)
            run_dir = save_results(result, output_dir=config.output_dir)
            if run_dir is not None:
                print(f"saved={run_dir}")
        barrier()
        return result
    finally:
        env.close()


def _load_experiment_config(
    experiment: str | Path | ExperimentConfig,
) -> ExperimentConfig:
    if isinstance(experiment, ExperimentConfig):
        return experiment
    return load_experiment(experiment)


def _load_checkpoint(
    checkpoint: str | Path | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if checkpoint is None:
        return None
    if isinstance(checkpoint, Mapping):
        return dict(checkpoint)
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"checkpoint must load to a dict, got {type(loaded).__name__}.")
    return loaded


def _policy_evaluation_metadata(
    *,
    config: PolicyEvaluationConfig,
    checkpoint: dict[str, Any] | None,
    train_config: dict[str, Any],
    global_num_envs: int,
    local_num_envs: int,
    extra: Mapping[str, Any] | None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "checkpoint": _checkpoint_reference(config.checkpoint),
        "checkpoint_graph_name": checkpoint.get("graph_name") if checkpoint is not None else None,
        "checkpoint_num_actions": (
            checkpoint.get("num_actions") if checkpoint is not None else None
        ),
        "checkpoint_observation_dim": (
            checkpoint.get("observation_dim") if checkpoint is not None else None
        ),
        "checkpoint_train_config": train_config,
        "global_num_envs": global_num_envs,
        "local_num_envs": local_num_envs,
    }
    if extra is not None:
        metadata.update(dict(extra))
    return {key: value for key, value in metadata.items() if value is not None}


def _checkpoint_reference(checkpoint: str | Path | Mapping[str, Any] | None) -> str | None:
    if checkpoint is None:
        return None
    if isinstance(checkpoint, Mapping):
        return "<in-memory>"
    return str(checkpoint)


def _train_config_from_checkpoint(
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    if checkpoint is None:
        return {}
    train_config = checkpoint.get("train_config", {})
    if not isinstance(train_config, Mapping):
        return {}
    return dict(train_config)


__all__ = [
    "ObservationConfigFactory",
    "PolicyEvaluationConfig",
    "PolicyFactory",
    "add_policy_evaluation_args",
    "policy_evaluation_config_from_args",
    "run_policy_evaluation",
]
