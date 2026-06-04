"""Train an MLP policy with TorchRL PPO components."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from policy import TorchMLPPolicy
from tensordict import TensorDict
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from inventory_lab.config.experiment import load_experiment
from inventory_lab.distributed import (
    SEED_STRIDE,
    allreduce_mean,
    allreduce_sum,
    barrier,
    init_distributed,
)
from inventory_lab.envs import ObservationConfig, make_torchrl_env
from inventory_lab.tracking import CompositeTracker, create_tracker

OBSERVATION_NORMALIZATION_SCALE = 1_000.0
CHECKPOINT_SCHEMA_VERSION = 2
_SIM_STATE_FIELDS = (
    "inventory",
    "pipeline",
    "time_step",
    "done",
    "lost_sales",
    "demand",
    "costs",
    "realized_shipments",
    "cumulative_cost",
    "cumulative_costs_by_component",
    "cumulative_lost_sales",
    "cumulative_demand",
    "stockout_steps",
    "cumulative_inventory",
    "inventory_after_arrivals",
)


@dataclass(frozen=True)
class TrainConfig:
    experiment: str
    output_dir: str | None
    checkpoint: str | None = None


def train(config: TrainConfig) -> None:
    """Train a TorchRL PPO MLP policy against an InventoryLab environment."""
    experiment = load_experiment(config.experiment)
    training_config = experiment.training
    training = training_config.training
    runtime = training_config.runtime
    policy_config = training_config.policy
    optimizer_config = training_config.optimizer
    action_config = training_config.action
    obs_config = _training_obs_config(experiment)

    # init_distributed() is a no-op for normal `python train.py` runs. Under
    # torchrun, it initializes NCCL and binds each process to LOCAL_RANK.
    dist_info = init_distributed(experiment.simulator.device)
    device = (
        f"cuda:{dist_info.local_rank}"
        if dist_info.is_distributed
        else experiment.simulator.device
    )

    # The config stores the global simulator batch. In DDP, each process owns
    # one shard of that batch, so 16,384 envs across 8 ranks becomes 2,048 envs
    # per rank while preserving the intended global rollout size.
    global_num_envs = experiment.simulator.num_envs
    if dist_info.is_distributed and global_num_envs % dist_info.world_size != 0:
        raise ValueError("num_envs must be divisible by WORLD_SIZE for distributed MLP training.")
    local_num_envs = (
        global_num_envs // dist_info.world_size if dist_info.is_distributed else global_num_envs
    )
    if local_num_envs <= 0:
        raise ValueError(
            f"local num_envs must be positive after sharding, got {local_num_envs}."
        )

    base_seed = experiment.metadata.seed
    # Offset seeds by rank so shards do not replay identical demand streams.
    seed = base_seed + dist_info.rank * SEED_STRIDE
    torch.manual_seed(seed)

    if config.output_dir is not None and dist_info.rank == 0:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    # Make sure all ranks see the output directory before rank 0 starts logging
    # or checkpointing.
    barrier()

    # The environment is the simulated supply chain
    env = make_torchrl_env(
        experiment=experiment,
        num_envs=local_num_envs,
        device=device,
        seed=seed,
        obs_config=obs_config,
        action_scale=action_config.scale,
        action_round_to_int=action_config.round_to_int,
    )

    # The policy owns the actor used for decisions and the value model used by
    # PPO to judge those decisions during training.
    policy = TorchMLPPolicy.build(
        obs_dim=env.observation_dim,
        action_dim=env.num_actions,
        device=torch.device(env.device),
        hidden_sizes=policy_config.hidden_sizes,
        activation=policy_config.activation,
        log_std_min=training.log_std_min,
        log_std_max=training.log_std_max,
    )
    obs_normalizer = (
        RunningMeanStd(
            shape=(env.observation_dim,),
            device=str(env.device),
            dist_info=dist_info,
        )
        if training.normalize_observations
        else None
    )
    reward_normalizer = (
        RunningMeanStd(device=str(env.device), dist_info=dist_info)
        if training.normalize_rewards
        else None
    )
    loaded_checkpoint: dict[str, Any] | None = None
    loaded_checkpoint_path: Path | None = None
    loaded_rank_local_checkpoint = False
    warm_start_config: dict[str, object] | None = None
    if config.checkpoint is not None:
        requested_checkpoint = Path(config.checkpoint)
        loaded_checkpoint_path = _checkpoint_path_for_rank(
            requested_checkpoint,
            dist_info=dist_info,
        )
        loaded_rank_local_checkpoint = (
            not dist_info.is_distributed
            or loaded_checkpoint_path == _rank_checkpoint_path(
                requested_checkpoint,
                int(dist_info.rank),
            )
        )
        loaded_checkpoint = _load_checkpoint_dict(
            checkpoint_path=loaded_checkpoint_path,
            env=env,
        )
        warm_start_config = _load_checkpoint_weights(
            checkpoint=loaded_checkpoint,
            policy=policy,
            env=env,
            obs_normalizer=obs_normalizer,
            reward_normalizer=reward_normalizer,
        )
    actor = policy.actor
    value = policy.value
    actor_network: nn.Module = policy.actor_network
    shared_network: nn.Module | None = policy.shared_network
    if policy.value_network is None:
        raise RuntimeError("TorchMLPPolicy.build() must create a value network for training.")
    value_network: nn.Module = policy.value_network
    if value is None:
        raise RuntimeError("TorchMLPPolicy.build() must create a value operator for training.")
    if dist_info.is_distributed:
        # DDP wraps raw nn.Modules. When the actor and value share a trunk,
        # wrap the shared module once and rebuild both TorchRL views around it.
        if shared_network is not None:
            shared_network = DDP(
                shared_network,
                device_ids=[dist_info.local_rank],
                output_device=dist_info.local_rank,
            )
            actor_network, value_network = policy.shared_wrappers(shared_network)
        else:
            actor_network = DDP(
                policy.actor_network,
                device_ids=[dist_info.local_rank],
                output_device=dist_info.local_rank,
            )
            value_network = DDP(
                policy.value_network,
                device_ids=[dist_info.local_rank],
                output_device=dist_info.local_rank,
            )
        actor, value = policy.as_torchrl_modules(
            actor_network=actor_network,
            value_network=value_network,
        )
    trainable_params = (
        list(shared_network.parameters())
        if shared_network is not None
        else policy.trainable_parameters()
    )
    rollout_actor: nn.Module = _ObservationNormalizingActor(actor, obs_normalizer)

    # Extract training hyperparameters from the config.
    local_minibatch_size = training.minibatch_size
    if dist_info.is_distributed:
        # Config minibatch_size is global. Divide it here so every rank trains
        # on its local slice while DDP synchronizes gradients across ranks.
        if training.minibatch_size % dist_info.world_size != 0:
            raise ValueError(
                "minibatch_size is global and must be divisible by WORLD_SIZE "
                "for distributed MLP training."
            )
        local_minibatch_size = training.minibatch_size // dist_info.world_size
    if local_minibatch_size <= 0:
        raise ValueError(f"local minibatch size must be positive, got {local_minibatch_size}.")
    frames_per_batch = training.rollout_length
    updates = training.total_steps // (global_num_envs * frames_per_batch)
    if updates <= 0:
        raise ValueError(
            f"total_steps ({training.total_steps}) < steps per rollout "
            f"({global_num_envs * frames_per_batch})."
        )
    max_grad_norm = training.max_grad_norm if training.max_grad_norm is not None else 1.0
    normalize_advantages = (
        training.normalize_advantages
        if training.normalize_advantages is not None
        else True
    )
    target_kl = training.target_kl
    checkpoint_every_updates = (
        runtime.checkpoint_every_updates
        if runtime is not None and runtime.checkpoint_every_updates is not None
        else None
    )

    # TorchRL owns the PPO-specific pieces here: GAE and clipped PPO loss.
    advantage = GAE(
        gamma=training.gamma,
        lmbda=training.gae_lambda,
        value_network=value,
        average_gae=False,
        shifted=True,
    )
    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=value,
        clip_epsilon=training.clip_ratio,
        entropy_bonus=training.entropy_coef > 0.0,
        entropy_coeff=training.entropy_coef,
        # TorchRL's "l2" critic loss is plain MSE. The reference PPO trainer
        # used 0.5 * MSE before applying value_loss_coef.
        critic_coeff=0.5 * training.value_loss_coef,
        loss_critic_type="l2",
        normalize_advantage=normalize_advantages,
        clip_value=training.clip_ratio,
    )
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=optimizer_config.lr,
        eps=optimizer_config.eps if optimizer_config.eps is not None else 1e-8,
    )
    resume_update = 0
    resume_mode = "fresh"
    if loaded_checkpoint is not None:
        resume_mode = "warm_start"
        if loaded_rank_local_checkpoint and _can_resume_training(loaded_checkpoint):
            resume_mode = "resume"
            resume_update = int(loaded_checkpoint["completed_updates"])
            if resume_update > updates:
                raise ValueError(
                    f"Checkpoint completed update {resume_update}, but this "
                    f"configuration only has {updates} updates."
                )
            if "optimizer_state_dict" in loaded_checkpoint:
                optimizer.load_state_dict(loaded_checkpoint["optimizer_state_dict"])
                _move_optimizer_state(optimizer, torch.device(env.device))
    train_config = {
        "experiment": config.experiment,
        "output_dir": config.output_dir,
        "checkpoint": config.checkpoint,
        "loaded_checkpoint": str(loaded_checkpoint_path) if loaded_checkpoint_path else None,
        "loaded_rank_local_checkpoint": loaded_rank_local_checkpoint,
        "checkpoint_resume_mode": resume_mode,
        "resume_completed_updates": resume_update,
        "device": experiment.simulator.device,
        "seed": base_seed,
        "num_envs": global_num_envs,
        "frames_per_batch": frames_per_batch,
        "updates": updates,
        "update_epochs": training.update_epochs,
        "minibatch_size": training.minibatch_size,
        "local_minibatch_size": local_minibatch_size,
        "hidden_sizes": tuple(policy_config.hidden_sizes),
        "activation": policy_config.activation,
        "obs_config": asdict(env.vec_env.obs_config),
        "lr": optimizer_config.lr,
        "optimizer_eps": optimizer_config.eps,
        "gamma": training.gamma,
        "gae_lambda": training.gae_lambda,
        "clip_epsilon": training.clip_ratio,
        "entropy_coef": training.entropy_coef,
        "critic_coef": training.value_loss_coef,
        "torchrl_critic_coeff": 0.5 * training.value_loss_coef,
        "max_grad_norm": max_grad_norm,
        "normalize_advantages": normalize_advantages,
        "normalize_observations": training.normalize_observations,
        "normalize_rewards": training.normalize_rewards,
        "log_std_min": training.log_std_min,
        "log_std_max": training.log_std_max,
        "actor_std_mode": policy.actor_std_mode,
        "policy_layout": policy.policy_layout,
        "target_kl": target_kl,
        "checkpoint_every_updates": checkpoint_every_updates,
        "action_scale": action_config.scale,
        "round_actions": action_config.round_to_int,
    }
    if warm_start_config is not None:
        train_config["warm_start_train_config"] = warm_start_config

    # Use the same TensorBoard/MLflow tracker config as the built-in trainers.
    tracker = (
        create_tracker(env.experiment.tracking)
        if dist_info.rank == 0
        else CompositeTracker([])
    )
    tracker.start_run(
        run_name=f"torchrl_mlp_{env.experiment.metadata.name}",
        params=train_config,
        log_dir=config.output_dir,
    )

    try:
        if resume_mode == "resume" and loaded_checkpoint is not None:
            _restore_training_state(
                checkpoint=loaded_checkpoint,
                env=env,
                device=torch.device(env.device),
            )
            tensordict = _root_tensordict_from_checkpoint(
                loaded_checkpoint,
                device=torch.device(env.device),
            )
        else:
            # Reset the simulation
            tensordict = env.reset()

        # Run the simulation
        for update in range(resume_update + 1, updates + 1):
            # Run a batch of simulation steps and collect the results.
            with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
                rollout = env.rollout(
                    max_steps=frames_per_batch,
                    policy=rollout_actor,
                    auto_reset=False,
                    tensordict=tensordict,
                    break_when_any_done=False,
                    return_contiguous=True,
                )
            # step_mdp returns a TensorDict that shares storage with
            # rollout["next"]. Clone before normalizing rollout data for PPO,
            # so the next collection starts from the raw env observation.
            tensordict = step_mdp(rollout[:, -1]).clone()
            raw_mean_reward = rollout["next", "reward"].mean()
            if obs_normalizer is not None:
                next_obs = rollout["next", "observation"]
                final_next_obs = next_obs[:, -1]
                obs_normalizer.update(final_next_obs)
                next_obs[:, -1] = obs_normalizer.normalize(final_next_obs).clamp(
                    -10.0,
                    10.0,
                )
                rollout["next", "observation"] = next_obs
            if reward_normalizer is not None:
                rewards = rollout["next", "reward"]
                for step in range(rewards.shape[1]):
                    step_reward = rewards[:, step]
                    reward_normalizer.update(step_reward)
                    rewards[:, step] = reward_normalizer.normalize(step_reward).clamp(
                        -10.0,
                        10.0,
                    )
                rollout["next", "reward"] = rewards
            advantage(rollout)

            # run multiple training epochs on batches of collected data
            latest_loss_values = None
            optimizer_steps_this_update = 0
            stopped_for_kl = False
            for _epoch in range(training.update_epochs):
                train_batch = rollout.reshape(-1)
                # Shuffle the rollout samples, then walk through them in
                # minibatches. Each minibatch computes a PPO loss and updates
                # the actor/value weights once.
                permutation = torch.randperm(train_batch.numel(), device=env.device)
                for start in range(0, train_batch.numel(), local_minibatch_size):
                    indices = permutation[start : start + local_minibatch_size]
                    minibatch = train_batch[indices]
                    loss_values = loss_module(minibatch)
                    if "loss_entropy" not in loss_values:
                        loss_values.set(
                            "loss_entropy",
                            loss_values["loss_objective"].new_zeros(()),
                        )
                    latest_loss_values = loss_values
                    if target_kl is not None and "kl_approx" in loss_values:
                        global_kl = allreduce_mean(loss_values["kl_approx"].detach())
                        if float(global_kl.item()) > 1.5 * target_kl:
                            stopped_for_kl = True
                            break
                    loss = (
                        loss_values["loss_objective"]
                        + loss_values["loss_critic"]
                        + loss_values["loss_entropy"]
                    )

                    # update the actor and value network weights
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params,
                        max_grad_norm,
                    )
                    optimizer.step()
                    _clamp_state_independent_log_std(
                        actor_network,
                        log_std_min=training.log_std_min,
                        log_std_max=training.log_std_max,
                    )
                    optimizer_steps_this_update += 1
                if stopped_for_kl:
                    break

            if latest_loss_values is None:
                continue
            # Average logging metrics across ranks so rank 0 prints one global
            # view of the update instead of its local shard only.
            log_std_mean, log_std_min, log_std_max = _log_std_stats(actor_network)
            metric_tensor = torch.stack(
                [
                    latest_loss_values["loss_objective"].detach(),
                    latest_loss_values["loss_critic"].detach(),
                    latest_loss_values["loss_entropy"].detach(),
                    raw_mean_reward.detach(),
                    _loss_metric(latest_loss_values, "kl_approx"),
                    _loss_metric(latest_loss_values, "clip_fraction"),
                    raw_mean_reward.new_tensor(float(optimizer_steps_this_update)),
                    raw_mean_reward.new_tensor(float(stopped_for_kl)),
                    log_std_mean,
                    log_std_min,
                    log_std_max,
                ]
            )
            metric_tensor = allreduce_mean(metric_tensor)
            if dist_info.rank == 0:
                metrics = {
                    "loss/objective": float(metric_tensor[0].item()),
                    "loss/critic": float(metric_tensor[1].item()),
                    "loss/entropy": float(metric_tensor[2].item()),
                    "reward/mean": float(metric_tensor[3].item()),
                    "ppo/kl_approx": float(metric_tensor[4].item()),
                    "ppo/clip_fraction": float(metric_tensor[5].item()),
                    "ppo/optimizer_steps": float(metric_tensor[6].item()),
                    "ppo/kl_stop": float(metric_tensor[7].item()),
                    "policy/log_std_mean": float(metric_tensor[8].item()),
                    "policy/log_std_min": float(metric_tensor[9].item()),
                    "policy/log_std_max": float(metric_tensor[10].item()),
                }
                tracker.log_metrics(metrics, step=update)
                print(
                    f"update={update:04d} "
                    f"mean_reward={metrics['reward/mean']:.2f} "
                    f"kl={metrics['ppo/kl_approx']:.4f} "
                    f"steps={metrics['ppo/optimizer_steps']:.0f}",
                )
            should_checkpoint = (
                checkpoint_every_updates is not None
                and checkpoint_every_updates > 0
                and update % checkpoint_every_updates == 0
            )
            if should_checkpoint:
                if config.output_dir is not None:
                    output_dir = Path(config.output_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    path = output_dir / f"torchrl_mlp_update_{update:06d}.pt"
                    _save_checkpoint_files(
                        path=path,
                        policy=policy,
                        optimizer=optimizer,
                        train_config=train_config,
                        env=env,
                        dist_info=dist_info,
                        global_num_envs=global_num_envs,
                        local_num_envs=local_num_envs,
                        obs_normalizer=obs_normalizer,
                        reward_normalizer=reward_normalizer,
                        completed_updates=update,
                        root_tensordict=tensordict,
                    )
                    if dist_info.rank == 0:
                        tracker.log_artifact(path)
                        print(f"checkpoint={path}")
                barrier()

        if config.output_dir is not None and dist_info.rank == 0:
            path = Path(config.output_dir) / "torchrl_mlp.pt"
            _save_checkpoint_files(
                path=path,
                policy=policy,
                optimizer=optimizer,
                train_config=train_config,
                env=env,
                dist_info=dist_info,
                global_num_envs=global_num_envs,
                local_num_envs=local_num_envs,
                obs_normalizer=obs_normalizer,
                reward_normalizer=reward_normalizer,
                completed_updates=updates,
                root_tensordict=tensordict,
            )
            tracker.log_artifact(path)
            print(f"saved={path}")
        elif config.output_dir is not None:
            _save_checkpoint_files(
                path=Path(config.output_dir) / "torchrl_mlp.pt",
                policy=policy,
                optimizer=optimizer,
                train_config=train_config,
                env=env,
                dist_info=dist_info,
                global_num_envs=global_num_envs,
                local_num_envs=local_num_envs,
                obs_normalizer=obs_normalizer,
                reward_normalizer=reward_normalizer,
                completed_updates=updates,
                root_tensordict=tensordict,
            )
    finally:
        tracker.end_run()
        env.close()
        barrier()


def parse_args() -> TrainConfig:
    """Parse CLI arguments into the training configuration dataclass."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def _training_obs_config(experiment: object) -> ObservationConfig:
    training = experiment.training.training
    if training.normalize_observations:
        return ObservationConfig(
            inventory_scale=OBSERVATION_NORMALIZATION_SCALE,
            pipeline_scale=OBSERVATION_NORMALIZATION_SCALE,
            lost_sales_scale=OBSERVATION_NORMALIZATION_SCALE,
            episode_length=experiment.simulator.episode_horizon,
        )
    return ObservationConfig(episode_length=experiment.simulator.episode_horizon)


def _loss_metric(loss_values: object, key: str) -> torch.Tensor:
    if key in loss_values:
        return loss_values[key].detach()
    return loss_values["loss_objective"].detach().new_zeros(())


def _clamp_state_independent_log_std(
    actor_network: nn.Module,
    *,
    log_std_min: float | None,
    log_std_max: float | None,
) -> None:
    raw_network = actor_network.module if isinstance(actor_network, DDP) else actor_network
    with torch.no_grad():
        for name, param in raw_network.named_parameters():
            if name.endswith("log_std"):
                param.clamp_(
                    -20.0 if log_std_min is None else float(log_std_min),
                    2.0 if log_std_max is None else float(log_std_max),
                )
                return


def _log_std_stats(actor_network: nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_network = actor_network.module if isinstance(actor_network, DDP) else actor_network
    for name, param in raw_network.named_parameters():
        if name.endswith("log_std"):
            detached = param.detach()
            return detached.mean(), detached.min(), detached.max()
    first_param = next(raw_network.parameters())
    zero = first_param.detach().new_zeros(())
    return zero, zero, zero


def _checkpoint_path_for_rank(
    checkpoint_path: Path,
    *,
    dist_info: object,
) -> Path:
    if not dist_info.is_distributed:
        return checkpoint_path
    rank_path = _rank_checkpoint_path(checkpoint_path, int(dist_info.rank))
    return rank_path if rank_path.exists() else checkpoint_path


def _rank_checkpoint_path(path: Path, rank: int) -> Path:
    suffix = path.suffix or ".pt"
    stem = path.name[: -len(path.suffix)] if path.suffix else path.name
    return path.with_name(f"{stem}.rank{rank:04d}{suffix}")


def _load_checkpoint_dict(
    *,
    checkpoint_path: Path,
    env: object,
) -> dict[str, Any]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch.device(env.device),
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"checkpoint must load to a dict, got {type(checkpoint).__name__}."
        )
    return checkpoint


def _can_resume_training(checkpoint: dict[str, Any]) -> bool:
    required_keys = (
        "completed_updates",
        "optimizer_state_dict",
        "env_state",
        "root_tensordict",
        "rng_state",
    )
    return all(key in checkpoint for key in required_keys)


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _save_checkpoint_files(
    *,
    path: Path,
    policy: TorchMLPPolicy,
    optimizer: torch.optim.Optimizer,
    train_config: dict[str, object],
    env: object,
    dist_info: object,
    global_num_envs: int,
    local_num_envs: int,
    obs_normalizer: object | None,
    reward_normalizer: object | None,
    completed_updates: int,
    root_tensordict: object,
) -> None:
    if dist_info.is_distributed:
        rank_path = _rank_checkpoint_path(path, int(dist_info.rank))
        _save_checkpoint(
            path=rank_path,
            policy=policy,
            optimizer=optimizer,
            train_config=train_config,
            env=env,
            dist_info=dist_info,
            global_num_envs=global_num_envs,
            local_num_envs=local_num_envs,
            obs_normalizer=obs_normalizer,
            reward_normalizer=reward_normalizer,
            completed_updates=completed_updates,
            root_tensordict=root_tensordict,
        )
    if dist_info.rank == 0:
        _save_checkpoint(
            path=path,
            policy=policy,
            optimizer=optimizer,
            train_config=train_config,
            env=env,
            dist_info=dist_info,
            global_num_envs=global_num_envs,
            local_num_envs=local_num_envs,
            obs_normalizer=obs_normalizer,
            reward_normalizer=reward_normalizer,
            completed_updates=completed_updates,
            root_tensordict=root_tensordict,
        )


def _restore_training_state(
    *,
    checkpoint: dict[str, Any],
    env: object,
    device: torch.device,
) -> None:
    env.reset()
    _load_env_state(env, checkpoint["env_state"])
    _restore_rng_state(checkpoint["rng_state"], device=device)


def _env_state_dict(env: object) -> dict[str, Any]:
    vec_env = env.vec_env
    sim_state = vec_env.state
    return {
        "sim_state": {
            name: getattr(sim_state, name).detach().cpu().clone()
            for name in _SIM_STATE_FIELDS
        },
        "steps_since_reset": int(vec_env._steps_since_reset),
        "needs_reset": bool(vec_env._needs_reset),
        "generator_state": vec_env._generator.get_state().cpu().clone(),
    }


def _load_env_state(env: object, state: dict[str, Any]) -> None:
    vec_env = env.vec_env
    sim_state = vec_env.state
    saved_sim_state = state["sim_state"]
    for name in _SIM_STATE_FIELDS:
        getattr(sim_state, name).copy_(saved_sim_state[name].to(vec_env.device))
    vec_env._steps_since_reset = int(state["steps_since_reset"])
    vec_env._needs_reset = bool(state["needs_reset"])
    vec_env._generator.set_state(state["generator_state"].cpu())


def _rng_state(device: torch.device) -> dict[str, torch.Tensor]:
    state = {"torch": torch.random.get_rng_state().cpu().clone()}
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state(device).cpu().clone()
    return state


def _restore_rng_state(state: dict[str, torch.Tensor], *, device: torch.device) -> None:
    torch.random.set_rng_state(state["torch"].cpu())
    cuda_state = state.get("cuda")
    if cuda_state is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_state.cpu(), device)


def _root_tensordict_state(root_tensordict: object) -> dict[str, Any]:
    return {
        "batch_size": list(root_tensordict.batch_size),
        "data": {
            key: value.detach().cpu().clone()
            for key, value in root_tensordict.items()
            if torch.is_tensor(value)
        },
    }


def _root_tensordict_from_checkpoint(
    checkpoint: dict[str, Any],
    *,
    device: torch.device,
) -> TensorDict:
    root = checkpoint["root_tensordict"]
    return TensorDict(
        {key: value.to(device) for key, value in root["data"].items()},
        batch_size=root["batch_size"],
        device=device,
    )


class _ObservationNormalizingActor(nn.Module):
    """Normalize observations before delegating to a TorchRL actor."""

    def __init__(self, actor: nn.Module, normalizer: object | None) -> None:
        super().__init__()
        self.actor = actor
        self.normalizer = normalizer

    def forward(self, tensordict: object) -> object:
        if self.normalizer is not None:
            obs = tensordict["observation"]
            self.normalizer.update(obs)
            tensordict["observation"] = self.normalizer.normalize(obs).clamp(-10.0, 10.0)
        return self.actor(tensordict)


def _save_checkpoint(
    *,
    path: Path,
    policy: TorchMLPPolicy,
    optimizer: torch.optim.Optimizer,
    train_config: dict[str, object],
    env: object,
    dist_info: object,
    global_num_envs: int,
    local_num_envs: int,
    obs_normalizer: object | None,
    reward_normalizer: object | None,
    completed_updates: int,
    root_tensordict: object,
) -> None:
    torch.save(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "actor_state_dict": policy.actor.state_dict(),
            "value_state_dict": policy.value.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_config": train_config,
            "completed_updates": completed_updates,
            "graph_name": env.graph.graph_name,
            "num_actions": env.num_actions,
            "observation_dim": env.observation_dim,
            "distributed": {
                "world_size": dist_info.world_size,
                "global_num_envs": global_num_envs,
                "local_num_envs": local_num_envs,
                "rank": dist_info.rank,
            },
            "env_state": _env_state_dict(env),
            "root_tensordict": _root_tensordict_state(root_tensordict),
            "rng_state": _rng_state(torch.device(env.device)),
            "obs_normalizer": (
                {
                    "mean": obs_normalizer.mean.detach().cpu(),
                    "var": obs_normalizer.var.detach().cpu(),
                    "count": obs_normalizer.count.detach().cpu(),
                }
                if obs_normalizer is not None
                else None
            ),
            "reward_normalizer": (
                {
                    "mean": reward_normalizer.mean.detach().cpu(),
                    "var": reward_normalizer.var.detach().cpu(),
                    "count": reward_normalizer.count.detach().cpu(),
                }
                if reward_normalizer is not None
                else None
            ),
        },
        path,
    )


def _load_checkpoint_weights(
    *,
    checkpoint: dict[str, Any],
    policy: TorchMLPPolicy,
    env: object,
    obs_normalizer: object | None,
    reward_normalizer: object | None,
) -> dict[str, object]:
    if int(checkpoint.get("num_actions", env.num_actions)) != env.num_actions:
        raise ValueError(
            "Checkpoint action count does not match this experiment "
            f"({checkpoint.get('num_actions')} != {env.num_actions})."
        )
    if int(checkpoint.get("observation_dim", env.observation_dim)) != env.observation_dim:
        raise ValueError(
            "Checkpoint observation dim does not match this experiment "
            f"({checkpoint.get('observation_dim')} != {env.observation_dim})."
        )
    policy.actor.load_state_dict(checkpoint["actor_state_dict"])
    if policy.value is not None and "value_state_dict" in checkpoint:
        policy.value.load_state_dict(checkpoint["value_state_dict"])
    if obs_normalizer is not None and checkpoint.get("obs_normalizer") is not None:
        normalizer_state = checkpoint["obs_normalizer"]
        obs_normalizer.mean = normalizer_state["mean"].to(env.device)
        obs_normalizer.var = normalizer_state["var"].to(env.device)
        obs_normalizer.count = normalizer_state["count"].to(env.device)
    if reward_normalizer is not None and checkpoint.get("reward_normalizer") is not None:
        normalizer_state = checkpoint["reward_normalizer"]
        reward_normalizer.mean = normalizer_state["mean"].to(env.device)
        reward_normalizer.var = normalizer_state["var"].to(env.device)
        reward_normalizer.count = normalizer_state["count"].to(env.device)
    train_config = checkpoint.get("train_config", {})
    return dict(train_config) if isinstance(train_config, dict) else {}


class RunningMeanStd:
    """GPU-friendly running mean/variance used for PPO reward normalization."""

    def __init__(
        self,
        *,
        shape: tuple[int, ...] = (),
        device: str = "cpu",
        epsilon: float = 1e-8,
        dist_info: object,
    ) -> None:
        self.shape = shape
        self.device = torch.device(device)
        self.epsilon = epsilon
        self._dist_info = dist_info
        self.mean = torch.zeros(shape, device=self.device)
        self.var = torch.ones(shape, device=self.device)
        self.count = torch.zeros(1, device=self.device, dtype=torch.float64)

    def update(self, batch: torch.Tensor) -> None:
        batch = batch.detach().float()
        if self._dist_info.is_distributed:
            batch_mean, batch_var, batch_count = self._distributed_batch_stats(batch)
        elif self.shape == ():
            batch = batch.reshape(-1)
            batch_mean = batch.mean()
            batch_var = batch.var(correction=0) if batch.numel() > 1 else torch.zeros_like(self.var)
            batch_count = torch.tensor(
                float(batch.numel()),
                device=self.device,
                dtype=torch.float64,
            )
        else:
            if batch.ndim == 1:
                batch = batch.unsqueeze(0)
            batch_mean = batch.mean(dim=0)
            batch_var = (
                batch.var(dim=0, correction=0)
                if batch.shape[0] > 1
                else torch.zeros_like(self.var)
            )
            batch_count = torch.tensor(
                float(batch.shape[0]),
                device=self.device,
                dtype=torch.float64,
            )

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count.float()
        m_a = self.var * self.count.float()
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count.float() * batch_count / total_count.float()
        self.mean = new_mean
        self.var = m2 / total_count.float()
        self.count = total_count

    def _distributed_batch_stats(
        self,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.shape == ():
            batch = batch.reshape(-1)
            local_sum = batch.sum().reshape(())
            local_sumsq = batch.pow(2).sum().reshape(())
            local_count = torch.tensor(
                float(batch.numel()),
                device=self.device,
                dtype=torch.float64,
            )
        else:
            if batch.ndim == 1:
                batch = batch.unsqueeze(0)
            local_sum = batch.sum(dim=0)
            local_sumsq = batch.pow(2).sum(dim=0)
            local_count = torch.tensor(
                float(batch.shape[0]),
                device=self.device,
                dtype=torch.float64,
            )

        global_sum = allreduce_sum(local_sum)
        global_sumsq = allreduce_sum(local_sumsq)
        global_count = allreduce_sum(local_count)
        count = global_count.clamp_min(1.0).to(dtype=global_sum.dtype)
        batch_mean = global_sum / count
        batch_var = (global_sumsq / count - batch_mean.pow(2)).clamp_min(0.0)
        return batch_mean.to(self.mean.dtype), batch_var.to(self.var.dtype), global_count

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.var.sqrt() + self.epsilon)


if __name__ == "__main__":
    train(parse_args())
