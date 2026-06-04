"""Train an NDA-style visibility-constrained MLP policy with TorchRL PPO."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from policy import VisibilityConstrainedMLPPolicy, VisibilityMode
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from inventory_lab.config.experiment import load_experiment
from inventory_lab.distributed import SEED_STRIDE, allreduce_mean, barrier, init_distributed
from inventory_lab.envs import make_torchrl_env
from inventory_lab.tracking import CompositeTracker, create_tracker


@dataclass(frozen=True)
class TrainConfig:
    experiment: str
    output_dir: str | None
    visibility: VisibilityMode
    sku_dim: int


def train(config: TrainConfig) -> None:
    """Train the visibility policy with TorchRL rollout, GAE, and PPO loss."""
    experiment = load_experiment(config.experiment)
    training_config = experiment.training
    training = training_config.training
    policy_config = training_config.policy
    optimizer_config = training_config.optimizer
    action_config = training_config.action

    # init_distributed() is a no-op for normal `python train.py` runs. Under
    # torchrun, it initializes NCCL and binds each process to LOCAL_RANK.
    dist_info = init_distributed(experiment.simulator.device)
    device = (
        f"cuda:{dist_info.local_rank}"
        if dist_info.is_distributed
        else experiment.simulator.device
    )

    # The config stores the global simulator batch. In DDP, each process owns
    # one shard of that batch while preserving the intended global rollout size.
    global_num_envs = experiment.simulator.num_envs
    if dist_info.is_distributed and global_num_envs % dist_info.world_size != 0:
        raise ValueError(
            "num_envs must be divisible by WORLD_SIZE for distributed visibility MLP training."
        )
    local_num_envs = (
        global_num_envs // dist_info.world_size
        if dist_info.is_distributed
        else global_num_envs
    )
    if local_num_envs <= 0:
        raise ValueError(
            f"local num_envs must be positive after sharding, got {local_num_envs}."
        )

    base_seed = experiment.metadata.seed
    # Offset seeds by rank so shards do not replay identical demand streams.
    seed = base_seed + dist_info.rank * SEED_STRIDE
    torch.manual_seed(seed)

    if config.output_dir and dist_info.rank == 0:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    # Make sure all ranks see the output directory before rank 0 starts logging
    # or checkpointing.
    barrier()

    # The environment emits the full truthful observation; the policy chooses
    # which fields each action is allowed to see.
    env = make_torchrl_env(
        experiment=experiment,
        num_envs=local_num_envs,
        device=device,
        seed=seed,
        action_scale=action_config.scale,
        action_round_to_int=action_config.round_to_int,
    )
    policy = VisibilityConstrainedMLPPolicy.build(
        graph=env.graph,
        obs_config=env.vec_env.obs_config,
        visibility=config.visibility,
        hidden_dim=policy_config.hidden_sizes[0],
        sku_dim=config.sku_dim,
        device=torch.device(env.device),
    )
    actor = policy.actor
    value = policy.value
    actor_network: nn.Module = policy.actor_network
    if policy.value_network is None:
        raise RuntimeError(
            "VisibilityConstrainedMLPPolicy.build() must create a value network for training."
        )
    value_network: nn.Module = policy.value_network
    if value is None:
        raise RuntimeError(
            "VisibilityConstrainedMLPPolicy.build() must create a value operator for training."
        )
    if dist_info.is_distributed:
        # DDP wraps the raw nn.Modules. TorchRL's actor/value operators still
        # need TensorDict interfaces, so we rebuild those wrappers around the
        # DDP modules after wrapping.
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
    trainable_params = list(actor_network.parameters()) + list(value_network.parameters())

    # Minibatching splits one large rollout into smaller optimizer batches.
    # That keeps memory bounded and gives PPO several gradient steps over the
    # same collected experience instead of one giant update.
    local_minibatch_size = training.minibatch_size
    if dist_info.is_distributed:
        # Config minibatch_size is global. Divide it here so every rank trains
        # on its local slice while DDP synchronizes gradients across ranks.
        if training.minibatch_size % dist_info.world_size != 0:
            raise ValueError(
                "minibatch_size is global and must be divisible by WORLD_SIZE "
                "for distributed visibility MLP training."
            )
        local_minibatch_size = training.minibatch_size // dist_info.world_size
    if local_minibatch_size <= 0:
        raise ValueError(f"local minibatch size must be positive, got {local_minibatch_size}.")
    frames_per_batch = training.rollout_length
    updates = math.ceil(training.total_steps / (global_num_envs * frames_per_batch))
    max_grad_norm = training.max_grad_norm if training.max_grad_norm is not None else 1.0
    normalize_advantages = (
        training.normalize_advantages
        if training.normalize_advantages is not None
        else True
    )

    advantage = GAE(
        gamma=training.gamma,
        lmbda=training.gae_lambda,
        value_network=value,
        average_gae=True,
    )
    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=value,
        clip_epsilon=training.clip_ratio,
        entropy_bonus=training.entropy_coef > 0.0,
        entropy_coeff=training.entropy_coef,
        critic_coeff=training.value_loss_coef,
        loss_critic_type="smooth_l1",
        normalize_advantage=normalize_advantages,
    )
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=optimizer_config.lr,
        eps=optimizer_config.eps if optimizer_config.eps is not None else 1e-8,
    )
    train_config = {
        "experiment": config.experiment,
        "output_dir": config.output_dir,
        "device": experiment.simulator.device,
        "seed": base_seed,
        "num_envs": global_num_envs,
        "frames_per_batch": frames_per_batch,
        "updates": updates,
        "update_epochs": training.update_epochs,
        "minibatch_size": training.minibatch_size,
        "local_minibatch_size": local_minibatch_size,
        "visibility": config.visibility,
        "hidden_dim": policy_config.hidden_sizes[0],
        "sku_dim": config.sku_dim,
        "lr": optimizer_config.lr,
        "optimizer_eps": optimizer_config.eps,
        "gamma": training.gamma,
        "gae_lambda": training.gae_lambda,
        "clip_epsilon": training.clip_ratio,
        "entropy_coef": training.entropy_coef,
        "critic_coef": training.value_loss_coef,
        "max_grad_norm": max_grad_norm,
        "normalize_advantages": normalize_advantages,
        "action_scale": action_config.scale,
        "round_actions": action_config.round_to_int,
    }

    tracker = (
        create_tracker(env.experiment.tracking)
        if dist_info.rank == 0
        else CompositeTracker([])
    )
    tracker.start_run(
        run_name=f"visibility_mlp_{env.experiment.metadata.name}",
        params=train_config,
        log_dir=config.output_dir,
    )

    try:
        tensordict = env.reset()
        for update in range(1, updates + 1):
            with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
                rollout = env.rollout(
                    max_steps=frames_per_batch,
                    policy=actor,
                    auto_reset=False,
                    tensordict=tensordict,
                    break_when_any_done=False,
                    return_contiguous=True,
                )
            tensordict = step_mdp(rollout[:, -1])

            raw_mean_reward = rollout["next", "reward"].mean()

            latest_loss_values = None
            for _epoch in range(training.update_epochs):
                advantage(rollout)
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
                    loss = (
                        loss_values["loss_objective"]
                        + loss_values["loss_critic"]
                        + loss_values["loss_entropy"]
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params,
                        max_grad_norm,
                    )
                    optimizer.step()
                    latest_loss_values = loss_values

            if latest_loss_values is None:
                continue
            # Average logging metrics across ranks so rank 0 prints one global
            # view of the update instead of its local shard only.
            metric_tensor = torch.stack(
                [
                    latest_loss_values["loss_objective"].detach(),
                    latest_loss_values["loss_critic"].detach(),
                    latest_loss_values["loss_entropy"].detach(),
                    raw_mean_reward.detach(),
                ]
            )
            metric_tensor = allreduce_mean(metric_tensor)
            if dist_info.rank == 0:
                metrics = {
                    "loss/objective": float(metric_tensor[0].item()),
                    "loss/critic": float(metric_tensor[1].item()),
                    "loss/entropy": float(metric_tensor[2].item()),
                    "reward/mean": float(metric_tensor[3].item()),
                }
                tracker.log_metrics(metrics, step=update)
                print(
                    f"update={update:04d} "
                    f"visibility={config.visibility} "
                    f"mean_reward={metrics['reward/mean']:.2f}",
                )

        if config.output_dir is not None and dist_info.rank == 0:
            output_dir = Path(config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            path = output_dir / f"visibility_mlp_{config.visibility}.pt"
            torch.save(
                {
                    "actor_state_dict": policy.actor.state_dict(),
                    "value_state_dict": policy.value.state_dict(),
                    "train_config": train_config,
                    "graph_name": env.graph.graph_name,
                    "num_actions": env.graph.num_actions,
                    "episode_length": env.episode_length,
                    "distributed": {
                        "world_size": dist_info.world_size,
                        "global_num_envs": global_num_envs,
                        "local_num_envs": local_num_envs,
                    },
                },
                path,
            )
            tracker.log_artifact(path)
            print(f"saved={path}")
    finally:
        tracker.end_run()
        env.close()
        barrier()


def parse_args() -> TrainConfig:
    """Parse CLI arguments into the training configuration dataclass."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--visibility",
        choices=["local", "local-plus-global-summary"],
        default="local",
    )
    parser.add_argument("--sku-dim", type=int, default=16)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    train(parse_args())
