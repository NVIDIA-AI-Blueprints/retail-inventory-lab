"""Train an MLP policy with TorchRL PPO components."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from policy import TorchMLPPolicy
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
    device: str | None
    seed: int | None
    num_envs: int | None
    frames_per_batch: int
    updates: int
    update_epochs: int
    minibatch_size: int
    hidden_dim: int
    lr: float
    gamma: float
    gae_lambda: float
    clip_epsilon: float
    entropy_coef: float
    critic_coef: float
    max_grad_norm: float
    action_scale: float
    round_actions: bool


def train(config: TrainConfig) -> None:
    """Train a TorchRL PPO MLP policy against an InventoryLab environment."""
    experiment = load_experiment(config.experiment)

    requested_device = config.device or experiment.simulator.device
    dist_info = init_distributed(requested_device)
    device = f"cuda:{dist_info.local_rank}" if dist_info.is_distributed else config.device

    global_num_envs = config.num_envs or experiment.simulator.num_envs
    if dist_info.is_distributed and global_num_envs % dist_info.world_size != 0:
        raise ValueError("num_envs must be divisible by WORLD_SIZE for distributed MLP training.")
    local_num_envs = (
        global_num_envs // dist_info.world_size if dist_info.is_distributed else global_num_envs
    )
    if local_num_envs <= 0:
        raise ValueError(
            f"local num_envs must be positive after sharding, got {local_num_envs}."
        )

    base_seed = config.seed if config.seed is not None else experiment.metadata.seed
    seed = base_seed + dist_info.rank * SEED_STRIDE
    torch.manual_seed(seed)

    if config.output_dir is not None and dist_info.rank == 0:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    barrier()

    # The environment is the simulated supply chain
    env = make_torchrl_env(
        experiment=config.experiment,
        num_envs=local_num_envs,
        device=device,
        seed=seed,
        action_scale=config.action_scale,
        action_round_to_int=config.round_actions,
    )

    # The policy owns the actor used for decisions and the value model used by
    # PPO to judge those decisions during training.
    policy = TorchMLPPolicy.build(
        obs_dim=env.observation_dim,
        action_dim=env.num_actions,
        hidden_dim=config.hidden_dim,
        device=torch.device(env.device),
    )
    actor = policy.actor
    value = policy.value
    actor_network: nn.Module = policy.actor_network
    value_network: nn.Module = policy.value_network
    if dist_info.is_distributed:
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

    # TorchRL owns the PPO-specific pieces here: GAE and clipped PPO loss.
    advantage = GAE(
        gamma=config.gamma,
        lmbda=config.gae_lambda,
        value_network=value,
        average_gae=True,
    )
    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=value,
        clip_epsilon=config.clip_epsilon,
        entropy_bonus=config.entropy_coef > 0.0,
        entropy_coeff=config.entropy_coef,
        critic_coeff=config.critic_coef,
        loss_critic_type="smooth_l1",
        normalize_advantage=True,
    )
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=config.lr,
    )

    # Use the same TensorBoard/MLflow tracker config as the built-in trainers.
    tracker = (
        create_tracker(env.experiment.tracking)
        if dist_info.rank == 0
        else CompositeTracker([])
    )
    tracker.start_run(
        run_name=f"torchrl_mlp_{env.experiment.metadata.name}",
        params=asdict(config),
        log_dir=config.output_dir,
    )

    try:
        # Reset the simulation
        tensordict = env.reset()

        # Run the simulation
        for update in range(1, config.updates + 1):
            # Run a batch of simulation steps and collect the results.
            with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
                rollout = env.rollout(
                    max_steps=config.frames_per_batch,
                    policy=actor,
                    auto_reset=False,
                    tensordict=tensordict,
                    break_when_any_done=False,
                    return_contiguous=True,
                )
            tensordict = step_mdp(rollout[:, -1])

            # run multiple training epochs on batches of collected data
            latest_loss_values = None
            for _epoch in range(config.update_epochs):
                advantage(rollout)
                train_batch = rollout.reshape(-1)
                permutation = torch.randperm(train_batch.numel(), device=env.device)
                for start in range(0, train_batch.numel(), config.minibatch_size):
                    indices = permutation[start : start + config.minibatch_size]
                    minibatch = train_batch[indices]
                    loss_values = loss_module(minibatch)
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
                        config.max_grad_norm,
                    )
                    optimizer.step()
                    latest_loss_values = loss_values

            raw_mean_reward = rollout["next", "reward"].mean()
            if latest_loss_values is None:
                continue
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
                    f"mean_reward={metrics['reward/mean']:.2f}",
                )

        if config.output_dir is not None and dist_info.rank == 0:
            path = Path(config.output_dir) / "torchrl_mlp.pt"
            train_config = asdict(config)
            train_config["num_envs"] = global_num_envs
            train_config["seed"] = base_seed
            torch.save(
                {
                    "actor_state_dict": policy.actor.state_dict(),
                    "value_state_dict": policy.value.state_dict(),
                    "train_config": train_config,
                    "graph_name": env.graph.graph_name,
                    "num_actions": env.num_actions,
                    "observation_dim": env.observation_dim,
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
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--frames-per-batch", type=int, default=16)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=1e-3)
    parser.add_argument("--critic-coef", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--action-scale", type=float, default=10.0)
    parser.add_argument("--round-actions", action="store_true")
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    train(parse_args())
