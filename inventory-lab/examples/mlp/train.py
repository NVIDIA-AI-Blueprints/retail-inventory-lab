"""Train the TorchRL-native MLP actor-critic with PPO."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from policy.bundle import save_policy_bundle
from policy.model import make_actor_critic, wrap_ddp
from ppo import (
    PPOReplayBufferSampler,
    PPOTrainerMetrics,
    TargetKLPPOOptimizationStepper,
    TrainerCheckpointSaver,
    make_ppo_training_stack,
)
from torchrl.trainers import Trainer, UpdateWeights

from inventory_lab.config.experiment import load_experiment
from inventory_lab.distributed import (
    barrier,
    init_distributed,
    shard_env_batch_size,
    shard_seed,
)
from inventory_lab.envs import (
    make_torchrl_env,
    make_training_observation_config,
    transform_torchrl_training_env,
)
from inventory_lab.tracking.torchrl import create_torchrl_logger

TRAINER_CHECKPOINT_NAME = "torchrl_native_mlp_trainer.pt"
POLICY_BUNDLE_NAME = "torchrl_native_mlp_policy_bundle.pt"


@dataclass(frozen=True)
class TrainConfig:
    """CLI configuration for the native TorchRL MLP trainer."""

    experiment: str
    output_dir: str | None
    checkpoint: str | None = None


def train(config: TrainConfig) -> None:
    """Train the native TorchRL MLP example."""
    # load configuration
    experiment = load_experiment(config.experiment)
    training_config = experiment.training
    training = training_config.training
    runtime = training_config.runtime
    policy_config = training_config.policy
    optimizer_config = training_config.optimizer
    action_config = training_config.action

    # setup distributed training
    dist_info, device_id = init_distributed(experiment.simulator.device or "cpu")
    device = torch.device(device_id)
    global_num_envs = experiment.simulator.num_envs
    local_num_envs = shard_env_batch_size(global_num_envs)
    seed = shard_seed(experiment.metadata.seed)
    torch.manual_seed(seed)

    # create the output directory
    if config.output_dir is not None and dist_info.rank == 0:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    # wait for all processes to be ready
    barrier()

    # Create the gymnasium environment
    obs_config = make_training_observation_config(experiment)
    base_env = make_torchrl_env(
        experiment=experiment,
        num_envs=local_num_envs,
        device=device_id,
        seed=seed,
        obs_config=obs_config,
        action_scale=action_config.scale,
        action_round_to_int=action_config.round_to_int,
    )
    env = transform_torchrl_training_env(base_env, training=training)

    # Create the actor-critic / policy-value model.
    actor_critic = make_actor_critic(
        obs_dim=base_env.observation_dim,
        action_dim=base_env.num_actions,
        hidden_sizes=policy_config.hidden_sizes,
        activation=policy_config.activation,
        device=device,
        log_std_min=training.log_std_min,
        log_std_max=training.log_std_max,
    )

    # Distribute the actor-critic modules (in memory data) if using distributed training
    training_actor_critic = (
        wrap_ddp(actor_critic, device=device)
        if dist_info.is_distributed
        else actor_critic
    )
    trainable_params = list(training_actor_critic.parameters())
    log_std_params = [
        param
        for name, param in training_actor_critic.named_parameters()
        if name.endswith("log_std")
    ]

    # Calculate training parameters and extract config
    local_minibatch_size = (
        training.minibatch_size // dist_info.world_size
        if dist_info.is_distributed
        else training.minibatch_size
    )
    updates = math.ceil(training.total_steps / (global_num_envs * training.rollout_length))
    local_frames_per_batch = local_num_envs * training.rollout_length
    local_total_frames = updates * local_frames_per_batch
    max_grad_norm = training.max_grad_norm if training.max_grad_norm is not None else 1.0
    checkpoint_every_updates = (
        runtime.checkpoint_every_updates
        if runtime is not None and runtime.checkpoint_every_updates is not None
        else None
    )
    trainer_checkpoint_path = (
        Path(config.output_dir)
        / (
            f"torchrl_native_mlp_trainer_rank{dist_info.rank:05d}.pt"
            if dist_info.is_distributed
            else TRAINER_CHECKPOINT_NAME
        )
        if config.output_dir is not None
        else None
    )
    policy_bundle_path = (
        Path(config.output_dir) / POLICY_BUNDLE_NAME
        if config.output_dir is not None and dist_info.rank == 0
        else None
    )
    log_every_updates = (
        runtime.log_every_updates
        if runtime is not None and runtime.log_every_updates is not None
        else 1
    )

    # Configure experiment tracking and logging.
    run_name = f"torchrl_native_mlp_{base_env.experiment.metadata.name}"
    logger = create_torchrl_logger(
        config=base_env.experiment.tracking,
        run_name=run_name,
        log_dir=config.output_dir,
        rank=dist_info.rank,
    )
    if logger is not None:
        logger.log_hparams(
            {
                "experiment": config.experiment,
                "checkpoint": config.checkpoint,
                "checkpoint_load_mode": (
                    "resume" if config.checkpoint is not None else "fresh"
                ),
                "checkpoint_output": (
                    str(trainer_checkpoint_path) if trainer_checkpoint_path else None
                ),
                "policy_bundle_output": (
                    str(policy_bundle_path) if policy_bundle_path else None
                ),
                "device": device_id,
                "seed": experiment.metadata.seed,
                "global_num_envs": global_num_envs,
                "local_num_envs": local_num_envs,
                "observation_dim": base_env.observation_dim,
                "total_steps": training.total_steps,
                "rollout_length": training.rollout_length,
                "updates": updates,
                "update_epochs": training.update_epochs,
                "minibatch_size": training.minibatch_size,
                "local_minibatch_size": local_minibatch_size,
                "actor_std_mode": "state_independent",
                "policy_layout": "shared_actor_critic",
                "policy_std_mode": "global_bounded_log_std",
                "observation_clip": training.observation_clip,
                "log_std_min": training.log_std_min,
                "log_std_max": training.log_std_max,
                "metric_step_unit": "ppo_update",
            }
        )

    # Build the PPO training stack.
    #   - The collector handles environment interaction and data collection for PPO updates.
    #   - The advantage module computes GAE advantages for PPO updates.
    #   - The loss module computes the PPO clipped surrogate objective and value loss.
    #   - The optimizer updates the actor-critic parameters based on the PPO loss.
    #   - The optimization stepper handles PPO-specific update logic.
    collector, advantage, loss_module, optimizer = make_ppo_training_stack(
        env=env,
        actor_critic=training_actor_critic,
        training=training,
        optimizer_config=optimizer_config,
        optimizer_params=trainable_params,
        frames_per_batch=local_frames_per_batch,
        total_frames=local_total_frames,
        device=device,
    )
    stepper = TargetKLPPOOptimizationStepper(
        target_kl=training.target_kl,
        trainable_params=trainable_params,
        optimizer=optimizer,
        log_std_params=log_std_params,
        log_std_min=training.log_std_min,
        log_std_max=training.log_std_max,
    )

    # Create the Trainer that will create and train our model.
    trainer = Trainer(
        collector=collector,
        total_frames=local_total_frames,
        frame_skip=1,
        optim_steps_per_batch=math.ceil(local_frames_per_batch / local_minibatch_size),
        loss_module=loss_module,
        logger=None,
        optimizer=None,
        optimization_stepper=stepper,
        clip_grad_norm=True,
        clip_norm=max_grad_norm,
        progress_bar=False,
        seed=seed,
        log_interval=0,
        save_trainer_interval=local_total_frames + 1,
        save_trainer_file=None,
        num_epochs=training.update_epochs,
    )

    # Add custom hooks to the Trainer for PPO training and logging.
    minibatches = PPOReplayBufferSampler(
        minibatch_size=local_minibatch_size,
        device=device,
        stepper=stepper,
    )
    metrics = PPOTrainerMetrics(
        dist_info=dist_info,
        log_every_updates=log_every_updates,
        updates=updates,
        stepper=stepper,
        logger=logger,
    )
    checkpoint_saver = (
        TrainerCheckpointSaver(
            trainer=trainer,
            checkpoint_path=trainer_checkpoint_path,
            checkpoint_every_updates=checkpoint_every_updates,
            updates=updates,
            dist_info=dist_info,
            on_checkpoint_saved=(
                _make_policy_bundle_exporter(base_env, policy_bundle_path)
                if policy_bundle_path is not None
                else None
            ),
        )
        if trainer_checkpoint_path is not None
        else None
    )
    trainer.register_op("batch_process", stepper.prepare_batch)
    trainer.register_op("batch_process", advantage)
    trainer.register_op("pre_epoch", minibatches.reset_epoch)
    trainer.register_op("process_optim_batch", minibatches)
    trainer.register_op("pre_steps_log", metrics.record_rollout)
    trainer.register_op("post_optim_complete_log", metrics.log_update)
    if checkpoint_saver is not None:
        trainer.register_op("post_optim_complete_log", checkpoint_saver)
    UpdateWeights(collector, 1).register(trainer)

    # Start the training loop.
    try:
        if config.checkpoint is not None:
            trainer.load_from_file(config.checkpoint, map_location=device)
        trainer.train()
    finally:
        barrier()


def parse_args() -> TrainConfig:
    """Parse CLI arguments into the training configuration dataclass."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def _make_policy_bundle_exporter(env: object, bundle_path: Path):
    """Create a checkpoint callback that exports rank-local native MLP bundles."""

    def export_bundle(
        state: Mapping[str, object],
        _checkpoint_path: Path,
        _update_checkpoint_path: Path,
        update: int,
    ) -> None:
        save_policy_bundle(state, bundle_path, env=env)
        save_policy_bundle(state, _policy_bundle_update_path(bundle_path, update), env=env)

    return export_bundle


def _policy_bundle_update_path(bundle_path: Path, update: int) -> Path:
    return bundle_path.with_name(
        f"{bundle_path.stem}_update_{update:06d}{bundle_path.suffix}"
    )


if __name__ == "__main__":
    train(parse_args())
