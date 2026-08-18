"""Train the TorchRL-native MLP actor-critic with PPO."""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from policy.bundle import PolicyBundleContext, save_policy_bundle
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
from inventory_lab.config.policy import FreshMLPPolicyConfig
from inventory_lab.config.runtime import ResolvedRuntime, RuntimeConfig, resolve_launcher_runtime
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.config.tracking import (
    MLflowConfig,
    TensorBoardConfig,
    TrackingConfig,
    TrackingProtocol,
)
from inventory_lab.config.training import TrainingProtocol
from inventory_lab.distributed import (
    DistInfo,
    barrier,
    init_distributed,
    shard_seed,
)
from inventory_lab.envs import (
    ObservationConfig,
    make_scenario_torchrl_env,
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


def train_scenario(
    *,
    scenario_components: ScenarioComponents,
    resolved_runtime: ResolvedRuntime,
    base_seed: int,
    horizon: int,
    policy: FreshMLPPolicyConfig,
    training_protocol: TrainingProtocol,
    tracking: TrackingProtocol | None = None,
    output_dir: str | None = None,
    resume_checkpoint: str | None = None,
    dist_info: DistInfo | None = None,
) -> None:
    """Train from public scenario, policy, runtime, and protocol models."""
    resolved = resolved_runtime
    dist_info = dist_info or DistInfo(
        rank=resolved.rank,
        world_size=resolved.world_size,
        local_rank=resolved.local_rank,
        is_distributed=resolved.is_distributed,
    )
    if (
        dist_info.rank != resolved.rank
        or dist_info.world_size != resolved.world_size
        or dist_info.local_rank != resolved.local_rank
        or dist_info.is_distributed != resolved.is_distributed
    ):
        raise ValueError("dist_info does not match resolved_runtime")
    if str(scenario_components.device) != resolved.device:
        raise ValueError("scenario components do not match resolved runtime device")

    training = training_protocol.training
    local_minibatch_size = training_protocol.local_minibatch_size(
        world_size=resolved.world_size
    )
    seed = base_seed + resolved.rank * 10_000
    torch.manual_seed(seed)
    if output_dir is not None and resolved.owns_filesystem_writes:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    observation = ObservationConfig(
        include_action_mask=policy.observation.include_action_mask,
        inventory_scale=float(policy.observation.inventory_scale),
        pipeline_scale=float(policy.observation.pipeline_scale),
        lost_sales_scale=float(policy.observation.lost_sales_scale),
        episode_length=horizon,
        mask_infinite_supplier_inventory=(
            policy.observation.mask_infinite_supplier_inventory
        ),
    )
    base_env = make_scenario_torchrl_env(
        scenario=scenario_components,
        runtime=resolved.runtime,
        resolved_runtime=resolved,
        horizon=horizon,
        base_seed=seed,
        observation=observation,
        action_decoder=policy.action_decoder,
    )
    env = transform_torchrl_training_env(
        base_env,
        training=training,
        normalize_observations=policy.observation.normalize,
        observation_clip=policy.observation.clip,
    )
    device = torch.device(resolved.device)
    actor_critic = make_actor_critic(
        obs_dim=base_env.observation_dim,
        action_dim=base_env.num_actions,
        hidden_sizes=policy.architecture.hidden_sizes,
        activation=policy.architecture.activation,
        device=device,
        log_std_min=policy.log_std_min,
        log_std_max=policy.log_std_max,
    )
    training_actor_critic = (
        wrap_ddp(actor_critic, device=device) if dist_info.is_distributed else actor_critic
    )
    trainable_params = list(training_actor_critic.parameters())
    log_std_params = [
        parameter
        for name, parameter in training_actor_critic.named_parameters()
        if name.endswith("log_std")
    ]
    updates = math.ceil(
        training.total_steps
        / (resolved.runtime.num_envs * training.rollout_length)
    )
    local_frames_per_batch = resolved.local_num_envs * training.rollout_length
    local_total_frames = updates * local_frames_per_batch
    logger = create_torchrl_logger(
        config=_tracking_config(tracking),
        run_name="torchrl_native_mlp_scenario",
        rank=resolved.rank,
    )
    collector, advantage, loss_module, optimizer = make_ppo_training_stack(
        env=env,
        actor_critic=training_actor_critic,
        training=training,
        optimizer_config=training_protocol.optimizer,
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
        log_std_min=policy.log_std_min,
        log_std_max=policy.log_std_max,
    )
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
        clip_norm=training.max_grad_norm or 1.0,
        progress_bar=False,
        seed=seed,
        log_interval=0,
        save_trainer_interval=local_total_frames + 1,
        save_trainer_file=None,
        num_epochs=training.update_epochs,
    )
    minibatches = PPOReplayBufferSampler(
        minibatch_size=local_minibatch_size, device=device, stepper=stepper
    )
    metrics = PPOTrainerMetrics(
        dist_info=dist_info,
        log_every_updates=training_protocol.log_every_updates or 1,
        updates=updates,
        stepper=stepper,
        logger=logger,
    )
    checkpoint_path = (
        Path(output_dir) / TRAINER_CHECKPOINT_NAME
        if output_dir is not None
        else None
    )
    bundle_path = (
        Path(output_dir) / POLICY_BUNDLE_NAME
        if output_dir is not None and resolved.owns_bundle_writes
        else None
    )
    bundle_context = PolicyBundleContext(
        experiment=None,
        graph=base_env.graph,
        obs_config=observation,
        action_method=base_env.vec_env.action_method,
        action_scale=float(base_env.vec_env.action_scale),
        action_round_to_int=bool(base_env.vec_env.action_round_to_int),
        obs_dim=base_env.observation_dim,
        action_dim=base_env.num_actions,
        hidden_sizes=tuple(policy.architecture.hidden_sizes),
        activation=policy.architecture.activation,
        log_std_min=policy.log_std_min,
        log_std_max=policy.log_std_max,
        observation_clip=policy.observation.clip,
    )
    checkpoint_saver = (
        TrainerCheckpointSaver(
            trainer=trainer,
            checkpoint_path=checkpoint_path,
            checkpoint_every_updates=training_protocol.checkpoint_every_updates,
            updates=updates,
            dist_info=dist_info,
            on_checkpoint_saved=(
                _make_policy_bundle_exporter(
                    base_env, bundle_path, context=bundle_context
                )
                if bundle_path is not None
                else None
            ),
        )
        if checkpoint_path is not None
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
    try:
        if resume_checkpoint is not None:
            trainer.load_from_file(resume_checkpoint, map_location=device)
        trainer.train()
    finally:
        env.close()
        barrier()


def _tracking_config(protocol: TrackingProtocol | None) -> TrackingConfig:
    tensorboard = TensorBoardConfig(enabled=False)
    mlflow = MLflowConfig(enabled=False)
    if protocol is not None:
        for backend in protocol.backends:
            if backend.kind == "tensorboard":
                tensorboard = TensorBoardConfig(enabled=True, log_dir=backend.log_dir)
            else:
                mlflow = MLflowConfig(
                    enabled=True,
                    tracking_uri=backend.tracking_uri,
                    artifact_location=backend.artifact_location,
                    experiment_name=backend.experiment_name,
                    run_name=backend.run_name,
                    tags=backend.tags,
                )
    return TrackingConfig(tensorboard=tensorboard, mlflow=mlflow)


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

    # Resolve launcher shape without touching hardware, then let the existing
    # runtime boundary initialize hardware from that validated contract.
    requested_device = experiment.simulator.device or "cpu"
    configured_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    runtime_config = RuntimeConfig(
        device=requested_device,
        num_envs=experiment.simulator.num_envs,
        world_size=configured_world_size,
    )
    training_protocol = TrainingProtocol(
        optimizer=optimizer_config,
        training=training.model_dump(
            exclude={
                "normalize_observations",
                "observation_clip",
                "log_std_min",
                "log_std_max",
            }
        ),
        checkpoint_every_updates=(
            runtime.checkpoint_every_updates if runtime is not None else None
        ),
        log_every_updates=runtime.log_every_updates if runtime is not None else None,
    )
    resolved_runtime = resolve_launcher_runtime(
        runtime_config,
        global_minibatch_size=training.minibatch_size,
    )
    dist_info, device_id = init_distributed(resolved_runtime.device)
    device = torch.device(device_id)
    global_num_envs = runtime_config.num_envs
    local_num_envs = resolved_runtime.local_num_envs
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
    local_minibatch_size = training_protocol.local_minibatch_size(
        world_size=runtime_config.world_size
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
        Path(config.output_dir) / TRAINER_CHECKPOINT_NAME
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


def _make_policy_bundle_exporter(
    env: object,
    bundle_path: Path,
    *,
    context: PolicyBundleContext | None = None,
):
    """Create a checkpoint callback that exports rank-local native MLP bundles."""

    def export_bundle(
        state: Mapping[str, object],
        _checkpoint_path: Path,
        _update_checkpoint_path: Path,
        update: int,
    ) -> None:
        if context is None:
            save_policy_bundle(state, bundle_path, env=env)
            save_policy_bundle(state, _policy_bundle_update_path(bundle_path, update), env=env)
        else:
            from policy.bundle import policy_bundle_from_checkpoint

            bundle = policy_bundle_from_checkpoint(state, context=context)
            save_policy_bundle(bundle, bundle_path)
            save_policy_bundle(bundle, _policy_bundle_update_path(bundle_path, update))

    return export_bundle


def _policy_bundle_update_path(bundle_path: Path, update: int) -> Path:
    return bundle_path.with_name(
        f"{bundle_path.stem}_update_{update:06d}{bundle_path.suffix}"
    )


if __name__ == "__main__":
    train(parse_args())
