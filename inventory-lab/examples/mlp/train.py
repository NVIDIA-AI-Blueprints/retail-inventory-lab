"""Train the TorchRL-native MLP actor-critic with PPO."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import torch
import yaml
from policy.bundle import PolicyBundleContext, save_policy_bundle
from policy.model import make_actor_critic, wrap_ddp
from ppo import (
    PPOReplayBufferSampler,
    PPOTrainerMetrics,
    TargetKLPPOOptimizationStepper,
    TrainerCheckpointSaver,
    make_ppo_training_stack,
)
from pydantic import BaseModel
from torchrl.trainers import Trainer, UpdateWeights

from inventory_lab.config.evaluation import EvaluationProtocol
from inventory_lab.config.policy import FreshMLPPolicyConfig
from inventory_lab.config.runtime import ResolvedRuntime, RuntimeConfig, resolve_launcher_runtime
from inventory_lab.config.scenario import ScenarioComponents, load_scenario_components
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
)
from inventory_lab.envs import (
    ObservationConfig,
    make_scenario_torchrl_env,
    transform_torchrl_training_env,
)
from inventory_lab.tracking.torchrl import create_torchrl_logger

TRAINER_CHECKPOINT_NAME = "torchrl_native_mlp_trainer.pt"
POLICY_BUNDLE_NAME = "torchrl_native_mlp_policy_bundle.pt"
ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass(frozen=True)
class TrainConfig:
    """CLI configuration for the native TorchRL MLP trainer."""

    scenario: str
    policy_config: str
    device: str
    num_envs: int
    world_size: int
    horizon: int
    base_seed: int
    training_protocol: str
    post_training_evaluation_protocol: str
    output_dir: str
    tracking_config: str | None = None
    checkpoint: str | None = None
    validate_only: bool = False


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
    if output_dir is not None and resolved.is_rank_zero:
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
        if output_dir is not None and resolved.is_rank_zero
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
            write_checkpoint=resolved.is_rank_zero,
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


def _load_model(path: str, model: type[ModelT]) -> ModelT:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return model.model_validate(value)


def train(config: TrainConfig) -> None:
    """Validate explicit inputs and run the shared scenario training core."""
    runtime = RuntimeConfig(
        device=config.device,
        num_envs=config.num_envs,
        world_size=config.world_size,
    )
    training_protocol = _load_model(config.training_protocol, TrainingProtocol)
    resolved = resolve_launcher_runtime(
        runtime,
        global_minibatch_size=training_protocol.training.minibatch_size,
    )
    policy = _load_model(config.policy_config, FreshMLPPolicyConfig)
    evaluation_protocol = _load_model(
        config.post_training_evaluation_protocol, EvaluationProtocol
    )
    evaluation_protocol.validate_for_execution(
        horizon=config.horizon, world_size=runtime.world_size
    )
    tracking = (
        None
        if config.tracking_config is None
        else _load_model(config.tracking_config, TrackingProtocol)
    )
    components = load_scenario_components(config.scenario, device=resolved.device)
    if config.validate_only:
        return

    train_scenario(
        scenario_components=components,
        resolved_runtime=resolved,
        base_seed=config.base_seed,
        horizon=config.horizon,
        policy=policy,
        training_protocol=training_protocol,
        tracking=tracking,
        output_dir=config.output_dir,
        resume_checkpoint=config.checkpoint,
    )

    # The bundle owns neural construction and normalization for evaluation.
    from evaluate import evaluate_serialized_policy

    evaluate_serialized_policy(
        scenario_components=components,
        runtime=runtime,
        resolved_runtime=resolved,
        evaluation_protocol=evaluation_protocol,
        horizon=config.horizon,
        base_seed=config.base_seed,
        policy_bundle=Path(config.output_dir) / POLICY_BUNDLE_NAME,
        output_dir=Path(config.output_dir) / "post_training_evaluation",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an MLP using explicit Inventory Lab inputs."
    )
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--policy-config", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--num-envs", required=True, type=int)
    parser.add_argument("--world-size", required=True, type=int)
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--base-seed", required=True, type=int)
    parser.add_argument("--training-protocol", required=True)
    parser.add_argument("--post-training-evaluation-protocol", required=True)
    parser.add_argument("--tracking-config")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def parse_args() -> TrainConfig:
    """Parse explicit standalone training inputs."""
    return TrainConfig(**vars(build_parser().parse_args()))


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
