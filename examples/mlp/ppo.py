# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composable TorchRL PPO stack factories for the native MLP example."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDictBase
from torch import nn
from torchrl.collectors import Collector
from torchrl.data import (
    LazyTensorStorage,
    SamplerWithoutReplacement,
    TensorDictReplayBuffer,
)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from torchrl.trainers import OptimizationStepper

from inventory_lab.distributed import DistInfo, allreduce_mean, allreduce_sum, get_dist_info

if TYPE_CHECKING:
    from torchrl.envs import EnvBase
    from torchrl.modules import ActorValueOperator
    from torchrl.record.loggers import Logger
    from torchrl.trainers import Trainer

    from inventory_lab.config.training import OptimizerConfig, PPOTrainingParams

CheckpointSavedCallback = Callable[[Mapping[str, object], Path, Path, int], None]


def make_ppo_training_stack(
    *,
    env: EnvBase,
    actor_critic: ActorValueOperator,
    training: PPOTrainingParams,
    optimizer_config: OptimizerConfig,
    optimizer_params: Iterable[nn.Parameter] | None = None,
    frames_per_batch: int | None = None,
    total_frames: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[Collector, GAE, ClipPPOLoss, torch.optim.Optimizer]:
    """Build the TorchRL collector, GAE, PPO loss, and optimizer."""
    device = torch.device(device if device is not None else env.device)
    actor = actor_critic.get_policy_operator()
    value = actor_critic.get_value_operator()
    frames_per_batch = (
        int(env.batch_size.numel()) * training.rollout_length
        if frames_per_batch is None
        else frames_per_batch
    )
    total_frames = training.total_steps if total_frames is None else total_frames

    collector = Collector(
        env,
        actor,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        device=device,
        storing_device=device,
        policy_device=device,
        env_device=device,
        split_trajs=False,
        use_buffers=False,
    )
    advantage = GAE(
        gamma=training.gamma,
        lmbda=training.gae_lambda,
        value_network=value,
        average_gae=False,
        shifted=True,
    )
    loss_module = ClipPPOLoss(
        actor_network=actor,  # pyright: ignore[reportArgumentType]
        critic_network=value,
        clip_epsilon=training.clip_ratio,
        entropy_bonus=training.entropy_coef > 0.0,
        entropy_coeff=training.entropy_coef,
        critic_coeff=0.5 * training.value_loss_coef,
        loss_critic_type="l2",
        normalize_advantage=(
            training.normalize_advantages
            if training.normalize_advantages is not None
            else True
        ),
        clip_value=training.clip_ratio,
    )
    optimizer = _make_optimizer(
        actor_critic.parameters() if optimizer_params is None else optimizer_params,
        optimizer_config=optimizer_config,
    )
    return collector, advantage, loss_module, optimizer


def _make_optimizer(
    params: Iterable[nn.Parameter],
    *,
    optimizer_config: OptimizerConfig,
) -> torch.optim.Optimizer:
    """Build the optimizer named by the InventoryLab training config."""
    match optimizer_config.name:
        case "adam":
            return torch.optim.Adam(
                params,
                lr=optimizer_config.lr,
                eps=optimizer_config.eps if optimizer_config.eps is not None else 1e-8,
            )
        case "sgd":
            return torch.optim.SGD(params, lr=optimizer_config.lr)
        case _:
            raise ValueError(f"Unsupported optimizer: {optimizer_config.name}")


@dataclass
class TargetKLPPOOptimizationStepper(OptimizationStepper):
    """Apply one PPO optimizer step, with optional target-KL early stopping."""

    target_kl: float | None
    trainable_params: list[nn.Parameter]
    optimizer: torch.optim.Optimizer
    log_std_params: list[nn.Parameter] = field(default_factory=list)
    log_std_min: float | None = None
    log_std_max: float | None = None
    stopped_for_kl: bool = False
    stopped_for_nonfinite: bool = False
    optimizer_steps: int = 0

    def prepare_batch(self, batch: TensorDictBase) -> TensorDictBase:
        """Reset rollout-local counters before the Trainer processes a new batch."""
        self.stopped_for_kl = False
        self.stopped_for_nonfinite = False
        self.optimizer_steps = 0
        return batch

    def step(self, trainer: Trainer, sub_batch: TensorDictBase) -> TensorDictBase:
        """Compute PPO losses for one minibatch and update model parameters."""
        loss_values = trainer.loss_module(sub_batch)
        if "loss_entropy" not in loss_values:
            loss_values.set(
                "loss_entropy",
                loss_values["loss_objective"].new_zeros(()),
            )

        if _any_rank_nonfinite(_loss_values_finite(loss_values)):
            self.stopped_for_nonfinite = True
            self.optimizer.zero_grad(set_to_none=True)
            return loss_values.detach()

        if self.target_kl is not None and "kl_approx" in loss_values:
            global_kl = allreduce_mean(loss_values["kl_approx"].detach())
            if float(global_kl.item()) > 1.5 * self.target_kl:
                self.stopped_for_kl = True
                return loss_values.detach()

        loss = (
            loss_values["loss_objective"]
            + loss_values["loss_critic"]
            + loss_values["loss_entropy"]
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if _any_rank_nonfinite(_gradients_finite(self.trainable_params, loss.device)):
            self.stopped_for_nonfinite = True
            self.optimizer.zero_grad(set_to_none=True)
            return loss_values.detach()
        torch.nn.utils.clip_grad_norm_(self.trainable_params, trainer.clip_norm)
        self.optimizer.step()
        _clamp_log_std_params(
            self.log_std_params,
            log_std_min=self.log_std_min,
            log_std_max=self.log_std_max,
        )
        self.optimizer_steps += 1
        return loss_values.detach()

    def state_dict(self) -> dict[str, object]:
        """Return Trainer-checkpointable PPO stepper state."""
        return {
            "optimizer_state_dict": self.optimizer.state_dict(),
            "stopped_for_kl": self.stopped_for_kl,
            "stopped_for_nonfinite": self.stopped_for_nonfinite,
            "optimizer_steps": self.optimizer_steps,
        }

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        """Restore Trainer-checkpointable PPO stepper state."""
        optimizer_state = state_dict.get("optimizer_state_dict")
        if isinstance(optimizer_state, dict):
            self.optimizer.load_state_dict(optimizer_state)
        self.stopped_for_kl = bool(state_dict.get("stopped_for_kl", False))
        self.stopped_for_nonfinite = bool(
            state_dict.get("stopped_for_nonfinite", False)
        )
        self.optimizer_steps = int(state_dict.get("optimizer_steps", 0))


@dataclass
class PPOReplayBufferSampler:
    """Feed PPO minibatches to Trainer with TorchRL replay-buffer primitives.

    PPO is on-policy, so this buffer is temporary: each update epoch refills it
    from the latest rollout and samples shuffled minibatches without replacement.
    """

    minibatch_size: int
    device: torch.device
    stepper: TargetKLPPOOptimizationStepper
    _buffer: TensorDictReplayBuffer | None = None
    _storage_size: int | None = None

    def reset_epoch(self, batch: TensorDictBase) -> TensorDictBase:
        """Refill the replay buffer from the current rollout for a new PPO epoch."""
        # Minibatching turns one collected rollout into shuffled optimizer batches.
        train_batch = batch.reshape(-1)
        buffer = self._get_buffer(train_batch.numel())
        buffer.empty()
        buffer.extend(train_batch)
        return batch

    def __call__(self, batch: TensorDictBase) -> TensorDictBase:
        """Return the next replay-buffer sampled minibatch for PPO loss updates."""
        if self.stepper.stopped_for_kl or self.stepper.stopped_for_nonfinite:
            raise StopIteration
        if self._buffer is None:
            self.reset_epoch(batch)
        if self._buffer is None:
            raise RuntimeError("PPO replay buffer was not initialized.")
        return self._buffer.sample().exclude("index")

    def state_dict(self) -> dict[str, object]:
        """Return Trainer-checkpointable sampler state."""
        return {}

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        """Restore Trainer-checkpointable sampler state."""
        return

    def _get_buffer(self, storage_size: int) -> TensorDictReplayBuffer:
        if self._buffer is None or self._storage_size != storage_size:
            self._buffer = TensorDictReplayBuffer(
                storage=LazyTensorStorage(storage_size, device=self.device),
                sampler=SamplerWithoutReplacement(drop_last=False, shuffle=True),
                batch_size=self.minibatch_size,
            )
            self._storage_size = storage_size
        return self._buffer


@dataclass
class TrainerCheckpointSaver:
    """Save finite Trainer checkpoints without overwriting the last good snapshot."""

    trainer: Trainer
    checkpoint_path: Path
    checkpoint_every_updates: int | None
    updates: int
    dist_info: DistInfo
    on_checkpoint_saved: CheckpointSavedCallback | None = None
    write_checkpoint: bool = True
    update: int = 0

    def __call__(
        self,
        optim_steps: int,
        loss_values: TensorDictBase | None,
    ) -> None:
        self.update += 1
        if not _should_save_checkpoint(
            update=self.update,
            updates=self.updates,
            checkpoint_every_updates=self.checkpoint_every_updates,
        ):
            return

        state = self.trainer.state_dict()
        local_finite = _state_dict_finite(state)
        local_flag = torch.tensor(
            1.0 if local_finite else 0.0,
            device=_checkpoint_flag_device(state),
        )
        global_flag = allreduce_sum(local_flag)
        if float(global_flag.item()) != float(self.dist_info.world_size):
            if self.dist_info.rank == 0:
                print(
                    f"skipping checkpoint at update={self.update:04d}: "
                    "non-finite trainer state detected",
                )
            return

        if not self.write_checkpoint:
            return

        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        update_checkpoint_path = self._update_checkpoint_path(self.update)
        torch.save(state, self.checkpoint_path)
        torch.save(state, update_checkpoint_path)
        if self.on_checkpoint_saved is not None:
            self.on_checkpoint_saved(
                state,
                self.checkpoint_path,
                update_checkpoint_path,
                self.update,
            )

    def _update_checkpoint_path(self, update: int) -> Path:
        return self.checkpoint_path.with_name(
            f"{self.checkpoint_path.stem}_update_{update:06d}"
            f"{self.checkpoint_path.suffix}"
        )


def _should_save_checkpoint(
    *,
    update: int,
    updates: int,
    checkpoint_every_updates: int | None,
) -> bool:
    if update == updates:
        return True
    return (
        checkpoint_every_updates is not None
        and checkpoint_every_updates > 0
        and update % checkpoint_every_updates == 0
    )


def _loss_values_finite(loss_values: TensorDictBase) -> torch.Tensor:
    finite = loss_values["loss_objective"].new_tensor(1.0)
    for value in loss_values.values():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            finite = finite * torch.isfinite(value.detach()).all().to(dtype=finite.dtype)
    return finite


def _gradients_finite(
    params: Iterable[nn.Parameter],
    device: torch.device,
) -> torch.Tensor:
    finite = torch.ones((), device=device)
    for param in params:
        grad = param.grad
        if grad is not None:
            finite = finite * torch.isfinite(grad.detach()).all().to(dtype=finite.dtype)
    return finite


def _any_rank_nonfinite(local_finite: torch.Tensor) -> bool:
    global_finite = allreduce_sum(local_finite.detach())
    return float(global_finite.item()) < float(get_dist_info().world_size)


def _clamp_log_std_params(
    params: Iterable[nn.Parameter],
    *,
    log_std_min: float | None,
    log_std_max: float | None,
) -> None:
    min_value = math.log(1e-4) if log_std_min is None else float(log_std_min)
    max_value = None if log_std_max is None else float(log_std_max)
    with torch.no_grad():
        for param in params:
            if max_value is None:
                param.clamp_(min=min_value)
            else:
                param.clamp_(min=min_value, max=max_value)


def _state_dict_finite(state: object) -> bool:
    if isinstance(state, dict):
        return all(_state_dict_finite(value) for value in state.values())
    if isinstance(state, torch.Tensor) and state.is_floating_point():
        return bool(torch.isfinite(state).all())
    return True


def _checkpoint_flag_device(state: object) -> torch.device:
    if isinstance(state, dict):
        for value in state.values():
            device = _checkpoint_flag_device(value)
            if device.type != "cpu":
                return device
    if isinstance(state, torch.Tensor):
        return state.device
    return torch.device("cpu")


@dataclass
class _CompletedEpisodeStats:
    count: torch.Tensor
    return_sum: torch.Tensor
    raw_return_sum: torch.Tensor
    length_sum: torch.Tensor


@dataclass
class PPOTrainerMetrics:
    """Compute PPO metrics for TorchRL Trainer logging hooks."""

    dist_info: DistInfo
    log_every_updates: int | None
    updates: int
    stepper: TargetKLPPOOptimizationStepper
    logger: Logger | None = None
    update: int = 0
    mean_reward: torch.Tensor | None = None
    total_reward: torch.Tensor | None = None
    mean_raw_reward: torch.Tensor | None = None
    total_raw_reward: torch.Tensor | None = None
    _episode_return: torch.Tensor | None = None
    _episode_raw_return: torch.Tensor | None = None
    _episode_length: torch.Tensor | None = None
    _completed_count: torch.Tensor | None = None
    _completed_return_sum: torch.Tensor | None = None
    _completed_raw_return_sum: torch.Tensor | None = None
    _completed_length_sum: torch.Tensor | None = None

    def record_rollout(self, batch: TensorDictBase) -> None:
        """Capture rollout reward statistics before PPO optimization begins."""
        self.update += 1
        reward = batch["next", "reward"]
        raw_reward = (
            batch["next", "raw_reward"]
            if ("next", "raw_reward") in batch.keys(True, True)
            else reward
        )
        self.mean_reward = reward.mean()
        self.total_reward = reward.sum()
        self.mean_raw_reward = raw_reward.mean()
        self.total_raw_reward = raw_reward.sum()
        self._record_episode_stats(
            reward=reward,
            raw_reward=raw_reward,
            done=batch["next", "done"],
        )

    def log_update(
        self,
        optim_steps: int,
        loss_values: TensorDictBase | None,
    ) -> dict[str, float] | None:
        """Return reduced PPO metrics after Trainer finishes a rollout update."""
        if (
            loss_values is None
            or self.mean_reward is None
            or self.total_reward is None
            or self.mean_raw_reward is None
            or self.total_raw_reward is None
            or not _should_log(
                update=self.update,
                updates=self.updates,
                log_every_updates=self.log_every_updates,
            )
        ):
            return
        metrics = _update_metrics(
            loss_values=loss_values,
            mean_reward=self.mean_reward,
            total_reward=self.total_reward,
            mean_raw_reward=self.mean_raw_reward,
            total_raw_reward=self.total_raw_reward,
            episode_stats=self._completed_episode_stats(),
            optimizer_steps=self.stepper.optimizer_steps,
            stopped_for_kl=self.stepper.stopped_for_kl,
            stopped_for_nonfinite=getattr(
                self.stepper,
                "stopped_for_nonfinite",
                False,
            ),
            dist_info=self.dist_info,
        )
        self._reset_completed_episode_stats()
        if metrics is None:
            return None
        _add_log_std_metrics(metrics, getattr(self.stepper, "log_std_params", []))
        episode_info = ""
        if "episode/mean_raw_return" in metrics:
            episode_info = (
                f" ep={metrics['episode/count']:.0f} "
                f"ret={metrics['episode/mean_raw_return']:.1f}"
            )
        nonfinite_info = " nonfinite_stop" if metrics["ppo/nonfinite_stop"] else ""
        print(
            f"update={self.update:04d} "
            f"mean_reward={metrics['reward/mean']:.2f} "
            f"total_reward={metrics['reward/total']:.2f} "
            f"kl={metrics['ppo/kl_approx']:.4f} "
            f"steps={metrics['ppo/optimizer_steps']:.0f}"
            f"{episode_info}"
            f"{nonfinite_info}",
        )
        if self.logger is not None:
            self.logger.log_metrics(metrics, step=self.update)
        return metrics

    def _record_episode_stats(
        self,
        *,
        reward: torch.Tensor,
        raw_reward: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        reward_seq = _as_env_time_matrix(reward)
        raw_reward_seq = _as_env_time_matrix(raw_reward)
        done_seq = _as_env_time_matrix(done).to(dtype=torch.bool)
        if reward_seq.shape != raw_reward_seq.shape or reward_seq.shape != done_seq.shape:
            raise ValueError("reward, raw_reward, and done must have matching rollout shapes.")

        num_envs = reward_seq.shape[0]
        self._ensure_episode_buffers(
            num_envs=num_envs,
            device=reward_seq.device,
            dtype=reward_seq.dtype,
        )
        assert self._episode_return is not None
        assert self._episode_raw_return is not None
        assert self._episode_length is not None
        assert self._completed_count is not None
        assert self._completed_return_sum is not None
        assert self._completed_raw_return_sum is not None
        assert self._completed_length_sum is not None

        for step in range(reward_seq.shape[1]):
            self._episode_return += reward_seq[:, step]
            self._episode_raw_return += raw_reward_seq[:, step]
            self._episode_length += 1.0
            done_f = done_seq[:, step].to(dtype=reward_seq.dtype)
            self._completed_count += done_f.sum()
            self._completed_return_sum += (self._episode_return * done_f).sum()
            self._completed_raw_return_sum += (
                self._episode_raw_return * done_f
            ).sum()
            self._completed_length_sum += (self._episode_length * done_f).sum()
            keep = 1.0 - done_f
            self._episode_return *= keep
            self._episode_raw_return *= keep
            self._episode_length *= keep

    def _ensure_episode_buffers(
        self,
        *,
        num_envs: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if (
            self._episode_return is not None
            and self._episode_return.shape == (num_envs,)
            and self._episode_return.device == device
            and self._episode_return.dtype == dtype
        ):
            return
        self._episode_return = torch.zeros(num_envs, device=device, dtype=dtype)
        self._episode_raw_return = torch.zeros(num_envs, device=device, dtype=dtype)
        self._episode_length = torch.zeros(num_envs, device=device, dtype=dtype)
        self._reset_completed_episode_stats(device=device, dtype=dtype)

    def _completed_episode_stats(self) -> _CompletedEpisodeStats | None:
        if self._completed_count is None:
            return None
        return _CompletedEpisodeStats(
            count=self._completed_count,
            return_sum=self._completed_return_sum,
            raw_return_sum=self._completed_raw_return_sum,
            length_sum=self._completed_length_sum,
        )

    def _reset_completed_episode_stats(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if device is None:
            if self._completed_count is None:
                return
            device = self._completed_count.device
            dtype = self._completed_count.dtype
        if dtype is None:
            dtype = torch.float32
        self._completed_count = torch.zeros((), device=device, dtype=dtype)
        self._completed_return_sum = torch.zeros((), device=device, dtype=dtype)
        self._completed_raw_return_sum = torch.zeros((), device=device, dtype=dtype)
        self._completed_length_sum = torch.zeros((), device=device, dtype=dtype)


def _should_log(*, update: int, updates: int, log_every_updates: int | None) -> bool:
    if log_every_updates is None or log_every_updates <= 0:
        return update == updates
    return update % log_every_updates == 0 or update == updates


def _as_env_time_matrix(tensor: torch.Tensor) -> torch.Tensor:
    """View a rollout tensor as ``(num_envs, time)`` for episode accounting."""
    if tensor.ndim > 0 and tensor.shape[-1] == 1:
        tensor = tensor.squeeze(-1)
    if tensor.ndim == 0:
        return tensor.reshape(1, 1)
    if tensor.ndim == 1:
        return tensor.reshape(1, -1)
    return tensor.reshape(-1, tensor.shape[-1])


def _add_log_std_metrics(
    metrics: dict[str, float],
    params: Iterable[nn.Parameter],
) -> None:
    tensors = [param.detach().float().reshape(-1) for param in params]
    if not tensors:
        return
    log_std = torch.cat(tensors)
    metrics.update(
        {
            "policy/log_std_mean": float(log_std.mean().item()),
            "policy/log_std_min": float(log_std.min().item()),
            "policy/log_std_max": float(log_std.max().item()),
        }
    )


def _update_metrics(
    *,
    loss_values: TensorDictBase,
    mean_reward: torch.Tensor,
    total_reward: torch.Tensor,
    mean_raw_reward: torch.Tensor,
    total_raw_reward: torch.Tensor,
    episode_stats: _CompletedEpisodeStats | None,
    optimizer_steps: int,
    stopped_for_kl: bool,
    stopped_for_nonfinite: bool,
    dist_info: DistInfo,
) -> dict[str, float] | None:
    metric_tensor = torch.stack(
        [
            loss_values["loss_objective"].detach(),
            loss_values["loss_critic"].detach(),
            loss_values["loss_entropy"].detach(),
            mean_reward.detach(),
            mean_raw_reward.detach(),
            _loss_metric(loss_values, "kl_approx"),
            _loss_metric(loss_values, "clip_fraction"),
            mean_reward.new_tensor(float(optimizer_steps)),
            mean_reward.new_tensor(float(stopped_for_kl)),
            mean_reward.new_tensor(float(stopped_for_nonfinite)),
        ]
    )
    metric_tensor = allreduce_mean(metric_tensor)
    total_reward = allreduce_sum(total_reward.detach())
    total_raw_reward = allreduce_sum(total_raw_reward.detach())
    episode_tensor = None
    if episode_stats is not None:
        episode_tensor = torch.stack(
            [
                episode_stats.count.detach(),
                episode_stats.return_sum.detach(),
                episode_stats.raw_return_sum.detach(),
                episode_stats.length_sum.detach(),
            ]
        )
        episode_tensor = allreduce_sum(episode_tensor)
    if dist_info.rank != 0:
        return None

    metrics = {
        "loss/objective": float(metric_tensor[0].item()),
        "loss/critic": float(metric_tensor[1].item()),
        "loss/entropy": float(metric_tensor[2].item()),
        "reward/mean": float(metric_tensor[3].item()),
        "reward/total": float(total_reward.item()),
        "reward/raw_mean": float(metric_tensor[4].item()),
        "reward/raw_total": float(total_raw_reward.item()),
        "ppo/kl_approx": float(metric_tensor[5].item()),
        "ppo/clip_fraction": float(metric_tensor[6].item()),
        "ppo/optimizer_steps": float(metric_tensor[7].item()),
        "ppo/kl_stop": float(metric_tensor[8].item()),
        "ppo/nonfinite_stop": float(metric_tensor[9].item()),
    }
    if episode_tensor is not None:
        episode_count = episode_tensor[0]
        if float(episode_count.item()) > 0.0:
            metrics.update(
                {
                    "episode/count": float(episode_count.item()),
                    "episode/mean_return": float(
                        (episode_tensor[1] / episode_count).item()
                    ),
                    "episode/mean_raw_return": float(
                        (episode_tensor[2] / episode_count).item()
                    ),
                    "episode/mean_length": float(
                        (episode_tensor[3] / episode_count).item()
                    ),
                }
            )
    return metrics


def _loss_metric(loss_values: TensorDictBase, key: str) -> torch.Tensor:
    if key in loss_values:
        return loss_values[key].detach()
    return loss_values["loss_objective"].detach().new_zeros(())


__all__ = [
    "PPOReplayBufferSampler",
    "PPOTrainerMetrics",
    "TargetKLPPOOptimizationStepper",
    "TrainerCheckpointSaver",
    "make_ppo_training_stack",
]
