"""PPO training loop for centralized MLP inventory control.

Collects GPU-resident rollouts from :class:`InventoryVecEnv`, computes GAE
advantages, and performs clipped PPO updates.  All tensors stay on device —
no ``.cpu()`` or ``.numpy()`` during rollout collection or gradient updates.

Configuration is driven by ``configs/training/ppo_small.yaml``.

Usage
-----
::

    trainer = PPOTrainer(env=env, policy=policy, config=config, device="cuda:0")
    metrics = trainer.train()

References: ``docs/training_rules.md`` for PPO integration rules, logging,
and reproducibility requirements.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from inventory_lab.distributed import (
    DistInfo,
    allreduce_mean,
    allreduce_sum,
    broadcast_object,
    get_dist_info,
)
from inventory_lab.distributed import (
    barrier as dist_barrier,
)
from inventory_lab.envs.vec_env import InventoryVecEnv
from inventory_lab.policies.mlp_policy import MLPPolicy
from inventory_lab.training.rollout_buffer import RolloutBuffer, RunningMeanStd

if TYPE_CHECKING:
    from inventory_lab.tracking.tracker import CompositeTracker

logger = logging.getLogger(__name__)


def _mem_debug_enabled() -> bool:
    return os.environ.get("INVENTORY_LAB_MEM_DEBUG", "0") not in ("0", "", "false", "False")


def _disable_compile() -> bool:
    return os.environ.get("INVENTORY_LAB_DISABLE_COMPILE", "0") not in (
        "0",
        "",
        "false",
        "False",
    )


def _log_mem(tag: str, rank: int) -> None:
    """Log a one-line CUDA memory snapshot. Rank-0 only to avoid log spam.

    Use INVENTORY_LAB_MEM_DEBUG=1 to enable. Tag identifies the call site so
    we can correlate growth between checkpoints (env build, policy build,
    after first rollout, after first update, etc.).
    """
    if not _mem_debug_enabled() or rank != 0 or not torch.cuda.is_available():
        return
    dev = torch.cuda.current_device()
    alloc = torch.cuda.memory_allocated(dev) / 1024**3
    reserved = torch.cuda.memory_reserved(dev) / 1024**3
    max_alloc = torch.cuda.max_memory_allocated(dev) / 1024**3
    max_reserved = torch.cuda.max_memory_reserved(dev) / 1024**3
    logger.info(
        "[mem] %s: allocated=%.2f GiB reserved=%.2f GiB "
        "peak_allocated=%.2f GiB peak_reserved=%.2f GiB",
        tag,
        alloc,
        reserved,
        max_alloc,
        max_reserved,
    )


def _start_memory_history(rank: int) -> None:
    """Start recording the allocator history for later snapshot dumping.

    Only rank 0 records to avoid 8x snapshot files. Snapshot is dumped via
    `_dump_memory_snapshot` and viewable at https://pytorch.org/memory_viz.
    """
    if not _mem_debug_enabled() or rank != 0 or not torch.cuda.is_available():
        return
    try:
        torch.cuda.memory._record_memory_history(max_entries=100_000)
        logger.info("[mem] recording allocator history (rank 0)")
    except (RuntimeError, AttributeError) as e:
        logger.warning("[mem] could not start memory history: %s", e)


def _dump_memory_snapshot(tag: str, rank: int, output_dir: Path | None = None) -> None:
    if not _mem_debug_enabled() or rank != 0 or not torch.cuda.is_available():
        return
    out = output_dir if output_dir is not None else Path.cwd()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"memory_snapshot_{tag}.pickle"
    try:
        torch.cuda.memory._dump_snapshot(str(path))
        logger.info("[mem] dumped snapshot to %s", path)
    except (RuntimeError, AttributeError) as e:
        logger.warning("[mem] could not dump memory snapshot: %s", e)


# ---------------------------------------------------------------------------
# Config dataclass (mirrors ppo_small.yaml structure)
# ---------------------------------------------------------------------------


@dataclass
class PPOConfig:
    """PPO training configuration.

    Mirrors the structure of ``configs/training/ppo_small.yaml``.
    """

    # Algorithm
    total_steps: int = 1_000_000
    rollout_length: int = 256
    minibatch_size: int = 8192
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    log_std_min: float = -2.0
    log_std_max: float = 2.0
    # Per-batch early-stop on the inner SGD loop. When the running mean of
    # Schulman's approx_kl across the rollout's minibatches exceeds
    # 1.5 * target_kl, the remaining minibatches (and any further epochs)
    # are skipped. None disables the check. Acts as a dynamic cap on
    # grad-steps/rollout when the policy gradient sharpens late in training.
    target_kl: float | None = None
    normalize_advantages: bool = True
    # Default off so PPO optimizes the raw r = -c MDP reward (docs/math_appendix.md A.6 / A.8)
    # by default. Opt in explicitly via config when reward scaling is needed.
    normalize_rewards: bool = False
    normalize_observations: bool = True
    # When normalize_rewards is True, the per-step reward is divided by the
    # running std of returns and then clamped to [-reward_clip, +reward_clip]
    # before being inserted into the rollout buffer for GAE / loss
    # computation. Raw env reward (r = -c, per docs/math_appendix.md A.6) is
    # always preserved on self._ep_raw_return for logging. Set
    # normalize_rewards=False to optimize the raw reward directly.
    reward_clip: float = 10.0

    # Optimizer
    lr: float = 3e-4
    lr_schedule: str = "linear"  # "linear" (decay to 0) or "constant"
    eps: float = 1e-8

    # Runtime
    device: str = "cuda:0"
    mixed_precision: bool = False
    checkpoint_every_updates: int = 50
    log_every_updates: int = 10
    eval_every_updates: int = 0  # 0 = disabled
    eval_episodes: int = 10
    early_stop_patience: int = 0  # 0 = disabled; eval cycles without improvement
    checkpoint_dir: str | None = None
    seed: int = 42

    @classmethod
    def from_training_config(
        cls,
        training: Any,
        *,
        device: str,
        seed: int,
        checkpoint_dir: str | None = None,
        **overrides: Any,
    ) -> PPOConfig:
        """Build a PPOConfig from a validated TrainingConfig pydantic block.

        This is the single source of truth for translating an experiment's
        ``training`` Pydantic block (as defined in
        :mod:`inventory_lab.config.training`) into a runtime ``PPOConfig``.
        Both ``run_train`` (CLI) and ``ppo_trainable`` (Ray Tune) must
        delegate to this method so that Tune trials cannot diverge from CLI
        runs through silently-omitted fields.

        Parameters
        ----------
        training:
            Validated ``TrainingConfig`` (sub-blocks: ``training``,
            ``optimizer``, ``runtime``, ``policy``).
        device:
            Torch device string (e.g. ``"cuda:0"``).
        seed:
            RNG seed (typically ``experiment.metadata.seed``).
        checkpoint_dir:
            Directory for trainer-managed checkpoints, or ``None`` (e.g.
            when Ray Tune owns checkpointing).
        **overrides:
            Optional keyword overrides applied last (e.g.
            ``checkpoint_every_updates=0``, ``early_stop_patience=0`` in
            the Tune trainable).
        """
        t = training.training
        o = training.optimizer
        r = training.runtime
        kwargs: dict[str, Any] = dict(
            total_steps=t.total_steps,
            rollout_length=t.rollout_length,
            minibatch_size=t.minibatch_size,
            update_epochs=t.update_epochs,
            gamma=t.gamma,
            gae_lambda=t.gae_lambda,
            clip_ratio=t.clip_ratio,
            value_loss_coef=t.value_loss_coef,
            entropy_coef=t.entropy_coef,
            max_grad_norm=t.max_grad_norm if t.max_grad_norm is not None else cls.max_grad_norm,
            log_std_min=t.log_std_min if t.log_std_min is not None else cls.log_std_min,
            log_std_max=t.log_std_max if t.log_std_max is not None else cls.log_std_max,
            target_kl=t.target_kl if t.target_kl is not None else cls.target_kl,
            normalize_advantages=(
                t.normalize_advantages
                if t.normalize_advantages is not None
                else cls.normalize_advantages
            ),
            normalize_rewards=(
                t.normalize_rewards if t.normalize_rewards is not None else cls.normalize_rewards
            ),
            normalize_observations=(
                t.normalize_observations
                if t.normalize_observations is not None
                else cls.normalize_observations
            ),
            lr=o.lr,
            lr_schedule=o.lr_schedule or cls.lr_schedule,
            eps=o.eps if o.eps is not None else cls.eps,
            device=device,
            mixed_precision=(
                r.mixed_precision
                if (r is not None and r.mixed_precision is not None)
                else cls.mixed_precision
            ),
            checkpoint_dir=checkpoint_dir,
            checkpoint_every_updates=(
                r.checkpoint_every_updates
                if (r is not None and r.checkpoint_every_updates is not None)
                else cls.checkpoint_every_updates
            ),
            log_every_updates=(
                r.log_every_updates
                if (r is not None and r.log_every_updates is not None)
                else cls.log_every_updates
            ),
            eval_every_updates=(
                r.eval_every_updates
                if (r is not None and r.eval_every_updates is not None)
                else cls.eval_every_updates
            ),
            eval_episodes=(
                r.eval_episodes
                if (r is not None and r.eval_episodes is not None)
                else cls.eval_episodes
            ),
            early_stop_patience=(
                r.early_stop_patience
                if (r is not None and r.early_stop_patience is not None)
                else cls.early_stop_patience
            ),
            seed=seed,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, raw: dict[str, Any]) -> PPOConfig:
        """Construct from a parsed YAML dict (ppo_small.yaml layout)."""
        t = raw.get("training", {})
        o = raw.get("optimizer", {})
        r = raw.get("runtime", {})
        return cls(
            total_steps=t.get("total_steps", cls.total_steps),
            rollout_length=t.get("rollout_length", cls.rollout_length),
            minibatch_size=t.get("minibatch_size", cls.minibatch_size),
            update_epochs=t.get("update_epochs", cls.update_epochs),
            gamma=t.get("gamma", cls.gamma),
            gae_lambda=t.get("gae_lambda", cls.gae_lambda),
            clip_ratio=t.get("clip_ratio", cls.clip_ratio),
            value_loss_coef=t.get("value_loss_coef", cls.value_loss_coef),
            entropy_coef=t.get("entropy_coef", cls.entropy_coef),
            max_grad_norm=t.get("max_grad_norm", cls.max_grad_norm),
            log_std_min=t.get("log_std_min", cls.log_std_min),
            log_std_max=t.get("log_std_max", cls.log_std_max),
            target_kl=t.get("target_kl", cls.target_kl),
            normalize_advantages=t.get("normalize_advantages", cls.normalize_advantages),
            normalize_rewards=t.get("normalize_rewards", cls.normalize_rewards),
            normalize_observations=t.get("normalize_observations", cls.normalize_observations),
            reward_clip=t.get("reward_clip", cls.reward_clip),
            lr=o.get("lr", cls.lr),
            lr_schedule=o.get("lr_schedule", cls.lr_schedule),
            eps=o.get("eps", cls.eps),
            device=r.get("device", cls.device),
            mixed_precision=r.get("mixed_precision", cls.mixed_precision),
            checkpoint_every_updates=r.get(
                "checkpoint_every_updates", cls.checkpoint_every_updates
            ),
            log_every_updates=r.get("log_every_updates", cls.log_every_updates),
            eval_every_updates=r.get("eval_every_updates", cls.eval_every_updates),
            eval_episodes=r.get("eval_episodes", cls.eval_episodes),
            early_stop_patience=r.get("early_stop_patience", cls.early_stop_patience),
            seed=t.get("seed", cls.seed),
            checkpoint_dir=r.get("checkpoint_dir", cls.checkpoint_dir),
        )


# ---------------------------------------------------------------------------
# Metrics container
# ---------------------------------------------------------------------------


@dataclass
class TrainMetrics:
    """Accumulated metrics from a training run."""

    update_metrics: list[dict[str, float]] = field(default_factory=list)
    total_env_steps: int = 0
    total_updates: int = 0
    wall_time_seconds: float = 0.0
    throughput_steps_per_sec: float = 0.0
    early_stopped: bool = False


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------


class _DDPPolicyAdapter(nn.Module):
    """DDP-facing policy wrapper that includes ``log_std`` in forward output."""

    def __init__(self, policy: MLPPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        action_mean, value = self.policy(obs)
        log_std = self.policy.log_std.expand_as(action_mean)
        return action_mean, value, log_std


class PPOTrainer:
    """End-to-end PPO trainer for the inventory simulator.

    Parameters
    ----------
    env:
        Vectorized inventory environment.
    policy:
        Centralized MLP policy (already on device).
    config:
        PPO configuration.
    """

    def __init__(
        self,
        env: InventoryVecEnv,
        policy: MLPPolicy,
        config: PPOConfig,
        tracker: CompositeTracker | None = None,
        eval_env: InventoryVecEnv | None = None,
        dist_info: DistInfo | None = None,
    ) -> None:
        self.env = env
        self.eval_env = eval_env
        self.config = config
        self.device = torch.device(config.device)
        self._tracker = tracker
        self._dist_info = dist_info if dist_info is not None else get_dist_info()

        # Keep reference to the original (uncompiled) module for checkpointing
        # and direct parameter access (log_std clamping).
        self._raw_policy = policy

        self._policy_returns_log_std = False
        policy_module: nn.Module = policy
        if self._dist_info.is_distributed:
            policy_module = DDP(
                _DDPPolicyAdapter(policy),
                device_ids=[self._dist_info.local_rank],
                output_device=self._dist_info.local_rank,
            )
            self._policy_returns_log_std = True

        _start_memory_history(self._dist_info.rank)
        _log_mem("before_compile", self._dist_info.rank)

        # Compile the policy for fused kernels and reduced launch overhead.
        # mode="reduce-overhead" uses CUDA graphs internally, minimizing
        # the Python dispatch latency that dominates small-kernel workloads.
        # INVENTORY_LAB_DISABLE_COMPILE=1 bypasses compilation entirely; useful
        # for diagnosing whether the CUDA graphs private pool is contributing
        # to peak memory at large obs_dim.
        self.policy: nn.Module
        if self.device.type == "cuda" and not _disable_compile():
            self.policy = torch.compile(policy_module, mode="reduce-overhead")  # type: ignore[assignment]
        elif _disable_compile():
            logger.info("torch.compile disabled via INVENTORY_LAB_DISABLE_COMPILE")
            self.policy = policy_module
        else:
            self.policy = policy_module

        _log_mem("after_compile", self._dist_info.rank)

        # Optimizer and LR schedule (use raw policy for parameter access)
        self.optimizer = torch.optim.Adam(
            self._raw_policy.parameters(), lr=config.lr, eps=config.eps
        )
        self._lr_schedule = config.lr_schedule
        self._initial_lr = config.lr
        self._minibatch_size = config.minibatch_size
        if self._dist_info.is_distributed:
            if config.minibatch_size < self._dist_info.world_size:
                raise ValueError(
                    "training.minibatch_size must be at least WORLD_SIZE under DDP "
                    f"(got {config.minibatch_size} for world_size="
                    f"{self._dist_info.world_size})."
                )
            if config.minibatch_size % self._dist_info.world_size != 0:
                raise ValueError(
                    "training.minibatch_size must be divisible by WORLD_SIZE under "
                    f"DDP (got {config.minibatch_size} for world_size="
                    f"{self._dist_info.world_size})."
                )
            self._minibatch_size = config.minibatch_size // self._dist_info.world_size

        # Rollout buffer
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        assert obs_shape is not None, "observation_space.shape must not be None"
        assert act_shape is not None, "action_space.shape must not be None"
        self.buffer = RolloutBuffer(
            num_envs=env.num_envs,
            rollout_length=config.rollout_length,
            obs_dim=obs_shape[-1],
            action_dim=act_shape[-1],
            device=config.device,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        self._action_dim = int(act_shape[-1])

        # RNG for minibatch shuffling
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(config.seed)

        # Observation normalization (per-feature running mean/std)
        self.obs_normalizer: RunningMeanStd | None = None
        if config.normalize_observations:
            self.obs_normalizer = RunningMeanStd(
                shape=(obs_shape[-1],), device=config.device, dist_info=self._dist_info
            )

        # Reward normalization (scalar running mean/std)
        self.reward_normalizer: RunningMeanStd | None = None
        if config.normalize_rewards:
            self.reward_normalizer = RunningMeanStd(device=config.device, dist_info=self._dist_info)

        # Per-environment episode accumulators (persist across rollouts)
        self._ep_return = torch.zeros(env.num_envs, device=self.device)
        self._ep_raw_return = torch.zeros(env.num_envs, device=self.device)
        self._ep_length = torch.zeros(env.num_envs, dtype=torch.int64, device=self.device)

        # Completed-episode logs (drained each update).
        # Stored as on-device tensors to avoid host-device sync in the
        # collection hot path; transferred to CPU when computing metrics.
        self._completed_returns: list[Tensor] = []
        self._completed_raw_returns: list[Tensor] = []
        self._completed_lengths: list[Tensor] = []
        self._completed_kpis: list[dict[str, Tensor | int]] = []

    # ------------------------------------------------------------------
    # Learning rate schedule
    # ------------------------------------------------------------------

    def _update_lr(self, update: int, num_updates: int) -> float:
        """Apply learning rate schedule and return current LR.

        For ``"linear"``, decays from ``initial_lr`` to 0 over training.
        For ``"constant"``, returns ``initial_lr`` unchanged.
        """
        if self._lr_schedule == "linear":
            frac = 1.0 - (update - 1) / max(num_updates, 1)
            lr = self._initial_lr * frac
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr
            return lr
        return self._initial_lr

    # ------------------------------------------------------------------
    # Policy helpers
    # ------------------------------------------------------------------

    def _forward_policy(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run the policy module and return mean, value, expanded log_std."""
        out = self.policy(obs)
        if self._policy_returns_log_std:
            return cast(tuple[Tensor, Tensor, Tensor], out)
        action_mean, value = cast(tuple[Tensor, Tensor], out)
        log_std = self._raw_policy.log_std.expand_as(action_mean)
        return action_mean, value, log_std

    def _get_action_distribution(self, obs: Tensor) -> tuple[torch.distributions.Normal, Tensor]:
        """Build the diagonal Gaussian action distribution from policy output."""
        action_mean, value, log_std = self._forward_policy(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(action_mean, std)  # type: ignore[no-untyped-call]
        return dist, value

    # ------------------------------------------------------------------
    # Observation normalization
    # ------------------------------------------------------------------

    def _normalize_obs(self, obs: Tensor, *, update_stats: bool = True) -> Tensor:
        """Optionally update obs running stats and return normalized observations.

        Parameters
        ----------
        obs:
            Raw observation tensor, shape (B, obs_dim).
        update_stats:
            If True (default), update running mean/var with this batch.
            Set to False during evaluation to normalize without changing
            learned statistics.

        If observation normalization is disabled, returns ``obs`` unchanged.
        """
        if self.obs_normalizer is None:
            return obs
        if update_stats:
            self.obs_normalizer.update(obs)
        return self.obs_normalizer.normalize(obs).clamp(-10.0, 10.0)

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def collect_rollout(self, obs: Tensor) -> Tensor:
        """Collect one rollout of ``rollout_length`` steps.

        Parameters
        ----------
        obs:
            Current observation, shape (B, obs_dim), on device.

        Returns
        -------
        next_obs:
            Observation after the last step, shape (B, obs_dim).
        """
        self.buffer.reset()
        self.policy.eval()

        with torch.no_grad():
            for _ in range(self.config.rollout_length):
                # Observation normalization
                policy_obs = self._normalize_obs(obs)

                dist, value = self._get_action_distribution(policy_obs)
                action = dist.sample()  # type: ignore[no-untyped-call]
                log_prob = dist.log_prob(action).sum(dim=-1)  # type: ignore[no-untyped-call]

                next_obs, reward, terminated, _truncated, info = self.env.step(action)

                # Accumulate raw (pre-normalization) episode returns
                self._ep_raw_return += reward
                self._ep_length += 1

                # Reward normalization: update running stats and normalize
                normalized_reward = reward
                if self.reward_normalizer is not None:
                    self.reward_normalizer.update(reward)
                    normalized_reward = self.reward_normalizer.normalize(reward)
                    clip = self.config.reward_clip
                    normalized_reward = normalized_reward.clamp(-clip, clip)

                self._ep_return += normalized_reward

                self.buffer.insert(
                    obs=policy_obs,
                    action=action,
                    log_prob=log_prob,
                    reward=normalized_reward,
                    value=value.squeeze(-1),  # (B,1) -> (B,)
                    done=terminated,
                )

                # Log completed episodes and reset their accumulators.
                # Unconditional: indexing with the bool mask is a zero-cost
                # no-op on GPU when no envs are done, avoiding the host-device
                # sync that terminated.any() would force every step.
                self._completed_returns.append(self._ep_return[terminated].clone())
                self._completed_raw_returns.append(self._ep_raw_return[terminated].clone())
                self._completed_lengths.append(self._ep_length[terminated].clone())
                # Reset accumulators for done envs
                self._ep_return[terminated] = 0.0
                self._ep_raw_return[terminated] = 0.0
                self._ep_length[terminated] = 0

                # Collect simulator KPIs per done env using the fixed-shape
                # done_mask/KPI contract from InventoryVecEnv.
                if "kpis" in info:
                    kpis = info["kpis"]
                    done_mask = info["done_mask"].to(dtype=torch.float32)
                    n_done = done_mask.sum()
                    denom = n_done.clamp(min=1.0)
                    summary: dict[str, Tensor | int] = {}
                    for key in (
                        "total_cost",
                        "fill_rate",
                        "service_level",
                        "holding_cost",
                    ):
                        if key in kpis:
                            summary[key] = (kpis[key] * done_mask).sum() / denom
                    summary["_n_done"] = n_done
                    self._completed_kpis.append(summary)

                obs = next_obs

            # Bootstrap value for GAE (use normalized obs)
            _, next_value, _ = self._forward_policy(self._normalize_obs(obs))
            self.buffer.compute_gae(next_value.squeeze(-1))

        return obs

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def update(self) -> dict[str, float]:
        """Perform one PPO update (multiple epochs over the rollout buffer).

        Returns
        -------
        Dictionary of aggregated metrics for this update.
        """
        self.policy.train()
        use_amp = self.config.mixed_precision and self.device.type == "cuda"

        total_policy_loss_t = torch.zeros(1, device=self.device)
        total_value_loss_t = torch.zeros(1, device=self.device)
        total_entropy_t = torch.zeros(1, device=self.device)
        total_approx_kl_t = torch.zeros(1, device=self.device)
        total_clip_frac_t = torch.zeros(1, device=self.device)
        num_batches = 0
        early_stopped = False
        # Threshold uses the standard 1.5x multiplier on target_kl (Schulman
        # PPO heuristic). None disables the check.
        kl_threshold = 1.5 * self.config.target_kl if self.config.target_kl is not None else None

        for _epoch in range(self.config.update_epochs):
            if early_stopped:
                break
            batches = self.buffer.get_batches(self._minibatch_size, generator=self._generator)
            for batch in batches:
                obs = batch["obs"]
                actions = batch["actions"]
                old_log_probs = batch["old_log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]
                old_values = batch["old_values"]

                # Normalize advantages
                if self.config.normalize_advantages and advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Forward + loss under optional BF16 autocast.
                # BF16 has the same dynamic range as FP32 so GradScaler
                # is not needed.  Optimizer master weights stay FP32
                # automatically (standard AMP pattern).
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    # Forward pass
                    dist, values = self._get_action_distribution(obs)
                    values = values.squeeze(-1)
                    new_log_probs = dist.log_prob(actions).sum(dim=-1)  # type: ignore[no-untyped-call]
                    entropy = dist.entropy().sum(dim=-1).mean()  # type: ignore[no-untyped-call]

                    # Policy loss (clipped surrogate)
                    log_ratio = new_log_probs - old_log_probs
                    ratio = log_ratio.exp()
                    surr1 = ratio * advantages
                    surr2 = (
                        torch.clamp(
                            ratio,
                            1.0 - self.config.clip_ratio,
                            1.0 + self.config.clip_ratio,
                        )
                        * advantages
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Value loss (clipped)
                    value_pred_clipped = old_values + torch.clamp(
                        values - old_values,
                        -self.config.clip_ratio,
                        self.config.clip_ratio,
                    )
                    value_loss_unclipped = (values - returns).pow(2)
                    value_loss_clipped = (value_pred_clipped - returns).pow(2)
                    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                    # Total loss
                    loss = (
                        policy_loss
                        + self.config.value_loss_coef * value_loss
                        - self.config.entropy_coef * entropy
                    )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                # Clamp log_std to prevent divergence (use raw policy for
                # direct parameter access through compiled wrapper)
                with torch.no_grad():
                    self._raw_policy.log_std.clamp_(
                        self.config.log_std_min, self.config.log_std_max
                    )

                # Accumulate metrics (detached)
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_frac = (ratio - 1.0).abs().gt(self.config.clip_ratio).float().mean()

                total_policy_loss_t += policy_loss.detach()
                total_value_loss_t += value_loss.detach()
                total_entropy_t += entropy.detach()
                total_approx_kl_t += approx_kl.detach()
                total_clip_frac_t += clip_frac.detach()
                num_batches += 1

                # KL early-stop. Check every minibatch during the first few
                # grad steps, then sync every 8 minibatches to amortize the
                # host-device transfer once the update is behaving normally.
                if kl_threshold is not None and (num_batches <= 8 or num_batches % 8 == 0):
                    running_kl_t = total_approx_kl_t / num_batches
                    running_kl_t = allreduce_mean(running_kl_t.detach())
                    running_kl = running_kl_t.item()
                    if running_kl > kl_threshold:
                        early_stopped = True
                        break

        n = max(num_batches, 1)
        # Explained variance
        with torch.no_grad():
            flat_values = self.buffer.values.reshape(-1)
            flat_returns = self.buffer.returns.reshape(-1)
            var_returns = flat_returns.var()
            if var_returns > 0:
                explained_var = 1.0 - (flat_returns - flat_values).var() / var_returns
            else:
                explained_var = torch.tensor(0.0, device=self.device)

        metric_t = torch.stack(
            [
                (total_policy_loss_t / n).squeeze(),
                (total_value_loss_t / n).squeeze(),
                (total_entropy_t / n).squeeze(),
                (total_approx_kl_t / n).squeeze(),
                (total_clip_frac_t / n).squeeze(),
                explained_var.reshape(()),
                self._raw_policy.log_std.detach().mean(),
                self._raw_policy.log_std.detach().min(),
                self._raw_policy.log_std.detach().max(),
                torch.tensor(float(early_stopped), device=self.device),
                torch.tensor(float(num_batches), device=self.device),
            ]
        )
        metric_t = allreduce_mean(metric_t).detach()
        action_dim = max(self._action_dim, 1)

        return {
            "policy_loss": float(metric_t[0]),
            "value_loss": float(metric_t[1]),
            "entropy": float(metric_t[2]),
            "entropy_per_dim": float(metric_t[2]) / action_dim,
            "approx_kl": float(metric_t[3]),
            "approx_kl_per_dim": float(metric_t[3]) / action_dim,
            "clip_fraction": float(metric_t[4]),
            "explained_variance": float(metric_t[5]),
            "log_std_mean": float(metric_t[6]),
            "log_std_min": float(metric_t[7]),
            "log_std_max": float(metric_t[8]),
            "kl_early_stop": float(metric_t[9]),
            "grad_steps": float(metric_t[10]),
        }

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: Path, update_step: int, env_steps: int) -> None:
        """Save policy, optimizer, RNG states, and metadata."""
        dist_info = getattr(self, "_dist_info", get_dist_info())
        if dist_info.is_distributed and dist_info.rank != 0:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        ckpt: dict[str, Any] = {
            "policy_state_dict": self._raw_policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "update_step": update_step,
            "env_steps": env_steps,
            "config": self.config,
        }
        if self.obs_normalizer is not None:
            ckpt["obs_normalizer"] = {
                "mean": self.obs_normalizer.mean,
                "var": self.obs_normalizer.var,
                "count": self.obs_normalizer.count,
            }
        if self.reward_normalizer is not None:
            ckpt["reward_normalizer"] = {
                "mean": self.reward_normalizer.mean,
                "var": self.reward_normalizer.var,
                "count": self.reward_normalizer.count,
            }
        # RNG states for reproducible resume
        ckpt["rng"] = {
            "minibatch_generator": self._generator.get_state(),
            "torch_cpu": torch.random.get_rng_state(),
        }
        if self.device.type == "cuda":
            ckpt["rng"]["torch_cuda"] = torch.cuda.get_rng_state(self.device)
        torch.save(ckpt, path)
        logger.info("Checkpoint saved: %s", path)
        # Phase 2: propagate the checkpoint to the experiment tracker
        # (e.g. MLflow artifacts).  CompositeTracker isolates per-backend
        # failures, so a misconfigured/unreachable MLflow server cannot
        # affect local-disk persistence above.
        if self._tracker is not None:
            self._tracker.log_artifact(path)
            # Phase 4: also log the policy as a Registry-compatible model
            # under a stable artifact path so ``inventory-lab register-policy``
            # and ``mlflow.pytorch.load_model("runs:/<id>/policy")`` can
            # consume it. Subsequent checkpoints overwrite ``policy/`` so
            # the run's registered model always reflects the latest weights;
            # the raw ``checkpoint_*.pt`` files preserve per-step history.
            extra_state: dict[str, Any] = {
                "obs_dim": self._raw_policy.obs_dim,
                "action_dim": self._raw_policy.action_dim,
                "log_std": self._raw_policy.log_std.detach().cpu(),
            }
            if self.obs_normalizer is not None:
                extra_state["obs_normalizer"] = {
                    "mean": self.obs_normalizer.mean.detach().cpu(),
                    "var": self.obs_normalizer.var.detach().cpu(),
                    "count": self.obs_normalizer.count.detach().cpu(),
                }
            if self.reward_normalizer is not None:
                extra_state["reward_normalizer"] = {
                    "mean": self.reward_normalizer.mean.detach().cpu(),
                    "var": self.reward_normalizer.var.detach().cpu(),
                    "count": self.reward_normalizer.count.detach().cpu(),
                }
            self._tracker.log_model(
                self._raw_policy,
                artifact_path="policy",
                extra_state=extra_state,
            )

    def load_checkpoint(self, path: Path) -> dict[str, Any]:
        """Load policy, optimizer, and RNG state from checkpoint.

        Older checkpoints without ``rng`` metadata still load successfully;
        a warning is emitted that resume may not be bitwise-identical.
        """
        if self._dist_info.is_distributed:
            data_obj = (
                torch.load(path, map_location="cpu", weights_only=False)
                if self._dist_info.rank == 0
                else None
            )
            data = cast(dict[str, Any], broadcast_object(data_obj, src=0))
        else:
            data = torch.load(path, map_location=self.device, weights_only=False)
        self._raw_policy.load_state_dict(data["policy_state_dict"])
        self.optimizer.load_state_dict(data["optimizer_state_dict"])
        if self.obs_normalizer is not None and "obs_normalizer" in data:
            on = data["obs_normalizer"]
            self.obs_normalizer.mean = on["mean"].to(self.device)
            self.obs_normalizer.var = on["var"].to(self.device)
            self.obs_normalizer.count = on["count"].to(self.device)
        if self.reward_normalizer is not None and "reward_normalizer" in data:
            rn = data["reward_normalizer"]
            self.reward_normalizer.mean = rn["mean"].to(self.device)
            self.reward_normalizer.var = rn["var"].to(self.device)
            self.reward_normalizer.count = rn["count"].to(self.device)
        # Restore RNG states when available.
        # set_state / set_rng_state expect CPU ByteTensors regardless of
        # the device the checkpoint was loaded on, so move explicitly.
        if "rng" in data:
            rng = data["rng"]
            self._generator.set_state(rng["minibatch_generator"].cpu())
            torch.random.set_rng_state(rng["torch_cpu"].cpu())
            if self.device.type == "cuda" and "torch_cuda" in rng:
                torch.cuda.set_rng_state(rng["torch_cuda"].cpu(), self.device)
        else:
            logger.warning(
                "Checkpoint %s lacks RNG metadata; resume will start from the "
                "last checkpoint boundary but may not be bitwise-identical to "
                "an uninterrupted run.",
                path,
            )
        logger.info("Checkpoint loaded: %s (update=%d)", path, data["update_step"])
        return data

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        num_episodes: int = 10,
        seed: int | None = None,
    ) -> dict[str, float]:
        """Run evaluation rollouts using learned normalizer stats.

        Observations are normalized using the current running mean/var
        but statistics are **not** updated, so evaluation does not
        contaminate training statistics.

        Actions are sampled from the learned distribution (same as
        training) to avoid train/eval distribution mismatch.

        Parameters
        ----------
        num_episodes:
            Number of full episodes to run.
        seed:
            Optional RNG seed for evaluation reproducibility.

        Returns
        -------
        Dictionary of aggregated evaluation metrics including business
        KPIs and mean episode reward.
        """
        eval_env = self.eval_env if self.eval_env is not None else self.env
        self.policy.eval()
        obs, _ = eval_env.reset(seed=seed)

        # On-device accumulators — host transfer deferred to end.
        reward_batches: list[Tensor] = []
        cost_batches: list[Tensor] = []
        fill_rate_batches: list[Tensor] = []
        service_level_batches: list[Tensor] = []
        completed = 0
        current_returns = torch.zeros(eval_env.num_envs, device=self.device)

        with torch.no_grad():
            while completed < num_episodes:
                # Normalize without updating stats
                policy_obs = self._normalize_obs(obs, update_stats=False)
                dist, _value = self._get_action_distribution(policy_obs)
                action = dist.sample()  # type: ignore[no-untyped-call]
                obs, reward, terminated, _truncated, info = eval_env.step(action)
                current_returns += reward

                done_idx = terminated.nonzero(as_tuple=False).squeeze(-1)
                n_done = done_idx.numel()
                if n_done > 0:
                    # Limit to remaining episodes needed
                    remaining = num_episodes - completed
                    take = min(n_done, remaining)
                    done_idx = done_idx[:take]
                    reward_batches.append(current_returns[done_idx].clone())
                    current_returns[done_idx] = 0.0
                    completed += take

                    # Collect simulator KPIs (already subset to done envs)
                    if "kpis" in info:
                        kpis = info["kpis"]
                        if "total_cost" in kpis:
                            cost_batches.append(kpis["total_cost"][:take])
                        if "fill_rate" in kpis:
                            fill_rate_batches.append(kpis["fill_rate"][:take])
                        if "service_level" in kpis:
                            service_level_batches.append(kpis["service_level"][:take])

        # Single host transfer at evaluation boundary
        all_rewards = torch.cat(reward_batches) if reward_batches else torch.zeros(0)
        n = all_rewards.numel()
        metrics: dict[str, float] = {
            "eval_episodes": float(n),
            "eval_mean_reward": float(all_rewards.mean()) if n else 0.0,
        }
        if cost_batches:
            metrics["eval_mean_cost"] = float(torch.cat(cost_batches).mean())
        if fill_rate_batches:
            metrics["eval_mean_fill_rate"] = float(torch.cat(fill_rate_batches).mean())
        if service_level_batches:
            metrics["eval_mean_service_level"] = float(torch.cat(service_level_batches).mean())
        return metrics

    def _drain_completed_episode_metrics(self) -> dict[str, float]:
        """Aggregate completed episode returns/lengths across ranks."""
        stats = torch.zeros(4, device=self.device)
        if self._completed_returns:
            all_ret = torch.cat(self._completed_returns)
            all_raw = torch.cat(self._completed_raw_returns)
            all_len = torch.cat(self._completed_lengths)
            stats[0] = float(all_ret.numel())
            if all_ret.numel() > 0:
                stats[1] = all_ret.sum()
                stats[2] = all_raw.sum()
                stats[3] = all_len.float().sum()
            self._completed_returns.clear()
            self._completed_raw_returns.clear()
            self._completed_lengths.clear()

        stats = allreduce_sum(stats)
        n = int(stats[0].item())
        if n <= 0:
            return {}
        return {
            "episodes_completed": float(n),
            "mean_episode_return": float(stats[1] / n),
            "mean_episode_raw_return": float(stats[2] / n),
            "mean_episode_length": float(stats[3] / n),
        }

    def _drain_completed_kpi_metrics(self) -> dict[str, float]:
        """Aggregate weighted KPI means across ranks."""
        keys = ("total_cost", "fill_rate", "service_level", "holding_cost")
        stats = torch.zeros(1 + 2 * len(keys), device=self.device)
        if self._completed_kpis:
            for kpi_batch in self._completed_kpis:
                raw_n_done = kpi_batch["_n_done"]
                n_done = int(raw_n_done.item() if isinstance(raw_n_done, Tensor) else raw_n_done)
                if n_done <= 0:
                    continue
                stats[0] += float(n_done)
                for idx, key in enumerate(keys, start=1):
                    value = kpi_batch.get(key)
                    if value is not None:
                        stats[idx] += cast(Tensor, value).detach().float() * n_done
                        stats[idx + len(keys)] += float(n_done)
            self._completed_kpis.clear()

        stats = allreduce_sum(stats)
        metrics: dict[str, float] = {}
        for idx, key in enumerate(keys, start=1):
            key_count = int(stats[idx + len(keys)].item())
            if key_count > 0:
                metrics[f"mean_{key}"] = float(stats[idx] / key_count)
        return metrics

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(
        self,
        resume_update: int = 0,
        resume_env_steps: int = 0,
    ) -> TrainMetrics:
        """Run the full PPO training loop.

        Parameters
        ----------
        resume_update:
            Last completed update step from a checkpoint.  Training starts
            at ``resume_update + 1``.  Default ``0`` means start from scratch.
        resume_env_steps:
            Environment steps already completed at checkpoint time.

        Returns
        -------
        TrainMetrics with per-update metrics and throughput.
        """
        cfg = self.config
        local_steps_per_rollout = cfg.rollout_length * self.env.num_envs
        steps_per_rollout = local_steps_per_rollout * self._dist_info.world_size
        num_updates = cfg.total_steps // steps_per_rollout

        if num_updates == 0:
            raise ValueError(
                f"total_steps ({cfg.total_steps}) < steps per rollout "
                f"({steps_per_rollout}). Increase total_steps or decrease "
                f"rollout_length / num_envs."
            )

        if resume_update >= num_updates:
            raise ValueError(
                f"Resumed update ({resume_update}) >= total updates "
                f"({num_updates}). Increase training.total_steps to continue "
                f"training beyond the checkpoint."
            )

        start_update = resume_update + 1

        if resume_update > 0:
            logger.info(
                "Resuming PPO training from update %d (env_steps=%d). Remaining: %d updates.",
                resume_update,
                resume_env_steps,
                num_updates - resume_update,
            )
        else:
            logger.info(
                "PPO training: %d updates, %d steps/rollout, %d total steps",
                num_updates,
                steps_per_rollout,
                num_updates * steps_per_rollout,
            )

        metrics = TrainMetrics()
        _log_mem("before_initial_reset", self._dist_info.rank)
        obs, _ = self.env.reset(seed=cfg.seed)
        _log_mem("after_initial_reset", self._dist_info.rank)

        # Early stopping state
        best_eval_reward = float("-inf")
        patience_counter = 0

        wall_start = time.perf_counter()

        snapshot_dir = (
            Path(cfg.checkpoint_dir).parent / "memory_snapshots"
            if cfg.checkpoint_dir is not None
            else None
        )

        for update in range(start_update, num_updates + 1):
            # Learning rate schedule (uses global update/num_updates so
            # the schedule continues from where it left off on resume)
            current_lr = self._update_lr(update, num_updates)

            rollout_start = time.perf_counter()

            # Collect rollout
            obs = self.collect_rollout(obs)
            if update == start_update:
                _log_mem("after_first_rollout", self._dist_info.rank)
                _dump_memory_snapshot("after_first_rollout", self._dist_info.rank, snapshot_dir)

            # PPO update
            update_metrics = self.update()
            update_metrics["learning_rate"] = current_lr
            if update == start_update:
                _log_mem("after_first_update", self._dist_info.rank)
                _dump_memory_snapshot("after_first_update", self._dist_info.rank, snapshot_dir)

            rollout_end = time.perf_counter()
            rollout_time = rollout_end - rollout_start

            # Throughput
            env_steps = update * steps_per_rollout
            throughput = steps_per_rollout / max(rollout_time, 1e-9)

            update_metrics["env_steps"] = float(env_steps)
            update_metrics["throughput_sps"] = throughput
            update_metrics["update"] = float(update)

            # Episode statistics from completed episodes
            # (single host transfer at update boundary)
            update_metrics.update(self._drain_completed_episode_metrics())

            # Business KPIs (weighted average across termination batches)
            # float() conversion deferred here from the rollout loop to
            # avoid host-device sync during collection.
            update_metrics.update(self._drain_completed_kpi_metrics())

            metrics.update_metrics.append(update_metrics)

            # Logging
            if update % cfg.log_every_updates == 0:
                ep_info = ""
                if "episodes_completed" in update_metrics:
                    ep_info = (
                        f" ep={int(update_metrics['episodes_completed'])}"
                        f" ret={update_metrics['mean_episode_raw_return']:.1f}"
                    )
                    if "mean_fill_rate" in update_metrics:
                        ep_info += f" fill={update_metrics['mean_fill_rate']:.3f}"
                kl_stop_marker = (
                    " kl_stop" if update_metrics.get("kl_early_stop", 0.0) > 0.5 else ""
                )
                logger.info(
                    "update=%d env_steps=%d ploss=%.4f vloss=%.4f "
                    "ent=%.4f ent/d=%.6f kl=%.4f kl/d=%.6f "
                    "clip=%.3f grad=%d ev=%.3f sps=%.0f%s%s",
                    update,
                    env_steps,
                    update_metrics["policy_loss"],
                    update_metrics["value_loss"],
                    update_metrics["entropy"],
                    update_metrics["entropy_per_dim"],
                    update_metrics["approx_kl"],
                    update_metrics["approx_kl_per_dim"],
                    update_metrics["clip_fraction"],
                    int(update_metrics["grad_steps"]),
                    update_metrics["explained_variance"],
                    throughput,
                    ep_info,
                    kl_stop_marker,
                )

                # TensorBoard live logging
                if self._tracker is not None:
                    tb_metrics: dict[str, float] = {
                        "loss/policy": update_metrics["policy_loss"],
                        "loss/value": update_metrics["value_loss"],
                        "diagnostics/entropy": update_metrics["entropy"],
                        "diagnostics/entropy_per_dim": update_metrics["entropy_per_dim"],
                        "diagnostics/approx_kl": update_metrics["approx_kl"],
                        "diagnostics/approx_kl_per_dim": update_metrics["approx_kl_per_dim"],
                        "diagnostics/clip_fraction": update_metrics["clip_fraction"],
                        "diagnostics/explained_variance": update_metrics["explained_variance"],
                        "diagnostics/grad_steps": update_metrics["grad_steps"],
                        "perf/throughput_sps": throughput,
                    }
                    if "mean_episode_raw_return" in update_metrics:
                        tb_metrics["reward/mean_raw_return"] = update_metrics[
                            "mean_episode_raw_return"
                        ]
                    if "mean_total_cost" in update_metrics:
                        tb_metrics["reward/mean_cost"] = update_metrics["mean_total_cost"]
                    if "mean_fill_rate" in update_metrics:
                        tb_metrics["kpi/fill_rate"] = update_metrics["mean_fill_rate"]
                    if "mean_holding_cost" in update_metrics:
                        tb_metrics["kpi/holding_cost"] = update_metrics["mean_holding_cost"]
                    self._tracker.log_metrics(tb_metrics, step=env_steps)

            # Checkpoint
            if cfg.checkpoint_dir is not None and update % cfg.checkpoint_every_updates == 0:
                ckpt_path = Path(cfg.checkpoint_dir) / f"checkpoint_{update:06d}.pt"
                if self._dist_info.rank == 0:
                    self.save_checkpoint(ckpt_path, update, env_steps)
                dist_barrier()

            # Periodic evaluation
            if cfg.eval_every_updates > 0 and update % cfg.eval_every_updates == 0:
                if self._dist_info.rank == 0:
                    eval_metrics = self.evaluate(
                        num_episodes=cfg.eval_episodes, seed=cfg.seed + update
                    )
                else:
                    eval_metrics = {}
                eval_metrics = cast(dict[str, float], broadcast_object(eval_metrics, src=0))
                for k, v in eval_metrics.items():
                    update_metrics[k] = v
                logger.info(
                    "eval: update=%d reward=%.1f cost=%.1f fill=%.3f",
                    update,
                    eval_metrics.get("eval_mean_reward", 0.0),
                    eval_metrics.get("eval_mean_cost", 0.0),
                    eval_metrics.get("eval_mean_fill_rate", 0.0),
                )

                # Log eval metrics to tracker
                if self._tracker is not None:
                    eval_tb: dict[str, float] = {}
                    for k, v in eval_metrics.items():
                        if isinstance(v, float):
                            eval_tb[f"eval/{k}"] = v
                    if eval_tb:
                        self._tracker.log_metrics(eval_tb, step=env_steps)

                # Early stopping check
                if cfg.early_stop_patience > 0:
                    eval_reward = eval_metrics.get("eval_mean_reward", 0.0)
                    if eval_reward > best_eval_reward:
                        best_eval_reward = eval_reward
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    if patience_counter >= cfg.early_stop_patience:
                        logger.info(
                            "Early stopping at update %d: no eval "
                            "improvement for %d cycles (best=%.2f)",
                            update,
                            cfg.early_stop_patience,
                            best_eval_reward,
                        )
                        metrics.early_stopped = True
                        break

        wall_end = time.perf_counter()
        actual_new_updates = len(metrics.update_metrics)
        metrics.total_env_steps = resume_env_steps + actual_new_updates * steps_per_rollout
        metrics.total_updates = resume_update + actual_new_updates
        metrics.wall_time_seconds = wall_end - wall_start
        metrics.throughput_steps_per_sec = metrics.total_env_steps / max(
            metrics.wall_time_seconds, 1e-9
        )

        logger.info(
            "Training complete: %d updates, %d steps, %.1fs, %.0f sps",
            metrics.total_updates,
            metrics.total_env_steps,
            metrics.wall_time_seconds,
            metrics.throughput_steps_per_sec,
        )

        return metrics


__all__ = ["PPOConfig", "PPOTrainer", "TrainMetrics"]
