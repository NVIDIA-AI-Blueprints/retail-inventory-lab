"""GPU-resident rollout buffer with GAE computation.

Stores observations, actions, log-probabilities, rewards, values, and done
flags collected during vectorized rollouts.  Computes Generalized Advantage
Estimation (GAE) in-place and yields shuffled minibatches for PPO updates.

All tensors remain on the device specified at construction time — no host
transfers in the hot path.
"""

from __future__ import annotations

import torch
from torch import Tensor


class RunningMeanStd:
    """Welford's online algorithm for running mean/variance on GPU.

    Supports both scalar statistics (for reward normalization) and
    per-feature statistics (for observation normalization).

    Parameters
    ----------
    shape:
        Shape of the tracked statistics. ``()`` for scalar, ``(D,)``
        for per-feature tracking over D-dimensional vectors.
    device:
        PyTorch device string.
    epsilon:
        Small constant added to std for numerical stability.
    """

    def __init__(
        self,
        shape: tuple[int, ...] = (),
        device: str = "cpu",
        epsilon: float = 1e-8,
    ) -> None:
        self.shape = shape
        self.device = torch.device(device)
        self.epsilon = epsilon
        self.mean = torch.zeros(shape, device=self.device)
        self.var = torch.ones(shape, device=self.device)
        self.count = torch.zeros(1, device=self.device, dtype=torch.float64)

    def update(self, batch: Tensor) -> None:
        """Update running statistics with a new batch of values.

        Parameters
        ----------
        batch:
            For scalar mode: 1-D tensor of values.
            For vector mode: ``(N, D)`` tensor where N is batch size
            and D matches ``self.shape[-1]``.
        """
        batch = batch.detach().float()
        if self.shape == ():
            # Scalar mode: flatten everything
            batch = batch.reshape(-1)
            batch_mean = batch.mean()
            batch_var = batch.var(correction=0) if batch.numel() > 1 else torch.zeros_like(self.var)
            batch_count = batch.numel()
        else:
            # Vector mode: mean/var over the batch dimension (dim=0)
            if batch.ndim == 1:
                batch = batch.unsqueeze(0)
            batch_mean = batch.mean(dim=0)
            batch_var = (
                batch.var(dim=0, correction=0)
                if batch.shape[0] > 1
                else torch.zeros_like(self.var)
            )
            batch_count = batch.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count.float()
        m_a = self.var * self.count.float()
        m_b = batch_var * batch_count
        m2 = (
            m_a + m_b
            + delta.pow(2) * self.count.float() * batch_count
            / total_count.float()
        )
        new_var = m2 / total_count.float()

        self.mean = new_mean
        self.var = new_var
        self.count = total_count

    def normalize(self, x: Tensor) -> Tensor:
        """Normalize values using running mean and std.

        Parameters
        ----------
        x:
            Tensor of values to normalize. For vector mode, the last
            dimension must match ``self.shape[-1]``.

        Returns
        -------
        Normalized tensor on the same device.
        """
        return (x - self.mean) / (self.var.sqrt() + self.epsilon)

    @property
    def std(self) -> Tensor:
        """Running standard deviation."""
        return self.var.sqrt() + self.epsilon


class RolloutBuffer:
    """Fixed-size GPU rollout buffer for PPO.

    Parameters
    ----------
    num_envs:
        Batch size B (number of parallel environments).
    rollout_length:
        Number of steps T collected per rollout.
    obs_dim:
        Flat observation dimension.
    action_dim:
        Action dimension (|F| eligible edge-SKU pairs).
    device:
        PyTorch device string.
    gamma:
        Discount factor for GAE.
    gae_lambda:
        GAE λ parameter.
    """

    def __init__(
        self,
        num_envs: int,
        rollout_length: int,
        obs_dim: int,
        action_dim: int,
        device: str = "cpu",
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        self.num_envs = num_envs
        self.rollout_length = rollout_length
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.total_size = num_envs * rollout_length

        # Pre-allocate storage — shape (T, B, ...) for cache-friendly sequential writes
        self.observations = torch.zeros(
            rollout_length, num_envs, obs_dim, device=self.device
        )
        self.actions = torch.zeros(
            rollout_length, num_envs, action_dim, device=self.device
        )
        self.log_probs = torch.zeros(
            rollout_length, num_envs, device=self.device
        )
        self.rewards = torch.zeros(
            rollout_length, num_envs, device=self.device
        )
        self.values = torch.zeros(
            rollout_length, num_envs, device=self.device
        )
        self.dones = torch.zeros(
            rollout_length, num_envs, dtype=torch.bool, device=self.device
        )

        # Computed by compute_gae()
        self.advantages = torch.zeros(
            rollout_length, num_envs, device=self.device
        )
        self.returns = torch.zeros(
            rollout_length, num_envs, device=self.device
        )

        self._step = 0

    def insert(
        self,
        obs: Tensor,
        action: Tensor,
        log_prob: Tensor,
        reward: Tensor,
        value: Tensor,
        done: Tensor,
    ) -> None:
        """Insert one step of rollout data.

        Parameters
        ----------
        obs: (B, obs_dim)
        action: (B, action_dim)
        log_prob: (B,)
        reward: (B,)
        value: (B,)
        done: (B,) bool
        """
        self.observations[self._step] = obs
        self.actions[self._step] = action
        self.log_probs[self._step] = log_prob
        self.rewards[self._step] = reward
        self.values[self._step] = value
        self.dones[self._step] = done
        self._step += 1

    def compute_gae(self, next_value: Tensor, next_done: Tensor) -> None:
        """Compute GAE advantages and returns in-place.

        Parameters
        ----------
        next_value: (B,) — value estimate at step T (bootstrap).
        next_done: (B,) bool — done flag at step T.
        """
        gae = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.rollout_length)):
            if t == self.rollout_length - 1:
                next_val = next_value
                next_nonterminal = (~next_done).float()
            else:
                next_val = self.values[t + 1]
                next_nonterminal = (~self.dones[t + 1]).float()

            delta = (
                self.rewards[t]
                + self.gamma * next_val * next_nonterminal
                - self.values[t]
            )
            gae = delta + self.gamma * self.gae_lambda * next_nonterminal * gae
            self.advantages[t] = gae

        self.returns[:] = self.advantages + self.values

    def reset(self) -> None:
        """Reset the step counter for a new rollout (buffers are overwritten)."""
        self._step = 0

    @property
    def ready(self) -> bool:
        """Whether the buffer has collected a full rollout."""
        return self._step == self.rollout_length

    def get_batches(
        self,
        minibatch_size: int,
        generator: torch.Generator | None = None,
    ) -> list[dict[str, Tensor]]:
        """Flatten and shuffle into minibatches.

        Returns a list of dicts, each containing ``obs``, ``actions``,
        ``old_log_probs``, ``advantages``, ``returns``, ``old_values``
        with first dimension equal to ``minibatch_size`` (last batch may
        be smaller).
        """
        # Flatten (T, B, ...) -> (T*B, ...)
        flat_obs = self.observations.reshape(self.total_size, self.obs_dim)
        flat_actions = self.actions.reshape(self.total_size, self.action_dim)
        flat_log_probs = self.log_probs.reshape(self.total_size)
        flat_advantages = self.advantages.reshape(self.total_size)
        flat_returns = self.returns.reshape(self.total_size)
        flat_values = self.values.reshape(self.total_size)

        # Shuffle indices
        indices = torch.randperm(self.total_size, device=self.device, generator=generator)

        batches: list[dict[str, Tensor]] = []
        for start in range(0, self.total_size, minibatch_size):
            end = min(start + minibatch_size, self.total_size)
            idx = indices[start:end]
            batches.append(
                {
                    "obs": flat_obs[idx],
                    "actions": flat_actions[idx],
                    "old_log_probs": flat_log_probs[idx],
                    "advantages": flat_advantages[idx],
                    "returns": flat_returns[idx],
                    "old_values": flat_values[idx],
                }
            )
        return batches


__all__ = ["RolloutBuffer", "RunningMeanStd"]
