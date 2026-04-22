"""Centralized MLP policy and value network for PPO.

A shared-backbone MLP with separate policy and value heads.
The policy head outputs raw (unnormalized) action means for a continuous
Gaussian policy over the |F|-dimensional action space. The value head
outputs a scalar state-value estimate.

Configuration is driven by ``configs/training/ppo_small.yaml``::

    policy:
      family: mlp
      hidden_sizes: [256, 256]
      activation: relu

All tensors stay on device — no .cpu() or .numpy() in the forward path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch import Tensor

if TYPE_CHECKING:
    from inventory_lab.envs.actions import NonNegativityMethod
    from inventory_lab.envs.observations import ObservationConfig
    from inventory_lab.graph.types import CompiledGraph
    from inventory_lab.sim.state import SimState
    from inventory_lab.training.rollout_buffer import RunningMeanStd

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
}


def _build_mlp(
    in_dim: int,
    hidden_sizes: Sequence[int],
    activation: str,
) -> nn.Sequential:
    """Build an MLP trunk (no output head)."""
    act_cls = _ACTIVATIONS.get(activation)
    if act_cls is None:
        raise ValueError(
            f"Unknown activation '{activation}'. "
            f"Supported: {sorted(_ACTIVATIONS)}"
        )
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(prev, h))
        layers.append(act_cls())
        prev = h
    return nn.Sequential(*layers)


class MLPPolicy(nn.Module):
    """Centralized MLP policy + value network.

    Parameters
    ----------
    obs_dim:
        Observation vector length (flat).
    action_dim:
        Number of action outputs (|F| eligible edge-SKU pairs).
    hidden_sizes:
        Width of each hidden layer in the shared backbone.
    activation:
        Activation function name (``relu``, ``tanh``, ``elu``, ``leaky_relu``).
    log_std_init:
        Initial value for the learnable log-std parameter.

    Outputs
    -------
    Calling ``forward(obs)`` returns ``(action_mean, value)``:
    - ``action_mean``: shape ``(B, action_dim)``, raw means for a diagonal
      Gaussian.  Non-negativity enforcement and integer rounding happen
      downstream in ``envs.actions.decode_actions``.
    - ``value``: shape ``(B, 1)``, state-value estimate.

    The log-std is a learnable parameter (not state-dependent) of shape
    ``(action_dim,)``, accessible via :attr:`log_std`.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "relu",
        log_std_init: float = 0.0,
    ) -> None:
        super().__init__()
        if obs_dim <= 0:
            raise ValueError(f"obs_dim must be positive, got {obs_dim}")
        if action_dim <= 0:
            raise ValueError(f"action_dim must be positive, got {action_dim}")
        if len(hidden_sizes) == 0:
            raise ValueError("hidden_sizes must be non-empty")

        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Shared backbone
        self.backbone = _build_mlp(obs_dim, hidden_sizes, activation)
        backbone_out = hidden_sizes[-1]

        # Policy head: outputs action means
        self.policy_head = nn.Linear(backbone_out, action_dim)

        # Value head: outputs scalar value
        self.value_head = nn.Linear(backbone_out, 1)

        # Learnable log standard deviation (state-independent)
        self.log_std = nn.Parameter(
            torch.full((action_dim,), log_std_init, dtype=torch.float32)
        )

        # Orthogonal init for better early training stability
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply orthogonal initialization (common PPO practice)."""
        for module in self.backbone:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=2**0.5)
                nn.init.zeros_(module.bias)
        # Policy head: small gain for exploration
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        # Value head: unit gain
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Forward pass.

        Parameters
        ----------
        obs:
            Observation tensor, shape ``(B, obs_dim)``, float32, on device.

        Returns
        -------
        action_mean:
            Shape ``(B, action_dim)``, raw action means.
        value:
            Shape ``(B, 1)``, state-value estimate.
        """
        features = self.backbone(obs)
        action_mean = self.policy_head(features)
        value = self.value_head(features)
        return action_mean, value

    def get_action_distribution(
        self, obs: Tensor
    ) -> tuple[torch.distributions.Normal, Tensor]:
        """Build action distribution and value estimate.

        Convenience method for PPO rollout collection and loss computation.

        Parameters
        ----------
        obs:
            Observation tensor, shape ``(B, obs_dim)``.

        Returns
        -------
        dist:
            Diagonal Gaussian over actions.
        value:
            Shape ``(B, 1)``.
        """
        action_mean, value = self.forward(obs)
        std = self.log_std.exp().expand_as(action_mean)
        dist = torch.distributions.Normal(action_mean, std)
        return dist, value


class MLPRolloutPolicy:
    """Adapter: wraps MLPPolicy behind the Policy(SimState -> Tensor) protocol.

    Applies observation construction, optional normalization, forward pass,
    and action decoding (non-negativity, scaling, and integer rounding) --
    the same pipeline that InventoryVecEnv.step uses during training.
    """

    def __init__(
        self,
        policy: MLPPolicy,
        graph: CompiledGraph,
        obs_config: ObservationConfig,
        obs_normalizer: RunningMeanStd | None = None,
        action_method: NonNegativityMethod | None = None,
        action_scale: float = 30.0,
        action_round_to_int: bool = True,
    ) -> None:
        from inventory_lab.envs.actions import NonNegativityMethod as _NNM

        self._policy = policy
        self._graph = graph
        self._obs_config = obs_config
        self._obs_normalizer = obs_normalizer
        self._action_method = action_method if action_method is not None else _NNM.SOFTPLUS
        self._action_scale = action_scale
        self._action_round_to_int = action_round_to_int
        # Lazily-allocated (B, N, K) scratch tensor for build_obs pipeline scatter.
        # Reused across rollout steps to avoid per-step allocator churn.
        self._pipe_buffer: Tensor | None = None

    def _ensure_pipe_buffer(self, state: SimState) -> Tensor:
        B = state.inventory.shape[0]
        N = self._graph.num_nodes
        K = self._graph.num_skus
        dev = state.inventory.device
        buf = self._pipe_buffer
        if (
            buf is None
            or buf.shape != (B, N, K)
            or buf.device != dev
        ):
            buf = torch.zeros(B, N, K, dtype=torch.float32, device=dev)
            self._pipe_buffer = buf
        return buf

    @torch.no_grad()
    def __call__(self, state: SimState) -> Tensor:
        from inventory_lab.envs.actions import decode_actions
        from inventory_lab.envs.observations import build_obs

        pipe_buf = self._ensure_pipe_buffer(state)
        obs = build_obs(state, self._graph, self._obs_config, pipe_buffer=pipe_buf)
        if self._obs_normalizer is not None:
            obs = self._obs_normalizer.normalize(obs).clamp(-10.0, 10.0)
        dist, _value = self._policy.get_action_distribution(obs)
        action = dist.sample()  # type: ignore[no-untyped-call]
        return decode_actions(
            action,
            self._graph,
            method=self._action_method,
            scale=self._action_scale,
            round_to_int=self._action_round_to_int,
        )


__all__ = ["MLPPolicy", "MLPRolloutPolicy"]
