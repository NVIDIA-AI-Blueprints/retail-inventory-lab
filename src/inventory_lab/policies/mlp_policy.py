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
      shared_backbone: true

All tensors stay on device — no .cpu() or .numpy() in the forward path.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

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
      Gaussian.  Non-negativity enforcement happens downstream in
      ``envs.actions.decode_actions``.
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


__all__ = ["MLPPolicy"]
