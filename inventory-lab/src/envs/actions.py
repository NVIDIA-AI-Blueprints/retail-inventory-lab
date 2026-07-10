"""Action decoding for RL policies.

Maps raw neural network outputs to valid simulator actions.

The NN outputs a continuous vector of shape (B, |F|) where |F| is the number
of eligible (edge, SKU) pairs. This module applies non-negativity enforcement,
optional scaling, and optional integer rounding. Rationing and clipping to
inventory availability happen inside the transition kernel — this module does
NOT enforce those constraints.

Integer rounding (``round_to_int=True``) projects actions to the nearest
integer via ``torch.round``, matching the integer projection applied to demand
(equation D in ``docs/math_appendix.md``) and lead times. The output remains
float32 so downstream tensor ops are unaffected.

Design rules (from skills/inventory-policy-discovery/references/training-rules.md):
- Action space maps directly to replenishment/shipment control variables
- Clipping and feasibility enforcement must be explicit
- Action postprocessing must not silently rewrite policy intent
"""

from __future__ import annotations

from enum import Enum

try:
    from enum import StrEnum as _StrEnum
except ImportError:

    class _StrEnum(str, Enum):
        """Python 3.10 compatibility fallback for enum.StrEnum."""

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph


class NonNegativityMethod(_StrEnum):
    """Method for enforcing non-negative action values."""

    CLAMP = "clamp"
    """Hard clamp at zero: max(0, x)."""

    SOFTPLUS = "softplus"
    """Smooth approximation: log(1 + exp(x)). Preserves gradients near zero."""

    RELU = "relu"
    """Equivalent to clamp but via torch.relu (fused kernel)."""


def decode_actions(
    raw_actions: Tensor,
    graph: CompiledGraph,
    *,
    method: NonNegativityMethod = NonNegativityMethod.SOFTPLUS,
    scale: float = 1.0,
    round_to_int: bool = False,
) -> Tensor:
    """Decode raw NN outputs into non-negative simulator actions.

    Parameters
    ----------
    raw_actions:
        Raw policy outputs, shape (B, |F|), float32, on device.
    graph:
        Compiled graph (used for validation only; action_edge/action_sku
        define the mapping but are consumed by the transition kernel).
    method:
        Non-negativity enforcement method.
    scale:
        Multiplicative scaling applied after non-negativity enforcement.
        Useful for controlling action magnitude range. Default 1.0.
    round_to_int:
        If True, round actions to the nearest integer after non-negativity
        enforcement and scaling.  Replenishment quantities are inherently
        integral; this mirrors the integer projection applied to demand
        (equation D) and lead times (equation L).  The result stays float32.

    Returns
    -------
    Tensor
        Non-negative actions, shape (B, |F|), float32, same device.

    Raises
    ------
    ValueError
        If raw_actions has wrong shape.
    """
    F = graph.num_actions
    if raw_actions.ndim != 2 or raw_actions.shape[1] != F:
        raise ValueError(f"Expected raw_actions shape (B, {F}), got {tuple(raw_actions.shape)}")

    if method == NonNegativityMethod.CLAMP:
        actions = raw_actions.clamp(min=0.0)
    elif method == NonNegativityMethod.SOFTPLUS:
        actions = torch.nn.functional.softplus(raw_actions)
    elif method == NonNegativityMethod.RELU:
        actions = torch.relu(raw_actions)
    else:
        raise ValueError(f"Unknown non-negativity method: {method}")

    if scale != 1.0:
        actions = actions * scale

    if round_to_int:
        actions = actions.round()

    return actions


__all__ = ["NonNegativityMethod", "decode_actions"]
