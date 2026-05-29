"""Policy-representation action decoding for discovery candidates."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.graph.types import CompiledGraph

PolicySearchRepresentation = Literal["centralized_mlp", "decentralized_mlp", "gnn_policy"]
SmokeOnlyRepresentation = Literal["smoke_template", "action_scale_probe"]
CandidateActionFormat = Literal["simulator_action", "raw_representation"]
CandidateImplementationMechanism = Literal[
    "builtin_policy",
    "manual_candidate",
    "agent_candidate",
    "opencode_candidate",
    "trainable_module",
    "trained_checkpoint",
    "bounded_optimizer",
    "smoke_template",
    "action_scale_probe",
]

NEURAL_POLICY_REPRESENTATIONS = frozenset({"centralized_mlp", "decentralized_mlp", "gnn_policy"})
SMOKE_ONLY_REPRESENTATIONS = frozenset({"smoke_template", "action_scale_probe"})
SMOKE_IMPLEMENTATION_MECHANISMS = frozenset({"smoke_template", "action_scale_probe"})
NEURAL_IMPLEMENTATION_MECHANISMS = frozenset(
    {"agent_candidate", "opencode_candidate", "trainable_module", "trained_checkpoint"}
)


def decode_candidate_action(
    action: Tensor,
    graph: CompiledGraph,
    *,
    representation: str,
    action_format: CandidateActionFormat = "simulator_action",
    method: NonNegativityMethod,
    scale: float,
    round_to_int: bool,
) -> Tensor:
    """Decode candidate output to simulator SKU-level action shape ``(B, |F|)``.

    Direct policies use ``action_format='simulator_action'`` and must already
    return the simulator action vector. Neural representation candidates may
    declare ``action_format='raw_representation'`` so the evaluator applies the
    same non-negativity decode used by the training environment.

    GNN candidates may emit either flat edge-SKU logits ``(B, |F|)`` or dense
    edge-by-SKU logits ``(B, E, K)``. The dense form is gathered through the
    graph's immutable ``action_edge`` and ``action_sku`` map, preserving the
    simulator's eligible SKU-level action contract.
    """
    if action_format == "simulator_action":
        return action
    if action_format != "raw_representation":
        raise ValueError(f"unknown candidate action format: {action_format!r}")

    raw_actions = _flatten_representation_action(action, graph, representation)
    return decode_actions(
        raw_actions,
        graph,
        method=method,
        scale=scale,
        round_to_int=round_to_int,
    )


def _flatten_representation_action(
    action: Tensor,
    graph: CompiledGraph,
    representation: str,
) -> Tensor:
    if representation in {
        "centralized_mlp",
        "decentralized_mlp",
        "smoke_template",
        "action_scale_probe",
    }:
        if action.ndim != 2 or action.shape[1] != graph.num_actions:
            raise ValueError(
                f"{representation} raw action must have shape (B, {graph.num_actions}), "
                f"got {tuple(action.shape)}"
            )
        return action

    if representation == "gnn_policy":
        if action.ndim == 2:
            if action.shape[1] != graph.num_actions:
                raise ValueError(
                    f"gnn_policy flat raw action must have shape (B, {graph.num_actions}), "
                    f"got {tuple(action.shape)}"
                )
            return action
        if action.ndim == 3:
            expected = (graph.num_edges, graph.num_skus)
            if tuple(action.shape[1:]) != expected:
                raise ValueError(
                    f"gnn_policy dense raw action must have shape (B, {expected[0]}, "
                    f"{expected[1]}), got {tuple(action.shape)}"
                )
            edge_device_mismatch = graph.action_edge.device != action.device
            sku_device_mismatch = graph.action_sku.device != action.device
            if edge_device_mismatch or sku_device_mismatch:
                raise ValueError(
                    "gnn_policy dense raw action device must match graph action-index device"
                )
            return action[:, graph.action_edge, graph.action_sku]

    raise ValueError(f"unsupported policy-search representation: {representation!r}")


def validate_decoded_action(
    action: Tensor,
    *,
    batch_size: int,
    action_dim: int,
    device: torch.device,
) -> None:
    """Validate shape, device, dtype, and finite nonnegative action values."""
    if action.ndim != 2 or tuple(action.shape) != (batch_size, action_dim):
        raise ValueError(
            f"decoded action shape {tuple(action.shape)} != ({batch_size}, {action_dim})"
        )
    if action.device != device:
        raise ValueError(f"decoded action device {action.device} != expected {device}")
    if not action.dtype.is_floating_point:
        raise ValueError(f"decoded action dtype {action.dtype} is not floating")
    if not bool(torch.isfinite(action).all().detach().cpu()):
        raise ValueError("decoded action contains NaN/Inf")
    if not bool((action >= 0).all().detach().cpu()):
        raise ValueError("decoded action contains negative values")


__all__ = [
    "NEURAL_IMPLEMENTATION_MECHANISMS",
    "NEURAL_POLICY_REPRESENTATIONS",
    "SMOKE_IMPLEMENTATION_MECHANISMS",
    "SMOKE_ONLY_REPRESENTATIONS",
    "CandidateActionFormat",
    "CandidateImplementationMechanism",
    "PolicySearchRepresentation",
    "SmokeOnlyRepresentation",
    "decode_candidate_action",
    "validate_decoded_action",
]
