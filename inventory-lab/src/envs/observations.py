"""Observation construction from SimState for RL policies.

Builds a flat observation vector per environment from simulator state tensors.
All construction stays on GPU — no .cpu() or .numpy() calls.

Feature layout (baseline scenario N=5, E=7, K=10, N_ret=2, |F|=37):
    on-hand inventory:     (N, K)    = 50  features
    pipeline summary:      (N, K)    = 50  features  (total inbound per node)
    recent lost sales:     (N_ret,K) = 20  features
    normalised time index: scalar    =  1  feature
    ---
    total (without mask):            = 121 features
    optional action mask:  (|F|,)    =  37 features
    total (with mask):               = 158 features

Design rules (from skills/inventory-policy-development/references/policy-design.md):
- Every feature has clear business meaning
- Features reproducible from simulator state
- Normalization is explicit and configurable
- No features that leak future exogenous information
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.state import INFINITE_SUPPLIER_INVENTORY, SimState


@dataclass(frozen=True)
class ObservationConfig:
    """Configuration for observation construction.

    Parameters
    ----------
    include_action_mask:
        If True, append valid-action mask (|F|,) to the observation vector.
    inventory_scale:
        Divisor for on-hand inventory normalisation. 1.0 = no scaling.
    pipeline_scale:
        Divisor for pipeline inventory normalisation. 1.0 = no scaling.
    lost_sales_scale:
        Divisor for lost-sales normalisation. 1.0 = no scaling.
    episode_length:
        Episode length T for time normalisation (time / T).
        If None, raw time_step is used (no normalisation).
    mask_infinite_supplier_inventory:
        If True, replace the simulator's infinite-supplier stock sentinel with
        zero in observations. The sentinel preserves simulator semantics but is
        not a useful neural-network feature.
    """

    include_action_mask: bool = False
    inventory_scale: float = 1.0
    pipeline_scale: float = 1.0
    lost_sales_scale: float = 1.0
    episode_length: int | None = None
    mask_infinite_supplier_inventory: bool = True


def compute_obs_dim(graph: CompiledGraph, config: ObservationConfig) -> int:
    """Compute the flat observation dimension.

    Parameters
    ----------
    graph:
        Compiled graph providing N, K, N_ret, |F|.
    config:
        Observation configuration.

    Returns
    -------
    int
        Total feature count.
    """
    N = graph.num_nodes
    K = graph.num_skus
    N_ret = int(graph.retailer_mask.sum().item())
    F = graph.num_actions

    dim = N * K + N * K + N_ret * K + 1
    if config.include_action_mask:
        dim += F
    return dim


def build_obs(
    state: SimState,
    graph: CompiledGraph,
    config: ObservationConfig,
    *,
    pipe_buffer: Tensor | None = None,
    mask_buffer: Tensor | None = None,
) -> Tensor:
    """Build a flat observation tensor from simulator state.

    Parameters
    ----------
    state:
        Current SimState with all tensors on device.
    graph:
        Compiled graph (read-only).
    config:
        Observation configuration controlling normalisation and features.
    pipe_buffer:
        Optional pre-allocated (B, N, K) tensor for pipeline scatter.
        When provided, zeroed in-place and reused to avoid per-step
        GPU allocation.
    mask_buffer:
        Optional pre-allocated (B, |F|) tensor used in place of allocating
        a fresh ones-tensor when ``config.include_action_mask`` is True.
        The buffer must be filled with 1.0 by the caller (eligibility is
        baked into |F|, so the mask values are constant for a given B/F).

    Returns
    -------
    Tensor
        Shape (B, obs_dim), float32, same device as state.
    """
    B = state.inventory.shape[0]

    # --- On-hand inventory: (B, N, K) -> (B, N*K) ---
    inventory = state.inventory
    if config.mask_infinite_supplier_inventory:
        supplier_mask = graph.supplier_mask.view(1, graph.num_nodes, 1)
        infinite_supplier_mask = supplier_mask & (inventory >= INFINITE_SUPPLIER_INVENTORY)
        inventory = inventory.masked_fill(infinite_supplier_mask, 0.0)
    inv = inventory.reshape(B, -1)
    if config.inventory_scale != 1.0:
        inv = inv / config.inventory_scale

    # --- Pipeline summary per node: sum inbound pipeline per destination ---
    # pipeline shape: (B, E, K, L_max) -> sum over L_max -> (B, E, K)
    pipe_per_edge = state.pipeline.sum(dim=-1)  # (B, E, K)
    # Scatter-add to destination nodes: (B, E, K) -> (B, N, K)
    N = graph.num_nodes
    K = graph.num_skus
    dst = graph.edge_dst  # (E,) int64
    # Expand dst to (1, E, K) for scatter
    dst_expanded = dst.unsqueeze(0).unsqueeze(-1).expand(B, -1, K)  # (B, E, K)
    if pipe_buffer is not None:
        pipe_per_node = pipe_buffer
        pipe_per_node.zero_()
    else:
        pipe_per_node = torch.zeros(B, N, K, dtype=torch.float32, device=state.inventory.device)
    pipe_per_node.scatter_add_(1, dst_expanded, pipe_per_edge)  # (B, N, K)
    pipe_flat = pipe_per_node.reshape(B, -1)  # (B, N*K)
    if config.pipeline_scale != 1.0:
        pipe_flat = pipe_flat / config.pipeline_scale

    # --- Recent lost sales: (B, N_ret, K) -> (B, N_ret*K) ---
    lost = state.lost_sales.reshape(B, -1)
    if config.lost_sales_scale != 1.0:
        lost = lost / config.lost_sales_scale

    # --- Normalised time index: (B,) -> (B, 1) ---
    if config.episode_length is not None and config.episode_length > 0:
        time_feat = (state.time_step.float() / config.episode_length).unsqueeze(-1)  # (B, 1)
    else:
        time_feat = state.time_step.float().unsqueeze(-1)  # (B, 1)

    parts = [inv, pipe_flat, lost, time_feat]

    # --- Optional action mask: (|F|,) broadcast to (B, |F|) ---
    if config.include_action_mask:
        # Build a static mask from the edge-SKU eligibility.
        # action_edge and action_sku define eligible pairs — mask is all-ones
        # for the flat action vector (eligibility is baked into F).
        # The mask is 1.0 for eligible actions; graph padding would be 0.0
        # but since F = |eligible pairs| there is no padding in the action vector.
        F = graph.num_actions
        if mask_buffer is not None:
            assert mask_buffer.shape == (B, F), (
                f"mask_buffer shape {tuple(mask_buffer.shape)} != ({B}, {F})"
            )
            mask = mask_buffer
        else:
            mask = torch.ones(B, F, dtype=torch.float32, device=state.inventory.device)
        parts.append(mask)

    return torch.cat(parts, dim=-1)


__all__ = ["ObservationConfig", "build_obs", "compute_obs_dim"]
