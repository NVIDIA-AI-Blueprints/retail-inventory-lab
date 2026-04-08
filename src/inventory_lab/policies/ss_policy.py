"""(s, S) baseline replenishment policy.

Computes inventory position per node per SKU and places orders on primary
inbound edges when IP drops below the reorder point s.

All computation is batched on GPU — no Python loops over environments,
nodes, or SKUs in the hot path.
"""

from __future__ import annotations

import torch
from torch import Tensor

from inventory_lab.config.policy import SSPolicyConfig
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.state import SimState


class SSPolicy:
    """Batched (s, S) inventory replenishment policy.

    Parameters
    ----------
    config : SSPolicyConfig
        Policy configuration with per-node (s, S) thresholds, optionally
        specified per SKU.
    graph : CompiledGraph
        Compiled graph providing topology and action mapping.

    After construction, call :meth:`__call__` with a :class:`SimState` to
    produce a ``(B, |F|)`` action tensor.
    """

    def __init__(self, config: SSPolicyConfig, graph: CompiledGraph) -> None:
        self.config = config
        self.graph = graph

        N = graph.num_nodes
        K = graph.num_skus
        device = graph.device

        # Build (N, K) tensors for s and S thresholds.
        # Supplier nodes are not controllable — leave their thresholds at 0
        # so they never trigger orders.
        s_thresh = torch.zeros(N, K, dtype=torch.float32, device=device)
        S_thresh = torch.zeros(N, K, dtype=torch.float32, device=device)

        for node_name, params in config.parameters.items():
            # Find node tensor index from name
            idx = graph.node_name_to_idx.get(node_name)
            if idx is None:
                raise ValueError(
                    f"Policy node '{node_name}' not found in compiled graph. "
                    f"Known nodes: {sorted(graph.node_idx_to_name.values())}"
                )
            if params.per_sku is not None:
                for sku_id, sku_params in params.per_sku.items():
                    k_idx = graph.sku_id_to_idx.get(int(sku_id))
                    if k_idx is None:
                        raise ValueError(
                            f"Policy node '{node_name}' has unknown sku_id '{sku_id}'. "
                            f"Valid sku_ids: {sorted(graph.sku_id_to_idx)}"
                        )
                    s_thresh[idx, k_idx] = sku_params.s
                    S_thresh[idx, k_idx] = sku_params.S
            else:
                # Legacy scalar behavior: broadcast one (s,S) pair across SKUs.
                if params.s is None or params.S is None:
                    raise ValueError(
                        f"Policy node '{node_name}' must define scalar s/S or per_sku."
                    )
                s_thresh[idx, :] = params.s
                S_thresh[idx, :] = params.S

        self._s = s_thresh          # (N, K)
        self._S = S_thresh          # (N, K)

        # Build primary-edge mapping: for each (node, SKU) pair that has
        # a policy entry, find the primary inbound edge and its action index.
        # Result: (N, K) tensor of action indices into the |F|-length vector,
        # with -1 for (node, SKU) pairs that have no inbound edge or no policy.
        self._primary_action_idx = _build_primary_action_map(config, graph)

        # Edge shipment upper bounds mapped to (|F|,) for clipping
        # action_edge gives the edge index for each action slot
        self._max_ship = graph.edge_ship_bounds[graph.action_edge, 1]  # (|F|,)

        # Precompute valid (node, SKU) indices from the primary action map.
        # This is a static graph mask — avoids .any() sync in __call__.
        valid = self._primary_action_idx >= 0  # (N, K) mask
        node_idx, sku_idx = torch.where(valid)  # each (num_valid,)
        self._valid_node_idx = node_idx          # (num_valid,) int64
        self._valid_sku_idx = sku_idx            # (num_valid,) int64
        self._valid_act_idx = self._primary_action_idx[node_idx, sku_idx]  # (num_valid,)
        self._has_valid_actions = node_idx.numel() > 0

        # Lazy-allocated buffer for _compute_inventory_position (avoids
        # per-step GPU allocation during baseline rollouts).
        self._ip_buffer: Tensor | None = None

    def __call__(self, state: SimState) -> Tensor:
        """Compute replenishment actions from current state.

        Parameters
        ----------
        state : SimState
            Current simulator state. Uses ``inventory`` and ``pipeline``.

        Returns
        -------
        actions : Tensor, shape (B, |F|)
            Requested shipment quantities for each eligible (edge, SKU) pair.
        """
        graph = self.graph
        B = state.inventory.shape[0]
        F = graph.num_actions

        # -- Inventory position: IP[b, n, k] = I[b,n,k] + sum of inbound pipeline
        # Lazy-allocate the IP scatter buffer on first call.
        B = state.inventory.shape[0]
        if (
            self._ip_buffer is None
            or self._ip_buffer.shape[0] != B
            or self._ip_buffer.device != state.inventory.device
        ):
            self._ip_buffer = torch.zeros(
                B, graph.num_nodes, graph.num_skus,
                dtype=torch.float32, device=state.inventory.device,
            )
        ip = _compute_inventory_position(state, graph, self._ip_buffer)  # (B, N, K)

        # -- Reorder decision: where IP < s, order (S - IP); else 0
        order_qty = torch.where(
            ip < self._s.unsqueeze(0),  # (1, N, K) broadcast to (B, N, K)
            self._S.unsqueeze(0) - ip,
            0.0,
        )  # (B, N, K)

        # -- Map node/SKU orders to the (B, |F|) action tensor via primary edges
        actions = torch.zeros(B, F, dtype=torch.float32, device=ip.device)

        if self._has_valid_actions:
            # Use precomputed valid indices (static graph mask; no per-step sync).
            qty = order_qty[:, self._valid_node_idx, self._valid_sku_idx]  # (B, num_valid)
            actions.scatter_(1, self._valid_act_idx.unsqueeze(0).expand(B, -1), qty)

        # -- Clip to edge max shipment bounds
        actions = torch.clamp(actions, max=self._max_ship.unsqueeze(0))

        return actions


def _compute_inventory_position(
    state: SimState,
    graph: CompiledGraph,
    buffer: Tensor | None = None,
) -> Tensor:
    """Compute inventory position per node per SKU.

    IP[b, n, k] = I[b, n, k] + sum_{e in E_in(n)} sum_{tau} P[b, e, k, tau]

    Equation (IP) from docs/math_appendix.md A.2.
    """
    B, N, K = state.inventory.shape

    # Sum pipeline across all lead-time buckets: (B, E, K)
    pipeline_total = state.pipeline.sum(dim=-1)  # (B, E, K)

    # Sum inbound pipeline per destination node using scatter_add
    # edge_dst: (E,) -> destination node index for each edge
    edge_dst = graph.edge_dst  # (E,)

    # Expand edge_dst for scatter: (1, E, 1) -> (B, E, K)
    dst_expanded = edge_dst.view(1, -1, 1).expand(B, -1, K)

    # Scatter-add pipeline totals to destination nodes
    if buffer is not None:
        inbound_pipeline = buffer.zero_()
    else:
        inbound_pipeline = torch.zeros(
            B, N, K, dtype=torch.float32, device=state.inventory.device
        )
    inbound_pipeline.scatter_add_(1, dst_expanded, pipeline_total)

    return state.inventory + inbound_pipeline


def _build_primary_action_map(
    config: SSPolicyConfig, graph: CompiledGraph
) -> Tensor:
    """Build (N, K) tensor mapping each (node, SKU) to its primary action index.

    For each controllable node with a policy entry, and for each SKU eligible
    on at least one inbound edge, find the primary inbound edge (lowest
    priority_rank, ties broken by edge tensor index which preserves edge_id
    lexicographic order from compilation).

    Returns -1 for (node, SKU) pairs without a valid primary edge.
    """
    N = graph.num_nodes
    K = graph.num_skus
    device = graph.device

    primary_map = torch.full(
        (N, K), -1, dtype=torch.int64, device=device
    )

    # Build a reverse lookup: action index for a given (edge_idx, sku_idx)
    # action_edge and action_sku are sorted by (edge, sku) from compilation
    action_lookup: dict[tuple[int, int], int] = {}
    for f_idx in range(graph.num_actions):
        e = int(graph.action_edge[f_idx].item())
        k = int(graph.action_sku[f_idx].item())
        action_lookup[(e, k)] = f_idx

    # For each node with policy parameters, find primary inbound edge per SKU
    for node_name in config.parameters:
        n_idx = graph.node_name_to_idx.get(node_name)
        if n_idx is None:
            raise ValueError(
                f"Policy node '{node_name}' not found in compiled graph. "
                f"Known nodes: {sorted(graph.node_idx_to_name.values())}"
            )

        # Get inbound edges for this node (from padded tensor, -1 = pad)
        inbound = graph.inbound_edges[n_idx]  # (max_in_degree,)
        valid_inbound = inbound[inbound >= 0].tolist()

        if not valid_inbound:
            continue

        # For each SKU, find the primary inbound edge that carries it
        for k_idx in range(K):
            # Filter to edges that are eligible for this SKU
            candidates = []
            for e_idx in valid_inbound:
                if graph.edge_sku_mask[e_idx, k_idx]:
                    priority = graph.edge_priority[e_idx].item()
                    candidates.append((priority, e_idx))

            if not candidates:
                continue

            # Sort by (priority_rank, edge_idx) — edge_idx preserves
            # edge_id lexicographic order from compilation
            candidates.sort()
            primary_edge = candidates[0][1]

            # Look up the action index for this (edge, SKU)
            act_idx = action_lookup.get((primary_edge, k_idx))
            if act_idx is not None:
                primary_map[n_idx, k_idx] = act_idx

    return primary_map
