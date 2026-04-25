"""CompiledGraph dataclass — holds all index tensors produced by the graph compiler.

All tensors are placed on the device specified at compilation time.
Shapes use N=nodes, E=edges, K=SKUs, F=eligible (edge,SKU) pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class CapacityPools:
    """Precomputed capacity-pool tensors for runtime constraint checking.

    Attributes
    ----------
    edge_pool_idx : Tensor, shape (E,), int64
        For each edge, the index of its capacity pool (-1 if unconstrained).
    pool_daily_cap : Tensor, shape (num_pools,), float32
        Averaged per-step (daily) capacity limit for each pool.
        Preserved for backwards compatibility; prefer time-bucketed caps.
    pool_bucket_daily_caps : Tensor, shape (num_pools, num_buckets), float32
        Per-bucket daily capacity for each pool.  When ``num_buckets == 0``
        (no constraints), shape is ``(0, 0)``.
    bucket_day_boundaries : Tensor, shape (num_buckets + 1,), int64
        Cumulative day offsets marking bucket start/end boundaries.
        ``bucket_day_boundaries[i]`` is the first day of bucket *i*;
        ``bucket_day_boundaries[-1]`` is the total cycle length.
        Empty (shape ``(0,)``) when there are no constraints.
    pool_edge_coeff : Tensor, shape (E,), float32
        Coefficient applied to shipment quantity when consuming pool capacity.
        0.0 for edges that are not members of any pool.
    """

    edge_pool_idx: Tensor   # (E,)  int64, -1 = unconstrained
    pool_daily_cap: Tensor  # (num_pools,) float32  — averaged fallback
    pool_bucket_daily_caps: Tensor  # (num_pools, num_buckets) float32
    bucket_day_boundaries: Tensor   # (num_buckets + 1,) int64
    pool_edge_coeff: Tensor  # (E,) float32
    cycle_length: int = 0   # Total cycle length in days (Python int, no .item() needed)


@dataclass
class CompiledGraph:
    """Immutable compiled graph representation used by the simulator.

    Created once from the 6 compiled-graph CSVs and consumed read-only
    at simulation runtime.  All tensors reside on ``device``.

    Attributes
    ----------
    compiled_graph_id : str
        Unique identifier for this compilation run.
    graph_name : str
        Human-readable name.
    num_nodes : int  (N)
    num_edges : int  (E)
    num_skus : int   (K)
    num_actions : int  (|F|)

    node_id_to_idx : dict[int, int]
        Maps raw CSV node_id → tensor index 0..N-1 (sorted by node_id).
    edge_id_to_idx : dict[str, int]
        Maps raw CSV edge_id string → tensor index 0..E-1.
    sku_id_to_idx : dict[int, int]
        Maps raw CSV sku_id → tensor index 0..K-1 (sorted by sku_id).
    node_idx_to_name : dict[int, str]
        Maps tensor index → human-readable name from data_contract convention.

    node_types : Tensor (N,) int64
        Node role enum: 0=SUPPLIER, 1=WAREHOUSE, 2=RETAILER, 3=DC.
    retailer_mask : Tensor (N,) bool
        True for RETAILER nodes (demand-bearing).
    supplier_mask : Tensor (N,) bool
        True for SUPPLIER nodes (infinite-stock sources).

    edge_src : Tensor (E,) int64
        Tensor-index of source node for each edge.
    edge_dst : Tensor (E,) int64
        Tensor-index of destination node for each edge.
    lane_types : Tensor (E,) int64
        Lane type enum: 0=INBOUND, 1=DELIVERY, 2=TRANSFER.
    edge_priority : Tensor (E,) int64
        priority_rank values from compiled_edges.csv (lower = higher priority).

    edge_sku_mask : Tensor (E, K) bool
        True where SKU k is eligible to flow on edge e.
    edge_sku_mask_f32 : Tensor (E, K) float32
        Float32 cast of ``edge_sku_mask`` cached at compile time so the
        rationing hot path can broadcast-multiply without per-step casts.
    action_edge : Tensor (|F|,) int64
        Edge index for each eligible (edge, SKU) pair, sorted (edge, sku).
    action_sku : Tensor (|F|,) int64
        SKU index for each eligible (edge, SKU) pair, sorted (edge, sku).

    inbound_edges : Tensor (N, max_in_degree) int64
        Padded inbound edge indices per node; -1 = padding.
    outbound_edges : Tensor (N, max_out_degree) int64
        Padded outbound edge indices per node; -1 = padding.

    edge_costs : Tensor (E, K) float32
        Resolved variable (per-unit) transport cost for each (edge, SKU).
        Uses SKU-level override if present, else edge default.
    edge_fixed_costs : Tensor (E,) float32
        Fixed cost per shipment per edge (0.0 if not specified).
    edge_ship_bounds : Tensor (E, 2) float32
        [:, 0] = min shipment qty, [:, 1] = max shipment qty.
        0.0 / inf used when unspecified.
    capacity_pools : CapacityPools
        Precomputed capacity constraint tensors.

    device : torch.device
    """

    # Metadata
    compiled_graph_id: str
    graph_name: str
    num_nodes: int
    num_edges: int
    num_skus: int
    num_actions: int

    # Index mappings (Python-side, not tensors)
    node_id_to_idx: dict[int, int]
    edge_id_to_idx: dict[str, int]
    sku_id_to_idx: dict[int, int]
    node_idx_to_name: dict[int, str]

    # Node tensors
    node_types: Tensor       # (N,) int64
    retailer_mask: Tensor    # (N,) bool
    supplier_mask: Tensor    # (N,) bool

    # Edge tensors
    edge_src: Tensor         # (E,) int64
    edge_dst: Tensor         # (E,) int64
    lane_types: Tensor       # (E,) int64
    edge_priority: Tensor    # (E,) int64

    # Eligibility
    edge_sku_mask: Tensor    # (E, K) bool
    edge_sku_mask_f32: Tensor  # (E, K) float32, cached cast for hot-path multiplies
    action_edge: Tensor      # (|F|,) int64
    action_sku: Tensor       # (|F|,) int64

    # Adjacency (padded)
    inbound_edges: Tensor    # (N, max_in_degree) int64, -1 = pad
    outbound_edges: Tensor   # (N, max_out_degree) int64, -1 = pad

    # Cost tensors
    edge_costs: Tensor       # (E, K) float32  variable transport cost
    edge_fixed_costs: Tensor # (E,) float32
    edge_ship_bounds: Tensor # (E, 2) float32  [min, max]


    # Capacity
    capacity_pools: CapacityPools

    # Node-level capacity constraints (A.7)
    node_storage_cap: Tensor     # (N,) float32, inf = unconstrained (X1)
    supplier_out_cap: Tensor     # (N,) float32, inf = unconstrained (X2, only supplier slots)
    has_finite_storage_cap: bool  # True if any node has finite storage cap (avoids hot-path sync)
    has_finite_supplier_cap: bool  # True if any supplier has finite outbound cap

    # Derived convenience fields (built at compile time)
    retailer_indices: Tensor   # (N_ret,) int64 — torch.where(retailer_mask)[0]
    node_name_to_idx: dict[str, int]  # reverse of node_idx_to_name

    device: torch.device

    def serviceable_sku_ids(self, node_idx: int) -> set[int]:
        """Return the set of SKU IDs reachable at *node_idx* via inbound edges.

        A SKU is serviceable at a node if at least one inbound edge carries it
        (``edge_sku_mask[e, k]`` is True for some inbound edge *e*).  Supplier
        nodes have no inbound edges and return an empty set.
        """
        sku_idx_to_id = {idx: sid for sid, idx in self.sku_id_to_idx.items()}
        inbound = self.inbound_edges[node_idx]
        valid_inbound = inbound[inbound >= 0]
        if valid_inbound.numel() == 0:
            return set()
        serviceable_mask = self.edge_sku_mask[valid_inbound].any(dim=0)
        return {
            sku_idx_to_id[int(k)]
            for k in serviceable_mask.nonzero(as_tuple=False).flatten().tolist()
        }

    def serviceable_skus_by_node(self) -> dict[str, set[int]]:
        """Return ``{node_name: set_of_serviceable_sku_ids}`` for every node."""
        result: dict[str, set[int]] = {}
        for n_idx in range(self.num_nodes):
            name = self.node_idx_to_name[n_idx]
            result[name] = self.serviceable_sku_ids(n_idx)
        return result


# ---------------------------------------------------------------------------
# Node type and lane type enumerations used when building tensors
# ---------------------------------------------------------------------------

NODE_TYPE_SUPPLIER = 0
NODE_TYPE_WAREHOUSE = 1
NODE_TYPE_RETAILER = 2
NODE_TYPE_DC = 3

NODE_TYPE_MAP: dict[str, int] = {
    "SUPPLIER": NODE_TYPE_SUPPLIER,
    "WAREHOUSE": NODE_TYPE_WAREHOUSE,
    "RETAILER": NODE_TYPE_RETAILER,
    "DC": NODE_TYPE_DC,
}

LANE_TYPE_INBOUND = 0
LANE_TYPE_DELIVERY = 1
LANE_TYPE_TRANSFER = 2

LANE_TYPE_MAP: dict[str, int] = {
    "INBOUND": LANE_TYPE_INBOUND,
    "DELIVERY": LANE_TYPE_DELIVERY,
    "TRANSFER": LANE_TYPE_TRANSFER,
}
