"""Graph-to-tensor compiler.

Loads the 6 compiled-graph CSVs from a directory and produces a
:class:`CompiledGraph` with all index tensors placed on ``device``.

Loading order follows the spec in ``configs/networks/COMPILED_GRAPH_SPEC.md``:
  1. compiled_graphs.csv
  2. compiled_nodes.csv
  3. compiled_edges.csv
  4. compiled_edge_skus.csv
  5. compiled_capacity_constraints.csv
  6. compiled_capacity_constraint_members.csv
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path

import torch

from inventory_lab.graph.types import (
    LANE_TYPE_MAP,
    NODE_TYPE_MAP,
    CapacityPools,
    CompiledGraph,
)

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compile_graph(
    csv_dir: str | Path,
    device: str | torch.device = "cpu",
) -> CompiledGraph:
    """Load CSVs from *csv_dir* and return a :class:`CompiledGraph`.

    Parameters
    ----------
    csv_dir:
        Directory that contains the 6 compiled-graph CSV files.
    device:
        PyTorch device string or object.  All tensors are placed here.

    Raises
    ------
    FileNotFoundError
        If any required CSV is missing.
    ValueError
        If the graph data is structurally invalid (unknown endpoints, etc.).
    """
    csv_dir = Path(csv_dir)
    dev = torch.device(device)

    # ------------------------------------------------------------------
    # Step 1: compiled_graphs.csv
    # ------------------------------------------------------------------
    graphs_rows = _read_csv(csv_dir / "compiled_graphs.csv")
    if not graphs_rows:
        raise ValueError("compiled_graphs.csv is empty")
    meta = graphs_rows[0]
    compiled_graph_id: str = meta["compiled_graph_id"]
    graph_name: str = meta["graph_name"]

    # ------------------------------------------------------------------
    # Step 2: compiled_nodes.csv
    # ------------------------------------------------------------------
    nodes_rows = _read_csv(csv_dir / "compiled_nodes.csv")
    nodes_rows = [r for r in nodes_rows if r["compiled_graph_id"] == compiled_graph_id]
    # Sort by node_id for stable tensor indexing
    nodes_rows.sort(key=lambda r: int(r["node_id"]))

    node_id_to_idx: dict[int, int] = {}
    node_idx_to_name: dict[int, str] = {}
    node_type_list: list[int] = []
    # Per-type sequential counters for canonical names (supplier_0, warehouse_0, ...)
    # per docs/data_contract.md node ID mapping convention.
    _type_counters: dict[str, int] = {}

    for idx, row in enumerate(nodes_rows):
        nid = int(row["node_id"])
        ntype_str = row["node_type"].strip().upper()
        if ntype_str not in NODE_TYPE_MAP:
            raise ValueError(f"Unknown node_type '{ntype_str}' for node_id={nid}")
        node_id_to_idx[nid] = idx
        # Canonical name: <type_lower>_<sequential_index_within_type>
        # Matches the data_contract convention: retailer_0, retailer_1, etc.
        type_key = ntype_str.lower()
        type_seq = _type_counters.get(type_key, 0)
        node_idx_to_name[idx] = f"{type_key}_{type_seq}"
        _type_counters[type_key] = type_seq + 1
        node_type_list.append(NODE_TYPE_MAP[ntype_str])

    N = len(nodes_rows)
    if N == 0:
        raise ValueError("compiled_nodes.csv contains no rows for this graph_id")

    node_types_t = torch.tensor(node_type_list, dtype=torch.int64, device=dev)

    # ------------------------------------------------------------------
    # Step 3: compiled_edges.csv
    # ------------------------------------------------------------------
    edges_rows = _read_csv(csv_dir / "compiled_edges.csv")
    edges_rows = [r for r in edges_rows if r["compiled_graph_id"] == compiled_graph_id]
    # Stable ordering by edge_id (lexicographic; E-1 < E-2 ... < E-7 etc.)
    edges_rows.sort(key=lambda r: _edge_sort_key(r["edge_id"]))

    edge_id_to_idx: dict[str, int] = {}
    edge_src_list: list[int] = []
    edge_dst_list: list[int] = []
    lane_type_list: list[int] = []
    edge_priority_list: list[int] = []
    edge_cost_per_unit: list[float] = []
    edge_cost_per_ship: list[float] = []
    edge_min_ship: list[float] = []
    edge_max_ship: list[float] = []
    # Map lane_id -> edge_idx (for capacity member resolution)
    lane_id_to_edge_idx: dict[int, int] = {}

    for idx, row in enumerate(edges_rows):
        eid = row["edge_id"].strip()
        from_nid = int(row["from_node_id"])
        to_nid = int(row["to_node_id"])

        if from_nid not in node_id_to_idx:
            raise ValueError(
                f"Edge {eid}: from_node_id={from_nid} not in compiled_nodes"
            )
        if to_nid not in node_id_to_idx:
            raise ValueError(
                f"Edge {eid}: to_node_id={to_nid} not in compiled_nodes"
            )

        lane_str = row["lane_type"].strip().upper()
        if lane_str not in LANE_TYPE_MAP:
            raise ValueError(f"Edge {eid}: unknown lane_type '{lane_str}'")

        edge_id_to_idx[eid] = idx
        edge_src_list.append(node_id_to_idx[from_nid])
        edge_dst_list.append(node_id_to_idx[to_nid])
        lane_type_list.append(LANE_TYPE_MAP[lane_str])
        edge_priority_list.append(int(row["priority_rank"]))
        edge_cost_per_unit.append(float(row["cost_per_unit"]))
        edge_cost_per_ship.append(_parse_float_or(row.get("cost_per_shipment", ""), 0.0))
        edge_min_ship.append(_parse_float_or(row.get("min_ship_qty", ""), 0.0))
        edge_max_ship.append(_parse_float_or(row.get("max_ship_qty", ""), math.inf))
        lid = int(row["lane_id"])
        if lid in lane_id_to_edge_idx:
            raise ValueError(
                f"Duplicate lane_id={lid} in compiled_edges.csv "
                f"(edges '{eid}' and "
                f"'{edges_rows[lane_id_to_edge_idx[lid]]['edge_id'].strip()}')"
            )
        lane_id_to_edge_idx[lid] = idx

    E = len(edges_rows)
    if E == 0:
        raise ValueError("compiled_edges.csv contains no rows for this graph_id")

    edge_src_t = torch.tensor(edge_src_list, dtype=torch.int64, device=dev)
    edge_dst_t = torch.tensor(edge_dst_list, dtype=torch.int64, device=dev)
    lane_types_t = torch.tensor(lane_type_list, dtype=torch.int64, device=dev)
    edge_priority_t = torch.tensor(edge_priority_list, dtype=torch.int64, device=dev)

    # ------------------------------------------------------------------
    # Step 4: compiled_edge_skus.csv
    # ------------------------------------------------------------------
    edge_skus_rows = _read_csv(csv_dir / "compiled_edge_skus.csv")
    edge_skus_rows = [
        r for r in edge_skus_rows if r["compiled_graph_id"] == compiled_graph_id
    ]

    # Build sorted SKU index from unique sku_id values
    all_sku_ids = sorted({int(r["sku_id"]) for r in edge_skus_rows})
    sku_id_to_idx: dict[int, int] = {sid: i for i, sid in enumerate(all_sku_ids)}
    K = len(all_sku_ids)
    if K == 0:
        raise ValueError("compiled_edge_skus.csv contains no SKUs for this graph_id")

    # Build edge_sku_mask (E, K) and resolve per-(edge,SKU) cost/min overrides
    edge_sku_mask_arr = [[False] * K for _ in range(E)]
    # cost_per_unit resolved: start with edge default, apply SKU override
    edge_costs_arr = [[edge_cost_per_unit[e] for _ in range(K)] for e in range(E)]
    for row in edge_skus_rows:
        eid = row["edge_id"].strip()
        if eid not in edge_id_to_idx:
            raise ValueError(
                f"compiled_edge_skus references unknown edge_id '{eid}'"
            )
        e = edge_id_to_idx[eid]
        k = sku_id_to_idx[int(row["sku_id"])]
        edge_sku_mask_arr[e][k] = True

        cpu_override = row.get("cost_per_unit", "").strip()
        if cpu_override:
            edge_costs_arr[e][k] = float(cpu_override)

    edge_sku_mask_t = torch.tensor(edge_sku_mask_arr, dtype=torch.bool, device=dev)  # (E,K)
    edge_sku_mask_f32_t = edge_sku_mask_t.to(torch.float32)  # cached for hot-path multiplies
    edge_costs_t = torch.tensor(edge_costs_arr, dtype=torch.float32, device=dev)     # (E,K)

    # action_edge, action_sku: indices of eligible (edge,SKU) pairs, sorted by (edge, sku)
    F_pairs = [
        (e, k)
        for e in range(E)
        for k in range(K)
        if edge_sku_mask_arr[e][k]
    ]
    F = len(F_pairs)
    action_edge_t = torch.tensor([p[0] for p in F_pairs], dtype=torch.int64, device=dev)
    action_sku_t  = torch.tensor([p[1] for p in F_pairs], dtype=torch.int64, device=dev)

    # ------------------------------------------------------------------
    # Derived node masks
    # ------------------------------------------------------------------
    retailer_mask_t = node_types_t == NODE_TYPE_MAP["RETAILER"]
    supplier_mask_t = node_types_t == NODE_TYPE_MAP["SUPPLIER"]

    # ------------------------------------------------------------------
    # Padded adjacency lists
    # ------------------------------------------------------------------
    inbound_edges_t, outbound_edges_t = _build_adjacency(
        N, E, edge_src_list, edge_dst_list, dev
    )

    # ------------------------------------------------------------------
    # Edge cost/bounds tensors
    # ------------------------------------------------------------------
    edge_fixed_costs_t = torch.tensor(edge_cost_per_ship, dtype=torch.float32, device=dev)
    edge_ship_bounds_arr = list(zip(edge_min_ship, edge_max_ship, strict=True))
    edge_ship_bounds_t = torch.tensor(
        edge_ship_bounds_arr, dtype=torch.float32, device=dev
    )  # (E, 2)

    # ------------------------------------------------------------------
    # Step 5 & 6: capacity constraints
    # ------------------------------------------------------------------
    cap_constraints_rows = _read_csv(csv_dir / "compiled_capacity_constraints.csv")
    cap_constraints_rows = [
        r for r in cap_constraints_rows
        if r["compiled_graph_id"] == compiled_graph_id
    ]
    cap_members_rows = _read_csv(csv_dir / "compiled_capacity_constraint_members.csv")
    cap_members_rows = [
        r for r in cap_members_rows
        if r["compiled_graph_id"] == compiled_graph_id
    ]

    capacity_pools = _build_capacity_pools(
        E, cap_constraints_rows, cap_members_rows, lane_id_to_edge_idx, dev
    )

    # Node-level capacity constraints (A.7) — default to inf (unconstrained)
    node_storage_cap_t = torch.full((N,), math.inf, dtype=torch.float32, device=dev)
    supplier_out_cap_t = torch.full((N,), math.inf, dtype=torch.float32, device=dev)
    has_finite_storage_cap = False
    has_finite_supplier_cap = False

    # Derived convenience fields
    retailer_indices_t = torch.where(retailer_mask_t)[0]  # (N_ret,) int64
    name_to_idx = {name: idx for idx, name in node_idx_to_name.items()}

    return CompiledGraph(
        compiled_graph_id=compiled_graph_id,
        graph_name=graph_name,
        num_nodes=N,
        num_edges=E,
        num_skus=K,
        num_actions=F,
        node_id_to_idx=node_id_to_idx,
        edge_id_to_idx=edge_id_to_idx,
        sku_id_to_idx=sku_id_to_idx,
        node_idx_to_name=node_idx_to_name,
        node_types=node_types_t,
        retailer_mask=retailer_mask_t,
        supplier_mask=supplier_mask_t,
        edge_src=edge_src_t,
        edge_dst=edge_dst_t,
        lane_types=lane_types_t,
        edge_priority=edge_priority_t,
        edge_sku_mask=edge_sku_mask_t,
        edge_sku_mask_f32=edge_sku_mask_f32_t,
        action_edge=action_edge_t,
        action_sku=action_sku_t,
        inbound_edges=inbound_edges_t,
        outbound_edges=outbound_edges_t,
        edge_costs=edge_costs_t,
        edge_fixed_costs=edge_fixed_costs_t,
        edge_ship_bounds=edge_ship_bounds_t,
        capacity_pools=capacity_pools,
        node_storage_cap=node_storage_cap_t,
        supplier_out_cap=supplier_out_cap_t,
        has_finite_storage_cap=has_finite_storage_cap,
        has_finite_supplier_cap=has_finite_supplier_cap,
        retailer_indices=retailer_indices_t,
        node_name_to_idx=name_to_idx,
        device=dev,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file and return a list of dicts (one per row).

    Uses Python's ``csv.DictReader`` for robust handling of quoted fields,
    commas within values, and variable column ordering.
    """
    import csv

    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            # Strip whitespace from keys and values
            rows.append({k.strip(): (v.strip() if v else "") for k, v in row.items()})
    return rows


def _parse_float_or(value: str, default: float) -> float:
    """Return float(value) if non-empty, else default."""
    v = value.strip()
    if v == "":
        return default
    return float(v)


def _edge_sort_key(edge_id: str) -> tuple[str, int]:
    """Sort key for edge IDs like 'E-1', 'E-7', 'E-10'.

    Returns (prefix, numeric_suffix) so that 'E-2' < 'E-10'.
    """
    parts = edge_id.rsplit("-", 1)
    try:
        return (parts[0], int(parts[1]))
    except (IndexError, ValueError):
        return (edge_id, 0)


def _build_adjacency(
    N: int,
    E: int,
    edge_src: list[int],
    edge_dst: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded inbound and outbound edge-index tensors.

    Returns
    -------
    inbound_edges  : (N, max_in_degree)  int64, padding = -1
    outbound_edges : (N, max_out_degree) int64, padding = -1
    """
    inbound: list[list[int]] = [[] for _ in range(N)]
    outbound: list[list[int]] = [[] for _ in range(N)]
    for e, (src, dst) in enumerate(zip(edge_src, edge_dst, strict=True)):
        outbound[src].append(e)
        inbound[dst].append(e)

    max_in = max((len(lst) for lst in inbound), default=0)
    max_out = max((len(lst) for lst in outbound), default=0)
    # Ensure at least width 1 so shape is well-defined
    max_in = max(max_in, 1)
    max_out = max(max_out, 1)

    in_arr = [lst + [-1] * (max_in - len(lst)) for lst in inbound]
    out_arr = [lst + [-1] * (max_out - len(lst)) for lst in outbound]

    return (
        torch.tensor(in_arr, dtype=torch.int64, device=device),
        torch.tensor(out_arr, dtype=torch.int64, device=device),
    )


def _build_capacity_pools(
    E: int,
    constraints_rows: list[dict[str, str]],
    members_rows: list[dict[str, str]],
    lane_id_to_edge_idx: dict[int, int],
    device: torch.device,
) -> CapacityPools:
    """Build CapacityPools tensors from constraint and member CSV rows.

    Strategy: one pool per distinct capacity_pool_id.  Each pool stores
    per-bucket daily capacities and bucket day boundaries so that the
    rationing module can enforce time-varying capacity constraints.

    Capacity constraint members with ``member_type=NODE`` are ignored
    (only ``LANE`` members are processed).
    """
    if not constraints_rows:
        # No capacity constraints: all edges unconstrained
        edge_pool_idx = torch.full((E,), -1, dtype=torch.int64, device=device)
        pool_daily_cap = torch.zeros(0, dtype=torch.float32, device=device)
        pool_bucket_daily_caps = torch.zeros(0, 0, dtype=torch.float32, device=device)
        bucket_day_boundaries = torch.zeros(0, dtype=torch.int64, device=device)
        pool_edge_coeff = torch.zeros(E, dtype=torch.float32, device=device)
        return CapacityPools(
            edge_pool_idx, pool_daily_cap, pool_bucket_daily_caps,
            bucket_day_boundaries, pool_edge_coeff,
        )

    # Gather pool_ids in sorted order for stable indexing
    pool_ids_sorted = sorted({int(r["capacity_pool_id"]) for r in constraints_rows})
    pool_id_to_idx: dict[int, int] = {pid: i for i, pid in enumerate(pool_ids_sorted)}

    # Group constraint rows by pool, sorted by bucket start date.
    # All pools must share the same bucket boundaries (same calendar).
    pool_buckets: dict[int, list[dict[str, str]]] = {pid: [] for pid in pool_ids_sorted}
    for row in constraints_rows:
        pid = int(row["capacity_pool_id"])
        pool_buckets[pid].append(row)
    for pid in pool_ids_sorted:
        pool_buckets[pid].sort(key=lambda r: r["bucket_start_ts"])

    # Build bucket boundaries from the first pool (all pools share the same calendar).
    ref_buckets = pool_buckets[pool_ids_sorted[0]]
    # Compute day boundaries relative to the earliest bucket start.
    ref_start = _parse_date(ref_buckets[0]["bucket_start_ts"])
    day_boundaries: list[int] = []
    for row in ref_buckets:
        start = _parse_date(row["bucket_start_ts"])
        day_boundaries.append((start - ref_start).days)
    # Final boundary: end of last bucket
    last_end = _parse_date(ref_buckets[-1]["bucket_end_ts"])
    day_boundaries.append((last_end - ref_start).days)

    bucket_day_boundaries_t = torch.tensor(day_boundaries, dtype=torch.int64, device=device)

    # Build per-pool, per-bucket daily caps.
    bucket_daily_caps: list[list[float]] = []
    pool_avg_daily: list[float] = []
    for pid in pool_ids_sorted:
        buckets = pool_buckets[pid]
        daily_caps_for_pool: list[float] = []
        total_cap = 0.0
        total_days = 0.0
        for row in buckets:
            cap_val = float(row["capacity_value"])
            start = _parse_date(row["bucket_start_ts"])
            end = _parse_date(row["bucket_end_ts"])
            days = max((end - start).days, 1)
            daily_caps_for_pool.append(cap_val / days)
            total_cap += cap_val
            total_days += days
        bucket_daily_caps.append(daily_caps_for_pool)
        pool_avg_daily.append(total_cap / total_days)

    pool_daily_cap_t = torch.tensor(pool_avg_daily, dtype=torch.float32, device=device)
    pool_bucket_daily_caps_t = torch.tensor(
        bucket_daily_caps, dtype=torch.float32, device=device,
    )  # (num_pools, num_buckets)

    # Assign each edge to a pool via member table (member_type=LANE).
    # Track assignments to detect duplicates.
    edge_pool_idx_list = [-1] * E
    edge_coeff_list = [0.0] * E
    _edge_pool_source: dict[int, tuple[int, str]] = {}  # edge_idx -> (pool_idx, constraint_id)

    for row in members_rows:
        if row["member_type"].strip().upper() != "LANE":
            continue
        lane_id = int(row["member_id"])
        if lane_id not in lane_id_to_edge_idx:
            raise ValueError(
                f"Capacity constraint member references unknown lane_id={lane_id} "
                f"(constraint_id={row['capacity_constraint_id']!r}); "
                f"no matching edge in compiled_edges.csv"
            )
        e = lane_id_to_edge_idx[lane_id]
        # Find which constraint this member belongs to, then get pool_id
        constraint_id = row["capacity_constraint_id"].strip()
        # Find pool_id for this constraint
        pool_id = _find_pool_id(constraint_id, constraints_rows)
        if pool_id is None:
            continue
        # Reject assignment to *different* pools for the same edge.
        # Same-pool duplicates (multiple time-bucket constraints) are allowed.
        pool_idx = pool_id_to_idx[pool_id]
        if e in _edge_pool_source:
            prev_pool_idx, prev_cid = _edge_pool_source[e]
            if prev_pool_idx != pool_idx:
                raise ValueError(
                    f"Conflicting capacity-pool assignment for lane_id={lane_id} "
                    f"(edge idx {e}): pool {prev_pool_idx} via '{prev_cid}' vs "
                    f"pool {pool_idx} via '{constraint_id}'"
                )
            # Same pool, different bucket — skip redundant assignment
            continue
        _edge_pool_source[e] = (pool_idx, constraint_id)
        edge_pool_idx_list[e] = pool_idx
        edge_coeff_list[e] = float(row["coefficient"])

    edge_pool_idx_t = torch.tensor(edge_pool_idx_list, dtype=torch.int64, device=device)
    pool_edge_coeff_t = torch.tensor(edge_coeff_list, dtype=torch.float32, device=device)

    # Precompute cycle length as a Python int to avoid .item() in the hot path.
    cycle_len = int(day_boundaries[-1]) if day_boundaries else 0

    return CapacityPools(
        edge_pool_idx_t, pool_daily_cap_t, pool_bucket_daily_caps_t,
        bucket_day_boundaries_t, pool_edge_coeff_t, cycle_len,
    )


def _find_pool_id(
    constraint_id: str,
    constraints_rows: list[dict[str, str]],
) -> int | None:
    for row in constraints_rows:
        if row["capacity_constraint_id"].strip() == constraint_id:
            return int(row["capacity_pool_id"])
    return None


def _parse_date(ts_str: str) -> datetime.date:
    """Parse an ISO date string (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS) to datetime.date."""
    ts_str = ts_str.strip().split("T")[0]
    parts = ts_str.split("-")
    return datetime.date(int(parts[0]), int(parts[1]), int(parts[2]))
