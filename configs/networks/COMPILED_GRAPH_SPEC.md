# Compiled Graph Specification

This document defines the six CSV files that constitute a compiled simulation
graph.  A simulation engine loads these files to obtain a fully resolved,
immutable snapshot of the supply-chain network for a single scenario and time
horizon.

All rule resolution, eligibility filtering, override application, and capacity
membership has already been materialized by the compiler.  The simulation
engine does **not** need access to any master data at runtime.

---

## Scope and Responsibilities

The compiled graph defines the **physical network topology and operational
constraints** of the supply chain.  It answers: *where can things go, what can
move where, how fast, at what cost, and subject to what throughput limits?*

The **simulation engine** is responsible for everything else required to run an
inventory simulation.  The boundary is:

| Compiled Graph (this spec) | Simulation Engine |
|---|---|
| Network nodes (locations) | Demand forecasts and demand streams |
| Transport edges (lanes) with costs and lead times | Inventory policies (reorder points, safety stock, review periods) |
| Per-edge SKU flow eligibility | Initial inventory positions |
| Per-edge SKU-level parameter overrides | Holding cost rates |
| Shared capacity constraints with time buckets | Stockout and backorder penalty costs |
| | Service level targets |
| | Supply and production schedules |
| | Allocation and fulfillment logic |

The compiled graph is **immutable** for a simulation run.  The simulation
engine reads it once at startup and does not modify it.  To evaluate a
different network configuration, recompile a new graph from updated master
data.

---

## General Conventions

- All files are UTF-8 CSV with a header row.
- Every file contains a `compiled_graph_id` column that ties all six files to
  the same compilation run.
- Timestamp columns use ISO 8601 format (`YYYY-MM-DDTHH:MM:SS` or
  `YYYY-MM-DD`).  An empty value means open-ended (no expiry).
- Integer columns use signed 64-bit integers.  An empty cell in a nullable
  integer column means the value is absent.
- Float columns use 64-bit IEEE 754.  An empty cell means the value is absent
  (use the edge-level default).
- All files are sorted by their primary key columns for deterministic output.

---

## 1. compiled_graphs.csv

One row per compilation run.  The simulation engine should load this first to
discover the `compiled_graph_id` and the simulation horizon.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `compiled_graph_id` | string | no | Deterministic identifier for this compiled graph (SHA-256 prefix derived from scenario, horizon, and compiler version). |
| `scenario_id` | integer | no | The master scenario that was compiled. |
| `graph_name` | string | no | Human-readable name for the graph. |
| `compile_ts` | timestamp | no | UTC timestamp when compilation was performed. |
| `compiler_version` | string | no | Semantic version of the compiler that produced this graph. |
| `horizon_start_ts` | timestamp | no | Start of the simulation horizon (inclusive). |
| `horizon_end_ts` | timestamp | no | End of the simulation horizon (exclusive). |
| `notes` | string | yes | Free-text compilation notes. |

**Primary key:** `compiled_graph_id`

---

## 2. compiled_nodes.csv

Every active network location within the simulation horizon.  Each node
represents a physical or logical site that can hold inventory, generate supply,
or generate demand.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `compiled_graph_id` | string | no | Foreign key to `compiled_graphs`. |
| `node_id` | integer | no | Unique location identifier. |
| `node_type` | string | no | One of `SUPPLIER`, `WAREHOUSE`, `DC`, `RETAILER` (extensible). Determines the node's role in the simulation. |
| `region_id` | integer | no | Geographic region the node belongs to. |
| `active_from_ts` | timestamp | no | Earliest time the node is active (inclusive). |
| `active_to_ts` | timestamp | yes | Latest time the node is active (exclusive). Empty means no expiry. |

**Primary key:** `(compiled_graph_id, node_id)`

### Node type semantics

| Node Type | Simulation Role |
|-----------|----------------|
| `SUPPLIER` | Generates or sources inventory.  Typically the origin of inbound lanes. |
| `WAREHOUSE` | Stores inventory and fulfills downstream orders.  May have both inbound and outbound edges. |
| `DC` | Distribution center.  Stores inventory and forwards it to downstream nodes (retailers or other DCs).  Does not generate demand.  Excluded from `retailer_mask` and `supplier_mask`.  Used in multi-tier topologies (e.g., `test_structure_1`) between warehouses and retailers. |
| `RETAILER` | Generates demand.  The destination of delivery edges.  Demand assortment determines which SKUs are sold here. |

---

## 3. compiled_edges.csv

Directed transport links between compiled nodes.  Each edge represents a lane
over which inventory can flow from `from_node_id` to `to_node_id`.  Edge-level
attributes are the **default** parameters for all SKUs on this edge unless
overridden in `compiled_edge_skus`.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `compiled_graph_id` | string | no | Foreign key to `compiled_graphs`. |
| `edge_id` | string | no | Deterministic edge identifier (format: `E-{lane_id}`). |
| `lane_id` | integer | no | The master lane this edge was derived from. |
| `from_node_id` | integer | no | Source node. Foreign key to `compiled_nodes.node_id`. |
| `to_node_id` | integer | no | Destination node. Foreign key to `compiled_nodes.node_id`. |
| `lane_type` | string | no | Category of the lane (e.g., `INBOUND`, `DELIVERY`, `TRANSFER`). |
| `transport_mode` | string | no | How goods move (e.g., `TRUCK`, `RAIL`, `AIR`, `OCEAN`). |
| `lead_time_days` | float | no | Default transit time in days. Retained as operational reference metadata; the simulator reads lead times from `lead_times/*.yaml`, not from this column. See `docs/data_contract.md`. |
| `cost_per_unit` | float | no | Default variable cost per unit shipped. |
| `cost_per_shipment` | float | yes | Fixed cost per shipment (empty if not applicable). |
| `min_ship_qty` | float | yes | Minimum shipment quantity (empty if unconstrained). |
| `max_ship_qty` | float | yes | Maximum shipment quantity (empty if unconstrained). |
| `priority_rank` | integer | no | Tie-breaking priority when multiple edges serve the same destination. Lower is higher priority. |
| `active_from_ts` | timestamp | no | Earliest time the edge is active (inclusive). |
| `active_to_ts` | timestamp | yes | Latest time the edge is active (exclusive). Empty means no expiry. |

**Primary key:** `(compiled_graph_id, edge_id)`

**Referential integrity:** Both `from_node_id` and `to_node_id` are guaranteed
to exist in `compiled_nodes`.

---

## 4. compiled_edge_skus.csv

Per-SKU flow eligibility and parameter overrides for each edge.  This is the
commodity-level flow authorization table.  A row in this table means the given
SKU is authorized to flow on the given edge.

If a `(compiled_graph_id, edge_id)` pair has **no** rows in this table, no SKUs
may flow on that edge (an impossible-flow condition flagged during compilation).

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `compiled_graph_id` | string | no | Foreign key to `compiled_graphs`. |
| `edge_id` | string | no | Foreign key to `compiled_edges.edge_id`. |
| `sku_id` | integer | no | The SKU authorized to flow on this edge. |
| `flow_status` | string | no | Always `ALLOW` in the compiled output (blocked SKUs are excluded). |
| `lead_time_days` | float | yes | SKU-specific lead time override. Retained as operational reference metadata; the simulator reads lead times from `lead_times/*.yaml`, not from this column. See `docs/data_contract.md`. |
| `cost_per_unit` | float | yes | SKU-specific cost override. **If empty, use the edge default from `compiled_edges.cost_per_unit`.** |
| `min_ship_qty` | float | yes | SKU-specific minimum ship quantity override. **If empty, use the edge default from `compiled_edges.min_ship_qty`.** |

**Primary key:** `(compiled_graph_id, edge_id, sku_id)`

### Attribute resolution rule

For any `(edge, sku)` pair, the effective parameter is:

```
effective_value = edge_sku_override  IF NOT NULL
                  ELSE edge_default  FROM compiled_edges
```

This applies independently to `lead_time_days`, `cost_per_unit`, and
`min_ship_qty`.

### What was resolved before you got here

The compiler already applied four layers of precedence to produce this table:

1. **Stocking eligibility** -- the SKU must be eligible at both the source and
   destination node of the edge.
2. **Retailer assortment** -- if the destination is a retailer, the SKU must be
   in the retailer's active assortment.
3. **Lane rules** -- rule-based ALLOW/BLOCK decisions using dimensional
   predicates (node types, regions, lane type, transport mode, product class
   hierarchy, SKU attributes, lane attributes).
4. **Lane-SKU overrides** -- explicit per-lane per-SKU overrides that take
   final precedence over everything above.

---

## 5. compiled_capacity_constraints.csv

Time-bucketed capacity limits.  Each row represents a maximum throughput for a
capacity pool over a specific time window.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `compiled_graph_id` | string | no | Foreign key to `compiled_graphs`. |
| `capacity_constraint_id` | string | no | Deterministic identifier (format: `CAP-{pool_id}-{bucket_start_iso}`). |
| `capacity_pool_id` | integer | no | The master capacity pool this constraint was derived from. |
| `bucket_start_ts` | timestamp | no | Start of the capacity bucket (inclusive). |
| `bucket_end_ts` | timestamp | no | End of the capacity bucket (exclusive). |
| `capacity_value` | float | no | Maximum capacity available in this bucket. |
| `unit_of_measure` | string | no | Unit for the capacity value (e.g., `UNITS`, `PALLETS`, `KG`). |

**Primary key:** `(compiled_graph_id, capacity_constraint_id)`

---

## 6. compiled_capacity_constraint_members.csv

Maps edges and/or nodes to the capacity constraints they consume.  When the
simulation routes a shipment through a member entity, it should deduct from the
corresponding constraint's available capacity.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `compiled_graph_id` | string | no | Foreign key to `compiled_graphs`. |
| `capacity_constraint_id` | string | no | Foreign key to `compiled_capacity_constraints`. |
| `member_type` | string | no | The type of entity consuming capacity: `LANE` or `NODE`. |
| `member_id` | integer | no | The `lane_id` (if `member_type=LANE`) or `node_id` (if `member_type=NODE`). |
| `coefficient` | float | no | Multiplier applied to the shipment quantity when deducting from capacity. Typically `1.0`. |

**Primary key:** `(compiled_graph_id, capacity_constraint_id, member_type, member_id)`

### Capacity consumption logic

When a shipment of `qty` units moves through a member entity during time window
`[t_start, t_end)`:

1. Find all `compiled_capacity_constraint_members` rows matching the entity's
   `member_type` and `member_id`.
2. For each match, look up the corresponding `compiled_capacity_constraints`
   row by `capacity_constraint_id`.
3. If the shipment's time window overlaps the constraint's
   `[bucket_start_ts, bucket_end_ts)`, deduct `qty * coefficient` from the
   constraint's `capacity_value`.
4. If remaining capacity would go negative, the shipment violates the
   constraint.

---

## Entity Relationship Diagram

```
compiled_graphs
  |
  |-- compiled_nodes          (1:N via compiled_graph_id)
  |     ^
  |     |-- from_node_id --|
  |     |-- to_node_id   --|
  |                        |
  |-- compiled_edges ------+  (1:N via compiled_graph_id)
  |     |
  |     |-- compiled_edge_skus    (1:N via compiled_graph_id + edge_id)
  |
  |-- compiled_capacity_constraints    (1:N via compiled_graph_id)
        |
        |-- compiled_capacity_constraint_members  (1:N via capacity_constraint_id)
              |
              |-- member_id -> lane_id in compiled_edges  (if member_type=LANE)
              |-- member_id -> node_id in compiled_nodes  (if member_type=NODE)
```

---

## Loading Order

The recommended loading order for a simulation engine is:

1. `compiled_graphs.csv` -- extract `compiled_graph_id` and horizon bounds.
2. `compiled_nodes.csv` -- build the location registry.
3. `compiled_edges.csv` -- build the directed graph adjacency structure.
4. `compiled_edge_skus.csv` -- build the per-edge commodity eligibility lookup.
5. `compiled_capacity_constraints.csv` -- load capacity pools and time buckets.
6. `compiled_capacity_constraint_members.csv` -- link entities to capacity pools.
