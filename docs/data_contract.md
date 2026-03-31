# Data Contract: Baseline-Structure Scenario

This document resolves ambiguities between the compiled graph CSVs, config YAMLs,
and simulator implementation for the baseline-structure scenario. It is the
authoritative source when two files appear to define the same quantity.

---

## Node ID Mapping

Config YAML files use human-readable string names. Compiled CSVs use integer IDs.
The canonical mapping is:

| String Name   | Integer ID | Node Type  | Region |
|---------------|-----------|------------|--------|
| `supplier_0`  | 1         | SUPPLIER   | 10     |
| `warehouse_0` | 2         | WAREHOUSE  | 10     |
| `warehouse_1` | 3         | WAREHOUSE  | 20     |
| `retailer_0`  | 4         | RETAILER   | 10     |
| `retailer_1`  | 5         | RETAILER   | 20     |

The graph compiler must produce this mapping from `compiled_nodes.csv` and expose
it so that YAML configs referencing string names can be resolved to tensor indices.

**Tensor index convention.** Nodes are indexed `0..N-1` in the order they appear
in `compiled_nodes.csv` sorted by `node_id`. For the baseline structure:

| Tensor Index | node_id | String Name   |
|-------------|---------|---------------|
| 0           | 1       | `supplier_0`  |
| 1           | 2       | `warehouse_0` |
| 2           | 3       | `warehouse_1` |
| 3           | 4       | `retailer_0`  |
| 4           | 5       | `retailer_1`  |

---

## SKU Registry

The baseline-structure scenario uses 10 SKUs:

| SKU ID | Tensor Index |
|--------|-------------|
| 1001   | 0           |
| 1002   | 1           |
| 1003   | 2           |
| 1004   | 3           |
| 1005   | 4           |
| 1006   | 5           |
| 1007   | 6           |
| 1008   | 7           |
| 1009   | 8           |
| 1010   | 9           |

SKU tensor indices are assigned by sorting `sku_id` values from `compiled_edge_skus.csv`.

---

## Scenario Dimensions

| Symbol         | Value | Source                     |
|----------------|-------|----------------------------|
| $N$            | 5     | `compiled_nodes.csv` rows  |
| $E$            | 7     | `compiled_edges.csv` rows  |
| $K$            | 10    | Unique SKUs in `compiled_edge_skus.csv` |
| $\|\mathcal{F}\|$ | 37    | Total rows in `compiled_edge_skus.csv` |
| $N_{\text{ret}}$ | 2   | Nodes with `node_type=RETAILER` |
| $L_{\max}$     | 5     | Max `mean` across all edge-groups and edge-overrides in `lead_times/*.yaml` |

### Per-Edge Eligible SKU Counts

| Edge | From → To                    | Eligible SKUs | Count |
|------|------------------------------|---------------|-------|
| E-1  | supplier_0 → warehouse_0     | 1001–1007, 1009, 1010 | 9 |
| E-2  | supplier_0 → warehouse_1     | 1001, 1003, 1004, 1008–1010 | 6 |
| E-3  | warehouse_0 → retailer_0     | 1001–1003, 1005, 1007 | 5 |
| E-4  | warehouse_0 → retailer_1     | 1001, 1003, 1004, 1009, 1010 | 5 |
| E-5  | warehouse_1 → retailer_1     | 1001, 1003, 1004, 1008, 1010 | 5 |
| E-6  | warehouse_0 → warehouse_1    | 1001, 1003, 1004, 1009, 1010 | 5 |
| E-7  | warehouse_1 → retailer_0     | 1001, 1003 | 2 |
| **Total** | | | **37** |

---

## Data Source Authority

When both a YAML config file and a compiled CSV define the same quantity, the
**compiled CSV is authoritative for graph-structural parameters** (topology,
eligibility, shipment bounds, transport costs). YAML configs are authoritative
for simulation-level parameters (lead times, demand, costs, policies).

| Parameter               | Authoritative Source           | Notes |
|-------------------------|-------------------------------|-------|
| Lead times per edge/SKU | `lead_times/*.yaml`           | Authoritative for simulation. `compiled_edges.csv` retains `lead_time_days` as operational reference metadata but is not consumed by the simulator for lead-time values. |
| Edge transport costs    | `compiled_edges.csv` + `compiled_edge_skus.csv` | `cost_per_unit`, `cost_per_shipment` |
| Edge shipment bounds    | `compiled_edges.csv` + `compiled_edge_skus.csv` | `min_ship_qty`, `max_ship_qty` |
| Node holding costs      | `costs/baseline_costs.yaml`   | Node-level, not in compiled graph |
| Lost-sales penalties    | `costs/baseline_costs.yaml`   | Node-level, not in compiled graph |
| Fixed ordering costs    | `costs/baseline_costs.yaml` + `compiled_edges.csv` | Two-source: `K_e = graph.edge_fixed_costs[e] + config.fixed_order_cost[dst(e)]`. Charged per SKU activation on each edge (each SKU with positive flow pays `K_e`). Graph provides per-edge setup cost; config provides per-destination ordering overhead. Edges whose destination is absent from config contribute only the graph component. |
| Demand parameters       | `demand/normal_iid.yaml`      | Not in compiled graph |
| Policy parameters       | `policies/ss_policy.yaml`     | Not in compiled graph |
| Initial inventory       | `simulator/gpu_batched.yaml`  | Not in compiled graph |

---

## Supplier Model

The supplier node (`supplier_0`, node 1) is modeled as an **uncapacitated
external source with infinite stock**.

Implementation rules:

- The supplier's on-hand inventory is never decremented by outbound shipments.
  Alternatively, it is reset to a large sentinel value (e.g. `1e9`) at every step.
- The exogenous production term $Y_{n,k,t}$ in transition step T2 is effectively
  infinite for supplier nodes. The simplest implementation: skip the inventory
  deduction in step T7 for edges whose source is a supplier.
- The supplier does not generate demand.
- The supplier's holding cost is zero (no penalty for infinite stock).
- Supply capacity constraint (X2) remains enforceable if configured, but the
  baseline-structure scenario uses the uncapacitated case ($C^{\text{sup}} = \infty$).

---

## Initial Inventory

Initial inventory is defined in the simulator config (`simulator/gpu_batched.yaml`)
under the `initial_inventory` section. Values are per-node and broadcast uniformly
across all SKUs stocked at that node.

For the baseline structure:

| Node          | Initial On-Hand per SKU | Rationale |
|---------------|------------------------|-----------|
| `supplier_0`  | infinite (see supplier model) | Uncapacitated source |
| `warehouse_0` | 50                     | ~1.7 days of downstream demand |
| `warehouse_1` | 40                     | ~1.6 days of downstream demand |
| `retailer_0`  | 20                     | <1 day of demand |
| `retailer_1`  | 15                     | <1 day of demand |

Pipeline inventory is initialized to zero at episode start.

---

## Per-SKU Parameter Broadcasting

Several config files define parameters per node but not per SKU. The broadcasting
rule is: **uniform across all eligible SKUs at a node** unless per-SKU overrides
are provided.

### Demand

`demand/normal_iid.yaml` supports either scalar node-level `(mean, std)` or
per-SKU `(mean, std)` via `per_sku` entries. With scalar parameters and
`sku_broadcast: uniform`, every SKU at that retailer draws from the same
distribution independently. With `sku_broadcast: per_sku`, each SKU can use a
different `(mean, std)`.

### Node-Level Costs

`costs/baseline_costs.yaml` defines per-node holding costs and lost-sales penalties.
These apply uniformly to all SKUs at each node. Per-SKU cost overrides may be added
via optional `per_sku` sections in the cost config.

### Lead Times

`lead_times/*.yaml` defines per-edge `(mean, std)` through edge-groups (by
`lane_type`) and optional per-edge overrides. When `sku_broadcast: uniform`
(the default), every eligible SKU on an edge uses the same lead-time
parameters. Per-SKU lead-time overrides may be added via optional `per_sku`
sections in the lead-time config.

### (s,S) Policy Parameters

`policies/ss_policy.yaml` supports either scalar node-level `(s, S)` or per-SKU
`(s, S)` via `per_sku` entries. In all cases, inventory position and reorder
decisions are computed per SKU. Scalar values are broadcast to all SKUs at the
node; `per_sku` allows SKU-specific thresholds.

---

## (s,S) Policy Edge-Selection Logic

When a node has multiple inbound edges and the (s,S) policy triggers an order
for SKU $k$, the order must be routed to specific edges. The default routing
rule is **primary-edge ordering**:

1. For each controllable node $n$ and SKU $k$, identify all inbound edges
   $e \in \mathcal{E}^{\text{in}}(n)$ where $k \in \mathcal{A}_e$.
2. Select the inbound edge with the **lowest `priority_rank`** (from
   `compiled_edges.csv`). Ties are broken by `edge_id` lexicographic order.
3. Place the full order quantity $S - \text{IP}$ on that single edge.
4. The order is then subject to edge bounds and rationing in the transition kernel.

This means lateral transfers (e.g. E-7: warehouse_1→retailer_0) only carry
flow when explicitly requested by the NN policy or a future multi-source
baseline extension.

For the baseline structure, primary inbound edges per node are:

| Node          | Primary Inbound Edge | Alternative Edges |
|---------------|---------------------|-------------------|
| `warehouse_0` | E-1 (from supplier) | —                 |
| `warehouse_1` | E-2 (from supplier) | E-6 (from warehouse_0) |
| `retailer_0`  | E-3 (from warehouse_0) | E-7 (from warehouse_1) |
| `retailer_1`  | E-5 (from warehouse_1) | E-4 (from warehouse_0) |

---

## Capacity Constraint Time-Bucket Mapping

Compiled capacity constraints are time-bucketed (quarterly in the baseline
structure). The simulator operates in daily steps. The conversion rule is:

**Per-period capacity = bucket total / number of simulation steps in the bucket.**

For the baseline structure with daily steps:

| Bucket                | Total Capacity | Days | Daily Capacity |
|-----------------------|---------------|------|---------------|
| 2025-01-01 to 2025-04-01 | 5000 units | 90   | ~55.6 units/day |
| 2025-04-01 to 2025-07-01 | 6000 units | 91   | ~65.9 units/day |
| 2025-07-01 to 2025-10-01 | 5500 units | 92   | ~59.8 units/day |
| 2025-10-01 to 2026-01-01 | 7000 units | 92   | ~76.1 units/day |

The graph compiler should precompute the per-step capacity tensor at graph
compilation time. The simulator does not need to reason about calendar dates
at runtime.

Alternative implementation: track cumulative consumption against the bucket
total and check feasibility per step. Either approach is acceptable as long as
the constraint semantics match equation (X4) in the math appendix.

---

## Discount Factor

The math appendix objective (A.8) uses discount factor $\gamma$. The discount
factor is defined in the training config (`gamma: 0.99` in `ppo_small.yaml`).

For **baseline evaluation** (Monte Carlo), costs are **undiscounted** by default
(`gamma: 1.0`). This matches standard inventory management practice where the
objective is total expected cost over the planning horizon. The evaluation config
should explicitly specify this.

---

## Validation Checksums

After graph compilation, the following counts must hold for the baseline structure:

| Check                              | Expected |
|------------------------------------|----------|
| Nodes                              | 5        |
| Edges                              | 7        |
| Unique SKUs                        | 10       |
| Edge-SKU eligible pairs (|F|)      | 37       |
| Retailer nodes                     | 2        |
| Supplier nodes                     | 1        |
| Warehouse nodes                    | 2        |
| Capacity constraint buckets        | 4        |
| Capacity constraint member entries | 8        |
| Max lead time (L_max)              | 5        | From `lead_times/*.yaml`, not compiled CSVs |
