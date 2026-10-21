# Edit a Supply Chain Network

Network topology lives in six compiled-graph CSV files inside a
[scenario bundle](scenarios.md). Copy a maintained bundle before editing it;
keep completed experiments tied to their original scenario identity.

## Start From a Scenario

Follow [Copy a Bundle](scenarios.md#copy-a-bundle) to create a workspace scenario.
Edit its `graph/` directory and retain the exact headers in the
[compiled graph contract](scenarios.md#compiled-graph-contract). Keep all six
files, including header-only capacity files when no capacity pools are used.

Give the graph a descriptive name and a consistent `compiled_graph_id` in its
metadata and every populated CSV row. Changing semantic inputs produces a new
scenario digest even if you retain the graph ID.

## Add or Remove Locations

Edit `compiled_nodes.csv`. Each `node_id` must be a unique positive integer.

| Node type | Role |
| --- | --- |
| `SUPPLIER` | External inventory source, with optional production capacity |
| `DC` | Intermediate distribution center |
| `WAREHOUSE` | Intermediate inventory storage and fulfillment |
| `RETAILER` | Retail location served by the demand model |

Removing a location requires removing its incoming and outgoing edges, their
edge/SKU rows, and any capacity memberships referencing the removed lanes.
Update demand, initial inventory, and other node-specific settings to match.
When adding a retailer, configure its demand and inbound SKU eligibility together.

## Add or Change Lanes

Edit `compiled_edges.csv`. Each edge needs a unique, nonblank `edge_id`, a
unique positive integer `lane_id`, and existing source and destination node IDs.
Lanes are directed; an edge does not imply a reverse route. Supported lane
types are `INBOUND`, `DELIVERY`, and `TRANSFER`.

Set nonnegative costs and shipment bounds, with `min_ship_qty <= max_ship_qty`.
A blank `max_ship_qty` means no finite upper bound. Bounds apply to every
eligible SKU on that edge. Set a positive `priority_rank`; the built-in SS
policy uses it to select primary inbound routes, with edge tensor order breaking
ties. Adding alternate routes does not make the SS policy use them.

Keep lead-time groups and edge overrides aligned with the new lanes. When
removing a lane, remove its edge/SKU rows, capacity memberships, and obsolete
edge-specific configuration.

## Change SKU Eligibility

Add one `compiled_edge_skus.csv` row for each allowed edge/SKU pair. Every
edge must have at least one eligible SKU. Omitted pairs cannot carry that SKU.

Changing locations, lanes, or eligibility can change action counts, action
ordering, and observation dimensions. Rebuild policies against the new graph
and verify compatibility before reusing saved neural-policy bundles. Matching
tensor dimensions alone does not establish that action identities match.

Demand must refer to eligible retailer/SKU pairs. Scalar retailer demand
requires inbound eligibility for every compiled SKU; use explicit per-SKU
demand for a partial assortment. Inbound eligibility validation does not prove
that a route exists all the way from a supplier.

## Add Shared Capacity Limits

Define time buckets and capacity values in
`compiled_capacity_constraints.csv`, then assign lanes and consumption
coefficients in `compiled_capacity_constraint_members.csv`.

Only `LANE` members are supported. Pools share a common, gap-free bucket calendar,
with positive capacity values. Each pool repeats the same nonempty lane
membership and positive coefficients in every bucket. A lane cannot belong to
multiple pools. Node memberships and changing membership over time are unsupported.

## Validate Before Scaling Up

Use the [scenario-loading example](scenarios.md#copy-a-bundle) to validate and
resolve the edited bundle on CPU. Then construct a small
[environment](environment.md#run-a-batched-episode) using those components.

1. Check node, edge, SKU, and action counts against the intended network.
2. Run a short episode and inspect arrivals, shipments, demand, and costs.
3. Evaluate a baseline with a matching horizon and evaluation protocol.
4. Increase batch size or start training after the small case behaves as intended.

Keep runtime, policy, and evaluation inputs separate from the scenario bundle.
The simulator owns transitions and feasibility; policies only request shipments.
