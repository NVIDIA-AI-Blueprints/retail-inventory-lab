# Create and Select Scenarios

Inventory Lab represents a supply chain with a network model and scenario-defined
demand, lead times, costs, supplier behavior, and initial conditions. Immutable
scenario bundles own simulator truth. Runtime scale, policy, training/evaluation
protocols, tracking, and output paths are separate caller inputs.

## Packaged Scenario

`constrained_economic_sku_classes` is the sole packaged scenario: 4 suppliers,
2 DCs, 4 retailers, 2,000 SKUs, 16 lanes, and 24,000 actions. It includes six
shared capacity pools, stationary negative-binomial demand, categorical lead
times, and three economic SKU classes.

The complete YAML/CSV bundle is included in installed wheels. No generation
step is required. See the [scenario assumptions](../../inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md)
for the capacity calendar, economics, provenance, and smoke command.
`inventory_lab.config.DEFAULT_SCENARIO_ID` exposes its ID for caller defaults;
public environment constructors continue to require an explicit scenario.

The optional [economic-variant recipe](constrained-retail-benchmark.md) creates
standalone workspace copies. Runtime, policy, training/evaluation protocols,
and output paths remain separate from scenario truth. Small internal test
fixtures are not public scenarios and are not installed in the wheel.

The [supported examples](../../examples/README.md#supported-workflows) list the
maintained entry points and configurations for this scenario.

## Generate a Customer-Scale Prototype

The [customer-scale generator](customer-scale-scenario.md) creates standalone
bundles with regional assortments, mixed single/dual sourcing, economic SKU
classes, and shared dispatch limits. Its editable recipes include development
(10 suppliers / 2 DCs / 500 SKUs / 20 stores), representative
(100 / 4 / 3,000 / 300), and upper-range (200 / 6 / 5,000 / 500) presets.
Only small correctness and smoke runs are part of this prototype; full-scale
feasibility and policy comparisons require separate experiments.

## Copy a Bundle

From the repository root, create a workspace scenario:

```bash
mkdir -p scenarios
cp -R inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes scenarios/my-scenario
```

A schema-version-1 `scenario.yaml` references exactly these components:

```yaml
schema_version: 1
compiled_graph: graph
demand: demand.yaml
lead_time: lead_time.yaml
objective: objective.yaml
initial_state: initial_state.yaml
supplier: supplier.yaml
```

Edit the copied CSVs and component YAML files. Keep referenced paths inside the
bundle; symlinks, missing files, duplicate references, and path traversal are
rejected. All six graph CSV files are required, including header-only capacity
files when no capacity constraints apply.

Validate and resolve the bundle from the repository root:

```python
from inventory_lab.config import ScenarioReference, load_scenario_components

components = load_scenario_components(
    ScenarioReference(path="scenarios/my-scenario"),
    device="cpu",
    workspace_root=".",
)
print("eligible actions:", components.graph.num_actions)
```

Pass the resolved `components` as `scenario=components` to an environment
constructor with a matching runtime device. String scenario arguments select
packaged IDs; use `ScenarioReference(path=...)` for a workspace bundle. Run a small CPU episode and baseline evaluation before increasing
scale. Bundle identity hashes declared semantic inputs; changing a scenario
creates a different identity. Documentation files are excluded.
See [scenario identity](reference.md#scenario-identity).

## Compiled Graph Contract

For practical editing steps, see [Edit a supply chain network](network-editing.md).

A compiled graph directory contains exactly six semantic CSV inputs. Their
headers are exact and ordered; missing, extra, reordered, or duplicate columns
are invalid:

- `compiled_graphs.csv`: `compiled_graph_id,graph_name`
- `compiled_nodes.csv`: `compiled_graph_id,node_id,node_type`
- `compiled_edges.csv`: `compiled_graph_id,edge_id,lane_id,from_node_id,to_node_id,lane_type,cost_per_unit,cost_per_shipment,min_ship_qty,max_ship_qty,priority_rank`
- `compiled_edge_skus.csv`: `compiled_graph_id,edge_id,sku_id,cost_per_unit`
- `compiled_capacity_constraints.csv`: `compiled_graph_id,capacity_constraint_id,capacity_pool_id,bucket_start_ts,bucket_end_ts,capacity_value`
- `compiled_capacity_constraint_members.csv`: `compiled_graph_id,capacity_constraint_id,member_type,member_id,coefficient`

The metadata table contains one row, and one nonblank `compiled_graph_id`
appears in every row of every table. Edge/SKU row presence is the complete
eligibility declaration. An edge must have at least one such row. Per-SKU lead
times, status flags, and shipment bounds are unsupported; edge bounds apply to
all eligible SKUs. A blank edge `max_ship_qty` alone means positive infinity.
All other executable numbers are finite in float32. Costs and bounds are
nonnegative, priority ranks are positive integers, and minimum shipment
quantity cannot exceed maximum shipment quantity.

Capacity constraints use positive capacity values and a common, gap-free
bucket calendar across pools. Every bucket in a pool repeats the same nonempty
set of `LANE` members with identical positive coefficients. `NODE` and other
member types, time-varying membership, and assigning one lane to multiple pools
are invalid. The compiler validates the complete schema and all identities,
relations, numeric bounds, calendars, and memberships before allocating graph
tensors.

## Holding and lost-sales rates

In `objective.yaml`, `holding_cost` and `lost_sales_penalty` map node names to
one format: a required `default` rate and optional `per_sku` overrides. For example:

```yaml
holding_cost:
  dc_0:
    default: 0.02
    per_sku: {101: 0.01, 205: 0.03}
  retailer_0:
    default: 0.08
lost_sales_penalty:
  retailer_0:
    default: 5.0
    per_sku: {101: 7.5, 205: 2.5}
```

The default applies to every compiled SKU without an override. Explicit zero
rates are supported. All rates must be nonnegative and finite in float32;
unknown override SKU IDs are rejected. Scalar node values and bare SKU mappings
are not accepted. Fixed ordering costs remain node scalars.

Holding is charged per on-hand unit per day, and lost sales per unfilled unit.
Omitted nodes retain zero rates; supplier holding remains zero. Overrides resolve
through graph SKU IDs, not YAML insertion order. Policies receive the resolved
rates through existing cost tensors; there is no economic-class runtime object.

The [economic scenario recipe](constrained-retail-benchmark.md) creates complete,
standalone experiment bundles under ignored output directories. Only its compact
recipe and preparation script are tracked, avoiding duplicate physical inputs.
Changing authored configuration changes source digests even when resolved rates
remain identical.

## Supplier Model

The supplier model represents an external production source, not a finite
on-hand inventory balance. The required `infinite_stock` field accepts only the
strict Boolean value `true`; finite supplier inventory is not supported.
Supplier-sourced shipments are neither rationed by nor deducted from the
supplier inventory sentinel.

`mode: uncapacitated` requires `capacity_per_period: null` and imposes no
outbound production limit. `mode: capacitated` requires a
`capacity_per_period` that remains finite and strictly positive in the
simulator's float32 execution dtype; the configured quantity limits total
realized outbound production from each supplier in a period without
introducing supplier stock depletion.

## Actual Demand

`family: normal` retains projected/clipped Normal demand and its existing
pre-projection forecast parameters. `family: negative_binomial` uses the same
scalar or per-SKU `mean`/`std` shape, with `std**2 > mean > 0`. It requires
`nonnegative_projection: clamp_zero` and `integer_projection: round`; its
samples are already nonnegative integers, so neither projection is applied.
Scalar demand applies to every compiled SKU, so the target retailer must have
inbound eligibility for the complete compiled SKU set. A disconnected retailer
or a partial assortment cannot use scalar demand. Explicit `per_sku` demand may
select any subset of that retailer's eligible SKUs; each authored SKU must occur
on at least one inbound edge. This checks inbound eligibility, not end-to-end
supplier reachability. Omitted retailer/SKU pairs continue to have exactly zero
demand and moments.

For negative binomial demand, the simulator resolves Gamma shape
`r = mean**2 / (std**2 - mean)` and scale `(std**2 - mean) / mean`, then samples
a Gamma rate followed by a Poisson count using the explicit demand generator.
Resolved shape, scale and variance must remain finite and positive in float32
for active pairs; invalid combinations fail at construction. Policy-visible
mean and standard deviation are the actual distribution moments, to float32
precision. There is no separate forecast document.

## Actual Lead Times

Stochastic actual-lead-time models must author a non-null `clamp_max`.
Together with the effective `clamp_min` (1 when omitted), it defines the
inclusive realizable support and the pipeline depth. A normal draw is first
transformed by the configured `integer_projection`, then clipped to that
authored support. The internal baseline test fixture deliberately authors `[1, 11]`, where
11 is `ceil(5 + 4 * 1.5)` from the largest configured mean and standard
deviation. The packaged `constrained_economic_sku_classes` scenario uses
categorical delays supported within `[1, 14]`. The private retail test fixture
also uses categorical delays; it is excluded from the public catalog and wheel.

Fixed actual-lead-time models may leave `clamp_max` null. In that case pipeline
depth is the larger of the effective lower clamp and the maximum projected
float32 mean over actual graph edges, after applying per-edge overrides.
Superseded defaults and known lane groups unused by the graph do not enlarge
support. Fixed lead times use that same float32 floor/round/ceil projection,
then clip to support; round uses ties to even. An authored mean of `1.49999999`
therefore becomes float32 `1.5` and yields delay and implicit depth 2.
Explicit `clamp_max` remains authoritative. Lead-time support determines
pipeline storage as well as physical arrival behavior.

### Categorical lead times

`family: categorical` requires `mode: stochastic`, `sampling_scope: edge_day`,
`integer_projection: round`, and explicit upper support. Each edge group
supplies a `probabilities` mapping instead of `mean`/`std`, for example:

```yaml
family: categorical
mode: stochastic
bucket_semantics: discrete_arrival_buckets
sampling_scope: edge_day
integer_projection: round
clamp_min: 1
clamp_max: 14
edge_groups:
  INBOUND:
    probabilities: {5: 0.10, 7: 0.60, 10: 0.25, 14: 0.05}
  DELIVERY:
    probabilities: {1: 0.85, 2: 0.12, 4: 0.03}
edge_overrides:
  E-2:
    probabilities: {3: 0.20, 5: 0.65, 8: 0.15}
```

Group names must cover the graph's lane types. Overrides replace the complete
mapping. Days are positive integers within declared bounds; probabilities
must be finite, nonnegative, nonempty and sum to one within absolute tolerance
`1e-6`. Accepted sum error is normalized at setup. Float32 cumulative
thresholds determine the resolved sampling probabilities and their forecast
mean and standard deviation. Zero-probability days never occur.

The actual-lead-time generator samples once per edge/day, independently across
lanes and days, and the result is shared across SKUs. Authored integer days are
sampled directly, with all-false clipping flags; no projection is performed.
Forecast means remain fractional when appropriate. Normal and deterministic
families retain their existing mean/std fields, forecasts and random streams.

For exact transitions, feasibility, charged costs, and rewards, use the
[simulator mathematics](mathematics.md).
