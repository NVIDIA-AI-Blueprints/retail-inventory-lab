# Constrained retail network with 10 nodes and 2000 SKUs

Generate `retail_10n_2000sku_constrained_v1` using the
[scenario recipe](../README.md). This workspace bundle adds shared supplier
dispatch limits and a weekly DC dispatch calendar to the existing packaged
[`retail_10n_2000sku_v1`](../../inventory-lab/inventory_lab/scenarios/retail_10n_2000sku_v1/README.md).
Only the two capacity CSVs in this directory are tracked; the preparation script
copies the other inputs into ignored output storage. Select the result by path,
not by packaged ID.
All assumptions are synthetic, not retailer-calibrated data.

## Network and inherited assumptions

The network remains **4 suppliers → 2 regional DCs → 4 stores**, with 16 lanes,
2,000 SKUs, 12,000 replenishment node/SKU pairs, and 24,000 eligible actions.
Node, lane, SKU and action ordering are unchanged. Each supplier assortment
contains 1,000 SKUs; every store carries all 2,000 SKUs.

Demand, forecasts, categorical lead-time laws, costs, initial on-hand inventory,
and the empty initial pipeline are copied unchanged from the original bundle.
One step is one day; quantities and capacities are SKU units. Expected demand
is 41,720 units/day: 20,860 per supplier assortment, 17,209.5 in region A, and
24,510.5 in region B. Demand remains independent and stationary; lane/day
shipment delays remain shared across SKUs.

## Shared dispatch capacities

Every lane belongs to exactly one pool with consumption coefficient 1. Pool
capacity limits the sum of realized shipments across **all eligible SKUs and
all member lanes**. It is not a per-SKU limit or a warehouse storage limit.

| Pool ID | Resource | Lane IDs | Days 0–4 units/day | Days 5–6 units/day |
| --- | --- | --- | ---: | ---: |
| 1 | Primary supplier 0 | 1, 2 | 17,731 | 17,731 |
| 2 | Alternate supplier 1 | 3, 4 | 6,258 | 6,258 |
| 3 | Primary supplier 2 | 5, 6 | 17,731 | 17,731 |
| 4 | Alternate supplier 3 | 7, 8 | 6,258 | 6,258 |
| 5 | DC 0 outbound | 9, 10, 11, 12 | 22,372.35 | 10,325.70 |
| 6 | DC 1 outbound | 13, 14, 15, 16 | 31,863.65 | 14,706.30 |

Cheap primary supply covers 85% of expected demand for each assortment;
alternate capacity adds 30%, providing 115% combined capacity. The alternate
suppliers retain their faster, more expensive transport. Cheap supply alone
cannot sustain full expected demand. Each DC pool covers both local and
cross-region deliveries, so routing does not bypass the source DC's limit.

DC capacity is 130% of regional expected demand on five days and 60% on two:
`(5 × 1.30 + 2 × 0.60) / 7 = 1.10`. This creates predictable scarce days with
110% average capacity. These ratios are design inputs, not a demonstrated
service guarantee or evidence that RL outperforms tuned heuristics.

Suppliers retain `infinite_stock: true`, `mode: uncapacitated`, and
`capacity_per_period: null`. These settings mean there is no separate supplier
production constraint; the differentiated outbound limits above are enforced
by capacity pools. DC shipments also remain limited by available SKU inventory.
The simulator applies inventory rationing before pool scaling. Requests are
scaled proportionally when a pool binds; policies choose their allocation
through the requested quantities. Unaccepted requests are not backlogged.

## Calendar and capacity units

All six pools share two buckets, repeated forever:

| Bucket | Authored start inclusive | Authored end exclusive | Duration |
| --- | --- | --- | ---: |
| Higher capacity | 2026-01-05 | 2026-01-10 | 5 days |
| Lower capacity | 2026-01-10 | 2026-01-12 | 2 days |

The dates define relative offsets, not the wall-clock simulation date.
Simulation day `t` uses `t % 7`; day 0 starts the higher-capacity bucket,
days 5 and 6 use lower capacity, and day 7 wraps to higher capacity.

Each CSV `capacity_value` is **daily capacity × bucket duration**. The compiler
divides it by the duration to produce an independent daily limit; capacity
cannot be borrowed between days or carried forward. All capacities are positive.
The graph contains six pools, twelve constraint rows and thirty-two membership
rows, with identical membership and coefficients in both buckets. No lane
belongs to multiple pools. Shipment minima remain zero and maxima unbounded.

## Costs and objective

Reward remains negative native total cost: holding, lost sales, fixed ordering,
variable ordering, and shipping. DC/store holding costs remain 0.01/0.04 per
unit/day, lost sales cost 10 per unit, and ordering costs 2/0.5 per positive
realized edge/SKU shipment. Primary/alternate supplier transport costs 0.50/1.00
per unit; local/cross-region delivery costs 0.20/0.40. Variable ordering costs
and extra shipping surcharges remain zero.

Fixed charges apply separately to each SKU with positive realized flow, not
to a consolidated truck. Capacity does not change cost accounting, create a
hard service requirement, or limit stock held at DCs and stores.

## Prepare and load

From the repository root:

```bash
uv run --package inventory-lab python inventory-lab/scripts/prepare_economic_scenarios.py
```

This generates the constrained reference and four economic variants under
`artifacts/retail_scenarios/`. Use a fresh `--output-dir` if results already exist.
Load the reference through the existing public API:

```python
from inventory_lab.config import ScenarioReference, load_scenario_components

components = load_scenario_components(
    ScenarioReference(path="artifacts/retail_scenarios/retail_10n_2000sku_constrained_v1"),
    workspace_root=".", device="cpu",
)
assert components.graph.num_actions == 24000
assert components.graph.capacity_pools.cycle_length == 7
print(components.scenario.digest)
```

For a two-episode mechanics check, use the [evaluation example](../README.md)
with this reference path. It has seven warmup days plus fourteen measured days,
covering two complete capacity cycles after warmup. The native baseline uses
primary routes only and has no capacity-aware allocator or automatic alternate sourcing.

## Evaluation and comparison

Caller-owned protocols are separate from the immutable scenario:

| Protocol suffix | Episodes | Seed labels inclusive | Warmup | Measured | Total horizon |
| --- | ---: | --- | ---: | ---: | ---: |
| `smoke` | 2 | 30001–30002 | 7 | 14 | 21 |
| `dev` | 16 | 31001–31016 | 180 | 365 | 545 |
| `final` | 1,000 | 41001–42000 | 180 | 365 | 545 |

The filenames are
`examples/configs/evaluation/retail_10n_2000sku_constrained_<suffix>.yaml`.
Each explicitly records every seed. Warmup preserves inventory, pipeline, clock,
and RNG while resetting only measured metrics. Development and final measurement
start at cycle day 5 (`180 % 7`), and 365 measured days include 52 cycles plus
one lower-capacity day. Keep that alignment identical between policies.

Mean measured total cost is the primary objective. Protocols select existing
metric keys; fixed, variable, and shipping costs are already retained in native
per-episode records, although they are not selectable protocol metric keys.
Compute their means from those records. See the
[benchmark and controlled-comparison instructions](../../docs/lab/constrained-retail-benchmark.md)
for fair baselines, resource diagnostics, reserved seeds, and complete workspace
variants that isolate the mechanisms. Full development/final runs and training
are separate experiments; the scenario establishes no policy ranking.
