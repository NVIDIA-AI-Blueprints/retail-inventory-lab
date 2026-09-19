# Retail network: 18 nodes, 100 SKUs, version 1

Select `retail_18n_100sku_v1` with the public scenario loader or `--scenario`.
The YAML files and six graph CSVs are the complete, version-controlled simulator
inputs, also included in installed wheels. No generation step is required.
These are synthetic domestic, nonperishable general-merchandise assumptions,
not estimates from a particular retailer. One step is one day; quantities are
individual units of a SKU. The scenario digest binds semantic input bytes;
this README does not affect that digest.

## Locations and routes

Numeric IDs determine compiler-generated names in ascending order within type.

| Numeric IDs | Compiler names | Role / region |
| --- | --- | --- |
| 1, 2 | `supplier_0`, `supplier_1` | Primary and alternate for SKUs 1–50 |
| 3, 4 | `supplier_2`, `supplier_3` | Primary and alternate for SKUs 51–100 |
| 5, 6 | `dc_0`, `dc_1` | Region A and B DCs |
| 7, 8 | `warehouse_0`, `warehouse_1` | Region A warehouses |
| 9, 10 | `warehouse_2`, `warehouse_3` | Region B warehouses |
| 11–14 | `retailer_0`–`retailer_3` | Region A stores |
| 15–18 | `retailer_4`–`retailer_7` | Region B stores |

Both suppliers in each pair supply both DCs. Every DC supplies all four
warehouses. Each warehouse supplies all four stores in its region. Stores
0/1 primarily use warehouse 0, stores 2/3 warehouse 1, stores 4/5 warehouse 2,
and stores 6/7 warehouse 3. Their other regional warehouse is the alternate.
Warehouses primarily use the DC in their region. Rank 1 means primary and
rank 2 alternate. Both DCs, all warehouses and all stores carry all 100 SKUs.
SKU eligibility is defined by row presence in `compiled_edge_skus.csv`.

The 32 lanes are E-1–E-8 (supplier→DC, `INBOUND`), E-9–E-16 (DC→warehouse,
`DELIVERY`), and E-17–E-32 (warehouse→store, `DELIVERY`). Within each range,
source then destination IDs ascend. Every one of the 1,400 nonsupplier
node/SKU pairs has two inbound actions, totaling 2,800 eligible actions.

## Actual demand and forecasts

Only the eight stores have external demand. Each store/SKU independently draws
stationary negative binomial daily demand. For mean `mu` and dispersion `r`,
variance is `mu + mu²/r`. YAML commits all 800 mean/std pairs, with std computed
as the square root of that variance after scaling the mean by store size.
The simulator derives `r` from those pairs; there is no second runtime source.

| SKUs (two supplier groups) | Base mean range | r |
| --- | --- | ---: |
| 1–10, 51–60 (fast) | 8–20 units/day | 12 |
| 11–35, 61–85 (medium) | 2–7 units/day | 4 |
| 36–50, 86–100 (slow) | 0.1–1 units/day | 0.5 |

Within each group/class, base means are evenly spaced, including endpoints.
Store factors are 0.75, 0.90, 1.10, 1.25 in each region, in numeric store order.
The mean is 521.5 units/day per average-size store and 4,172 across the network.
Overdispersion allows zero-demand days and bursts, particularly for slow SKUs.
Seasonality, promotions and correlated shocks are excluded.

Policy demand forecasts are the actual mean and standard deviation, to float32
precision. They are constant known distribution moments, never future draws.
`clamp_zero` and `round` remain declared, but these count samples are already
nonnegative integers and do not undergo Normal projection.

## Actual shipment delays and forecasts

Categorical delays are independent across lanes and days. One draw is shared
by all SKUs dispatched on a lane that day (`edge_day`). Edge overrides replace
the complete group probability mapping. Bounds are 1–14 days; the authored
integer days are sampled directly, without clipping or rounding.

| Lane role | Days: probability | Mean days |
| --- | --- | ---: |
| Primary supplier→DC | 5: .10, 7: .60, 10: .25, 14: .05 | 7.90 |
| Alternate supplier→DC | 3: .20, 5: .65, 8: .15 | 5.05 |
| Local DC→warehouse | 1: .15, 2: .70, 4: .15 | 2.15 |
| Other DC→warehouse | 2: .20, 3: .65, 5: .15 | 3.10 |
| Primary warehouse→store | 1: .85, 2: .12, 4: .03 | 1.21 |
| Alternate warehouse→store | 1: .55, 2: .35, 4: .10 | 1.65 |

These model routine service with occasional late shipments and a faster,
more expensive alternate supplier. Forecast mean is `sum(day * probability)`;
forecast std is `sqrt(sum(probability * (day - mean)²))`, using the same resolved
probabilities as sampling. Fractional forecasts remain floating point.
Delays measure dispatch to arrival; source shortages separately constrain
shipment quantities. An order dispatched at step t with delay L arrives at t+L.

## Inventory, supply and objective

All suppliers have infinite stock and no production limit. There are no capacity
pools (the two capacity CSVs have headers only). All lane minima are zero;
blank maxima mean unbounded. On-hand stock still limits downstream dispatch.

Initial inventory is committed explicitly for all 1,400 decision-node/SKU pairs:
`ceil(days * primary downstream mean demand)`, with 14 days at DCs, 7 at
warehouses, and 4 at stores. A DC covers its four regional stores, a warehouse
its two primary stores. Arithmetic uses exact authored base means and store
factors before taking the ceiling; initialization is independent of policy.
The initial pipeline is empty. Use warm-up to reduce startup effects.

Costs are synthetic currency units (CU), uniform across SKUs:

| Location / route | Cost |
| --- | ---: |
| DC holding | 0.01 CU/unit/day |
| Warehouse holding | 0.02 CU/unit/day |
| Store holding | 0.04 CU/unit/day |
| Store lost sale | 10 CU/unfilled unit |
| Order overhead at DC / warehouse / store | 2 / 1 / 0.5 CU per positive edge/SKU flow |
| Supplier→DC primary / alternate transport | 0.50 / 1.00 CU/unit |
| DC→warehouse local / other-region transport | 0.20 / 0.40 CU/unit |
| Warehouse→store primary / alternate transport | 0.10 / 0.20 CU/unit |

Holding charges use end-of-step inventory. Ordering overhead is charged once
for **each SKU with positive realized shipment on each lane that day**, not
once for a consolidated truck or a requested-but-unfulfilled order. Graph
`cost_per_shipment` is zero; positive fixed charges come solely from objective
`fixed_order_cost` at the destination. Transport comes solely from graph
`cost_per_unit`; objective shipping surcharge and variable ordering cost are
zero, avoiding double charging. A unit traversing three tiers pays transport
on each leg. Supplier holding is zero. Reward is negative total cost.

## Evaluation and interpretation

From a repository checkout, run the existing heuristic with separate caller
inputs (60 warm-up days plus 365 measurement days; fixed episode seeds):

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario retail_18n_100sku_v1 \
  --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 425 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/retail_18n_100sku.yaml \
  --output-dir artifacts/retail_ss
```

Installed users can call `load_scenario_components("retail_18n_100sku_v1")`
and `run_scenario_evaluation` with their own policy/runtime/protocol. The
checkout's example scripts and evaluation protocol are caller inputs; they
are not scenario children or required to load the installed bundle.

The built-in dynamic `(s, S)` policy requests only primary routes. Its safety
stock uses a constant-mean-lead-time variance approximation and does not use
lead-time variance; its EOQ calculation does not use shipping costs. Alternate
routes are available to other policies, with no automatic fallback. A gain over
this baseline may reflect sourcing decisions rather than learning alone.

For later RL comparisons, use identical forecasts, costs, initial inventory,
held-out episode seeds and execution topology (including batching). Compare
total cost and fill rate, paired cost differences with uncertainty, and multiple
training seeds. A tuned routing-aware heuristic is a useful stronger baseline.
The uncapacitated SKUs mostly form separate problems; 100 SKUs increase learning
burden more than cross-SKU coordination. Check for route dominance. Neither RL
improvement nor policy optimality is claimed by this scenario. The suggested
long evaluation is an experiment protocol; publication validation is bounded.
