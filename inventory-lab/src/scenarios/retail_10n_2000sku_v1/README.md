# Retail network: 10 nodes, 2,000 SKUs, version 1

Select `retail_10n_2000sku_v1` through the public scenario loader or `--scenario`.
This complete version-controlled bundle is packaged in installed wheels; no
runtime generation is needed. It adapts `retail_18n_100sku_v1` to three tiers,
counting suppliers: **suppliers → regional DCs → stores**. These are synthetic
nonperishable general-merchandise assumptions, not retailer-calibrated data.
One simulation step is one day; quantities are individual SKU units.

## Topology and assortment

| IDs | Names | Role |
| --- | --- | --- |
| 1–2 | `supplier_0`, `supplier_1` | Primary / alternate for SKUs 1–1000 |
| 3–4 | `supplier_2`, `supplier_3` | Primary / alternate for SKUs 1001–2000 |
| 5–6 | `dc_0`, `dc_1` | Regions A / B; full assortment |
| 7–8 | `retailer_0`, `retailer_1` | Region A stores; primary DC 0, alternate DC 1 |
| 9–10 | `retailer_2`, `retailer_3` | Region B stores; primary DC 1, alternate DC 0 |

All stores carry all 2,000 SKUs. Each supplier serves both DCs for its own
assortment, and each DC serves all four stores. There are no warehouses,
DC-to-DC transfers, or supplier-to-store shipments. Lane rank 1 means primary;
rank 2 means alternate. SKU eligibility is defined by graph CSV row presence.

The six graph CSVs define 10 nodes and 16 lanes: E-1–E-8 are supplier→DC
(`INBOUND`), E-9–E-16 DC→store (`DELIVERY`), ordered by source then destination.
There are 6 replenishment locations, 12,000 replenishment node/SKU pairs and
24,000 eligible ordering actions: 8,000 inbound and 16,000 delivery actions.
Every replenishment node/SKU pair has exactly two sources.

## Demand and forecasts

Only stores have external demand. Each of the 8,000 store/SKU pairs draws
independent stationary negative-binomial demand, with variance `mu + mu²/r`.
Each supplier group uses the following mix, with evenly spaced base means
including both endpoints:

| Class | SKUs in each group | Count across groups | Mean units/day | r |
| --- | --- | ---: | --- | ---: |
| Fast | 1–200 / 1001–1200 | 400 | 8–20 | 12 |
| Medium | 201–700 / 1201–1700 | 1,000 | 2–7 | 4 |
| Slow | 701–1000 / 1701–2000 | 600 | 0.1–1 | 0.5 |

Store size factors in numeric order are 0.75, 0.90, 1.10 and 1.25. Multiply
base means by the factor, then compute standard deviation from the variance
above. The YAML records every mean/std pair explicitly. Expected volume is
10,430 units/day at an average-size store and **41,720 units/day network-wide**
(17,209.5 in region A and 24,510.5 in region B). Keeping the original per-SKU
rates intentionally increases throughput; this is not a fixed-volume rescaling.
Seasonality, promotions and correlated demand shocks are excluded.

Default demand forecasts equal actual distribution means and standard deviations
to float32 precision. Forecasts are constant moments, never future draws.

## Shipment lead times

Categorical shipment delays are independent across lanes/days; one draw is
shared by all SKUs shipped on the lane that day (`edge_day`).

| Lane role | Days: probability | Mean days |
| --- | --- | ---: |
| Primary supplier→DC | 5: .10, 7: .60, 10: .25, 14: .05 | 7.90 |
| Alternate supplier→DC | 3: .20, 5: .65, 8: .15 | 5.05 |
| Local DC→store | 1: .15, 2: .70, 4: .15 | 2.15 |
| Cross-region DC→store | 2: .20, 3: .65, 5: .15 | 3.10 |

Direct DC delivery reuses the original local/cross-region DC service laws;
there is no additional warehouse leg. Alternate suppliers are faster and more
expensive. Alternate DCs are slower and more expensive but may have stock when
the primary is depleted. Edge overrides replace the complete probability map.
Forecast mean is `sum(day * probability)` and variance is
`sum(probability * (day - mean)²)`, using the same resolved PMF as sampling.
Support is integer days 1–14; samples require no clipping or rounding. Dispatch
at t with delay L arrives at t+L. Source shortages separately limit dispatch.

## Inventory and costs

Suppliers have infinite stock and no production limit. Capacity CSVs have headers
only, lane minimum quantities are zero, and blank maxima mean unbounded. DC
inventory still constrains shipments to competing stores.

Initial inventory is explicit for all 12,000 replenishment pairs: ceiling of
14 days of each DC's two primary stores' mean demand, and 4 days of each store's
own mean demand. Exact rational authored means and store factors are used before
taking ceilings. The initial pipeline is empty; initialization is policy-independent.

| Cost | Synthetic currency units (CU) |
| --- | --- |
| DC / store holding | 0.01 / 0.04 per unit/day |
| Store lost sale | 10 per unfilled unit |
| Order overhead at DC / store | 2 / 0.5 per positive realized edge/SKU flow |
| Primary / alternate supplier transport | 0.50 / 1.00 per unit |
| Local / cross-region DC delivery | 0.20 / 0.40 per unit |

Holding uses end-of-step inventory. Fixed ordering charges apply separately to
every SKU with a positive realized shipment, not to consolidated trucks or
unfulfilled requests. Graph fixed shipment costs, objective shipping surcharges
and variable ordering costs are zero. Transport is charged on both physical
legs. Supplier holding is zero; reward is negative total cost.

## Evaluation

From the repository root:

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario retail_10n_2000sku_v1 \
  --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 425 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/retail_10n_2000sku.yaml \
  --output-dir artifacts/retail_2000sku_ss
```

The separate caller-owned protocol provides 16 fixed held-out seeds, 60 warm-up
and 365 measurement days. It is a suggested experiment, not a completed benchmark.
Installed callers can use `load_scenario_components("retail_10n_2000sku_v1")`
and `run_scenario_evaluation` with their own policy, runtime and protocol.

The built-in dynamic `(s, S)` policy uses primary routes only; alternate routing
is available to other policies without automatic fallback. Compare learned
policies against tuned routing-aware heuristics before attributing gains to RL.
Use matched forecasts, costs, initial state, episode seeds and execution topology.
With 24,000 actions this is a larger policy problem despite fewer nodes.
Uncapacitated SKUs mostly remain separate problems; no cross-SKU coordination,
retailer calibration, or RL improvement is established by this configuration.
