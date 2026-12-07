# Constrained retail with economic SKU classes

## The Problem in Plain Language

Decide how much of each product to send along **suppliers → distribution
centers (DCs) → stores** each day. The network has four suppliers, two DCs, and
four stores carrying 2,000 distinct products, or **SKUs**. These stages make it
a **multi-echelon** problem: a store's next replenishment depends on stock and
shipments further upstream. Customer demand and delivery times vary, so an
order placed today does not guarantee stock will be available when needed.

The scenario name describes the tradeoffs:

| Part of the name | What it means for a policy |
| --- | --- |
| `constrained` | Suppliers and DCs have shared daily dispatch limits across products and destinations. DCs have lower limits on two days of each repeating seven-day cycle, so a policy may need to build stock ahead of those days. The limits constrain shipments, not storage. |
| `economic` | Performance includes the cost of holding stock, ordering and transport, and a penalty for unfilled customer demand. More stock can prevent shortages but also increase cost. |
| `sku_classes` | Products have three different cost profiles: availability-sensitive products have higher shortage penalties and lower holding rates; inventory-sensitive products have lower shortage penalties and higher holding rates; standard products fall between them. These cost classes are separate from fast/medium/slow demand groups. |

For example, when two products compete for the same dispatch allowance, an
extra unit is not equally valuable for both: their expected demand, stock on
hand, arrival times, and shortage and holding costs differ. A policy must
balance those effects across locations and products. There is no hard spending
budget in this bundle; costs contribute to the objective, while stock and
dispatch constraints limit what can ship.

This is a synthetic, nonperishable retail setting. It does not model spoilage,
promotions, or customer backorders: unmet demand is recorded as lost sales.
See the [inventory glossary](../../../../docs/lab/getting-started.md#inventory-concepts)
for terminology and the [example workflows](../../../../examples/README.md#supported-workflows)
for approaches to try. The detailed assumptions below define the actual inputs.

## Load the Scenario

`constrained_economic_sku_classes` is the only packaged scenario. Load it
without generating or downloading any inputs:

```python
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components

components = load_scenario_components(DEFAULT_SCENARIO_ID, device="cpu")
```

This complete bundle ships in installed wheels. It models synthetic
nonperishable general merchandise across suppliers → regional DCs → stores.
One simulation step is one day; quantities are individual SKU units. The
assumptions are not calibrated to a particular retailer.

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
(17,209.5 in region A and 24,510.5 in region B). Seasonality, promotions and correlated demand shocks are excluded.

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

There is no additional warehouse leg. Alternate suppliers are faster and more
expensive. Alternate DCs are slower and more expensive but may have stock when
the primary is depleted. Edge overrides replace the complete probability map.
Forecast mean is `sum(day * probability)` and variance is
`sum(probability * (day - mean)²)`, using the same resolved PMF as sampling.
Support is integer days 1–14; samples require no clipping or rounding. Dispatch
at t with delay L arrives at t+L. Source shortages separately limit dispatch.

## Inventory and costs

Suppliers have infinite stock and no separate production limit. Six shared
lane pools limit dispatch across SKUs and destinations; source inventory is
rationed before pool capacity. Lane minimum quantities are zero and blank
maxima mean unbounded. Capacity is a dispatch limit, not a storage limit.

| Pool | Member lanes | Days 0–4, units/day | Days 5–6, units/day |
| --- | --- | ---: | ---: |
| Primary supplier 0 | 1, 2 | 17,731 | 17,731 |
| Alternate supplier 1 | 3, 4 | 6,258 | 6,258 |
| Primary supplier 2 | 5, 6 | 17,731 | 17,731 |
| Alternate supplier 3 | 7, 8 | 6,258 | 6,258 |
| DC 0 outbound | 9–12 | 22,372.35 | 10,325.70 |
| DC 1 outbound | 13–16 | 31,863.65 | 14,706.30 |

The CSV dates encode a repeating seven-day cycle: simulation day `t` uses
`t % 7`. Bucket values are totals over five or two days; the compiler resolves
daily rates. Capacity resets daily without borrowing or carryover. All lanes
have membership coefficient 1; there are 12 constraint and 32 membership rows.
Primary supply covers 85% of expected assortment demand, and alternate supply
adds 30%. DC limits average 110% of regional expected demand. These ratios do
not guarantee a service level.

Initial inventory is explicit for all 12,000 replenishment pairs: ceiling of
14 days of each DC's two primary stores' mean demand, and 4 days of each store's
own mean demand. Exact rational authored means and store factors are used before
taking ceilings. The initial pipeline is empty; initialization is policy-independent.

| Cost | Synthetic currency units (CU) |
| --- | --- |
| Order overhead at DC / store | 2 / 0.5 per positive realized edge/SKU flow |
| Primary / alternate supplier transport | 0.50 / 1.00 per unit |
| Local / cross-region DC delivery | 0.20 / 0.40 per unit |

Holding and lost-sales rates vary by economic class:

| Class | SKUs | DC holding / unit / day | Store holding / unit / day | Lost-sale penalty / unit |
| --- | ---: | ---: | ---: | ---: |
| Availability-sensitive | 400 | 0.01 | 0.04 | 7.5 |
| Standard | 1,200 | 0.02 | 0.08 | 5.0 |
| Inventory-sensitive | 400 | 0.03 | 0.12 | 2.5 |

Within each consecutive block of ten SKU IDs, positions 1 and 10 are
availability-sensitive, 2 and 9 are inventory-sensitive, and 3–8 are standard.
The 20/60/20 mix holds within each supplier assortment and demand-speed group.
Classes are an authoring convention; the objective uses ordinary defaults and
per-SKU overrides, with no runtime class registry.

Holding uses end-of-step inventory. Fixed ordering charges apply separately to
every SKU with a positive realized shipment, not to consolidated trucks or
unfulfilled requests. Graph fixed shipment costs, objective shipping surcharges
and variable ordering costs are zero. Transport is charged on both physical
legs. Supplier holding is zero; reward is negative total cost.

## Evaluation and customization

From the checkout's `examples/` directory:

```bash
uv sync --frozen
uv run --frozen python src/s-s/evaluate.py \
  --evaluation configs/evaluation/smoke.yaml \
  --output runs/ss-smoke
```

The smoke protocol uses two episodes with seven warm-up and fourteen measured
days. It checks installation and a complete capacity cycle, not policy quality.
`configs/evaluation/constrained_economic_sku_classes.yaml` provides sixteen
held-out seeds, sixty warm-up and 365 measurement days for a longer experiment.
Protocols, runtime and policies remain separate caller inputs.

Copy this bundle to a workspace to customize it, then load it with
`ScenarioReference(path="my-scenario")` and an explicit `workspace_root`.
The optional repository script `inventory-lab/scripts/prepare_economic_scenarios.py`
creates standalone economic variants from this packaged bundle. Preparation is
not required to run the default scenario.

The native `(s,S)` heuristic uses primary routes only; it has no automatic
alternate-source fallback. Shared capacities couple SKUs, while the example
per-SKU models do not automatically encode capacity context. Retune policies
and compare routing/capacity-aware baselines before attributing gains to RL.
No historical unconstrained-scenario performance claim applies to this bundle.

## Provenance and identity

The twelve semantic files were promoted unchanged from the reviewed
`test-tradeoff/configs/capacity-cost-tradeoffs/generated/constrained_economic_sku_classes`
authoring output. That external project is not a runtime dependency. The
existing `retail_10n_2000sku_constrained_v1` internal graph ID is preserved;
the public scenario ID is `constrained_economic_sku_classes`.

Source bundle SHA-256:

```text
f8ff8bb80f8623c290edb328648b1b113cd476ecc978fe523e0f3d0f446ec940
```

The README and containing directory name do not affect the source digest.
Changing a semantic input creates a new identity. Generated evaluations record
source and resolved component digests separately.
