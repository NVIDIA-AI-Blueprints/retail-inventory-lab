# Build a constrained 10 node 2000 SKU scenario

## Summary

Create the packaged scenario `retail_10n_2000sku_constrained_v1`, derived from
`retail_10n_2000sku_v1`. Combine shared supplier dispatch limits, limited alternate
supply, shared DC outbound throughput, and a repeating weekly capacity cycle.

Deliver the scenario, focused tests, documentation, evaluation protocols, and
benchmark instructions. Implementing comparison policies or running full
optimization and RL benchmarks is outside this build.

Success means the new scenario creates verified competition across SKUs and
predictable capacity shortages using existing simulator behavior. Success does
not depend on RL outperforming heuristics.

## Scenario specification

Preserve the original topology, 2,000-SKU assortment, 24,000 action identities,
demand distributions, forecasts, lead times, initial inventory, and costs. Give
the copied graph a new identity matching the scenario name.

Keep suppliers as infinite-stock sources. Implement differentiated supplier
dispatch limits through capacity pools rather than the supplier configuration's
single common capacity value. Create six pools with coefficient 1 on every lane:

| Pool | Member lanes | Daily capacity on days 0–4 | Daily capacity on days 5–6 |
| --- | --- | ---: | ---: |
| Primary supplier 0 | E-1, E-2 | 17,731 | 17,731 |
| Alternate supplier 1 | E-3, E-4 | 6,258 | 6,258 |
| Primary supplier 2 | E-5, E-6 | 17,731 | 17,731 |
| Alternate supplier 3 | E-7, E-8 | 6,258 | 6,258 |
| DC 0 outbound | E-9–E-12 | 22,372.35 | 10,325.70 |
| DC 1 outbound | E-13–E-16 | 31,863.65 | 14,706.30 |

Cheap supply covers 85% of each supplier assortment's expected demand. Alternate
supply covers another 30%, retaining its faster and more expensive routes. DC
capacity is 130% of regional expected demand for five days and 60% for two,
averaging 110% across the cycle.

Use common buckets `[2026-01-05, 2026-01-10)` and
`[2026-01-10, 2026-01-12)`. Dates define relative offsets; simulation time zero
starts cycle day zero. The calendar repeats every seven days.

Author each bucket's `capacity_value` as daily capacity multiplied by bucket
duration. Repeat identical lane membership and coefficients in both buckets.
Expect six pools, twelve constraint rows, and thirty-two membership rows.

Retain zero shipment minima and unbounded per-SKU maxima. Isolate those
mechanisms after capacity experiments rather than adding them to this version.

## Implementation sequence

1. Copy the existing bundle into
   `inventory-lab/inventory_lab/scenarios/retail_10n_2000sku_constrained_v1/`.
   Update graph identity across all six CSVs, populate capacities and memberships,
   and register the scenario in the packaged catalog. Preserve the original.
2. Add `inventory-lab/tests/regression/test_retail_constrained_scenario.py` with
   independent arithmetic oracles. Update catalog, package-resource,
   fresh-process, and installed-wheel expectations.
3. Add the following caller-owned protocols under `examples/configs/evaluation/`:

   | Filename | Episodes | Seed labels inclusive | Warmup | Measured | Horizon |
   | --- | ---: | --- | ---: | ---: | ---: |
   | `retail_10n_2000sku_constrained_smoke.yaml` | 2 | 30001–30002 | 7 | 14 | 21 |
   | `retail_10n_2000sku_constrained_dev.yaml` | 16 | 31001–31016 | 180 | 365 | 545 |
   | `retail_10n_2000sku_constrained_final.yaml` | 1,000 | 41001–42000 | 180 | 365 | 545 |

   Author seeds explicitly. Select existing metric keys for total cost, holding,
   lost sales, fill, service, and risk. Fixed, variable, and shipping components
   are already in native episode records; aggregate those fields rather than
   extending the protocol's supported metrics. Keep runtime, policies, tracking,
   and output paths outside scenario bundles.
4. Add a scenario README and update packaged-scenario documentation. Include
   capacity calculations, units, calendar phase, sourcing tradeoffs, validation
   and evaluation commands, and the unchanged cost objective. Describe
   throughput limits accurately; they do not constrain stored inventory.
5. Document complete diagnostic workspace copies with supplier-only constraints,
   DC-only constraints, and constant DC capacity equal to the weekly average.
   Use existing scenario loaders and evaluation APIs. Do not introduce runtime
   overrides, a new configuration format, or simulator changes.
6. Run focused checks, native baseline smoke evaluation, and required package
   checks. Record commands and outcomes. Prepare a concise PR against `main`
   with the scenario identity and any unresolved findings.

## Tests and acceptance criteria

- Original topology, eligibility, demand, lead-time laws, costs, and initial
  inventory are preserved, excluding graph identity and new capacity inputs.
- All six pools have correct lane assignments, coefficients, daily limits,
  and seven-day cycle. Days 0, 4, 5, 6, 7, and 12 select the expected bucket.
- Multiple SKUs compete for shared supplier and DC capacity. Supplier limits
  aggregate both destinations; DC limits aggregate local and cross-region lanes.
- Native stock rationing precedes pool scaling, realized flows remain within
  capacity and available inventory, and proportional allocation is preserved.
- Public loading, evaluation, fresh-process loading, package resources, and the
  installed wheel recognize the new scenario.
- Smoke evaluation produces finite nonnegative costs and quantities, valid
  service metrics, measured cost reconciliation, and deterministic replay.

Use synthetic requests to prove every pool binds; do not rely on baseline
behavior to exercise alternate suppliers. Apply float32-appropriate tolerances.

```bash
uv run --directory inventory-lab python -m pytest \
  tests/regression/test_retail_constrained_scenario.py \
  tests/regression/test_retail_2000sku_scenario.py \
  tests/regression/test_packaged_scenarios.py \
  tests/unit/test_scenario_catalog.py \
  tests/unit/test_scenario_config.py \
  tests/unit/test_graph_compiler.py \
  tests/unit/test_rationing.py -m "not gpu" -q
```

Run package lint, type-check, and tests required by `inventory-lab/AGENTS.md`.
Run native `(s,S)` smoke evaluation with two CPU environments and horizon 21.
Deliver development/final protocols without automatically executing them.

## Benchmark requirements and defaults

- Rank by mean measured total cost under native accounting; report service and
  risk as diagnostics. Compare native `(s,S)`, tuned `(s,S)`, a routing- and
  capacity-aware heuristic, optimization, and RL in subsequent experiments.
- Give methods equivalent access to configured capacities, calendar phase, and
  operational observations. Never expose future demand or lead-time draws.
- Revise the earlier neural specification before reuse: it excludes clocks and
  other-SKU state. Shared-resource policies need congestion context and training
  that accounts for effects on other SKUs.
- Freeze evaluation seeds, grouping, precision, and execution topology across
  policies. Reserve final seeds until selection; report paired cost differences.
- Preserve physical state and RNG across warmup. Inspect inventory at warmup and
  terminal behavior for evaluation-boundary effects.
- Report capacity utilization, unmet demand, alternate-route use, inventory,
  and cost decomposition. Derive diagnostics from native state and realized
  shipments without changing transitions or costs.
- Freeze capacities for the first version. Use development evidence for later
  revisions; never select capacities using final benchmark outcomes.
- Exclude finite supplier stock, storage limits, stochastic disruptions,
  nonstationary demand, per-SKU shortage values, case packs, shared truck setup
  costs, and perishability because they require simulator changes.
