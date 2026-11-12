# Constrained retail economics

The default `constrained_economic_sku_classes` bundle is already packaged and
can be loaded immediately. The optional [recipe](../../inventory-lab/scripts/scenario_inputs/economic_variants.yaml)
creates a uniform-cost reference and four economic variants from that complete
bundle. It copies the existing graph, including capacity constraints, and changes
only objective rates. Generated bundles and separate evaluation protocols are
written under ignored `artifacts/retail_scenarios/`.

## Physical assumptions

The generated reference `retail_10n_2000sku_constrained_v1` preserves the packaged
scenario's demand, forecasts, lead times, initial inventory, empty pipeline,
routing, and capacity calendar. It explicitly sets uniform reference economics. See its [network assumptions](../../inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md).
The network has 4 suppliers, 2 DCs, 4 stores, 16 lanes, 2,000 SKUs, and 24,000
eligible actions. Expected demand is 41,720 units/day: 20,860 per supplier
assortment, 17,209.5 in region A, and 24,510.5 in region B.

The packaged six shared dispatch pools impose these limits across all member lanes and SKUs:

| Pool | Resource | Lane IDs | Days 0–4, units/day | Days 5–6, units/day |
| --- | --- | --- | ---: | ---: |
| 1 | Primary supplier 0 | 1, 2 | 17,731 | 17,731 |
| 2 | Alternate supplier 1 | 3, 4 | 6,258 | 6,258 |
| 3 | Primary supplier 2 | 5, 6 | 17,731 | 17,731 |
| 4 | Alternate supplier 3 | 7, 8 | 6,258 | 6,258 |
| 5 | DC 0 outbound | 9–12 | 22,372.35 | 10,325.70 |
| 6 | DC 1 outbound | 13–16 | 31,863.65 | 14,706.30 |

Primary supply covers 85% of expected demand per assortment; faster, more
expensive alternate supply adds 30%. Each DC has 130% of regional expected
demand on five days and 60% on two, averaging 110%. Cross-region routing shares
the source DC's pool. These ratios do not guarantee a service level.

Every lane belongs to one pool with coefficient 1. The CSV calendar uses
2026-01-05 to 2026-01-10 and 2026-01-10 to 2026-01-12 as relative bucket offsets;
simulation day `t` uses `t % 7`. CSV capacity values equal daily capacity times
bucket duration. Capacity resets daily, without borrowing or carryover.
There are 12 constraint rows and 32 membership rows.

Suppliers retain infinite stock and no separate production limit. DC inventory
rationing precedes proportional pool scaling. Policies allocate capacity through
requested quantities; unaccepted requests are not backlogged. Shipment minima
remain zero and maxima unbounded. Pools limit dispatch, not warehouse storage.

## Economic variants

Holding rates are CU/on-hand unit/day; penalties are CU/lost unit.

| Bundle | DC holding | Store holding | Lost-sale penalty |
| --- | ---: | ---: | ---: |
| `retail_10n_2000sku_constrained_v1` | 0.01 | 0.04 | 10 |
| `constrained_holding_2x` | 0.02 | 0.08 | 10 |
| `constrained_economic_balanced` | 0.02 | 0.08 | 5 |
| `constrained_economic_strong` | 0.04 | 0.16 | 5 |
| `constrained_economic_sku_classes` | By class | By class | By class |

All variants preserve the reference's physical inputs and other economics.
Supplier holding is zero. Fixed ordering costs remain 2/0.5 per positive realized
DC/store edge-SKU shipment, rather than per truck. Primary/alternate supplier
transport costs are 0.50/1.00 per unit; local/cross-region delivery costs are
0.20/0.40. Variable ordering costs and extra shipping surcharges remain zero.
Reward is negative native total cost, with no service constraint or pipeline
carrying cost.

The class variant uses these rates at every location:

| Class | SKU share | DC holding | Store holding | Lost-sale penalty |
| --- | ---: | ---: | ---: | ---: |
| Availability-sensitive | 20% | 0.01 | 0.04 | 7.5 |
| Standard | 60% | 0.02 | 0.08 | 5 |
| Inventory-sensitive | 20% | 0.03 | 0.12 | 2.5 |

Within every consecutive ten SKU IDs, positions 1 and 10 are availability-sensitive,
2 and 9 are inventory-sensitive, and 3–8 are standard. This preserves the mix in
each supplier assortment and demand-speed group; symmetric positions balance
linear demand-mean gradients. Count-weighted rates equal the balanced variant.
Classes are an authoring convention: generated objectives use ordinary `default`
rates and explicit `per_sku` overrides, with no runtime class registry.

## Optional variant preparation

From the repository root:

```bash
uv run --package inventory-lab python inventory-lab/scripts/prepare_economic_scenarios.py
```

The script validates all five bundles and prints their paths and digests. It also
writes `evaluation/smoke.yaml`, `evaluation/dev.yaml`, and `evaluation/final.yaml`
inside the output directory, expanding each recipe's `seed_start` and
`num_episodes` into an explicit seed list. Generated files use the existing
scenario and evaluation APIs; the recipe is only needed during preparation.
Choose a fresh `--output-dir` for another experiment; existing destinations are
not overwritten. `--recipe` selects an edited recipe. Its `source` is a native scenario reference
(`{id: constrained_economic_sku_classes}` by default); a path-based source is
relative to the recipe directory. `reference_rates` declares uniform reference
costs. The source bundle is never modified. Capacity is inherited directly;
there is no separate overlay or dependency on a retired scenario. Preserve generated inputs with experiment evidence.

For a CPU smoke evaluation, run this with `uv run --package inventory-lab python`
from the repository root:

```python
from pathlib import Path
import yaml

from inventory_lab.config import (
    EvaluationProtocol, RuntimeConfig, ScenarioReference, load_scenario_components,
)
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy

root = Path.cwd()
prepared = root / "artifacts/retail_scenarios"
scenario = load_scenario_components(
    ScenarioReference(path="constrained_economic_sku_classes"),
    workspace_root=prepared, device="cpu",
)
protocol = EvaluationProtocol.model_validate(yaml.safe_load(
    (prepared / "evaluation/smoke.yaml").read_text()
))
result = run_scenario_evaluation(
    scenario_components=scenario,
    policy=BaselineSSPolicy(scenario.graph),
    runtime=RuntimeConfig(device="cpu", num_envs=2),
    evaluation_protocol=protocol, horizon=21, include_node_sku_records=False,
)
print(scenario.scenario.digest)
print(result.episode_records)
```

Policies, runtime, protocols, and output paths remain separate caller inputs.
The generated protocols preserve these settings:

| Protocol | Episodes | Seeds, inclusive | Warmup | Measured | Horizon |
| --- | ---: | --- | ---: | ---: | ---: |
| `smoke` | 2 | 30001–30002 | 7 | 14 | 21 |
| `dev` | 16 | 31001–31016 | 180 | 365 | 545 |
| `final` | 1,000 | 41001–42000 | 180 | 365 | 545 |

Warmup evolves inventory, pipeline, clock, and RNG while resetting only measured
metrics. Development/final measurement starts at cycle day 5 and spans 52 cycles
plus one lower-capacity day. Keep this alignment identical across policies.
Use development seeds for tuning and reserve final seeds until selection is
complete. Suggested single-device batch sizes are 16 for development and 32 for
final evaluation. Preserve execution topology and batch grouping for paired
comparisons: seed labels alone do not guarantee the same draws across batch
sizes or rank counts. Report only the requested trajectories in a partial batch.

## Research comparisons

Coefficients are starting assumptions, not an optimal service target. Smoke runs
verify mechanics. In subsequent experiments, retune routing-capable policies for
each objective. Compare native untuned `(s,S)`, tuned `(s,S)`, and a tuned heuristic
with alternate sourcing, capacity allocation, and calendar awareness before
claiming benefits for optimization or RL. Native `(s,S)` uses only primary routes;
its shortages do not establish that accepting shortages minimizes cost.

Rank policies by mean measured total cost within the same objective. Report paired
cost differences and uncertainty, all five cost components, inventory, fill rate,
service level, cost standard deviation, and CVaR95. Fixed, variable, and shipping
costs are native episode fields, not selectable protocol metric names. Use
detailed outputs for results by economic class and demand-speed group. Keep
bootstrap randomness separate and account for dependence within rollout groups.

Give policies equal access to capacity schedules and cycle phase through the
existing graph and `SimState.time_step`, without future realized demand or delays.
The default flat observation does not include capacity features. Per-SKU neural
policies need shared-resource context and credit assignment; verify feature and
action identities before reusing checkpoints. Account for fixed activation costs
when interpreting LP approximations. Check stock across warmup and the end of
measurement: this is continuing operation without liquidation.

For development diagnostics, track requested/accepted quantities, lost units,
on-hand/pipeline stock, alternate supply, and cross-region volume. Pool utilization
uses realized member-lane shipments divided by that dispatch day's capacity;
after a transition the dispatched day is `state.time_step - 1`. Separate calendar
phases and stock shortages from pool saturation. Accumulate measured-window
summaries in experiment code; these diagnostics add no simulator outputs.

Optional mechanism comparisons can use complete workspace copies with supplier
pools only, DC pools only, or constant DC limits of 18,930.45/26,961.55 units/day
(the weekly averages). Preserve other inputs and evaluate on development seeds;
an unconstrained mechanism comparison can be authored as a workspace copy
with header-only capacity CSVs. Freeze software,
scenario/component digests, policy assets, device, precision, and execution
settings before final evaluation.

Success means additional service pays for some SKUs while accepting more shortages
reduces cost for others. Repricing old trajectories alone does not establish that.
Policy development and large experiments remain separate from scenario preparation.
