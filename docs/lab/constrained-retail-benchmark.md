# Evaluate constrained retail policies

Use `retail_10n_2000sku_constrained_v1` to test the value of coordinated sourcing,
allocation, and replenishment under shared throughput limits. Its
[scenario assumptions](../../inventory-lab/inventory_lab/scenarios/retail_10n_2000sku_constrained_v1/README.md)
define the capacities and inherited operating economics. A larger benefit for
RL or optimization is a hypothesis to test, not a scenario acceptance criterion.

## Evaluation protocol

Rank policies by mean native measured total cost. Report fill, service, cost
standard deviation, and CVaR95 to explain tradeoffs, without adding a service
constraint or changing the cost objective. Keep the simulator's holding,
lost-sales, ordering, and transport accounting unchanged.

The separate `examples/configs/evaluation/retail_10n_2000sku_constrained_*.yaml`
protocols define smoke (2 episodes), development (16), and reserved final
(1,000) seed sets. The development and final protocols use 180 warmup plus 365
measured days, horizon 545. Warmup evolves the full physical state and RNG;
only metrics reset. Measurement starts at cycle day 5, and the last measured
day is also phase 5. Freeze this calendar alignment for all policies.

The following is the short mechanics check, run from the repository root:

```bash
uv run --package inventory-lab python examples/ss/evaluate.py \
  --scenario retail_10n_2000sku_constrained_v1 \
  --policy-config examples/configs/policies/baseline_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 21 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/retail_10n_2000sku_constrained_smoke.yaml \
  --output-dir artifacts/constrained_retail_smoke
```

For development use the `dev` protocol, horizon 545, and 16 environments on a
suitable device; for the final comparison use the `final` protocol, horizon
545, and 32 environments. Keep world size one unless a distinct distributed
experiment is declared. Do not launch the full protocols just to install or
validate a scenario. Pass the appropriate policy config and a separate output
directory for each policy; local Python policies use `examples/policy/evaluate.py`.
Runtime choices do not belong in the scenario or protocol YAML.

Freeze software revision, source/scenario and resolved-component digests,
policy assets, device class, precision, seeds, batch grouping, and execution
flags. Seed labels identify streams within the recorded execution topology;
they do not guarantee identical draws after changing batch size or rank count.
Record the native final partial-group mapping and report only the requested
1,000 trajectories. Keep final seeds inaccessible during policy selection and
capacity calibration. Use independent bootstrap randomness for paired cost
intervals, respecting native rollout-group dependence when resampling.

## Comparison policies and information

Include native untuned `(s,S)`, tuned `(s,S)`, and a stronger tuned heuristic
with capacity allocation, alternate sourcing, and calendar awareness. Compare
optimization and RL against all three. Native `(s,S)` only uses primary routes;
its poor service under insufficient cheap supply is not evidence against
routing-aware threshold policies. Compare each method within the same scenario;
changing capacities changes the attainable cost and service.

Make known capacity schedules, cycle phase, and operational information equally
available to comparison methods. Custom policies can use the existing
`PolicyBuildContext.graph` and `SimState.time_step`; policy-side feature
construction can read configured capacity tensors. The default flat observation
has time but does not automatically include capacity features. Do not change
the simulator or adapters just to install the scenario, and do not expose RNG
state or future realized demand/lead-time draws.

The previous per-SKU neural recipe excluded clocks and cross-SKU observations.
It must be revised before this benchmark: include resource-level stock,
congestion and capacity context, and account for one SKU's allocation reducing
capacity available to others. A global objective or appropriate centralized
credit assignment is needed; independent per-SKU rewards should not be assumed
to optimize shared-resource decisions. Supply the same information to heuristics
and optimization. Account for native fixed activation charges when interpreting
LP approximations. Reusing a neural checkpoint requires verifying action and
feature identities, not only tensor dimensions.

Inspect inventory carried across warmup and end-of-window decisions. The
protocol represents continuing operations without liquidation; avoid policies
that exploit a known metric-reset or sampling cutoff. Any longer-horizon or
phase sensitivity checks must be declared separately and cannot tune final
results.

## Resource diagnostics

Retain native episode records with all five cost components, requested and
accepted quantities, constraint-binding frequency, average on-hand/pipeline
stock, lost units, fill, and service. Fixed, variable and shipping cost components
are native record fields (`fixed_cost`, `variable_cost`, `shipping_cost`), not
selectable evaluation-protocol metric names; aggregate those records directly.

For richer development diagnostics, accumulate native post-step realized
shipments on-device. For dispatch step `t`, sum member-lane shipments across
SKUs with their pool coefficients and divide by that day's configured capacity.
After a completed transition, the dispatched step is `state.time_step - 1`.
Separate utilization and binding counts by pool and calendar phase. Track
alternate-supplier and cross-region volume, DC stock availability, store
shortages, and stock/pipeline trends. Consume measured-window values only;
reset diagnostic accumulators at the same warmup boundary as native metrics.

Native aggregate request/acceptance metrics do not attribute reductions to an
individual constraint. Distinguish an empty DC from a saturated pool using the
native available inventory and realized flow. Report cost/service evidence and
resource use together. Accumulate bounded summaries and short diagnostic traces,
not full training trajectories or large checked-in result files. These additional
diagnostics belong to experiment-owned policy/evaluation code and are not new
simulator semantics or outputs delivered by the scenario build.

## Controlled workspace variants

Use complete workspace bundles to isolate supplier scarcity, DC dispatch
constraints, and the value of anticipating the calendar:

| Workspace bundle | Supplier pools | DC pools |
| --- | --- | --- |
| `constrained_supplier_only` | Original limits | None |
| `constrained_dc_only` | None | Original weekly limits |
| `constrained_constant_dc` | Original limits | Constant weekly-average limits |

The constant-DC variant uses 18,930.45 and 26,961.55 units/day for DC 0 and DC 1,
respectively. All other semantic inputs remain unchanged. These diagnostic
copies are not new packaged scenario IDs. Create them before an experiment,
freeze their digests, and keep evaluation protocols and policies separate.

From the repository root, the following creates and validates complete copies.
It fails if a destination already exists; use a fresh destination or inspect
an existing experiment instead of overwriting it.

```bash
uv run --package inventory-lab python - <<'PY'
import csv
import shutil
from decimal import Decimal
from pathlib import Path

from inventory_lab.config import ScenarioReference, load_scenario_components

source = Path("inventory-lab/inventory_lab/scenarios/retail_10n_2000sku_constrained_v1")
for name in ("constrained_supplier_only", "constrained_dc_only", "constrained_constant_dc"):
    target = Path("scenarios") / name
    shutil.copytree(source, target)
    graph = target / "graph"
    tables = {}
    for path in graph.glob("*.csv"):
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            tables[path.name] = (reader.fieldnames, list(reader))
    constraints = tables["compiled_capacity_constraints.csv"][1]
    if name.endswith("supplier_only"):
        constraints[:] = [row for row in constraints if int(row["capacity_pool_id"]) <= 4]
    elif name.endswith("dc_only"):
        constraints[:] = [row for row in constraints if int(row["capacity_pool_id"]) >= 5]
    else:
        from datetime import date

        for row in constraints:
            pool = int(row["capacity_pool_id"])
            if pool in (5, 6):
                days = (date.fromisoformat(row["bucket_end_ts"]) - date.fromisoformat(row["bucket_start_ts"])).days
                daily = Decimal("18930.45" if pool == 5 else "26961.55")
                row["capacity_value"] = str(daily * days)
    retained = {row["capacity_constraint_id"] for row in constraints}
    members = tables["compiled_capacity_constraint_members.csv"][1]
    members[:] = [row for row in members if row["capacity_constraint_id"] in retained]
    for filename, (headers, rows) in tables.items():
        for row in rows:
            row["compiled_graph_id"] = name
            if "graph_name" in row:
                row["graph_name"] = name
        with (graph / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    components = load_scenario_components(
        ScenarioReference(path=target.as_posix()), workspace_root=Path.cwd(), device="cpu",
    )
    print(name, components.scenario.digest)
PY
```

Evaluate each workspace bundle through `load_scenario_components` with a
`ScenarioReference(path=...)`, then pass the resolved components to the existing
`run_scenario_evaluation` API with the same policy, runtime, and protocol inputs.
The maintained example CLIs take packaged IDs; do not pass workspace paths as
built-in IDs or add runtime semantic overrides. The existing uncapacitated
`retail_10n_2000sku_v1` is the unconstrained reference. Keep these mechanism
comparisons on development seeds; evaluate frozen policies on final seeds once
selection is complete.
