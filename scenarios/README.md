# Economic workspace scenarios

The compact [recipe](economic_variants.yaml) starts from the packaged
`retail_10n_2000sku_v1`. Preparation applies the two CSVs in
[constrained_capacity](constrained_capacity/README.md) to generate a constrained
reference, then creates four economic variants with different holding and
lost-sales rates. The reference preserves the original economics.

These are synthetic research scenarios selected by path, not packaged ID.
Generated bundles live under ignored `artifacts/retail_scenarios/`; copied demand,
inventory, and graph inputs are not checked in.

| Bundle | DC holding, CU/unit/day | Store holding, CU/unit/day | Lost sales, CU/unit |
| --- | ---: | ---: | ---: |
| `constrained_holding_2x` | 0.02 | 0.08 | 10 |
| `constrained_economic_balanced` | 0.02 | 0.08 | 5 |
| `constrained_economic_strong` | 0.04 | 0.16 | 5 |
| `constrained_economic_sku_classes` | By class | By class | By class |

All variants preserve demand, forecasts, lead times, initial stock, supplier/DC
capacity pools, weekly capacity phases, SKU/action ordering, transport rates,
and fixed ordering charges. Supplier holding remains zero. Reward is negative
native total cost; holding applies only to on-hand stock. There is no service
constraint, revenue model, pipeline carrying cost, or new shipment-charge model.

## Three SKU economic classes

The class variant uses the balanced scenario as its comparison:

| Class | SKU share | DC holding | Store holding | Lost-sale penalty |
| --- | ---: | ---: | ---: | ---: |
| Availability-sensitive | 20% | 0.01 | 0.04 | 7.5 |
| Standard | 60% | 0.02 | 0.08 | 5 |
| Inventory-sensitive | 20% | 0.03 | 0.12 | 2.5 |

Within each consecutive block of ten SKU IDs, positions 1 and 10 are
availability-sensitive, positions 2 and 9 are inventory-sensitive, and positions
3 through 8 are standard. Each supplier assortment and each fast/medium/slow
demand group has the same 20/60/20 mix. Symmetric positions balance the groups'
linear demand-mean gradients. Classification is identical at all locations.
The SKU-count-weighted mean rates equal the uniform balanced rates.

Classes are only an authoring convention in the recipe. The preparation script
writes standard default rates and explicit overrides for the two other classes
into `objective.yaml`. The simulator has no class registry or runtime assignment
rule. Uniform variants contain only defaults. Editing a rate changes the bundle's identity.

## Prepare, load, and smoke evaluate

From the repository root:

```bash
uv run --package inventory-lab python inventory-lab/scripts/prepare_economic_scenarios.py
```

The script reads `scenarios/economic_variants.yaml`, builds the constrained
reference from the existing unconstrained bundle and capacity CSVs, then changes
only objective rates for its four variants. It validates all five bundles and
prints each path and digest. Existing destinations are not overwritten; select a
fresh output directory with `--output-dir` for another experiment. `--recipe`
selects an edited recipe; its source path is relative to the recipe file.

The generated bundles remain standalone and require no recipe or script at runtime.
Keep generated bundles with experiment evidence, outside tracked source files.

Run from the repository root using `uv run --package inventory-lab python`:

```python
from pathlib import Path
import yaml

from inventory_lab.config import (
    EvaluationProtocol, RuntimeConfig, ScenarioReference, load_scenario_components,
)
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy

root = Path.cwd()
scenario = load_scenario_components(
    ScenarioReference(path="artifacts/retail_scenarios/constrained_economic_sku_classes"),
    workspace_root=root,
    device="cpu",
)
protocol = EvaluationProtocol.model_validate(yaml.safe_load((
    root / "examples/configs/evaluation/retail_10n_2000sku_constrained_smoke.yaml"
).read_text()))
result = run_scenario_evaluation(
    scenario_components=scenario,
    policy=BaselineSSPolicy(scenario.graph),
    runtime=RuntimeConfig(device="cpu", num_envs=2),
    evaluation_protocol=protocol,
    horizon=21,
    include_node_sku_records=False,
)
print(scenario.scenario.digest)
print(result.episode_records)
```

Use the public Python API above for these workspace paths.
Policies, runtime, evaluation protocols, and outputs are
separate inputs, not fields in a scenario bundle.

## Economic assessment

These coefficients are starting assumptions, not evidence of an optimal service
level. The smoke evaluation checks mechanics, not economic performance. Native
SS uses primary routes only, so its shortage rate cannot establish that accepting
shortages is economically optimal under constrained primary supply.

In follow-up experiments, retune existing routing-capable policies under each
objective on development seeds. Preserve the existing 180-day warmup, 365-day
measurement window, and matched execution topology. Compare policies within the
same objective using paired total costs and uncertainty, all five cost components,
inventory, fill rate, and the separate native service-level metric. For the class
variant, also report outcomes by economic class and demand-speed group using
existing detailed outputs. Freeze selections before reserved final evaluation.

The intended evidence is that additional service pays for some SKUs while accepting
more shortages reduces cost for others. Historical repricing alone does not prove
that outcome. Policy retuning and large benchmarks are separate experiments.
