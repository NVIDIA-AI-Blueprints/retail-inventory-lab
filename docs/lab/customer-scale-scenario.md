# Customer-scale constrained retail prototype

The optional customer-scale generator writes standalone scenario bundles using
Inventory Lab's existing YAML/CSV format. It extends the economic structure of
`constrained_economic_sku_classes` with more suppliers, regional warehouses and
stores, and partial assortments. The packaged scenario and its default remain
unchanged. This is synthetic research input, not a calibrated customer network.

## Generate and load

From the repository root:

```bash
uv run --directory inventory-lab python scripts/prepare_customer_scenario.py \
  --preset development \
  --output-dir ../artifacts/customer-scale/development
```

`uv --directory inventory-lab` runs the script from `inventory-lab/`, so the
output above is the repository's ignored `artifacts/customer-scale/development`.
The output directory must not already exist. Generation does not compile the
full simulator or run experiments. It prints counts, eligible actions, assortment
coverage, expected daily demand, demand ranges by speed, capacity totals, and the
source bundle digest.

The recipe is
[`inventory-lab/scripts/scenario_inputs/customer_scale.yaml`](../../inventory-lab/scripts/scenario_inputs/customer_scale.yaml).
Copy and edit it to change counts and assumptions; pass `--recipe PATH` to use
it. `--seed INTEGER` overrides the recipe's default seed, `20261112`. This is an
authoring seed, separate from episode seeds. Identical recipes and seeds produce
identical semantic input bytes in the same software environment. `authoring.json`
records the recipe, effective seed, class/assortment assignments and store size
factors; this informational file is outside the semantic bundle digest.

| Preset | Suppliers | Warehouses (DCs) | SKUs | Stores |
| --- | ---: | ---: | ---: | ---: |
| `development` | 10 | 2 | 500 | 20 |
| `representative` | 100 | 4 | 3,000 | 300 |
| `upper` | 200 | 6 | 5,000 | 500 |

Load and run the development smoke evaluation from the repository root:

```bash
OMP_NUM_THREADS=4 uv run --directory inventory-lab python - <<'PY'
from inventory_lab.config import (
    EvaluationProtocol, RuntimeConfig, ScenarioReference, load_scenario_components,
)
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy

components = load_scenario_components(
    ScenarioReference(path="artifacts/customer-scale/development"),
    workspace_root="..",
    device="cpu",
)
protocol = EvaluationProtocol(
    num_episodes=2,
    episode_seeds=[30001, 30002],
    warmup_steps=7,
    measurement_steps=14,
    metrics=["total_cost", "fill_rate", "service_level"],
)
result = run_scenario_evaluation(
    scenario_components=components,
    policy=BaselineSSPolicy(components.graph),
    runtime=RuntimeConfig(device="cpu", num_envs=2),
    evaluation_protocol=protocol,
    horizon=21,
    include_node_sku_records=False,
)
print(result.episode_records)
PY
```

This checks a complete small workflow, not policy quality. Runtime, policies,
protocols, and results remain separate from generated scenario truth.

## Synthetic network assumptions

Warehouses use the existing `DC` node type and canonical `dc_*` names. Stores
are assigned to regions round-robin and have the next region's warehouse as
a backup. Only suppliers → DCs → stores lanes are present. Each DC stocks the
union of its primary stores' assortments. Backup lanes carry only SKUs stocked
at both the source DC and destination store; they do not introduce extra
warehouse inventory or demand obligations.

The first half of suppliers, rounded up, are primary suppliers; the rest are
alternates. Primary assignments cover every SKU; 70% also have an alternate.
Seeded shuffled assignments balance SKU counts across each supplier group.
Every supplier must have an assigned SKU. Each supplier serves every DC that
stocks one of its assigned SKUs. Assignments are independent of SKU economics.

The catalog is 60% core products stocked everywhere, 30% divided among regions,
and 10% selectively stocked. Each store receives a seeded sample of half the
selective group, rounded up. Unstocked selective products replace duplicate
selections while preserving each store's assortment size. All products have a
complete supply path. General fraction partitions use largest-remainder
rounding with recipe-order tie breaking; exact class proportions are subject
to this rounding for custom small counts.

## Demand, economics, and timing

Fast/medium/slow products retain the original 20/50/30 split, linearly spaced
base mean ranges (8–20, 2–7, 0.1–1), and negative-binomial dispersion parameters
(12, 4, 0.5). Availability-sensitive/standard/inventory-sensitive classes retain
the 20/60/20 mix within each speed group, independently shuffled before supplier
or assortment effects are considered. Individual store assortments need not
have those exact proportions.

Store size factors are uniform on [0.75, 1.25]. Region/SKU popularity multipliers
are uniform on [0.8, 1.2]. Both are fixed during generation. For each store,
normalize its stocked SKU means to total **10,430 × store size factor** units/day;
then compute standard deviation as `sqrt(mean + mean² / dispersion)`.
Absent store/SKU pairs have no demand. There is no seasonality, promotion,
correlated demand shock, or future-draw forecast information.

Keeping store volume comparable means that small catalogs can have much higher
per-SKU demand. Speed labels describe relative groups, not an absolute
slow-moving threshold. Inspect the printed mean ranges when choosing a research
configuration. Normalization does not guarantee identical difficulty across sizes.

Class holding and lost-sales rates, per-SKU fixed order charges, and transport
rates match the original scenario. Primary suppliers are slower and cheaper;
alternates are faster and more expensive. Backup DC delivery is slower and more
expensive than local delivery. Shipment lead times reuse the original categorical
laws with a shared lane/day draw across SKUs. Suppliers have infinite stock
behind finite shared dispatch pools. Initial stock is the ceiling of 14 days of
primary-region mean demand at DCs and 4 days of local mean demand at stores;
the initial pipeline is empty.

## Dispatch capacity

Capacity scales from generated expected demand, rather than store or SKU count.
Each supplier has one dispatch pool across its destination DCs:

- Primary pool: 100% of assigned single-source demand plus 85% of assigned
  dual-source demand.
- Alternate pool: 30% of assigned dual-source demand.
- Each DC outbound pool: 130% of its primary-region demand on days 0–4 and
  60% on days 5–6 of the repeating seven-day calendar.

Supplier limits are constant throughout the week. The graph CSV stores totals
for five-day and two-day buckets; the compiler resolves daily rates. Backup
routes share the source DC's pool. Backup demand is not counted again when sizing
capacity. These are dispatch limits, not storage or fleet limits. Equal resource
use per unit and pooled supply do not guarantee service for individual products,
including single-source products competing with other SKUs in the same pool.

## Validation and later experiments

Run the focused checks from the repository root:

```bash
OMP_NUM_THREADS=4 uv run --directory inventory-lab python -m pytest \
  tests/regression/test_customer_scenario.py -q
```

Tests cover tiny-recipe topology, assortment eligibility, class balance, demand,
costs, initial stock, lead-time laws, capacity arithmetic, deterministic output,
refusal to overwrite, and public loading. Deliberately excessive requests exercise
all pools and limited warehouse stock. Tiny and development baseline runs each
use two episodes with seven warm-up and fourteen measurement days, and replay
with identical seeds.

Representative and upper-range generation, loading, full-scale GPU memory and
throughput profiling, and policy-quality experiments are a separate effort.
Their future authoring commands are:

```bash
uv run --directory inventory-lab python scripts/prepare_customer_scenario.py \
  --preset representative --output-dir ../artifacts/customer-scale/representative
uv run --directory inventory-lab python scripts/prepare_customer_scenario.py \
  --preset upper --output-dir ../artifacts/customer-scale/upper
```

These presets have not been established as feasible by the small smoke tests.
The compiler and simulator retain dense tensors even when assortment/action
eligibility is sparse. Later work should measure load and memory costs at batch
size one before choosing batch sizes or committing to training budgets.

The native `(s,S)` policy uses primary routes only. Later heuristic/cuOpt/RL
comparisons should account for backup sourcing and shared capacity, verify policy
compatibility with sparse assortments and one/two-source SKUs, and use separate
development/held-out episode seeds. Compare cost components, service by class,
speed and region, and runtime without assuming a method ranking. Historical
scenario-specific policy results do not establish performance on these bundles.
