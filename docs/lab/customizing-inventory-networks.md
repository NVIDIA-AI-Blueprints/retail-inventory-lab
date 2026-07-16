# Customize an Inventory Network and Scenario

Inventory Lab separates the physical supply-chain network from the behavior
used to simulate it. A complete scenario combines:

- A compiled Network Graph defining locations, lanes, SKU flows, and capacity.
- Demand, lead-time, cost, and baseline-policy configuration.
- Simulator, compute, training, evaluation, and tracking configuration.
- An experiment manifest that references all of those inputs.

Keep these inputs separate. Changing a lane is a network change; changing its
stochastic transit-time behavior is a lead-time change; changing the penalty
for a stockout is a cost change.

## Start From a Maintained Scenario

The fastest safe path is to copy the closest maintained network and its
experiment:

```bash
cp -R \
  inventory-lab/configs/networks/baseline_structure \
  inventory-lab/configs/networks/my_network

cp \
  inventory-lab/configs/experiments/baseline_experiment.yaml \
  inventory-lab/configs/experiments/my_network.yaml
```

Give the copied experiment unique metadata, then point its `network` field at
the new directory:

```yaml
metadata:
  name: my_network
  description: Custom multi-echelon inventory scenario
  tags:
    - custom
  owner: supply-chain-team
  seed: 42

network: configs/networks/my_network
```

Experiment paths resolve from the `inventory-lab/` project root. Keep the
remaining component references until you intentionally replace them.

## Define the Network Graph

Every network directory follows the
[compiled graph specification](../../inventory-lab/configs/networks/COMPILED_GRAPH_SPEC.md)
and contains six CSV files:

| File | Defines |
| --- | --- |
| `compiled_graphs.csv` | Graph identity, scenario, compiler version, and simulation horizon. |
| `compiled_nodes.csv` | Suppliers, warehouses, distribution centers, and retailers. |
| `compiled_edges.csv` | Directed lanes, endpoints, modes, costs, shipment limits, and priorities. |
| `compiled_edge_skus.csv` | SKUs allowed to flow over each lane and their lane-specific overrides. |
| `compiled_capacity_constraints.csv` | Time-bucketed throughput limits. |
| `compiled_capacity_constraint_members.csv` | Nodes and lanes that consume each capacity pool. |

Assign the customized graph a new `compiled_graph_id` and use it in every row
across all six files. A graph compiler should derive that identifier from the
scenario when available; manually maintained fixtures still need a unique,
consistent value. Keep header-only capacity files when the scenario has no
capacity constraints.

### Add or change locations

Edit `compiled_nodes.csv`. Each `node_id` must be unique and every node must
have a supported type:

- `SUPPLIER` sources inventory.
- `WAREHOUSE` stores and fulfills inventory.
- `DC` represents an intermediate distribution center.
- `RETAILER` generates demand.

Removing a node also requires removing every edge and capacity membership that
references it.

### Add or change lanes

Edit `compiled_edges.csv`. Each directed lane requires a unique `edge_id` and
`lane_id`, plus valid `from_node_id` and `to_node_id` values from
`compiled_nodes.csv`.

Direction matters. A lane from a supplier to a warehouse does not imply a
reverse lane. Use `priority_rank` to define deterministic precedence when
multiple lanes can serve the same destination.

### Define which SKUs can move

Add one `compiled_edge_skus.csv` row for every allowed edge/SKU pair. These
rows determine the environment's action columns: each eligible pair becomes
one controllable shipment quantity.

An edge with no SKU rows carries nothing. Removing a row changes the action
space and may invalidate saved policies or observation assumptions.

### Add capacity constraints

Define each time bucket in `compiled_capacity_constraints.csv`, then connect it
to lanes or nodes in `compiled_capacity_constraint_members.csv`. A membership's
`coefficient` controls how much capacity a shipment consumes.

Validate that every capacity member references an existing lane or node and
that bucket dates fit the graph horizon.

## Configure Scenario Behavior

Network CSVs own topology and structural constraints. YAML files own the
simulation behavior around that topology:

| Directory | Customize |
| --- | --- |
| `configs/demand/` | Demand distributions, parameters, scope, and projection rules. |
| `configs/lead_times/` | Stochastic transit-time behavior and lane-type coverage. |
| `configs/costs/` | Holding, lost-sales, fixed, variable, and shipping costs. |
| `configs/policies/` | Baseline heuristic parameters such as `(s, S)` levels. |
| `configs/simulator/` | Batch size, episode horizon, dtype, reset behavior, and supplier model. |
| `configs/runtime/` | CPU or GPU device selection. |
| `configs/training/` | Action decoding and policy-training defaults. |
| `configs/evaluation/` | Monte Carlo seeds, episode counts, comparisons, and artifacts. |
| `configs/tracking/` | TensorBoard, MLflow, or other tracking behavior. |

Copy a maintained YAML before modifying it. Do not pack every choice into the
experiment manifest; the manifest should compose focused component files.

The `lead_time_days` columns in the compiled graph are operational metadata.
The simulator's stochastic lead times come from `configs/lead_times/`. Keep
both representations intentionally aligned.

## Compose the Experiment

Update the copied experiment to reference each custom component:

```yaml
network: configs/networks/my_network
compute: configs/runtime/compute.yaml
demand: configs/demand/my_network.yaml
lead_time: configs/lead_times/my_network.yaml
cost: configs/costs/my_network.yaml
policy: configs/policies/my_network.yaml
simulator: configs/simulator/my_network.yaml
training: configs/training/my_network.yaml
evaluation: configs/evaluation/my_network.yaml
tracking: configs/tracking/my_network.yaml
```

Treat this manifest as the reproducible identity of the scenario. Use a new
experiment file when comparing alternative networks or assumptions instead of
silently changing a completed experiment in place.

## Validate Before Training

Construct a small CPU environment before starting a large rollout:

```bash
uv run --project inventory-lab python - <<'PY'
from inventory_lab import make_vec_env

env = make_vec_env(
    experiment="inventory-lab/configs/experiments/my_network.yaml",
    num_envs=2,
    episode_length=3,
    device="cpu",
    seed=42,
)

try:
    obs, _ = env.reset()
    print(f"observations: {tuple(obs.shape)}")
    print(f"actions: {env.num_actions}")
finally:
    env.close()
PY
```

Environment construction validates referenced files, configuration schemas,
graph endpoints, devices, and graph/config consistency before simulation. Fix
every validation failure rather than bypassing it.

After construction succeeds:

1. Run a short deterministic rollout.
2. Confirm observation and action shapes.
3. Verify demand, lead times, costs, and starting inventory on a small batch.
4. Evaluate a baseline policy.
5. Increase the horizon, batch size, or GPU scale only after the small scenario
   behaves as intended.

## Preserve Ownership Boundaries

Keep simulator semantics in `inventory-lab/src/sim/`. Policies, training loops,
wrappers, and diagnostics should consume simulator outputs rather than
reimplementing transition order, reward, costs, feasibility, demand, lead
times, or KPI logic.

Read the [configuration schema](config_schema.md) for every configuration
surface and [use the environment directly](using-the-environment-directly.md)
when validating a scenario without a training framework.
