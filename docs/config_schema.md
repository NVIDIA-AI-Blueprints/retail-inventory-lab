# Configuration Schema

## Purpose

Configuration is part of the simulator contract. It defines the supply-chain
scenario, stochastic processes, costs, runtime scale, training defaults,
evaluation settings, and tracking behavior without hardcoding those choices in
simulator code.

Every config change should be classifiable under one of the MDP elements:

- state variables
- decision variables
- exogenous information
- transition function
- objective function

If a config changes one of those elements, treat it as a modeling change rather
than a tuning change.

## Design Rules

1. Validate every config before simulation starts.
2. Keep modeling choices explicit; do not hide them in fallback defaults.
3. Keep network size, graph shape, node count, edge count, and SKU count out of
   simulator logic.
4. Do not let training config redefine environment or simulator semantics.
5. Preserve reproducibility through explicit seeds, metadata, resolved config
   snapshots, and artifact paths.
6. Prefer adding validation to accepting ambiguous config.

## Config Surfaces

| Path | Owns |
| --- | --- |
| `configs/experiments/*.yaml` | Composition of all sub-configs for one run. |
| `configs/runtime/compute.yaml` | Runtime device selection for experiments. |
| `configs/networks/*` | Compiled graph CSVs and network topology inputs. |
| `configs/demand/*.yaml` | Demand process and demand sampling behavior. |
| `configs/lead_times/*.yaml` | Transit-time process and pipeline bucket behavior. |
| `configs/costs/*.yaml` | Cost terms and reward conversion. |
| `configs/policies/*.yaml` | Baseline heuristic policy parameters. |
| `configs/simulator/*.yaml` | Batched simulator scale and runtime behavior. |
| `configs/training/*.yaml` | Training defaults, action decoding, and PPO settings. |
| `configs/evaluation/*.yaml` | Monte Carlo evaluation settings and output controls. |
| `configs/tracking/*.yaml` | TensorBoard, MLflow, and tracker configuration. |

The executable schemas live in `inventory-lab/src/inventory_lab/config/`. This document is a
human and agent guide to the contract, not a replacement for the code validators.

## Experiment Config

An experiment config is the reproducible unit of execution. It should compose
sub-config paths for:

- `metadata`
- `network`
- `compute`
- `demand`
- `lead_time`
- `cost`
- `policy`
- `simulator`
- `training`
- `evaluation`
- `tracking`

Experiments should not inline large scenario definitions when a sub-config can
own them.

## Network Config

Network inputs define graph structure and structural constraints:

- nodes and node types
- edges and endpoints
- edge/SKU eligibility
- lane types
- demand-bearing nodes
- control points
- capacity constraints

Validation must reject duplicate IDs, unknown endpoints, unknown SKUs, invalid
capacity memberships, and graph/config mismatches.

The compiled graph CSV contract is defined in
`configs/networks/COMPILED_GRAPH_SPEC.md`.

## Compute And Simulator Config

`configs/runtime/compute.yaml` owns the experiment device. Simulator configs
should usually use `device_source: experiment_compute` so device selection is
centralized.

Simulator configs own:

- dtype
- global `num_envs`
- episode horizon
- reset mode
- on-device metrics
- determinism and profiling flags
- supplier model
- initial inventory source

Validation must reject unsupported devices, unsupported dtypes, nonpositive
horizons, nonpositive environment counts, and ambiguous device fields.

## Demand And Lead-Time Config

Demand and lead-time configs own exogenous information. They must make sampling
and projection semantics explicit:

- distribution family
- parameters
- node or edge scope
- per-SKU or broadcast behavior
- clipping/projection rules
- seed strategy
- on-device sampling behavior

Validation must reject unknown nodes, unknown edges, unknown SKUs, invalid
distribution parameters, unsupported projection modes, and missing lane-type
coverage.

## Cost, Policy, Training, And Evaluation Config

Cost configs own objective terms and reward conversion. They must define all
required costs for the entities they apply to.

Policy configs own baseline heuristic parameters, such as `(s, S)` thresholds.
They must reference valid nodes/SKUs and must not encode simulator transition
logic.

Training configs own policy-discovery defaults and action decoding parameters.
They may shape training behavior, but final evaluation must use simulator-owned
costs, rewards, and KPIs.

Evaluation configs own Monte Carlo episode counts, seed strategy, baseline
comparison settings, metrics, output paths, and artifact behavior.

## Validation Expectations

The config layer must reject:

- missing referenced files
- unknown nodes, edges, SKUs, lane types, or capacity pools
- malformed demand, lead-time, policy, cost, simulator, training, or evaluation
  fields
- unsupported device or dtype settings
- invalid `(s, S)` relationships
- impossible capacity or inventory settings
- inconsistent lost-sales/backorder settings
- training settings that contradict observation/action schemas
- evaluation settings that cannot be reproduced from saved metadata

Validation failures should be explicit, actionable, and tied to the field that
failed.
