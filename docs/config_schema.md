# docs/config_schema.md

## Purpose

This document defines the detailed configuration standards for the GPU-native inventory simulation and RL repository.

All simulator behavior must be driven by validated configuration. Configuration is part of the modeling contract, not an implementation detail.

Every major config or sub-config should be classifiable under the five MDP elements:

- state variables
- decision variables
- exogenous information
- transition function
- objective function

A config must make it obvious which element it changes.

---

## Design Rules

1. Every config must be schema-validated before simulation starts.
2. Important modeling choices must be explicit, not hidden in fallback defaults.
3. The initial paper-style scenario must be expressible entirely via config.
4. Network size, graph shape, and node count must never be hardcoded in simulator logic.
5. Config changes that alter simulator semantics must be treated as model changes, not tuning changes.
6. Training configs must not silently redefine environment semantics.
7. Evaluation configs must preserve reproducibility through explicit seeds and metadata.

---

## Recommended Layout

```text
configs/
  runtime/
    compute.yaml
  networks/
    paper_reference.yaml
    arbitrary_multiechelon.yaml
  demand/
    normal_iid.yaml
    seasonal.yaml
    correlated.yaml
  lead_times/
    fixed.yaml
    stochastic.yaml
  costs/
    baseline_costs.yaml
    risk_sensitive_costs.yaml
  policies/
    ss_policy.yaml
  simulator/
    gpu_batched.yaml
  training/
    ppo_small.yaml
  evaluation/
    monte_carlo.yaml
  discovery/
    baseline.yaml
    search_space_ts1.yaml
  experiments/
    baseline_experiment.yaml
```

The reproducible unit of execution should be an **experiment config** that composes validated sub-configs.

---

## Top-Level Experiment Schema

Each experiment config should compose the following sections:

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
- `discovery` when running candidate search or `discover-evaluate`

### Example

```yaml
metadata:
  name: baseline_experiment_single_gpu
  description: Reproduce paper-style scenario with GPU batched simulator
  tags: [paper, baseline, single_gpu]
  owner: jeremy
  seed: 1234

network: configs/networks/paper_reference.yaml
compute: configs/runtime/compute.yaml
demand: configs/demand/normal_iid.yaml
lead_time: configs/lead_times/fixed.yaml
cost: configs/costs/baseline_costs.yaml
policy: configs/policies/ss_policy.yaml
simulator: configs/simulator/gpu_batched.yaml
training: configs/training/ppo_small.yaml
evaluation: configs/evaluation/monte_carlo.yaml
```

---

## Network Topology Schema

This config defines the graph structure and structural constraints of the inventory network.

### Required concepts

- nodes
- edges
- node types
- source/sink semantics where needed
- storage capacities
- initial inventory
- control points
- demand-bearing nodes
- review cadence
- allocation rule
- lost-sales/backorder semantics

### Example

```yaml
name: baseline_structure_network
review_period: daily
allocation_rule: proportional_rationing
lost_sales: true
backorders: false

nodes:
  - id: supplier_0
    type: supplier
    capacity: null
  - id: warehouse_0
    type: warehouse
    storage_capacity: 10000
    initial_inventory: 500
  - id: warehouse_1
    type: warehouse
    storage_capacity: 8000
    initial_inventory: 400
  - id: retailer_0
    type: retailer
    storage_capacity: 500
    initial_inventory: 100
  - id: retailer_1
    type: retailer
    storage_capacity: 500
    initial_inventory: 100

edges:
  - id: E-1
    source: supplier_0
    target: warehouse_0
    default_lead_time_config: fixed_supplier_to_warehouse
  - id: E-2
    source: supplier_0
    target: warehouse_1
    default_lead_time_config: fixed_supplier_to_warehouse
  - id: E-3
    source: warehouse_0
    target: retailer_0
    default_lead_time_config: fixed_warehouse_to_retail
  - id: E-4
    source: warehouse_0
    target: retailer_1
    default_lead_time_config: fixed_warehouse_to_retail
  - id: E-5
    source: warehouse_1
    target: retailer_1
    default_lead_time_config: fixed_warehouse_to_retail
  - id: E-6
    source: warehouse_0
    target: warehouse_1
    default_lead_time_config: fixed_warehouse_to_warehouse
  - id: E-7
    source: warehouse_1
    target: retailer_0
    default_lead_time_config: fixed_warehouse_to_retail
```

### Validation rules

- node ids must be unique
- edge ids must be unique
- all edge endpoints must reference existing nodes
- lost sales and backorders may not both be enabled unless explicitly supported
- initial inventory must not exceed storage capacity where capacity is defined
- all demand-bearing nodes must exist in `nodes`

---

## Compute Config Schema

`configs/runtime/compute.yaml` is the single authoritative source for the
execution device used by every experiment. Flipping a host between GPU and CPU
should require editing this one file.

Every experiment YAML references it via:

```yaml
compute: configs/runtime/compute.yaml
```

Simulator and discovery gate sub-configs do not hard-code a device. Instead
they use the sentinel:

```yaml
device_source: experiment_compute
```

`load_experiment()` resolves the sentinel against `compute.device` before
returning, so downstream simulator, training, evaluator, and discovery code
always sees a literal device string. The training runtime config has no
device field; PPO uses the resolved simulator device.

### Required concepts

- single `device` string consumed by every experiment that references this file
- explicit opt-out for sub-configs that pin a different literal device

### Example

```yaml
name: compute_default
device: cuda:0   # set to 'cpu' for CPU-only hosts; 'cuda:N' to target a specific GPU
```

### Sub-config opt-outs

A simulator sub-config may pin a literal `device` instead of using the sentinel.
Most checked-in experiment configs use `device_source: experiment_compute` so
the runtime device is controlled from `configs/runtime/compute.yaml`.

### Validation rules

- `device` must be `cpu`, `cuda`, or `cuda:<N>`
- a sub-config that supports the sentinel must set exactly one of `device` or
  `device_source` (never both, never neither)
- `device_source` must be the literal string `experiment_compute`; no other
  values are accepted

---

## Demand Model Schema

This config defines the exogenous information process for demand.

### Required concepts

- demand-bearing nodes
- distribution family
- distribution parameters
- device-side sampling flag
- clipping or rounding semantics
- correlation structure if present
- deterministic replay support
- seed strategy

### Example

```yaml
name: normal_iid_retail_demand
family: normal
on_device_sampling: true
nonnegative_projection: clamp_zero
integer_projection: round
seed_strategy: per_env_stream

target_nodes:
  retailer_0:
    per_sku:
      1001: {mean: 30.0, std: 8.0}
      1002: {mean: 30.0, std: 8.0}
  retailer_1:
    per_sku:
      1001: {mean: 25.0, std: 6.0}
      1002: {mean: 25.0, std: 6.0}

sku_broadcast: per_sku
```

### Future-supported concepts

- seasonal processes
- promotional lifts
- correlated multivariate demand
- regime switching
- shock or disruption processes
- deterministic trace replay

### Validation rules

- all target nodes must exist and be valid demand nodes
- each target node must define either scalar `mean/std` or `per_sku` entries
- all `sku_id` keys in `per_sku` must exist in the compiled graph
- all parameters must be valid for the selected family
- projection rules must be explicit when negative or fractional values are possible

---

## Lead-Time Model Schema

This config defines deterministic or stochastic delays on edges. The lead-time
YAML config is the **authoritative source** for all lead-time parameters at
simulation runtime. The compiled graph's `lead_time_days` column is retained as
operational reference metadata but is not consumed by the simulator.

### Required concepts

- scope by edge or edge class (via `edge_groups` keyed by `lane_type`)
- mode: `fixed` or `stochastic`
- distribution family: `deterministic` or `normal` (extensible)
- `mean` per edge-group and optional per-edge override (required in all modes)
- `std` per edge-group (required when `mode: stochastic`); optional in edge overrides (inherits from group)
- support/bounds: `clamp_min`, `clamp_max`
- pipeline bucket semantics
- integer projection rule
- device-side sampling settings (stochastic mode)
- SKU broadcasting rule
- disruption override hooks (future)

### Fixed example

```yaml
name: fixed_baseline_lead_times
mode: fixed
family: deterministic
bucket_semantics: discrete_arrival_buckets
integer_projection: floor

edge_groups:
  INBOUND:
    mean: 3
  DELIVERY:
    mean: 2
  TRANSFER:
    mean: 2

edge_overrides:
  E-2:
    mean: 5
  E-4:
    mean: 4
  E-5:
    mean: 1
  E-7:
    mean: 3
```

### Stochastic example

```yaml
name: stochastic_baseline_lead_times
mode: stochastic
family: normal
bucket_semantics: discrete_arrival_buckets
clamp_min: 1
clamp_max: null
integer_projection: round
on_device_sampling: true
seed_strategy: per_env_stream

edge_groups:
  INBOUND:
    mean: 3
    std: 1.0
  DELIVERY:
    mean: 2
    std: 0.5
  TRANSFER:
    mean: 2
    std: 0.5

edge_overrides:
  E-2:
    mean: 5
    std: 1.5
  E-4:
    mean: 4
  E-5:
    mean: 1
    std: 0.3
  E-7:
    mean: 3

sku_broadcast: uniform

sampling:
  dtype: float32
  device_source: simulator_device
  deterministic_replay_supported: true
```

### Future-supported concepts

- non-normal distribution families (lognormal, discrete empirical)
- per-SKU lead-time parameter overrides
- disruption-driven lead-time shocks
- time-varying lead-time regimes

### Validation rules

- `mean` must be a positive value in all edge-groups and edge-overrides
- `std` must be non-negative when present
- `std` is required in every edge-group when `mode: stochastic`; in edge overrides it is optional (inherits from its edge-group)
- `clamp_min >= 1` (pipeline bucket semantics require at least 1 period)
- all edge IDs in `edge_overrides` must exist in the compiled graph
- all `lane_type` keys in `edge_groups` must match lane types in `compiled_edges.csv`
- `integer_projection` must be one of `floor`, `round`, `ceil`
- when `mode: stochastic`, `on_device_sampling` and `seed_strategy` must be specified
- when `sku_broadcast: uniform`, the same `(mean, std)` applies to all eligible SKUs on an edge

---

## Cost Model Schema

This config defines the objective function and reward conversion.

### Required concepts

- holding cost
- stockout/lost-sales penalty
- fixed ordering cost
- variable ordering cost
- shipping cost
- optional expedite or backorder cost
- reward conversion rule
- risk metric settings

### Example

```yaml
name: baseline_costs
reward_mode: negative_total_cost
track_risk_metrics: true
risk_metrics:
  - cvar_95
  - var_95

holding_cost:
  warehouse_0: 0.50
  warehouse_1: 0.50
  retailer_0: 1.00
  retailer_1: 1.00

lost_sales_penalty:
  retailer_0: 10.0
  retailer_1: 10.0

fixed_order_cost:
  warehouse_0: 100.0
  warehouse_1: 150.0
  retailer_0: 50.0
  retailer_1: 40.0

variable_order_cost:
  default_per_unit: 1.0

shipping_cost:
  default_per_unit: 0.5
```

### Validation rules

- required cost terms must be defined for all controlled or demand-bearing entities as appropriate
- reward conversion mode must be explicit
- risk metrics must have clear confidence levels and naming

---

## Baseline Policy Schema

This config defines the baseline policy used for simulator validation and benchmarking.

### Required initial baseline

A configurable `(s, S)` policy.

### Required concepts

- policy family
- inventory-position definition
- per-node `s` thresholds
- per-node `S` order-up-to targets
- optional per-SKU `s/S` thresholds at each node
- action clipping semantics
- optional node eligibility masks

### Example

```yaml
name: ss_baseline_paper
family: sS
inventory_position_definition: on_hand_plus_pipeline

parameters:
  warehouse_0:
    per_sku:
      1001: {s: 113, S: 223}
      1002: {s: 113, S: 223}
  warehouse_1:
    per_sku:
      1001: {s: 147, S: 270}
      1002: {s: 147, S: 270}
  retailer_0:
    per_sku:
      1001: {s: 75, S: 130}
      1002: {s: 75, S: 130}
  retailer_1:
    per_sku:
      1001: {s: 33, S: 78}
      1002: {s: 33, S: 78}

sku_broadcast: per_sku
```

### Validation rules

- `s < S` for all entries
- each node must define either scalar `s/S` or `per_sku` entries
- all `sku_id` keys in `per_sku` must exist in the compiled graph
- all referenced nodes must exist and be controllable
- inventory-position definition must be supported by simulator state

---

## Simulator Config Schema

This config defines batched execution behavior.

### Required concepts

- device selection (literal `device` or `device_source: experiment_compute`)
- dtype
- number of parallel environments
- episode horizon
- reset mode
- deterministic mode flags
- on-device metric settings
- profiling toggles

### Example (experiment-driven device)

```yaml
name: gpu_batched_default
device_source: experiment_compute   # inherits from configs/runtime/compute.yaml
dtype: float32
num_envs: 4096
episode_horizon: 365
reset_mode: masked_batched_reset
on_device_metrics: true
profile_step_timing: true
strict_determinism: false
```

### Example (standalone fixture with explicit device)

```yaml
name: gpu_batched_test
device: cpu
dtype: float32
num_envs: 8
episode_horizon: 32
reset_mode: masked_batched_reset
on_device_metrics: false
profile_step_timing: false
strict_determinism: false
```

### Validation rules

- exactly one of `device` or `device_source` must be set
- `device`, when set, must be `cpu`, `cuda`, or `cuda:<N>`
- `device_source`, when set, must be `experiment_compute`
- dtype must be supported by simulator kernels
- horizon and env count must be positive
- deterministic flags must be compatible with enabled features

---

## Training And Action Defaults Config Schema

This config is retained for experiment compatibility and action-decoding
defaults used by environment factories. Example training scripts own their PPO
or TorchRL hyperparameters through explicit command-line arguments.

### Required concepts

- action nonnegativity method
- action scale
- integer rounding behavior
- legacy PPO metadata for existing experiment YAMLs

Device placement is owned by `configs/runtime/compute.yaml` and flows through
the simulator config. The retained runtime config has no device knob.

### Example

```yaml
name: ppo_mlp_small
algorithm: ppo
policy:
  family: mlp
  hidden_sizes: [256, 256]
  activation: relu
optimizer:
  name: adam
  lr: 3.0e-4
training:
  total_steps: 1000000
  rollout_length: 256
  minibatch_size: 8192
  update_epochs: 4
  gamma: 0.99
  gae_lambda: 0.95
  clip_ratio: 0.2
  value_loss_coef: 0.5
  entropy_coef: 0.0
  normalize_rewards: true
  reward_clip: 10.0  # optional post-normalization training-reward clamp
  normalize_observations: true
  observation_clip: 10.0  # optional post-normalization policy-input clamp
```

### Validation rules

- config must not redefine transition or reward semantics
- action scale must be positive
- action method must match supported environment action decoders
- observation_clip, when set, must be positive
- reward_clip, when set, must be positive and requires normalize_rewards=true

---

## Evaluation Config Schema

This config defines policy assessment and Monte Carlo analysis.

### Required concepts

- episode count
- seed strategy
- baseline comparisons
- metric list
- tail-risk settings
- stress-test scenarios
- output artifact configuration

### Example

```yaml
name: monte_carlo_eval
num_episodes: 10000
seed_mode: explicit_list
seeds: [0, 1, 2, 3, 4]
compare_against:
  - ss_baseline_paper
metrics:
  - total_cost
  - fill_rate
  - lost_sales
  - stockout_events
  - service_level
  - inventory_turns
  - cvar_95
```

## Schema Validation Expectations

The config layer must reject:

- missing referenced nodes or edges
- invalid graph semantics for the chosen scenario
- inconsistent lost-sales/backorder flags
- invalid `(s, S)` relationships
- impossible capacity or inventory settings
- malformed demand or lead-time parameters
- unsupported device or dtype settings
- training configs that do not match observation/action schema
- discovery configs that expose held-out seeds, permit forbidden imports, omit
  artifact paths, or mismatch target action/observation schema

Validation failures must be explicit, actionable, and tied to the config field that failed.
