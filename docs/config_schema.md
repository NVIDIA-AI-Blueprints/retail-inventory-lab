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
    mlp_policy.yaml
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
discovery: configs/discovery/baseline.yaml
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

A sub-config may pin a literal `device` instead of using the sentinel. This is
the only mechanism for intentional per-component overrides:

```yaml
# configs/discovery/baseline.yaml (excerpt)
gates:
  - name: static_scan
    budget:
      device: cpu        # explicit opt-out: static scan is always CPU
  - name: ts1_search_ranking
    budget:
      device_source: experiment_compute   # follows compute.yaml
```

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

## Training Config Schema

This config defines the neural-control training path.

### Required concepts

- algorithm
- policy family
- architecture
- optimizer
- rollout length
- minibatch size
- update epochs
- discounting and advantage parameters
- checkpoint cadence

Device placement is owned by `configs/runtime/compute.yaml` and flows through
the simulator config. The training runtime config has no device knob.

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
```

### Validation rules

- training config must not redefine transition or reward semantics
- model input size must match observation schema
- action head size must match action schema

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

---

## Discovery Config Schema

This config defines offline candidate evaluation, search-space boundaries, seed
splits, gate budgets, and artifact output for the planned discovery subsystem.
Discovery config must not redefine simulator transition, feasibility, cost,
reward, KPI, graph, demand, or lead-time semantics.

The Pydantic anchor is `src/inventory_lab/config/discovery.py`:
`DiscoveryConfig` validates the top-level discovery run, target experiment,
candidate family/import/mutation bounds, seed-split references, gate budgets,
automation run controls, bounded agent-runtime working-context budgets, and artifact
root. Score JSON and candidate-record serializers must remain compatible with
`docs/algorithmic-discovery/discovery-subsystem.md`.
The same module defines `DiscoverySeedBundleConfig` for named seed bundles,
including split name, seed IDs, candidate visibility, common-random-number
support, deterministic replay support, env count, and horizon.
`DiscoveryContextBudgetConfig` defines explicit context-budget units for
`DiscoveryContextPack` and shared evidence-pack sections: `max_items`,
`max_chars_per_item`, `max_total_chars`, and optional `max_bytes`.

### Required concepts

- discovery run name and schema version
- candidate family, representation, policy-search representation,
  implementation mechanism, and action format
- mutation scope and allowed imports
- evaluator target scenario and referenced experiment config
- baselines and trivial policies for comparison
- baseline evidence roles, including `purpose`, `gate_name`,
  `ranking_eligible`, and `candidate_context_role`
- primary metric (`mean_total_cost`) and KPI guardrails
- search, validation, and promotion seed split names
- common-random-number policy
- gate cascade and per-gate budgets
- automation enablement, level, budgets, batch size, planning cadence, and stop
  conditions
- configured `agent_runtime` and Deep Agents workflow/profile references
- bounded agent-runtime working-context budgets by section, with explicit item,
  character, and optional byte units
- deterministic search-controller artifact for batches, acquisition decisions,
  gate requests, stop decisions, and promotion blocking
- fail-closed promotion permissions, all false by default
- timeout, memory, and device requirements
- artifact root and retention policy

### Example

```yaml
name: discovery_ts1_baseline
schema_version: 1
artifact_root: artifacts/discovery

target:
  scenario: test_structure_1
  experiment: configs/experiments/ts1_experiment.yaml
  primary_metric: mean_total_cost

candidate:
  family: direct_policy
  representations:
    [no_order, base_stock, dynamic_threshold, ss_policy_adapter, centralized_mlp,
     decentralized_mlp, gnn_policy, action_scale_probe]
  policy_search_representations:
    [centralized_mlp, decentralized_mlp, gnn_policy, action_scale_probe]
  implementation_mechanisms: [builtin_policy, agent_candidate, trainable_module, action_scale_probe]
  action_formats: [simulator_action, raw_representation]
  action_shape: "(B, 375)"
  allowed_imports: [torch]
  mutation_scope:
    - candidate_policy
    - candidate_config

seeds:
  search: configs/discovery/seeds/search_v1.yaml
  validation: configs/discovery/seeds/validation_v1.yaml
  promotion: configs/discovery/seeds/hidden_promotion_v1.yaml
  common_random_numbers: true

automation:
  enabled: false
  automation_level: manual
  candidate_budget: 100
  wall_clock_budget_sec: null
  gpu_hour_budget: null
  batch_size: 1
  planning_interval: 1
  max_failure_rate: null
  max_repeated_failures: null
  max_no_improvement_batches: null
  allow_hidden_promotion_gates: false
  allow_pr_creation: false
  allow_champion_status: false
  allow_human_decision_synthesis: false

agent_runtime:
  runtime: deep_agents
  workflow_configs:
    suggest: configs/discovery/deep_agents/suggest.yaml
    plan_candidates: configs/discovery/deep_agents/plan_candidates.yaml
    implement_candidate: configs/discovery/deep_agents/implement_candidate.yaml
    discovery_loop: configs/discovery/deep_agents/discovery_loop.yaml
    analyze: configs/discovery/deep_agents/analyze.yaml
    promote: configs/discovery/deep_agents/promote.yaml
  model_profiles: configs/discovery/deep_agents/base_models.yaml
  candidate_harness_runtime: deep_agents
  trace_dir: deep_agents/traces

baseline_evidence:
  baseline_smoke:
    evidence_tier: smoke
    purpose: Cheap baseline wiring smoke for CLI and evaluator diagnostics.
    gate_name: baseline_smoke
    ranking_eligible: false
    candidate_context_role: non_ranking_smoke_wiring_evidence
  ts1_search_ranking:
    evidence_tier: ranking
    purpose: Seed-redacted TS1 search baseline context for planning and ranking.
    gate_name: ts1_search_ranking
    ranking_eligible: true
    candidate_context_role: ts1_search_ranking_baseline_context
  held_out_promotion:
    evidence_tier: promotion
    purpose: Hidden held-out promotion baseline context for human review only.
    gate_name: held_out_promotion
    ranking_eligible: true
    candidate_context_role: hidden_promotion_review_baseline_context

context_budgets:
  idea_catalog:
    max_items: 24
    max_chars_per_item: 1200
    max_total_chars: 12000
    max_bytes: 65536
  candidate_evidence:
    max_items: 32
    max_chars_per_item: 1500
    max_total_chars: 20000
    max_bytes: 98304
  analysis_findings:
    max_items: 16
    max_chars_per_item: 1500
    max_total_chars: 12000
    max_bytes: 65536
  recent_attempts:
    max_items: 16
    max_chars_per_item: 1000
    max_total_chars: 8000
    max_bytes: 49152
  prompt_markdown:
    max_items: 16
    max_chars_per_item: 1500
    max_total_chars: 16000
    max_bytes: 49152
  prompt_metadata:
    max_items: 16
    max_chars_per_item: 1200
    max_total_chars: 8000
    max_bytes: 49152
  task_packet:
    max_items: 16
    max_chars_per_item: 1500
    max_total_chars: 20000
    max_bytes: 65536

gates:
  - name: static_scan
    seed_split: search
    budget:
      timeout_sec: 30
      memory_bytes: -1
      device: cpu                       # explicit opt-out: scan is always CPU
  - name: tiny_invariant_rollout
    seed_split: search
    budget:
      timeout_sec: 120
      memory_bytes: -1
      device_source: experiment_compute
      num_envs: 32
      episode_horizon: 10
  - name: ts1_search_ranking
    kind: ts1_search_ranking
    seed_split: search
    budget:
      timeout_sec: 600
      memory_bytes: -1
      device_source: experiment_compute
      num_envs: 1024
      episode_horizon: 90
  - name: ts2_scaled_stress
    kind: ts2_scaled_ranking
    seed_split: search
    target:
      scenario: test_structure_2
      experiment: configs/experiments/ts2_smoke_experiment.yaml
      primary_metric: mean_total_cost
    budget:
      timeout_sec: 900
      memory_bytes: -1
      device_source: experiment_compute
      num_envs: 64
      episode_horizon: 10
      target_wall_clock_sec: 120
```

### Validation rules

- `target.experiment` and all referenced configs must exist.
- `primary_metric` must be `mean_total_cost` unless a human approves a modeling
  phase change.
- Automation budgets and stop counts must be positive when set; failure-rate
  stops must be between 0 and 1 inclusive.
- Context budgets must be positive and explicit by section. Every section must
  declare `max_items`, `max_chars_per_item`, `max_total_chars`, and may set
  `max_bytes` to a positive byte cap or `null` when no byte cap is enforced.
  Budget reports written by `DiscoveryContextPack` and `DiscoveryEvidencePack`
  artifacts must include raw source count, included count, omitted count,
  emitted chars, emitted bytes, truncation reason, and inclusion reason.
- Promotion automation permissions must remain false in Discovery Mode:
  `allow_hidden_promotion_gates`, `allow_pr_creation`,
  `allow_champion_status`, and `allow_human_decision_synthesis`.
- `BaselineEvidencePack` artifacts must expose `purpose`, `gate_name`,
  `ranking_eligible`, and `candidate_context_role`. `baseline_smoke` must stay
  non-ranking smoke wiring evidence. TS1 planning examples must cite a
  ranking-eligible `ts1_search_ranking` baseline pack, not only a smoke pack.
- `discover-run` writes `search_controller.json` for deterministic search
  orchestration. This artifact is runner-owned and must not redefine simulator,
  evaluator, rollout, seed, score, KPI, or promotion semantics.
- Promotion seed IDs and hidden stress configs must not be candidate-visible.
- Candidate action shape must match the target scenario's `|F|`.
- Candidate `family`, `representation`, `policy_search_representation`,
  `implementation_mechanism`, and `action_format` are separate enforceable
  fields. Constant raw-action smoke probes must be labeled with a smoke-only
  representation such as `action_scale_probe`; they must not be labeled as
  `centralized_mlp`, `decentralized_mlp`, or `gnn_policy`.
- `ts2_scaled_ranking` gates on a TS1 discovery config must declare a gate-level
  `target` with `scenario: test_structure_2`; the evaluator uses that target
  only for the selected gate and leaves the top-level TS1 ranking target intact.
- Allowed imports and mutation scope must be explicit.
- Artifact roots must stay under `artifacts/discovery/` unless explicitly
  configured for a trusted external store.
- Gate budgets must define timeout and memory behavior before candidate import:
  `memory_bytes > 0` is a hard peak-memory cap, while `memory_bytes <= 0` means
  no enforced cap for that gate.
- Gate budgets must set exactly one of `device` (literal `cpu`, `cuda`, or
  `cuda:<idx>`) or `device_source: experiment_compute`. The literal form is
  the explicit opt-out for gates that intentionally diverge from the
  experiment-wide device (e.g. `static_scan` stays on CPU).
- Seed bundles must name the split, seed IDs, candidate visibility, CRN support,
  env count, and horizon. Promotion bundles must be marked hidden and must not
  appear in candidate-visible summaries.

---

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
