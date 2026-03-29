# Phased Development Plan

GPU-native tensorized simulator for multi-echelon inventory control.
Scoped to the baseline-structure scenario (1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs), (s,S) baseline, centralized MLP, single-GPU.
Primary audience: Claude, as a working document to guide implementation sessions.

**Build order follows `CLAUDE.md`:** config schema, graph-to-tensor compilation, batched simulator state, transition kernel, demand and lead-time modules, cost and KPI accounting, baseline policies, vectorized environment interface, RL training integration, experiment orchestration.

## Current Phase

**Phase 3A: Vectorized Environment Interface** — not started

Update this marker as each phase is merged into `main`. When a phase is complete and merged, prefix its heading with `[DONE]` (e.g., `### [DONE] Phase 1A: Config Schema (Pydantic Models)`). This file is the single source of truth for which phase is active.

# Execution Rules

## General workflow
- Complete exactly one phase at a time.
- Do not begin the next phase until the current phase has:
  1. passing tests,
  2. its own branch,
  3. its own PR description,
  4. been merged into `main`.

## Branching
- For each phase, create a fresh branch from the latest `main`.
- Branch name format: `phase-<N>-<short-name>`
- Example: `phase-1-auth-foundation`

## Scope control
- Only change files required for the current phase.
- Do not include work from future phases.
- If a prerequisite is missing, stop and explain it before proceeding.

## Commits
- Make small, logical commits.
- Commit message format:
  - `phase-<N>: <what changed>`
- Example:
  - `phase-1: add auth service skeleton`

## Pull requests
For each phase, prepare:
- a PR title
- a PR body with:
  - summary
  - files changed
  - test plan
  - risks / follow-ups
- PR title format:
  - `Phase <N>: <phase title>`

## Merge process
- Rebase the phase branch onto the latest `main` before merging.
- Prefer squash merge unless preserving commit history is important.
- After merge:
  - switch to `main`
  - pull latest changes
  - delete the phase branch
  - update the **Current Phase** marker at the top of this file
  - prefix the completed phase heading with `[DONE]`
  - create the next phase branch from updated `main`

## Stop conditions
- Stop after finishing one phase and present:
  - what was implemented
  - commands run
  - tests run
  - proposed PR title/body
  - exact git commands for merge
- Do not auto-start the next phase.

---

## Milestone 1: Simulator Core

Build the config layer, graph compiler, state representation, transition kernel, stochastic modules, and cost accounting. This is the largest milestone and the foundation for everything else.

### [DONE] Phase 1A: Config Schema (Pydantic Models)

**Goal:** Validated Pydantic models for every config section so that malformed configs are rejected before simulation starts.

**Files to create:**
- `src/inventory_lab/config/__init__.py`
- `src/inventory_lab/config/network.py`
- `src/inventory_lab/config/demand.py`
- `src/inventory_lab/config/lead_time.py`
- `src/inventory_lab/config/cost.py`
- `src/inventory_lab/config/policy.py`
- `src/inventory_lab/config/simulator.py`
- `src/inventory_lab/config/training.py`
- `src/inventory_lab/config/evaluation.py`
- `src/inventory_lab/config/experiment.py`
- `tests/conftest.py`
- `tests/test_config.py`

**Key decisions:**
- Use `pydantic.BaseModel` with strict validation.
- Each model maps to its YAML counterpart in `configs/`.
- Experiment config composes sub-configs by path reference; loading resolves and validates the full tree.
- Validators enforce rules from `docs/config_schema.md`: `s < S`, node uniqueness, edge endpoint existence, etc.

**Acceptance:**
- All existing YAML files in `configs/` parse and validate successfully.
- Invalid configs (missing nodes, `s >= S`, bad device strings) raise clear `ValidationError`.
- Unit tests pass in `tests/test_config.py`.

---

### [DONE] Phase 1B: Graph-to-Tensor Compiler

**Goal:** Load the 6 compiled-graph CSVs and produce indexed GPU tensors that the simulator consumes at runtime.

**Files to create:**
- `src/inventory_lab/graph/__init__.py`
- `src/inventory_lab/graph/compiler.py` -- CSV loading + tensor construction
- `src/inventory_lab/graph/types.py` -- `CompiledGraph` dataclass holding all index tensors
- `tests/test_graph_compiler.py`

**Key tensors to produce (per `configs/networks/COMPILED_GRAPH_SPEC.md` and `docs/math_appendix.md` A.9):**

| Tensor | Shape | Source |
|---|---|---|
| `node_types` | `(N,)` | Node role enum from `compiled_nodes.csv` |
| `edge_src`, `edge_dst` | `(E,)` | From `compiled_edges.csv` |
| `edge_sku_mask` | `(E, K)` | Bool from `compiled_edge_skus.csv` |
| `action_map` | `(|F|,) -> (E, K)` | Eligible (edge, SKU) pair index |
| `inbound_edges`, `outbound_edges` | padded per-node | Derived from edge endpoints |
| `edge_costs` | `(E, K)` | Variable costs resolved |
| `edge_ship_bounds` | `(E, 2)` | Min/max shipment quantities |
| `retailer_mask` | `(N,)` | Bool marking demand-bearing nodes |
| `capacity_pools` | structured | From capacity CSVs |
| `lane_types` | `(E,)` | Lane type enum from `compiled_edges.csv`, used by lead-time config to resolve edge-groups |

Note: `lead_times` and `L_max` are **not** produced by the graph compiler. They are constructed from `lead_times/*.yaml` by the config layer. See `docs/data_contract.md`.

**Acceptance:**
- Baseline-structure CSVs compile to tensors with shapes: N=5, E=7, K=10, |F|=37.
- Arbitrary node ordering in CSVs produces stable indexed mapping.
- Invalid edge endpoints raise compiler error.
- Unit tests pass in `tests/test_graph_compiler.py`.

---

### [DONE] Phase 1C: Batched Simulator State

**Goal:** Define the `SimState` container holding all per-environment state on GPU.

**Files to create:**
- `src/inventory_lab/sim/__init__.py`
- `src/inventory_lab/sim/state.py`
- `tests/test_sim_state.py`

**State tensors** (B = `num_envs`, per `docs/math_appendix.md` A.2 and A.9):

| Tensor | Shape | Description |
|---|---|---|
| `inventory` | `(B, N, K)` | On-hand inventory |
| `pipeline` | `(B, E, K, L_max)` | In-transit inventory by remaining lead time |
| `time_step` | `(B,)` | Current step within episode |
| `done` | `(B,)` | Terminal flags |
| `lost_sales` | `(B, N_ret, K)` | Per-step lost sales |
| `demand` | `(B, N_ret, K)` | Per-step realized demand |
| `costs` | `(B, 5)` | Decomposed cost components for current step |
| KPI accumulators | various | Cumulative cost, lost sales, demand |

**Key decisions:**
- Store as a flat dataclass of tensors (not `TensorDict`).
- All tensors on the device specified by simulator config.
- Provide `SimState.zeros(batch_size, graph, device)` factory and `reset(mask)` method.

**Acceptance:**
- State initializes on GPU with correct shapes for baseline-structure graph.
- Masked reset zeros only flagged environments.
- Unit tests pass in `tests/test_sim_state.py`.

---

### [DONE] Phase 1D: Demand and Lead-Time Modules

**Goal:** GPU-side stochastic samplers for exogenous information.

**Files to create:**
- `src/inventory_lab/sim/demand.py`
- `src/inventory_lab/sim/lead_time.py`
- `tests/test_demand.py`
- `tests/test_lead_time.py`

**Demand sampler:**
- Takes demand config + `(B, N_ret, K)` shape.
- Samples `Normal(mu, sigma)`, clamps to non-negative, rounds to integer.
- Uses per-environment CUDA RNG streams for reproducibility.
- Returns `(B, N_ret, K)` tensor on device.

**Lead-time module:**
- Constructs `(E, K)` mu tensor (and sigma tensor for stochastic mode) from `lead_times/*.yaml`, resolved through edge-groups, edge-overrides, and SKU broadcasting. Uses `lane_types` from the graph compiler to map edge-group keys to edges.
- For fixed mode: returns precomputed `(E, K)` int tensor from the resolved YAML config values.
- For stochastic mode: samples `Normal(mu, sigma)`, clamps to `{1, ..., L_max}`, rounds to integer, on GPU using per-env streams.
- `L_max` is computed from the lead-time config, not from the compiled graph.

**Acceptance:**
- Normal demand sampler runs on GPU, respects mean/std, produces non-negative integers.
- Fixed seed yields reproducible samples.
- Unit tests pass.

---

### [DONE] Phase 1E: Transition Kernel

**Goal:** Implement the 10-step transition function from `docs/math_appendix.md` A.5 as a single batched GPU function.

**Files to create:**
- `src/inventory_lab/sim/transition.py` -- the core `step()` function
- `src/inventory_lab/sim/rationing.py` -- proportional rationing (Step 4)
- `tests/test_transition.py`
- `tests/test_invariants.py`

**The 10 steps** (all operating on `(B, ...)` tensors):

1. Receive arrivals from `pipeline[:, :, :, 0]` and scatter-add to `inventory` by `edge_dst`.
2. Realize start-of-period on-hand inventory after arrivals.
3. Get controller action from the current state (policy or baseline).
4. Enforce feasibility constraints: proportional rationing, edge bounds, and capacity pools.
5. Deduct feasible shipments/orders from source inventory.
6. Shift pipeline and insert new shipments at the appropriate lead-time bucket.
7. Sample current-period demand.
8. Fulfill demand and record lost sales: `sales = min(inventory, demand)`, `lost = demand - sales`, then deduct `sales`.
9. Compute decomposed costs from end-of-period inventory, shipments/orders, and lost sales.
10. Advance time and set done flags.

**Critical implementation details:**
- Proportional rationing: for each source node and SKU, if total outbound requests exceed available stock, scale proportionally. Use scatter operations for GPU efficiency.
- Pipeline shift: `torch.roll` or manual index shift on the `L_max` dimension.
- No Python loops over environments or nodes in the hot path.

**Acceptance:**
- Fixed lead-time bucket shift delivers units after exact number of steps.
- Proportional rationing never allocates more than available stock.
- Inventory never goes negative.
- Pipeline quantities are conserved across shifts.
- Deterministic scenario produces identical trajectory under replay.
- Unit tests and property tests pass.

---

### [DONE] Phase 1F: Cost and KPI Accounting

**Goal:** Compute the 5-component cost decomposition and maintain KPI accumulators.

**Files to create:**
- `src/inventory_lab/sim/costs.py`
- `src/inventory_lab/sim/kpi.py`
- `tests/test_costs.py`
- `tests/test_kpi.py`

**Cost components** (per `docs/math_appendix.md` A.6):

| Component | Formula |
|---|---|
| Holding cost | `sum(h[n,k] * I[n,k])` per env |
| Lost-sales penalty | `sum(p[n,k] * lost[n,k])` per env |
| Fixed ordering cost | `sum(K_e * 1[any shipment on e])` per env |
| Variable ordering cost | `sum(c_v[e,k] * a_bar[e,k])` per env |
| Shipping cost | `sum(c_s[e,k] * a_bar[e,k])` per env |
| Scalar reward | Negative total cost |

**KPI accumulators** (on-device):
- Cumulative cost and per-component costs.
- Cumulative demand and cumulative sales (for fill rate).
- Stockout event count.
- End-of-episode: fill rate, service level, inventory turns, working capital proxy, VaR/CVaR.

**Acceptance:**
- Decomposed costs match hand-computed values on a toy 2-node scenario.
- Reward = negative total cost.
- KPI accumulators produce correct fill rate over a known trajectory.
- Unit tests pass.

---

## Milestone 2: Baseline Evaluation

Build the (s,S) baseline policy, episode rollout runner, Monte Carlo evaluation with KPI reporting, and interactive KPI dashboard.

### [DONE] Phase 2A: (s,S) Baseline Policy

**Goal:** Configurable (s,S) policy that generates valid replenishment actions from simulator state.

**Files to create:**
- `src/inventory_lab/policies/__init__.py`
- `src/inventory_lab/policies/ss_policy.py`
- `tests/test_ss_policy.py`

**Logic:**
- For each controllable node and SKU: compute inventory position = on-hand + sum of pipeline inbound.
- If IP < s: order (S - IP) on the appropriate inbound edge(s).
- If IP >= s: order 0.
- Clip orders to edge bounds and capacity.
- Output: `(B, |F|)` action tensor.

**Acceptance:**
- Orders when IP < s, does not order when IP >= s.
- Order quantity = S - IP.
- Config with `s >= S` is rejected at config validation.
- Unit tests pass.

---

### [DONE] Phase 2B: Rollout Runner

**Goal:** Execute full episodes (reset -> step loop -> collect KPIs) on GPU.

**Files to create:**
- `src/inventory_lab/sim/rollout.py`
- `tests/test_rollout.py`

**Interface:**
- `run_rollout(simulator, policy, num_episodes, seeds, store_trajectories=False) -> RolloutResult`
- Handles batched reset, step loop for `episode_horizon` steps, masked auto-reset.
- Collects per-episode KPIs without host synchronization during rollout.
- Returns `RolloutResult` with episode costs, KPI tensors, optional trajectory storage.
- When `store_trajectories=True`, `RolloutResult` includes per-step snapshots: `inventory (B, T, N, K)`, `demand (B, T, N_ret, K)`, `lost_sales (B, T, N_ret, K)`, `costs (B, T, 5)`, `actions (B, T, |F|)`. Snapshots are collected on-device during rollout and transferred to CPU only at the end. Off by default due to memory cost.

**Acceptance:**
- Completes 4096-env rollout of 365-step episodes on GPU.
- No `.cpu()` calls during rollout hot path.
- Seeded runs are reproducible.
- Smoke test passes.

---

### [DONE] Phase 2C: Monte Carlo Evaluation and KPI Reporting

**Goal:** Run the (s,S) baseline on the baseline-structure scenario and report all KPIs from the evaluation config.

**Files to create:**
- `src/inventory_lab/evaluation/__init__.py`
- `src/inventory_lab/evaluation/monte_carlo.py`
- `src/inventory_lab/evaluation/reporting.py`
- `tests/test_evaluation.py`

**Capabilities:**
- Run N episodes across M seeds.
- Aggregate: mean, std, quantiles (5th, 50th, 95th).
- Compute tail-risk metrics: VaR-95, CVaR-95 on total episode cost.
- Per-node service level, fill rate.
- Output to console (Rich tables) and optionally TensorBoard.
- Serialize evaluation results to disk in a structured format consumable by the dashboard and other downstream tools:
  - `summary.json` -- scalar/aggregate KPIs: mean, std, quantiles for each metric in `EvaluationConfig.metrics`, plus VaR-95 and CVaR-95.
  - `episodes.parquet` -- per-episode row with columns: `episode_id`, `seed`, `total_cost`, per-component costs, `fill_rate`, `service_level`, `inventory_turns`, `working_capital_proxy`.
  - `node_sku_kpis.parquet` -- per-episode, per-node, per-SKU breakdowns: `fill_rate`, `stockout_rate`, `cumulative_lost_sales`, `cumulative_demand`.
  - `trajectories/` directory (optional, when trajectory storage is enabled) -- per-episode Parquet or `.pt` files with step-level state snapshots.
- Output directory structure: `<results_dir>/<experiment_name>/<timestamp>/`.
- Add `output_dir: str` field to `EvaluationConfig` (or `ExperimentConfig`).

**Acceptance:**
- Baseline KPIs are sensible: fill rate in (0,1), costs are positive, stockouts are non-zero but bounded.
- Results are reproducible across runs with same seeds.
- Regression reference values are established and recorded.
- Serialized artifacts (`summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`) are written to the output directory.
- Integration test passes.

---

### [DONE] Phase 2D: KPI Dashboard

**Goal:** Interactive Dash/Plotly web dashboard for exploring and comparing policy evaluation results.

**Files to create:**
- `src/inventory_lab/dashboard/__init__.py`
- `src/inventory_lab/dashboard/app.py` -- Dash app factory, layout composition, server config
- `src/inventory_lab/dashboard/pages/overview.py` -- summary KPI cards and cost decomposition
- `src/inventory_lab/dashboard/pages/distributions.py` -- cost distribution and tail-risk panels
- `src/inventory_lab/dashboard/pages/node_sku.py` -- per-node and per-SKU drill-down
- `src/inventory_lab/dashboard/pages/trajectories.py` -- time-series trajectory viewer
- `src/inventory_lab/dashboard/components/figures.py` -- reusable Plotly figure builders
- `src/inventory_lab/dashboard/components/filters.py` -- shared filter dropdowns (node, SKU, episode)
- `src/inventory_lab/dashboard/data_loader.py` -- load and cache serialized evaluation artifacts
- `tests/test_dashboard.py`

**Dependencies to add** (to `pyproject.toml` and `environment.yaml`):
- `dash` (includes Plotly)
- `dash-bootstrap-components` (for layout/theming)
- `pandas` (already in conda env, add to `pyproject.toml` if missing)

**Dashboard pages and panels:**

1. **Overview page** (`/`)
   - KPI summary cards: total cost (mean +/- std), fill rate, service level, VaR-95, CVaR-95, inventory turns
   - Cost decomposition: stacked bar chart of the 5 cost components (holding, lost-sales, fixed, variable, shipping) with mean and error bars
   - Cost waterfall: contribution of each component to total

2. **Distributions page** (`/distributions`)
   - Histogram of total episode cost across the Monte Carlo batch, with vertical lines at VaR-95 and CVaR-95
   - Empirical CDF of total cost with shaded tail region
   - Per-component cost distribution violin/box plots
   - Quantile table (5th, 25th, 50th, 75th, 95th)

3. **Node and SKU drill-down page** (`/node-sku`)
   - Grouped bar chart: fill rate by node, colored by SKU
   - Heatmap: stockout rate by (node, SKU)
   - Dropdown selectors for node and SKU filtering
   - Per-node service level comparison

4. **Trajectory viewer page** (`/trajectories`)
   - Time-series line charts (selectable episode, node, SKU):
     - On-hand inventory vs. time
     - Demand and lost sales vs. time
     - Cumulative cost by component vs. time
     - Replenishment actions vs. time
   - Episode selector dropdown (or slider)
   - Greyed out / informational message when trajectory data is not available

**Key decisions:**
- Use Dash multi-page app pattern with `dash.page_container`.
- The dashboard is **read-only**: it loads serialized artifacts from disk; it does not run simulations.
- `data_loader.py` validates that the artifact directory matches the expected schema before rendering.
- Use `dash-bootstrap-components` for responsive layout and theming (dark-mode compatible).
- The dashboard is launched via a CLI command: `inventory-lab dashboard <results-dir> [--port 8050]`.

**Acceptance:**
- `inventory-lab dashboard <results-dir>` launches a local Dash server and opens the browser.
- All four pages render correctly with real Monte Carlo evaluation data from Phase 2C.
- Dropdowns for node, SKU, and episode filtering trigger callbacks and update charts.
- Trajectory page gracefully handles missing trajectory data (informational message, no crash).
- Summary KPI values match the values in `summary.json` exactly (dashboard does not recompute KPIs).
- Smoke test: app layout builds, callbacks register, test client can GET each page.

---

## Milestone 3: RL Integration

Build the vectorized environment wrapper, observation/action logic, centralized MLP policy, and PPO training loop.

### Phase 3A: Vectorized Environment Interface

**Goal:** Gymnasium-compatible batched environment that wraps the simulator.

**Files to create:**
- `src/inventory_lab/envs/__init__.py`
- `src/inventory_lab/envs/vec_env.py`
- `tests/test_vec_env.py`

**Interface:**
- Subclass `gymnasium.Env` or provide a compatible API.
- `reset() -> obs, info`
- `step(action) -> obs, reward, terminated, truncated, info`
- Observation and reward tensors stay on GPU.
- Info dict includes cost decomposition and KPI snapshots.
- The wrapper is thin: it does not own transition, reward, or stochastic semantics.

**Acceptance:**
- Observation and action spaces have correct shapes and dtypes.
- `reset` and `step` return GPU tensors.
- Matches simulator semantics exactly (no wrapper-introduced logic).
- Smoke test passes.

---

### Phase 3B: Observation Construction and Action Decoding

**Goal:** Define and implement the observation vector and action postprocessing.

**Files to create:**
- `src/inventory_lab/envs/observations.py`
- `src/inventory_lab/envs/actions.py`
- `tests/test_observations.py`
- `tests/test_actions.py`

**Observation features** (per `docs/training_rules.md`):
- On-hand inventory per node per SKU: `(N, K)` flattened.
- Pipeline inventory summary per node (total inbound): `(N, K)`.
- Recent lost sales: `(N_ret, K)`.
- Normalized time index: scalar.
- Optional: valid action mask `(|F|,)`.

**Action decoding:**
- NN outputs `(B, |F|)` continuous values.
- Apply softplus or ReLU for non-negativity.
- Map through `action_map` to `(edge, SKU)` pairs.
- Rationing and clipping happen inside the transition kernel, not the wrapper.

**Acceptance:**
- Observation shape matches documented feature count.
- No future information leakage.
- Action decoding preserves non-negativity.
- Unit tests pass.

---

### Phase 3C: Centralized MLP Policy

**Goal:** Simple MLP policy and value network for PPO.

**Files to create:**
- `src/inventory_lab/policies/mlp_policy.py`
- `tests/test_mlp_policy.py`

**Architecture** (from `configs/training/ppo_small.yaml`):
- Shared backbone: 2x256 hidden layers with ReLU.
- Policy head: `(256) -> (|F|)` continuous action.
- Value head: `(256) -> (1)` scalar value.
- Action distribution: diagonal Gaussian with learnable log-std.

**Acceptance:**
- Forward pass produces correct output shapes.
- Gradient flows through both heads.
- Unit test passes.

---

### Phase 3D: PPO Training Loop

**Goal:** End-to-end PPO training using the vectorized environment and MLP policy.

**Files to create:**
- `src/inventory_lab/training/__init__.py`
- `src/inventory_lab/training/ppo.py`
- `src/inventory_lab/training/rollout_buffer.py`
- `tests/test_ppo.py`

**Implementation:**
- Rollout buffer stores obs, actions, log_probs, rewards, dones, values on GPU.
- GAE advantage computation on device.
- PPO clipped surrogate objective with value loss and optional entropy bonus.
- TensorBoard logging of learning metrics + business KPIs (per `docs/training_rules.md`).
- Periodic evaluation against (s,S) baseline.
- Checkpoint saving.

**Acceptance:**
- One full training cycle completes without error.
- Loss decreases over updates.
- Business KPIs are logged alongside learning metrics.
- Throughput (envs-stepped-per-second) is measured and reported.
- Integration test passes.

---

## Milestone 4: Experiment Orchestration

Wire up CLI entrypoints and experiment manifest execution.

### Phase 4A: CLI and Hydra Entrypoints

**Goal:** Command-line interface for running experiments.

**Files to create:**
- `src/inventory_lab/cli.py` (Typer-based CLI)
- `src/inventory_lab/run.py` (Hydra-based experiment runner)
- `tests/test_cli.py`

**Commands:**
- `inventory-lab validate <experiment.yaml>` -- validate all configs.
- `inventory-lab baseline <experiment.yaml>` -- run (s,S) baseline evaluation.
- `inventory-lab train <experiment.yaml>` -- run PPO training.
- `inventory-lab evaluate <experiment.yaml> --checkpoint <path>` -- evaluate trained policy.
- `inventory-lab dashboard <results-dir> [--port PORT]` -- launch KPI dashboard.

**Acceptance:**
- `baseline` command reproduces Monte Carlo KPIs from Phase 2C.
- Config validation catches errors before GPU allocation.
- Smoke test passes.

---

### Phase 4B: Experiment Manifest and Reproducibility

**Goal:** Full experiment lifecycle from manifest to logged results.

**Files to create:**
- `src/inventory_lab/evaluation/manifest.py`

**Capabilities:**
- Record experiment metadata: config snapshot, code revision, seeds, device, timestamps.
- Save run artifacts: KPI summaries, checkpoints, tensorboard logs.
- Support `configs/experiments/paper_reproduction.yaml` end-to-end.

**Acceptance:**
- A completed experiment can be reconstructed from saved metadata.
- `paper_reproduction.yaml` runs as `baseline_only` and produces stored KPI artifacts.

---

## Cross-Cutting Concerns

### Testing Infrastructure

- Create `tests/` directory with `conftest.py` providing shared fixtures (small graph, deterministic seeds, CPU fallback).
- Use pytest markers already defined in `pyproject.toml`: `gpu`, `slow`, `smoke`, `property`, `regression`, `performance`.
- Property tests with `hypothesis` for invariants (non-negativity, conservation).
- Every phase includes its own test files as listed above.

### README

- Create `README.md` (referenced by `pyproject.toml` but missing).
- Contents: project description, setup instructions (`conda env create -f environment.yaml`), quickstart, architecture overview.

### Build Order

Each phase depends on all prior phases. The strict ordering is:

```
1A -> 1B -> 1C -> 1D -> 1E -> 1F -> 2A -> 2B -> 2C -> 2D -> 3A -> 3B -> 3C -> 3D -> 4A -> 4B
```

No phase should be started before its predecessor is validated with passing tests.

---

## File Organization

```
src/inventory_lab/
  __init__.py
  cli.py
  run.py
  config/
    __init__.py
    network.py
    demand.py
    lead_time.py
    cost.py
    policy.py
    simulator.py
    training.py
    evaluation.py
    experiment.py
  graph/
    __init__.py
    compiler.py
    types.py
  sim/
    __init__.py
    state.py
    demand.py
    lead_time.py
    transition.py
    rationing.py
    costs.py
    kpi.py
    rollout.py
  policies/
    __init__.py
    ss_policy.py
    mlp_policy.py
  envs/
    __init__.py
    vec_env.py
    observations.py
    actions.py
  training/
    __init__.py
    ppo.py
    rollout_buffer.py
  evaluation/
    __init__.py
    monte_carlo.py
    reporting.py
    manifest.py
  dashboard/
    __init__.py
    app.py
    data_loader.py
    pages/
      overview.py
      distributions.py
      node_sku.py
      trajectories.py
    components/
      figures.py
      filters.py

tests/
  conftest.py
  test_config.py
  test_graph_compiler.py
  test_sim_state.py
  test_demand.py
  test_lead_time.py
  test_transition.py
  test_invariants.py
  test_costs.py
  test_kpi.py
  test_ss_policy.py
  test_rollout.py
  test_evaluation.py
  test_dashboard.py
  test_vec_env.py
  test_observations.py
  test_actions.py
  test_mlp_policy.py
  test_ppo.py
  test_cli.py
```

---

## Reference Documents

| Document | Purpose |
|---|---|
| `CLAUDE.md` | Governing rules, build order, simulator contract, MDP standard |
| `docs/math_appendix.md` | Formal MDP notation, tensor shapes, transition equations |
| `docs/config_schema.md` | Config design rules, layout, schema guidance |
| `docs/simulator_tests.md` | Testing layers, milestone acceptance criteria |
| `docs/training_rules.md` | RL integration rules, PPO scope, observation/action rules |
| `docs/agents.md` | Agent orchestration scope and boundaries |
| `docs/data_contract.md` | Node/SKU mappings, supplier model, data source authority, broadcasting rules |
| `configs/networks/COMPILED_GRAPH_SPEC.md` | Compiled graph CSV contract |
