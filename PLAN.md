# Phased Development Plan

GPU-native tensorized simulator for multi-echelon inventory control.
Scoped to the baseline-structure scenario (1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs), (s,S) baseline, centralized MLP, single-GPU.
Primary audience: Claude, as a working document to guide implementation sessions.

**Build order follows `CLAUDE.md`:** config schema, graph-to-tensor compilation, batched simulator state, transition kernel, demand and lead-time modules, cost and KPI accounting, baseline policies, vectorized environment interface, RL training integration, experiment orchestration.

## Current Phase

**Phase 4A: CLI and Hydra Entrypoints** — not started

Update this marker as each phase is merged into `main`. When a phase is complete and merged, prefix its heading with `[DONE]`. This file is the single source of truth for which phase is active.

# Execution Rules

## General workflow
- Complete exactly one phase at a time.
- Do not begin the next phase until the current phase is merged into `main` with passing tests.
- Only change files required for the current phase.
- If a prerequisite is missing, stop and explain it before proceeding.

## Branching
- Branch name format: `phase-<N>-<short-name>` (from latest `main`)

## Commits
- Commit message format: `phase-<N>: <what changed>`

## Pull requests
- PR title format: `Phase <N>: <phase title>`
- PR body: summary, files changed, test plan, risks/follow-ups.

## Merge process
- Rebase onto latest `main`, prefer squash merge.
- After merge: switch to `main`, pull, delete branch, update Current Phase marker, prefix heading with `[DONE]`, create next branch.

---

## Milestone 1: Simulator Core [DONE]

Config layer, graph compiler, state representation, transition kernel, stochastic modules, and cost accounting.

### [DONE] Phase 1A: Config Schema (Pydantic Models)
Validated Pydantic models for every config section. See `docs/config_schema.md`.

### [DONE] Phase 1B: Graph-to-Tensor Compiler
Graph CSV loading and indexed GPU tensor construction. See `docs/data_contract.md` and `docs/math_appendix.md` A.9.

### [DONE] Phase 1C: Batched Simulator State
`SimState` container holding all per-environment state on GPU. See `docs/math_appendix.md` A.2 and A.9.

### [DONE] Phase 1D: Demand and Lead-Time Modules
GPU-side stochastic samplers for exogenous information. See `docs/math_appendix.md` A.4.

### [DONE] Phase 1E: Transition Kernel
10-step batched GPU transition function. See `docs/math_appendix.md` A.5.

### [DONE] Phase 1F: Cost and KPI Accounting
5-component cost decomposition and KPI accumulators. See `docs/math_appendix.md` A.6.

---

## Milestone 2: Baseline Evaluation [DONE]

(s,S) baseline policy, rollout runner, Monte Carlo evaluation, and KPI dashboard.

### [DONE] Phase 2A: (s,S) Baseline Policy
Configurable (s,S) policy generating valid replenishment actions. See `docs/data_contract.md` for edge-selection logic.

### [DONE] Phase 2B: Rollout Runner
Full-episode GPU rollout execution with batched reset, KPI collection, and optional trajectory storage.

### [DONE] Phase 2C: Monte Carlo Evaluation and KPI Reporting
Monte Carlo evaluation with aggregate KPIs, tail-risk metrics, and serialized artifacts (`summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`).

### [DONE] Phase 2D: KPI Dashboard
Interactive Dash/Plotly dashboard with four pages: overview, distributions, node/SKU drill-down, and trajectory viewer. Launched via `inventory-lab dashboard <results-dir>`.

---

## Milestone 3: RL Integration

Vectorized environment wrapper, observation/action logic, centralized MLP policy, and PPO training loop.

### [DONE] Phase 3A: Vectorized Environment Interface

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

### [DONE] Phase 3B: Observation Construction and Action Decoding

**Goal:** Define and implement the observation vector and action postprocessing.

**Files to create:**
- `src/inventory_lab/envs/observations.py`
- `src/inventory_lab/envs/actions.py`
- `tests/test_observations.py`
- `tests/test_actions.py`

**Key references:** `docs/training_rules.md` (observation rules, action rules).

**Acceptance:**
- Observation shape matches documented feature count.
- No future information leakage.
- Action decoding preserves non-negativity.
- Unit tests pass.

---

### [DONE] Phase 3C: Centralized MLP Policy

**Goal:** Simple MLP policy and value network for PPO.

**Files to create:**
- `src/inventory_lab/policies/mlp_policy.py`
- `tests/test_mlp_policy.py`

**Key references:** `docs/training_rules.md`, `configs/training/ppo_small.yaml`.

**Acceptance:**
- Forward pass produces correct output shapes.
- Gradient flows through both heads.
- Unit test passes.

---

### [DONE] Phase 3D: PPO Training Loop

**Goal:** End-to-end PPO training using the vectorized environment and MLP policy.

**Files to create:**
- `src/inventory_lab/training/__init__.py`
- `src/inventory_lab/training/ppo.py`
- `src/inventory_lab/training/rollout_buffer.py`
- `tests/test_ppo.py`

**Key references:** `docs/training_rules.md` (PPO integration rules, logging, reproducibility).

**Acceptance:**
- One full training cycle completes without error.
- Loss decreases over updates.
- Business KPIs are logged alongside learning metrics.
- Throughput (envs-stepped-per-second) is measured and reported.
- Integration test passes.

---

## Milestone 4: Experiment Orchestration

CLI entrypoints and experiment manifest execution.

### Phase 4A: CLI and Hydra Entrypoints

**Goal:** Command-line interface for running experiments.

**Files to create:**
- `src/inventory_lab/cli.py`
- `src/inventory_lab/run.py`
- `tests/test_cli.py`

**Commands:**
- `inventory-lab validate <experiment.yaml>`
- `inventory-lab baseline <experiment.yaml>`
- `inventory-lab train <experiment.yaml>`
- `inventory-lab evaluate <experiment.yaml> --checkpoint <path>`
- `inventory-lab dashboard <results-dir> [--port PORT]`

**Acceptance:**
- `baseline` command reproduces Monte Carlo KPIs from Phase 2C.
- Config validation catches errors before GPU allocation.
- Smoke test passes.

---

### Phase 4B: Experiment Manifest and Reproducibility

**Goal:** Full experiment lifecycle from manifest to logged results.

**Files to create:**
- `src/inventory_lab/evaluation/manifest.py`

**Acceptance:**
- A completed experiment can be reconstructed from saved metadata.
- `paper_reproduction.yaml` runs as `baseline_only` and produces stored KPI artifacts.
