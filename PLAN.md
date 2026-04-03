# Phased Development Plan

GPU-native tensorized simulator for multi-echelon inventory control.
Scoped to the baseline-structure scenario (1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs), (s,S) baseline, centralized MLP, single-GPU.
Primary audience: Claude, as a working document to guide implementation sessions.

**Build order follows `CLAUDE.md`:** config schema, graph-to-tensor compilation, batched simulator state, transition kernel, demand and lead-time modules, cost and KPI accounting, baseline policies, vectorized environment interface, RL training integration, experiment orchestration.

## Current Phase

**Milestone 4 complete.** All phases through 4D are merged.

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

## Milestone 3: RL Integration [DONE]

Vectorized environment wrapper, observation/action logic, centralized MLP policy, and PPO training loop.

### [DONE] Phase 3A: Vectorized Environment Interface
Gymnasium-compatible batched environment wrapping the simulator. See `docs/training_rules.md`.

### [DONE] Phase 3B: Observation Construction and Action Decoding
Observation vector assembly and action postprocessing. See `docs/training_rules.md`.

### [DONE] Phase 3C: Centralized MLP Policy
MLP policy and value network for PPO. See `configs/training/ppo_small.yaml`.

### [DONE] Phase 3D: PPO Training Loop
End-to-end PPO training with business KPI logging. See `docs/training_rules.md`.

---

## Milestone 4: Experiment Orchestration

CLI entrypoints, experiment tracking (TensorBoard + MLflow), hyperparameter optimization (Ray Tune), and experiment manifest execution.

### [DONE] Phase 4A: CLI and Hydra Entrypoints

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
- `inventory-lab sweep <sweep.yaml>` (stub; implemented in Phase 4C)

**Acceptance:**
- `baseline` command reproduces Monte Carlo KPIs from Phase 2C.
- Config validation catches errors before GPU allocation.
- Smoke test passes.

---

### [DONE] Phase 4B: Experiment Tracking (TensorBoard + MLflow)

**Goal:** Unified `Tracker` protocol that dual-logs to TensorBoard (live dashboards) and MLflow (system of record). TensorBoard is already a dependency; MLflow is opt-in. Promotes the existing `reporting.log_to_tensorboard` to a full tracker backend.

**Files to create:**
- `src/inventory_lab/config/tracking.py` — `TrackingConfig` Pydantic model
- `src/inventory_lab/tracking/__init__.py`
- `src/inventory_lab/tracking/tracker.py` — `Tracker` protocol, `CompositeTracker`, factory
- `src/inventory_lab/tracking/tensorboard_tracker.py`
- `src/inventory_lab/tracking/mlflow_tracker.py`
- `configs/tracking/mlflow.yaml`
- `tests/test_tracking.py`

**Key decisions:**
- `Tracker` protocol: `start_run`, `log_params`, `log_metrics`, `log_artifact`, `log_summary`, `end_run`.
- `CompositeTracker` fans out to all enabled backends.
- Add optional `tracking: TrackingConfig | None` field on `ExperimentConfig`. When `None`, defaults to TensorBoard-only (backward compatible).
- MLflow is opt-in; missing package logs a warning, not an error.

**Acceptance:**
- Tracker factory creates correct backends from config.
- TensorBoard tracker logs scalars, hparams, and evaluation summaries.
- MLflow run logs params, metrics, and artifacts to tracking URI.
- Existing TensorBoard path continues to work.
- Unit tests pass (mock-based for MLflow).

---

### [DONE] Phase 4C: Hyperparameter Optimization (Ray Tune)

**Goal:** Ray Tune integration for hyperparameter sweeps over the PPO training loop, with results flowing to TensorBoard and MLflow via the tracker from Phase 4B.

**Files to create:**
- `src/inventory_lab/config/tuning.py` — `TuningConfig` Pydantic model
- `src/inventory_lab/tuning/__init__.py`
- `src/inventory_lab/tuning/trainable.py` — Ray Tune trainable wrapping the PPO loop
- `src/inventory_lab/tuning/search_space.py` — YAML-to-Ray search space builder
- `src/inventory_lab/tuning/sweep.py` — sweep orchestrator (CLI entry point)
- `configs/tuning/sweep_ppo.yaml` — example sweep config
- `tests/test_tuning.py`

**Key decisions:**
- Each trial wraps the PPO training loop as a Ray Tune function trainable.
- Search space defined in YAML, mapped to `tune.loguniform`, `tune.choice`, etc.
- Supports ASHA and PBT schedulers.
- Checkpointing integrates with Ray Tune's checkpoint protocol.
- `ray[tune]` is an optional dependency; training loop works without it.

**Acceptance:**
- Sweep config validates and produces correct Ray Tune search space.
- ASHA scheduler terminates underperforming trials early.
- Each trial logs to TensorBoard and MLflow independently.
- Best trial config and checkpoint are saved.
- Smoke test: 2-trial sweep on GPU with tiny config completes.
- Unit tests pass.

---

### [DONE] Phase 4D: Experiment Manifest and Reproducibility

**Goal:** Full experiment lifecycle from manifest to logged results, leveraging MLflow as the experiment registry and TensorBoard as the live dashboard.

**Files to create:**
- `src/inventory_lab/evaluation/manifest.py`

**Key decisions:**
- Manifest records MLflow run ID and TensorBoard log directory alongside config snapshot, code revision, seeds, device, timestamps.
- Sweep manifests include Ray Tune experiment ID and trial-level metadata.

**Acceptance:**
- A completed experiment can be reconstructed from saved metadata + MLflow registry.
- `baseline_experiment.yaml` runs as `baseline_only` and produces stored KPI artifacts.
- Sweep results are queryable via MLflow experiment search.
