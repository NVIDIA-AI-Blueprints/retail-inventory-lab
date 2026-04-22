# inventory-lab

GPU-native tensorized simulator for multi-echelon inventory control.

## Overview

This repository builds a batched PyTorch-on-CUDA simulator for multi-echelon,
multi-SKU inventory networks. It serves as the source of truth for baseline
policy evaluation, reinforcement learning training, hyperparameter sweeps, and
experiment orchestration.

The project follows the workflow pattern of Isaac Lab — keeping state, stepping,
observation construction, cost computation, and policy interaction tightly
coupled to the GPU. The inventory simulator itself is custom PyTorch-on-CUDA;
Isaac Sim is not a runtime dependency.

**Baseline scenario:** 1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs.

## Setup

```bash
conda env create -f environment.yaml
conda activate inventory-lab
pip install -e ".[dev]"
```

Verify the installation:

```bash
python -c "import inventory_lab; print(inventory_lab.__version__)"
python -m pytest --collect-only
python -m ruff check src/ tests/
```

Target hardware is 8× NVIDIA H100 GPUs; correctness and profiling start on a
single GPU. Tests auto-skip CUDA parametrizations on CPU-only machines.

## Architecture

```
src/inventory_lab/
├── config/       # Pydantic models for all config sections
├── graph/        # CSV-to-tensor graph compiler
├── sim/          # Batched GPU simulator (state, transition, costs, KPIs, demand, lead times)
├── policies/     # (s,S) baseline policy and centralized MLP policy
├── envs/         # Gymnasium-compatible vectorized environment, observations, actions
├── training/     # PPO training loop and rollout buffer
├── evaluation/   # Monte Carlo evaluation, KPI reporting, experiment manifests
├── tracking/     # Dual TensorBoard + MLflow experiment tracking
├── tuning/       # Ray Tune hyperparameter sweeps (ASHA, PBT)
├── dashboard/    # Interactive Dash/Plotly KPI dashboard
├── cli.py        # Typer CLI entry point
└── run.py        # Experiment runner
```

## CLI

All commands are available via the `inventory-lab` console script:

```bash
# Validate an experiment config (catches errors before GPU allocation)
inventory-lab validate configs/experiments/baseline_experiment.yaml

# Run (s,S) baseline Monte Carlo evaluation
inventory-lab baseline configs/experiments/baseline_experiment.yaml

# Train a centralized MLP policy with PPO
inventory-lab train configs/experiments/baseline_experiment.yaml

# Evaluate a trained checkpoint (writes dashboard artifacts when -o is set)
inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/my_run/checkpoint_000050.pt \
  --output-dir artifacts/eval_runs

# Launch the interactive KPI dashboard (use the timestamped run folder)
inventory-lab dashboard artifacts/eval_runs/<experiment_metadata_name>/<timestamp> --port 8050

# Run a hyperparameter sweep (Ray Tune)
inventory-lab sweep configs/tuning/sweep_ppo.yaml
```

## Quick Verification

Use `verify_sim_with_dashboard.py` to run (s,S) rollouts, save dashboard
artifacts, and optionally launch the dashboard:

```bash
# Quick developer run (small rollout + dashboard launch)
python verify_sim_with_dashboard.py \
  --output-dir artifacts/eval_runs \
  --quick \
  --store-trajectories

# Full config run, artifact generation only (no dashboard launch)
python verify_sim_with_dashboard.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/eval_runs \
  --no-launch
```

## Running Tests

```bash
python -m pytest                  # all tests (GPU tests auto-skip if no CUDA)
python -m pytest -m gpu           # GPU-marked tests (smoke + non-smoke)
python -m pytest -m "not gpu"     # skip GPU tests explicitly
python -m pytest -m smoke         # smoke tests only
python -m pytest -m "not slow"    # fast tests only
python -m pytest tests/test_ts1_structure.py          # scaled-network structure + rollout coverage
python -m pytest tests/test_ts1_structure.py -k rollout  # scaled-network rollout-focused checks
```

Tests are device-parametrized: core tests run on both CPU and CUDA when
available. The `device` fixture returns `"cuda:0"` when available, else `"cpu"`.
The scaled `test_structure_1` scenario lives in `tests/test_ts1_structure.py`; use the explicit path above when you want the full larger-topology validation, even if you also use marker-based subsets.

## Experiment tracking

Every shipped experiment logs to **both** TensorBoard (live scalars) and
MLflow (system of record) by default via `tracking: configs/tracking/mlflow.yaml`.
Both run side-by-side through `CompositeTracker`; a failure in one
backend cannot break the other.

```bash
# Train (logs to runs/<run_name>/ and mlruns/ by default)
inventory-lab train configs/experiments/baseline_experiment.yaml

# Live scalars
tensorboard --logdir runs                         # http://127.0.0.1:6006

# Historical runs, params, artifacts
mlflow ui --backend-store-uri ./mlruns            # http://127.0.0.1:5000
```

To point at a durable or team-shared backend, set env vars before launching:

```bash
MLFLOW_TRACKING_URI=http://mlflow.example.internal:5000 \
MLFLOW_ARTIFACT_URI=s3://inventory-lab-mlflow/artifacts \
inventory-lab train configs/experiments/baseline_experiment.yaml
```

For the full guide — deployment tiers, model registry, sweep parent/child
runs, and fallback behavior — see [`docs/mlflow-instructions.md`](docs/mlflow-instructions.md).

## Configuration

All behavior is driven by composable YAML configs:

| Directory | Purpose |
|-----------|---------|
| `configs/networks/` | Graph topology (compiled CSVs for nodes, edges, SKUs) |
| `configs/demand/` | Demand process parameters (normal i.i.d.) |
| `configs/lead_times/` | Lead-time distributions (fixed, stochastic) |
| `configs/costs/` | Cost structure (holding, shortage, transport, ordering, spoilage) |
| `configs/policies/` | Baseline (s,S) policy parameters |
| `configs/simulator/` | Simulator execution settings (batch size, horizon, device) |
| `configs/training/` | PPO hyperparameters |
| `configs/evaluation/` | Monte Carlo evaluation settings |
| `configs/tracking/` | TensorBoard and MLflow tracking config |
| `configs/tuning/` | Ray Tune sweep definitions |
| `configs/experiments/` | Full experiment specifications |

## Key Capabilities

- **Simulator:** 10-step batched GPU transition kernel with proportional
  rationing, lost-sales demand model, and 5-component cost decomposition.
- **Baseline policy:** Configurable (s,S) replenishment policy for simulator
  validation and benchmarking.
- **RL training:** Centralized MLP policy trained with PPO via a
  Gymnasium-compatible vectorized environment.
- **Evaluation:** Monte Carlo rollouts with aggregate KPIs (fill rate, service
  level, inventory turns, working capital, VaR, CVaR) and serialized artifacts
  (`summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`).
- **Dashboard:** Interactive Dash/Plotly dashboard with overview, distributions,
  node/SKU drill-down, and trajectory viewer pages.
- **Experiment tracking:** Dual TensorBoard (live dashboards) + MLflow (system
  of record) via a composable `Tracker` protocol.
- **Hyperparameter sweeps:** Ray Tune integration with ASHA and PBT schedulers,
  YAML-defined search spaces, and per-trial tracking.
- **Reproducibility:** Experiment manifests recording config snapshots, code
  revision, seeds, device info, and tracking run IDs.

## Documentation

| Document | Purpose |
|----------|---------|
| `CLAUDE.md` | Governing rules, simulator contract, MDP standard |
| `.claude/commands/` | Claude CLI slash-command workflows for env verification, review, and fix-up tasks |
| `.cursor/skills/` | Shared Cursor workflow skills; Claude CLI is also instructed via `CLAUDE.md` to read matching skill files when relevant |
| `PLAN.md` | Phased development plan with acceptance criteria |
| `docs/math_appendix.md` | Formal MDP notation, tensor shapes, transition equations |
| `docs/config_schema.md` | Config design rules and schema guidance |
| `docs/data_contract.md` | Data source authority, node/SKU mappings, supplier model |
| `docs/simulator_tests.md` | Testing strategy and milestone acceptance |
| `docs/training_rules.md` | RL integration rules and PPO scope |
| `docs/mlflow-instructions.md` | Full MLflow guide: tiers, registry, sweeps, fallback |
| `docs/agents.md` | Agent orchestration scope and boundaries |
| `configs/networks/COMPILED_GRAPH_SPEC.md` | Compiled graph CSV contract |

## License

Proprietary
