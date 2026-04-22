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
git config core.hooksPath .githooks
```

The final step activates `.githooks/commit-msg`, which appends a
`Co-Authored-By: Claude <claude@anthropic.com>` trailer to every commit.
The hook is idempotent (won't duplicate an existing trailer) but is
per-clone — fresh clones must run it once.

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

Every shipped experiment under `configs/experiments/` logs to **both**
backends by default via `tracking: configs/tracking/mlflow.yaml`:

- **TensorBoard** is the live monitoring backend. Scalar curves stream to
  `runs/<run_name>/` during training and are scrubbable in real time.
- **MLflow** is the system of record. Per-run params, metrics, and
  (Phase 2 onward) artifacts land under `mlruns/` relative to the repo
  root.

Both backends run side-by-side via `CompositeTracker`. A failure in one
(e.g. MLflow server unreachable) cannot break or slow the other; see
`src/inventory_lab/tracking/tracker.py`.

`mlflow` is already a hard dependency (`pyproject.toml`,
`mlflow>=2.10`) — no extra install step is required.

### Viewing a training run

Train as usual:

```bash
inventory-lab train configs/experiments/baseline_experiment.yaml
```

The startup log will show two enabled backends:

```
TensorBoard tracker enabled (log_dir=runs)
MLflow tracker enabled (uri=mlruns, experiment=inventory-lab)
```

Open the live scalar dashboards in TensorBoard:

```bash
tensorboard --logdir runs
# browse http://127.0.0.1:6006
```

Browse historical runs, params, and tags in the MLflow UI:

```bash
mlflow ui --backend-store-uri ./mlruns
# browse http://127.0.0.1:5000
```

### Finding your run in the MLflow UI

The reference tracking config (`configs/tracking/mlflow.yaml`) sets:

- `experiment_name: inventory-lab` — pick this from the left-hand
  experiment list.
- `tags: { project: inventory-lab }` — usable as a filter expression
  (`tags.project = "inventory-lab"`) in the run search bar.
- `run_name: null` — MLflow auto-generates a friendly run name; the
  experiment's `metadata.name` (e.g. `baseline_structure_single_gpu`)
  is also recorded as a param so you can search by it.

Use TensorBoard for live scalars during training; use MLflow for browsing
historical runs and (Phase 2+) downloading artifacts.

### Tracking server topology

The same shipped experiment YAML targets three deployment tiers without a
config edit. The MLflow client honors the standard
`MLFLOW_TRACKING_URI` env var; we additionally honor `MLFLOW_ARTIFACT_URI`
as the `artifact_location` for newly created experiments. TensorBoard
`log_dir` stays under `runs/` regardless of tier.

| Tier | `MLFLOW_TRACKING_URI` | `MLFLOW_ARTIFACT_URI` | Use case |
| --- | --- | --- | --- |
| Dev (default, no env vars) | `mlruns` (local file store) | colocated under `mlruns/` | Single-user, ephemeral |
| Persistent single-machine | `sqlite:///mlflow.db` | e.g. `/var/mlflow/artifacts` | Single-user, durable |
| Team-shared | `http://mlflow.<org>.internal:5000` (Postgres-backed) | `s3://…`, `gs://…`, or `azure://…` | Multi-user, system-of-record |

YAML is the default; environment variables override. Set the env vars on
the shell **before** launching `inventory-lab` (the values are snapshotted
once at module import, since `mlflow.set_tracking_uri` itself writes
`MLFLOW_TRACKING_URI` and would otherwise leak between trackers in the
same process). Examples:

```bash
# Persistent single-machine tier — same train command, durable backend.
MLFLOW_TRACKING_URI=sqlite:///$PWD/mlflow.db \
MLFLOW_ARTIFACT_URI=$PWD/mlflow-artifacts \
inventory-lab train configs/experiments/baseline_experiment.yaml

# Team-shared tier — point at the org's MLflow server and object store.
MLFLOW_TRACKING_URI=http://mlflow.example.internal:5000 \
MLFLOW_ARTIFACT_URI=s3://inventory-lab-mlflow/artifacts \
inventory-lab train configs/experiments/baseline_experiment.yaml
```

The startup log surfaces the resolved values so you can confirm where
the run will land:

```
MLflow tracker enabled (uri=http://mlflow.example.internal:5000, experiment=inventory-lab, artifact_location=s3://inventory-lab-mlflow/artifacts)
```

Note: `MLFLOW_ARTIFACT_URI` is consulted only when MLflow first creates
the experiment. To repoint an existing experiment to a new artifact root,
create a new experiment (e.g. `experiment_name: inventory-lab-v2`) with
the new `MLFLOW_ARTIFACT_URI` set.

### Viewing experiments on the team server

When a team server is configured, point the MLflow UI client at the same
URI to browse runs without copying any local files:

```bash
# From any developer machine — read-only by default.
mlflow ui --backend-store-uri http://mlflow.example.internal:5000
# browse http://127.0.0.1:5000

# Or open the server's own UI directly in a browser:
#   http://mlflow.example.internal:5000
```

TensorBoard remains a per-machine tool: each developer scrubs their own
local `runs/` directory with `tensorboard --logdir runs`. Team-shared
historical browsing happens in MLflow.

### Model Registry (Phase 4)

Every PPO checkpoint logs a registry-compatible copy of the policy under
the run-relative artifact path `policy/` via `mlflow.pytorch.log_model`.
The raw `checkpoint_*.pt` files are still written and `log_artifact`'d;
the `policy/` package adds a PyFunc-flavored model that the MLflow Model
Registry and `mlflow.pytorch.load_model` can consume directly.
Observation/reward normalizer state, action `log_std`, and shape
metadata travel alongside the model in `policy_state.pt` (attached via
`extra_files`) so registry consumers reproduce the training-time
inference pipeline, not just the bare `state_dict`.

Promote a finished run's policy to the registry:

```bash
# Auto-derives name from run params: <experiment_name>-<algorithm>-<policy_family>
inventory-lab register-policy <run_id>

# Or override:
inventory-lab register-policy <run_id> --name ts1-ppo-mlp --stage Production
```

Evaluate from the registry instead of a local checkpoint:

```bash
# By stage:
inventory-lab evaluate configs/experiments/ts1_experiment.yaml \
  --model-uri models:/ts1-ppo-mlp/Production

# By explicit version:
inventory-lab evaluate configs/experiments/ts1_experiment.yaml \
  --model-uri models:/ts1-ppo-mlp/3

# Direct from a run (no registration required):
inventory-lab evaluate configs/experiments/ts1_experiment.yaml \
  --model-uri runs:/<run_id>/policy
```

`--model-uri` and `--checkpoint` are mutually exclusive; the local-path
path (`--checkpoint runs/<name>/checkpoint_NNNNNN.pt`) keeps working
unchanged. `manifest.json` records whichever source was used.

### Sweeps and nested runs (Phase 5)

Ray Tune sweeps emit **one parent MLflow run per sweep + N child trial
runs** linked via the standard `mlflow.parentRunId` tag. The MLflow UI
groups them under a single parent so a sweep is browsable as one
experiment, not N detached runs.

```bash
inventory-lab sweep configs/tuning/sweep_ppo.yaml
```

What `run_sweep` does for tracking:

- Starts a parent run named after `tuning_config.name` (or
  `sweep_<base_experiment_name>`) and logs the search-space spec,
  scheduler config, `num_samples`, `metric`, and `mode` as parent
  params with the `sweep.` prefix. Tagged `sweep=parent`.
- Captures the parent's MLflow run id (`MLflowTracker.active_run_id`)
  and propagates it to every Ray worker through the trial config.
- Each trial process starts its own MLflow run with
  `tags={"mlflow.parentRunId": <parent_id>, "sweep": "child",
  "sweep.name": <name>}` so the parent/child link survives the
  worker-process boundary. (Ray workers don't share the driver's
  active-run state, so `nested=True` alone is insufficient.)
- After `tuner.fit()` completes, the parent run is finalized with
  `best_metric`, `num_trials`, and the `best_config.json` artifact.
  Failures during finalization can never mask the `SweepResult`
  returned to the caller.

What stays unchanged for TensorBoard:

- Each trial keeps writing its own event file under
  `runs/<sweep_name>/<trial_name>/`, so a single
  `tensorboard --logdir runs/<sweep_name>/` shows all N trials'
  curves side-by-side in real time.
- TensorBoard has no native parent/child concept; the trial subdir
  layout is the equivalent grouping mechanism.

Filter sweep runs in the MLflow UI:

```
tags.sweep = "parent"                     # all sweep parent runs
tags."sweep.name" = "sweep_ppo_baseline"  # parent + children of one sweep
tags.sweep = "child"                      # trial runs only
```

The same soft-fallback contract applies: if the tracking server
becomes unreachable mid-sweep, individual trial runs and the parent's
end-of-sweep summary write degrade to "no system-of-record write",
while local TensorBoard event files and the saved `best_config.json`
remain on disk.

### Fallback when the tracking server is unreachable

`CompositeTracker` isolates per-backend failures
(`src/inventory_lab/tracking/tracker.py` L75-76 try/except), so an
unreachable MLflow server **degrades to "no system-of-record write" while
TensorBoard logging and the local checkpoint/eval JSON writes continue
unchanged**. Training does not abort and `runs/<name>/` artifacts on
disk are intact.

To force the local file store explicitly (e.g. while the team server is
down) re-run with the env var pointed at the local path:

```bash
MLFLOW_TRACKING_URI=mlruns \
inventory-lab train configs/experiments/baseline_experiment.yaml
```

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
| `docs/agents.md` | Agent orchestration scope and boundaries |
| `configs/networks/COMPILED_GRAPH_SPEC.md` | Compiled graph CSV contract |

## License

Proprietary
