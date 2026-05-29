# MLflow Tracking — Detailed Instructions

This document covers the full MLflow integration: viewing runs, deployment
tiers, the model registry, sweep parent/child runs, and fallback behavior.
For a quick orientation, see the **Experiment tracking** section in the
top-level `README.md`.

## Backends

Every shipped experiment under `configs/experiments/` logs to **both**
backends by default via `tracking: configs/tracking/mlflow.yaml`:

- **TensorBoard** is the live monitoring backend. Scalar curves stream to
  `runs/<run_name>/` during training and are scrubbable in real time.
- **MLflow** is the system of record. Per-run params and metrics are stored
  in a local SQLite database (`mlflow.db` in the repo root); artifacts land
  under `mlruns/` relative to the repo root. The SQLite default replaced the
  previous filesystem tracking store, which MLflow deprecated in February
  2026; both `mlflow.db` and `mlruns/` are gitignored.

Both backends run side-by-side via `CompositeTracker`. A failure in one
(e.g. MLflow server unreachable) cannot break or slow the other; see
`src/inventory_lab/tracking/tracker.py`.

`mlflow` is already a hard dependency (`pyproject.toml`,
`mlflow>=2.10`) — no extra install step is required.

## Agent Trace Telemetry

MLflow tracks simulator, training, evaluation, and KPI evidence. Do not mix
agent workflow traces into MLflow metric series that rank policies or validate
simulator behavior.

Deep Agents workflow telemetry is recorded locally as `AgentTraceRecord`
artifacts under the configured trace directory, usually `deep_agents/traces`.
Those local records are the source of truth for agent role, model profile,
tool calls, prompt/response hashes, permissions, redaction status, latency, and
candidate-harness provenance.

Optional LangSmith telemetry may be enabled later for hosted agent-trace
inspection, but only as a separate observability channel for Deep Agents traces.
If enabled, LangSmith run IDs should be cited from `AgentTraceRecord` metadata;
MLflow remains reserved for simulator/training/evaluation tracking and policy
KPI evidence.

## Viewing a training run

Train as usual:

```bash
uv run inventory-lab train configs/experiments/baseline_experiment.yaml
```

The startup log will show two enabled backends:

```
TensorBoard tracker enabled (log_dir=runs)
MLflow tracker enabled (uri=sqlite:///mlflow.db, experiment=inventory-lab)
```

Open the live scalar dashboards in TensorBoard:

```bash
uv run tensorboard --logdir runs
# browse http://127.0.0.1:6006
```

Browse historical runs, params, and tags in the MLflow UI:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
# browse http://127.0.0.1:5000
```

## Finding your run in the MLflow UI

The reference tracking config (`configs/tracking/mlflow.yaml`) sets:

- `experiment_name: inventory-lab` — pick this from the left-hand
  experiment list.
- `tags: { project: inventory-lab }` — usable as a filter expression
  (`tags.project = "inventory-lab"`) in the run search bar.
- `run_name: null` — MLflow auto-generates a friendly run name; the
  experiment's `metadata.name` (e.g. `baseline_structure_single_gpu`)
  is also recorded as a param so you can search by it.

Use TensorBoard for live scalars during training; use MLflow for browsing
historical runs and downloading artifacts.

## Tracking server topology

The same shipped experiment YAML targets three deployment tiers without a
config edit. The MLflow client honors the standard
`MLFLOW_TRACKING_URI` env var; we additionally honor `MLFLOW_ARTIFACT_URI`
as the `artifact_location` for newly created experiments. TensorBoard
`log_dir` stays under `runs/` regardless of tier.

| Tier | `MLFLOW_TRACKING_URI` | `MLFLOW_ARTIFACT_URI` | Use case |
| --- | --- | --- | --- |
| Dev (default, no env vars) | `sqlite:///mlflow.db` (local SQLite store) | unset → colocated under `mlruns/` | Single-user, durable single-machine |
| Persistent shared-disk | `sqlite:///<shared>/mlflow.db` | e.g. `/var/mlflow/artifacts` | Single-host, durable, alternate path |
| Team-shared | `http://mlflow.<org>.internal:5000` (Postgres-backed) | `s3://…`, `gs://…`, or `azure://…` | Multi-user, system-of-record |

YAML is the default; environment variables override. Set the env vars on
the shell **before** launching `uv run inventory-lab` (the values are snapshotted
once at module import, since `mlflow.set_tracking_uri` itself writes
`MLFLOW_TRACKING_URI` and would otherwise leak between trackers in the
same process). Examples:

```bash
# Persistent single-machine tier — same train command, durable backend.
MLFLOW_TRACKING_URI=sqlite:///$PWD/mlflow.db \
MLFLOW_ARTIFACT_URI=$PWD/mlflow-artifacts \
uv run inventory-lab train configs/experiments/baseline_experiment.yaml

# Team-shared tier — point at the org's MLflow server and object store.
MLFLOW_TRACKING_URI=http://mlflow.example.internal:5000 \
MLFLOW_ARTIFACT_URI=s3://inventory-lab-mlflow/artifacts \
uv run inventory-lab train configs/experiments/baseline_experiment.yaml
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

## Viewing experiments on the team server

When a team server is configured, point the MLflow UI client at the same
URI to browse runs without copying any local files:

```bash
# From any developer machine — read-only by default.
uv run mlflow ui --backend-store-uri http://mlflow.example.internal:5000
# browse http://127.0.0.1:5000

# Or open the server's own UI directly in a browser:
#   http://mlflow.example.internal:5000
```

TensorBoard remains a per-machine tool: each developer scrubs their own
local `runs/` directory with `uv run tensorboard --logdir runs`. Team-shared
historical browsing happens in MLflow.

## Model Registry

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
uv run inventory-lab register-policy <run_id>

# Or override:
uv run inventory-lab register-policy <run_id> --name ts1-ppo-mlp --stage Production
```

Evaluate from the registry instead of a local checkpoint:

```bash
# By stage:
uv run inventory-lab evaluate configs/experiments/ts1_experiment.yaml \
  --model-uri models:/ts1-ppo-mlp/Production

# By explicit version:
uv run inventory-lab evaluate configs/experiments/ts1_experiment.yaml \
  --model-uri models:/ts1-ppo-mlp/3

# Direct from a run (no registration required):
uv run inventory-lab evaluate configs/experiments/ts1_experiment.yaml \
  --model-uri runs:/<run_id>/policy
```

`--model-uri` and `--checkpoint` are mutually exclusive; the local-path
path (`--checkpoint runs/<name>/checkpoint_NNNNNN.pt`) keeps working
unchanged. `manifest.json` records whichever source was used.

## Sweeps and nested runs

Ray Tune sweeps emit **one parent MLflow run per sweep + N child trial
runs** linked via the standard `mlflow.parentRunId` tag. The MLflow UI
groups them under a single parent so a sweep is browsable as one
experiment, not N detached runs.

```bash
uv run inventory-lab sweep configs/tuning/sweep_ppo.yaml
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
  `uv run tensorboard --logdir runs/<sweep_name>/` shows all N trials'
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

## Fallback when the tracking server is unreachable

`CompositeTracker` isolates per-backend failures
(`src/inventory_lab/tracking/tracker.py` L75-76 try/except), so an
unreachable MLflow server **degrades to "no system-of-record write" while
TensorBoard logging and the local checkpoint/eval JSON writes continue
unchanged**. Training does not abort and `runs/<name>/` artifacts on
disk are intact.

To force the local SQLite store explicitly (e.g. while the team server is
down) re-run with the env var pointed at a local SQLAlchemy URI:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db \
uv run inventory-lab train configs/experiments/baseline_experiment.yaml
```

Pre-existing `./mlruns/` filesystem tracking data from the deprecated
file-store backend remains on disk and is still readable by the legacy
`uv run mlflow ui --backend-store-uri ./mlruns` invocation. MLflow ships
a migration helper to move that history into a database backend; see
<https://mlflow.org/docs/latest/self-hosting/migrate-from-file-store>.
