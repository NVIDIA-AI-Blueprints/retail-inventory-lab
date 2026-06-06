# MLflow Tracking

This document covers MLflow integration for training, evaluation, model loading,
sweeps, and fallback behavior. TensorBoard remains the live scalar view; MLflow
is the historical run and artifact store.

## Backends

Every shipped experiment under `configs/experiments/` can log to both backends
through `tracking: configs/tracking/mlflow.yaml`:

- TensorBoard streams scalar curves to `runs/<run_name>/`.
- MLflow stores params, metrics, and artifacts in a local SQLite database by
  default (`mlflow.db` plus `mlruns/`, both gitignored).

Both backends run through `CompositeTracker`. A failure in one backend should
not break the other.

## Viewing A Training Run

```bash
uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/baseline
```

Open TensorBoard:

```bash
uv run tensorboard --logdir runs
# browse http://127.0.0.1:6006
```

Open MLflow:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
# browse http://127.0.0.1:5000
```

## Tracking Server Topology

The MLflow client honors `MLFLOW_TRACKING_URI`. `MLFLOW_ARTIFACT_URI` is used as
the artifact root for newly created experiments.

```bash
MLFLOW_TRACKING_URI=sqlite:///$PWD/mlflow.db \
MLFLOW_ARTIFACT_URI=$PWD/mlflow-artifacts \
uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/baseline
```

For a team server:

```bash
MLFLOW_TRACKING_URI=http://mlflow.example.internal:5000 \
MLFLOW_ARTIFACT_URI=s3://inventory-lab-mlflow/artifacts \
uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/baseline
```

## Model Registry

Example training scripts can log checkpoints and metrics through the shared
tracker stack. The MLP example writes `torchrl_native_mlp_policy_bundle.pt` and
logs it as an artifact; model-registry promotion can be added by loading that
bundle into the example policy and calling MLflow directly.

Registering or promoting a model can be done with MLflow directly:

```python
import mlflow
from mlflow.tracking import MlflowClient

name = "ts1-ppo-mlp"
version = mlflow.register_model("runs:/<run_id>/policy", name=name)
MlflowClient().transition_model_version_stage(
    name=name,
    version=version.version,
    stage="Production",
    archive_existing_versions=False,
)
```

Evaluate a local checkpoint:

```bash
uv run --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/ts1_experiment.yaml \
  --checkpoint runs/baseline/torchrl_native_mlp_policy_bundle.pt \
  --output-dir artifacts/eval_runs
```

For registry-backed evaluation, load the MLflow model in an example-specific
evaluate script, adapt it into the policy interface expected by the simulator
Monte Carlo evaluator, and call `inventory_lab.evaluation.run_monte_carlo_evaluation`.

## Sweeps And Nested Runs

Ray Tune sweep support was removed from the package during the example cleanup.
If sweep support is restored, prefer a generic example that can launch different
policy families rather than package-owned MLP-only tuning code.

When a generic tuning example is restored, each trial should write TensorBoard
events under `runs/<sweep_name>/<trial_name>/`, so a single TensorBoard command
can compare all trial curves:

```bash
uv run tensorboard --logdir runs/<sweep_name>
```

## Fallback When The Tracking Server Is Unreachable

Tracking failures should not fail simulator, training, or evaluation work:

- `MLflowTracker` logs connection and artifact failures.
- `CompositeTracker` isolates backend failures.
- Local checkpoints and JSON/Parquet evaluation artifacts are still written.
- TensorBoard continues to work if MLflow is down.
