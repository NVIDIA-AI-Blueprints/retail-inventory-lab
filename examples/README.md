# InventoryLab Examples

These examples are ordered as a learning path. Start with `(s, S)` for
evaluation, move to MLP to see training, then customize the MLP policy with
visibility constraints, then use GNN for a deeper custom policy/training shape,
and finish with aggregated observations as an extra downstream pattern.

## 1. Evaluate `(s, S)`

Folder: `examples/ss/`

The `(s, S)` policy is the easiest path. It is a heuristic policy defined by the
experiment config and built directly inside the example, so there is no training
script.

```bash
uv run python examples/ss/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval
```

Use this example when you want to see the Monte Carlo evaluation flow without
touching neural-network code.

## 2. Train And Evaluate MLP

Folder: `examples/mlp/`

This is the standard neural-policy path. The example owns the MLP policy object
and uses TorchRL PPO pieces with InventoryLab's TorchRL environment adapter.
Its train and evaluate scripts are rank-aware under `torchrun`.

```bash
uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/torchrl_mlp_demo
```

```bash
uv run --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/torchrl_mlp_demo/torchrl_mlp.pt \
  --output-dir artifacts/torchrl_mlp_eval
```

Use this example when you want a normal PPO-trained MLP while keeping the actor,
critic, rollout, loss, tracking, and checkpoint code visible.

## 3. Customize The MLP Policy

Folder: `examples/mlp_visibility/`

This example keeps the idea of an MLP, but owns the policy code. Each action
gets only a restricted view of the graph state, which is useful for testing
information-sharing constraints. It uses the same TorchRL/DDP training shape as
the plain MLP example.

```bash
uv run --extra torchrl python examples/mlp_visibility/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --visibility local \
  --output-dir runs/mlp_visibility_demo
```

```bash
uv run --extra torchrl python examples/mlp_visibility/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/mlp_visibility_demo/visibility_mlp_local.pt \
  --output-dir artifacts/mlp_visibility_eval
```

Use this example when the policy should have custom observation visibility or
action-specific feature construction.

## 4. Customize Policy And Training With GNN

Folder: `examples/gnn/`

This is the most custom example. It defines a graph actor-critic policy while
TorchRL still owns rollout, advantage estimation, and PPO loss. InventoryLab
provides the environment, graph tensors, simulator, and evaluator. The train
script also supports DDP under `torchrun`.

```bash
uv run --extra torchrl python examples/gnn/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/gnn_demo
```

```bash
uv run --extra torchrl python examples/gnn/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/gnn_demo/gnn_actor_critic.pt \
  --output-dir artifacts/gnn_eval
```

Use this example when your policy needs to reason over the network topology and
you also want to own the training loop.

## 5. Aggregate The Observation Downstream

Folder: `examples/aggregated_observation/`

This example keeps the simulator and environment state truthful, then compresses
the policy input by grouping retailers before the actor-critic sees them. It
uses the same TorchRL PPO and DDP training pieces as the plain MLP example.

```bash
uv run --extra torchrl python examples/aggregated_observation/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --retailer-group-size 5 \
  --output-dir runs/aggregated_observation_demo
```

```bash
uv run --extra torchrl python examples/aggregated_observation/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/aggregated_observation_demo/aggregated_observation_actor_critic.pt \
  --output-dir artifacts/aggregated_observation_eval
```

Use this example when you want to reduce policy input dimensionality without
changing simulator state, vector observations, or action semantics.

## Supporting Examples

The custom train/evaluate examples are written to run single-process for local
checks and under `torchrun` for single-node or multi-node scale-out when their
training script initializes distributed runtime. Rank 0 owns user-facing
printing and output artifacts during distributed runs.

Training examples read PPO/runtime settings from the experiment config. Their
CLI flags are limited to the experiment path, output path, and policy-specific
customization knobs such as visibility mode, message-passing depth, or retailer
group size.

Hyperparameter tuning is intentionally left as follow-up for this cleanup pass.
The next step is to make tuning generic enough to cover multiple example
families instead of keeping a dedicated MLP-only tuning script.
