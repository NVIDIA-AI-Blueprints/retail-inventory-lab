# Aggregated Observation Example

This example shows how to reduce policy input dimensionality downstream of the
simulator. The environment still exposes the true state, but the policy groups
retailers into configurable batches before it builds action features. Training
uses TorchRL rollout, GAE, and clipped PPO loss; grouping remains policy-local
code.

Use this pattern when the real simulator has many similar nodes and you want a
policy to reason over summaries, such as grouping 100 retailers into groups of
5. Suppliers, DCs, and warehouses stay as singleton groups so their state is not
mixed into retailer summaries.

## Train

```bash
uv run --extra torchrl python examples/aggregated_observation/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --retailer-group-size 5 \
  --output-dir runs/aggregated_observation_demo
```

The experiment config supplies simulator scale, PPO rollout/update settings,
optimizer settings, action decoding, seed, tracking, and device. The aggregated
example keeps only policy-specific knobs such as `--retailer-group-size` and
`--sku-dim` on the CLI.

The checkpoint is written to:

```text
runs/aggregated_observation_demo/aggregated_observation_actor_critic.pt
```

## Evaluate

```bash
uv run --extra torchrl python examples/aggregated_observation/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/aggregated_observation_demo/aggregated_observation_actor_critic.pt \
  --output-dir artifacts/aggregated_observation_eval
```

## Multi-Node

The train/evaluate scripts are rank-aware under `torchrun`. The simulator
config's `num_envs` is the global count and must divide evenly across ranks.

Single node, 8 GPUs:

```bash
uv run --extra torchrl torchrun --standalone --nproc_per_node=8 \
  examples/aggregated_observation/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --retailer-group-size 5 \
  --output-dir runs/aggregated_observation_multigpu
```

Two nodes, 8 GPUs per node:

```bash
uv run --extra torchrl torchrun \
  --nnodes=2 \
  --nproc_per_node=8 \
  --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  examples/aggregated_observation/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --retailer-group-size 5 \
  --output-dir runs/aggregated_observation_multinode
```

Evaluation can use the same launch shape:

```bash
uv run --extra torchrl torchrun --standalone --nproc_per_node=8 \
  examples/aggregated_observation/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/aggregated_observation_multigpu/aggregated_observation_actor_critic.pt \
  --output-dir artifacts/aggregated_observation_eval
```
