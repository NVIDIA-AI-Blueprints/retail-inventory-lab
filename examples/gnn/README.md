# GNN Policy Example

This folder shows a downstream user training and evaluating a graph neural
network policy while using InventoryLab only as an environment, graph compiler,
and evaluator. Training uses TorchRL rollout, GAE, and clipped PPO loss; graph
message passing remains policy-local code.

## Train

```bash
uv run --extra torchrl python examples/gnn/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/gnn_demo
```

The script saves `runs/gnn_demo/gnn_actor_critic.pt`.
The experiment config supplies simulator scale, PPO rollout/update settings,
optimizer settings, action decoding, seed, tracking, and device. The GNN
example keeps only graph-policy knobs such as `--sku-dim` and
`--message-steps` on the CLI.

## Evaluate

```bash
uv run --extra torchrl python examples/gnn/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/gnn_demo/gnn_actor_critic.pt \
  --output-dir artifacts/gnn_eval
```

The evaluator rebuilds `TorchGNNPolicy` from checkpoint metadata and passes it
to the same Monte Carlo evaluator used by other policy families.

Distributed evaluation shards Monte Carlo episodes across ranks:

```bash
uv run --extra torchrl torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/gnn/evaluate.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --checkpoint /shared/inventory-lab/gnn_ddp/gnn_actor_critic.pt \
  --output-dir /shared/inventory-lab/gnn_eval
```

Rank 0 gathers, prints, and saves the final evaluation results.

## GPU

Set `configs/runtime/compute.yaml` to a CUDA device when the host has GPU
access, then run the same command shape:

```bash
uv run --extra torchrl python examples/gnn/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/gnn_gpu
```

The model, observations, vectorized environments, and simulator tensors stay on
the requested device.

## Distributed Training

The training script supports `torchrun` DDP. The simulator config's `num_envs`
is treated as the global environment count and is sharded across ranks, so it
must be divisible by `WORLD_SIZE`.

Single-node multi-GPU:

```bash
uv run --extra torchrl torchrun --standalone --nproc_per_node=8 \
  examples/gnn/train.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir runs/gnn_ddp
```

Multi-node:

```bash
uv run --extra torchrl torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/gnn/train.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir /shared/inventory-lab/gnn_ddp
```

Only rank 0 writes the checkpoint. Each rank gets a rank-offset seed and a
local shard of the vectorized simulator batch.
