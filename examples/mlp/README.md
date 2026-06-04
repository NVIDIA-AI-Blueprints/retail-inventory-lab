# MLP Example

This example shows how to train an MLP policy with TorchRL PPO components while
keeping the policy implementation local to the example.

InventoryLab provides:

- the simulator
- the compiled graph/config loading
- `InventoryTorchRLEnv`, a TensorDict adapter around `InventoryVecEnv`

TorchRL provides:

- `ProbabilisticActor`
- `ValueOperator`
- `EnvBase.rollout`
- `GAE`
- `ClipPPOLoss`

`policy.py` contains the TorchRL MLP actor-critic policy:

- `TorchMLPPolicy` owns the actor and value model used during training.
- The same `TorchMLPPolicy` adapts the learned actor into the simulator
  `policy(sim_state) -> action_tensor` interface for Monte Carlo evaluation.

Install the optional extra first:

```bash
uv sync --extra torchrl
```

Then run a config-defined PPO training job:

```bash
uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/torchrl_mlp_demo
```

The experiment config supplies simulator scale, rollout length, total steps,
minibatch size, update epochs, optimizer settings, action decoding, seed,
device, and MLP architecture.

The checkpoint is written to:

```text
runs/torchrl_mlp_demo/torchrl_mlp.pt
```

You can resume training from a checkpoint with:

```bash
uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/torchrl_mlp_demo/torchrl_mlp_update_000100.pt \
  --output-dir runs/torchrl_mlp_resume
```

Checkpoints include policy weights, optimizer state, observation/reward
normalizers, RNG state, simulator state, and the next rollout root TensorDict.
Older lightweight checkpoints still load as policy warm-starts.

## Distributed Train

The training script supports `torchrun` DDP. The simulator config's `num_envs`
is treated as the global environment count and is sharded across ranks, so it
must be divisible by `WORLD_SIZE`.

Single-node multi-GPU:

```bash
uv run --extra torchrl torchrun --standalone --nproc_per_node=8 \
  examples/mlp/train.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir runs/torchrl_mlp_ddp
```

Multi-node:

```bash
uv run --extra torchrl torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/mlp/train.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir /shared/inventory-lab/torchrl_mlp_ddp
```

Rank 0 writes the evaluator-facing checkpoint and tracking artifacts. For
training resume, distributed runs also write rank-local sidecars next to each
checkpoint, named like `torchrl_mlp_update_000100.rank0003.pt`. When resuming
with `torchrun`, pass the rank-0 checkpoint path; each rank automatically loads
its matching sidecar when present. Each rank gets a rank-offset seed and a local
shard of the vectorized simulator batch.

Evaluate that checkpoint with the simulator Monte Carlo path:

```bash
uv run --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/torchrl_mlp_demo/torchrl_mlp.pt \
  --num-envs 4 \
  --output-dir artifacts/torchrl_mlp_eval
```

The evaluator uses `TorchMLPPolicy` as a simulator-state policy by building
the same flat observation, calling the actor, then applying the vector env's
action decoder. It writes the standard Monte Carlo artifacts:
`summary.json`, `episodes.parquet`, and `node_sku_kpis.parquet`.

Distributed evaluation shards Monte Carlo episodes across ranks:

```bash
uv run --extra torchrl torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/mlp/evaluate.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --checkpoint /shared/inventory-lab/torchrl_mlp_ddp/torchrl_mlp.pt \
  --output-dir /shared/inventory-lab/torchrl_mlp_eval
```

Use this as an integration example when you want TorchRL's rollout and
algorithm pieces for training while keeping InventoryLab's existing simulator
Monte Carlo path for evaluation.
