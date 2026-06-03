# Multi-Node DDP Runbook

Multi-node execution uses the same simulator transition semantics, action
semantics, rewards, costs, and checkpoints as single-process training. The
neural examples shard the vector environment across ranks and synchronize
policy weights with PyTorch DDP. Evaluation-only examples shard Monte Carlo
episodes across ranks and gather results on rank 0.

## Local Rendezvous Smoke

CI does not own real multi-node hardware. The checked-in smoke test is marked
`multi_node` and skips unless `INVENTORY_LAB_MULTINODE=1` is set.

```bash
mkdir -p /shared/inventory-lab/multinode-smoke
INVENTORY_LAB_MULTINODE=1 \
INVENTORY_LAB_MULTINODE_OUTPUT_DIR=/shared/inventory-lab/multinode-smoke \
uv run torchrun --nnodes=1 --nproc_per_node=2 \
  --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:29500 \
  -m pytest tests/smoke/test_multinode_smoke.py -q
```

## Single-Node Multi-GPU Training

Use the same launch shape for `examples/mlp/train.py`,
`examples/mlp_visibility/train.py`, `examples/aggregated_observation/train.py`,
or `examples/gnn/train.py`.

```bash
uv run --extra torchrl torchrun --standalone --nproc_per_node=8 \
  examples/mlp/train.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir runs/ts1-multigpu-fast
```

Use the dedicated `*_multigpu_*_experiment.yaml` configs when each GPU should
receive roughly the same local workload as the single-GPU TS1 config.

## Real Multi-Node Training

Run the same command shape on every node, changing only `--node_rank`.

```bash
uv run --extra torchrl torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/mlp/train.py \
  --experiment configs/experiments/ts1_experiment.yaml \
  --output-dir /shared/inventory-lab/ts1-multinode
```

`simulator.num_envs` is a global value and must be divisible by `WORLD_SIZE`.
The training code shards it as `num_envs / WORLD_SIZE` per rank.

## Multi-Node Evaluation

Evaluation examples use the same `torchrun` shape. The `(s, S)` example has no
training script, but its Monte Carlo evaluator can still shard episodes across
ranks.

```bash
uv run torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/ss/evaluate.py \
  --experiment configs/experiments/ts1_experiment.yaml \
  --output-dir /shared/inventory-lab/ss-eval
```

## Required Environment

`torchrun` sets these values for each process:

- `MASTER_ADDR`
- `MASTER_PORT`
- `RANK`
- `WORLD_SIZE`
- `LOCAL_RANK`
- `LOCAL_WORLD_SIZE`

The shared output directory must be visible at the same path on every node.
Rank 0 writes checkpoints, manifests, TensorBoard logs, and MLflow artifacts.

## Troubleshooting

- Rendezvous timeout: the worker cannot reach `<head_node_ip>:<port>`, a
  firewall blocks the port, or `--nnodes` / `--node_rank` values do not match.
- NCCL chooses the wrong interface: set `NCCL_SOCKET_IFNAME` and rerun with
  `NCCL_DEBUG=INFO`.
- IB HCA mismatch: set `NCCL_IB_HCA` to the available devices on every node.
- Shared directory issues: ensure `--output-dir` is mounted on every node at the
  same path and has matching permissions.
- MLflow logs only appear from rank 0: this is expected. Non-zero ranks use a
  null tracker so artifact structure matches single-node DDP.
- Collective hang after an exception: inspect the first rank-0 traceback and
  NCCL logs, then restart the whole job.

## Promotion Checklist

Before promoting a multi-node run:

1. `tests/smoke/test_multinode_smoke.py` passes on two real nodes.
2. Rank-0 logs include the DDP/NCCL environment snapshot.
3. `uv run python -m pytest tests/regression/test_distributed.py tests/regression/test_ddp_train.py`
   passes on the single-node multi-GPU host.
4. The training output directory contains `checkpoint_*.pt`,
   `resolved_config.json`, TensorBoard events, and `manifest.json`.
5. The MLflow run and TensorBoard directory have the same rank-0 artifact shape
   as a single-node DDP run.
