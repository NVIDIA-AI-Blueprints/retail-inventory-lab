# Multi-Node DDP Runbook

Milestone 8 keeps the M7 DDP code path intact. Multi-node execution is an
operational launch mode for `inventory-lab train`: `PPOTrainer`, simulator
transition semantics, action semantics, and reward/cost semantics are unchanged.

## Validation Scope

CI does not own real multi-node hardware. The checked-in test
`tests/smoke/test_multinode_smoke.py` is therefore marked `multi_node` and skips unless
`INVENTORY_LAB_MULTINODE=1` is set. It is intended for a real two-node launch
with one GPU process per node. For local launcher debugging, use the same c10d
rendezvous on one node with two processes; this validates rendezvous and NCCL
setup but is not accepted as the real 2-node gate.

Single-node simulation:

```bash
mkdir -p /shared/inventory-lab/m8-smoke
INVENTORY_LAB_MULTINODE=1 \
INVENTORY_LAB_MULTINODE_OUTPUT_DIR=/shared/inventory-lab/m8-smoke \
uv run torchrun --nnodes=1 --nproc_per_node=2 \
  --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:29500 \
  -m pytest tests/smoke/test_multinode_smoke.py -q
```

## Single-Node 8-GPU TS1 Training

Use the dedicated TS1 multi-GPU experiment configs when the goal is to keep
each GPU near the current single-GPU TS1 workload.

Preflight both config consistency and DDP output-dir access before a long run:

```bash
uv run torchrun --standalone --nproc_per_node=8 \
  -m inventory_lab.cli validate-multinode \
  configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir runs/ts1-multigpu-fast
```

Run the 8B-step fast-throughput variant:

```bash
uv run torchrun --standalone --nproc_per_node=8 \
  -m inventory_lab.cli train \
  configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir runs/ts1-multigpu-fast
```

Run the 64B-step scale-out variant when you want roughly the same PPO update
count as the single-GPU TS1 config:

```bash
uv run torchrun --standalone --nproc_per_node=8 \
  -m inventory_lab.cli train \
  configs/experiments/ts1_multigpu_scaleout_experiment.yaml \
  --output-dir runs/ts1-multigpu-scaleout
```

`simulator.num_envs` and `training.minibatch_size` are global DDP values. The
8-GPU TS1 configs set them to `28672 * 8 = 229376` and
`22528 * 8 = 180224`, respectively, so each rank receives the same env count
and local minibatch as the single-GPU TS1 config. For a different GPU count
`G`, scale those two global values as `28672 * G` and `22528 * G`, and keep
`simulator.num_envs` divisible by `WORLD_SIZE`.

Real 2-node smoke, run one command on each node:

```bash
# head node
INVENTORY_LAB_MULTINODE=1 \
INVENTORY_LAB_MULTINODE_OUTPUT_DIR=/shared/inventory-lab/m8-smoke \
uv run torchrun --nnodes=2 --node_rank=0 --nproc_per_node=1 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  -m pytest tests/smoke/test_multinode_smoke.py -q

# worker node
INVENTORY_LAB_MULTINODE=1 \
INVENTORY_LAB_MULTINODE_OUTPUT_DIR=/shared/inventory-lab/m8-smoke \
uv run torchrun --nnodes=2 --node_rank=1 --nproc_per_node=1 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  -m pytest tests/smoke/test_multinode_smoke.py -q
```

## Preflight

Run this before long training jobs. It loads and cross-checks the experiment
config, initializes the same distributed abstraction used by training, logs the
DDP/NCCL environment snapshot, and verifies that rank 0 can write a probe file
to the output directory and every rank can read it.

```bash
# head node
uv run torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  -m inventory_lab.cli validate-multinode \
  configs/experiments/ts1_experiment.yaml \
  --output-dir /shared/inventory-lab/ts1-multinode

# worker node
uv run torchrun --nnodes=2 --node_rank=1 --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  -m inventory_lab.cli validate-multinode \
  configs/experiments/ts1_experiment.yaml \
  --output-dir /shared/inventory-lab/ts1-multinode
```

Then train with the same rendezvous and output directory:

```bash
uv run torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  -m inventory_lab.cli train configs/experiments/ts1_experiment.yaml \
  --output-dir /shared/inventory-lab/ts1-multinode
```

`simulator.num_envs` is a global value and must be divisible by `WORLD_SIZE`.
The training code shards it as `num_envs / WORLD_SIZE` per rank.

## Required Environment

`torchrun` sets these values for each process:

- `MASTER_ADDR`
- `MASTER_PORT`
- `RANK`
- `WORLD_SIZE`
- `LOCAL_RANK`
- `LOCAL_WORLD_SIZE`

Set these explicitly when the default NCCL choice is wrong for the cluster:

- `NCCL_SOCKET_IFNAME`: network interface allowlist, for example `ib0` or `eth0`
- `NCCL_IB_HCA`: InfiniBand HCA allowlist, for example `mlx5_0,mlx5_1`
- `NCCL_DEBUG=INFO`: startup diagnostics and selected transport details
- `NCCL_IB_DISABLE=1`: force socket transport when IB is broken
- `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`: fail faster on collective errors

Every distributed training run logs a DDP/NCCL environment snapshot on rank 0.
Unset common variables are logged as `<unset>` so production logs show whether
transport selection was explicit or left to NCCL defaults.

## Shared Filesystem

The `--output-dir` passed to validation and training must be the same path on
every node and visible with the same contents from every rank. It stores rank-0
checkpoints, the resolved config snapshot, TensorBoard events, and
`manifest.json`.

Supported layouts:

- NFS mount with identical path on all nodes
- Lustre or another HPC shared filesystem
- S3-backed FUSE only if file creation and close-to-open read consistency are
  reliable enough for checkpoints and TensorBoard events

Avoid node-local paths such as `/tmp`, local home directories, or container
paths that are not mounted identically on every node.

## MLflow

For real multi-node training, `MLFLOW_TRACKING_URI` must point to a tracking
server reachable from every node, for example:

```bash
export MLFLOW_TRACKING_URI=http://mlflow.example.internal:5000
export MLFLOW_ARTIFACT_URI=s3://inventory-lab-mlflow/artifacts
```

The default local SQLite URI (`sqlite:///mlflow.db`) is acceptable for
local development and single-node smoke tests, but it is not a multi-node
production topology: SQLite cannot serve concurrent writers across hosts,
and the artifact root (`mlruns/`) is node-local unless it lives on a shared
filesystem. MLflow pins `artifact_location` when an experiment is created,
so verify the experiment's artifact root before relying on an existing
experiment name.

## Common Failure Modes

- Rendezvous timeout: the worker cannot reach `<head_node_ip>:<port>`, a
  firewall blocks the port, or `--nnodes` / `--node_rank` values do not match.
- NCCL chooses the wrong interface: set `NCCL_SOCKET_IFNAME` and rerun with
  `NCCL_DEBUG=INFO`.
- IB HCA mismatch: set `NCCL_IB_HCA` to the available devices on every node.
- Shared directory probe fails: `--output-dir` is node-local, missing on a
  worker, not mounted at the same path, or has permission differences.
- MLflow logs only appear from rank 0: this is expected. Non-zero ranks use a
  null tracker so tracking and artifact structure match single-node DDP.
- Checkpoint missing after training: confirm `--output-dir` was supplied and
  `training.runtime.checkpoint_every_updates` is nonzero.
- Collective hang after an exception: inspect the first rank-0 traceback and
  NCCL logs. A failure on one rank usually requires restarting the whole job.

## Promotion Checklist

Before promoting a multi-node run:

1. `inventory-lab validate-multinode ... --output-dir <shared>` passes under
   the exact node count and `nproc_per_node` planned for training.
2. Rank-0 logs include the DDP/NCCL environment snapshot.
3. `tests/smoke/test_multinode_smoke.py` passes on two real nodes.
4. `uv run python -m pytest tests/regression/test_distributed.py tests/regression/test_ddp_train.py`
   still passes on the single-node multi-GPU host.
5. The training output directory contains `checkpoint_*.pt`,
   `resolved_config.json`, TensorBoard events, and `manifest.json`.
6. The MLflow run and TensorBoard directory have the same rank-0 artifact shape
   as a single-node DDP run.
