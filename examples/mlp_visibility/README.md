# Visibility-Constrained MLP Example

This folder has a custom downstream-style MLP. Each edge/SKU action receives
only a restricted set of source/destination features, which is useful for
testing information-sharing constraints. Training uses TorchRL rollout, GAE,
and clipped PPO loss; visibility remains policy-local code.

## Train

```bash
uv run --extra torchrl python examples/mlp_visibility/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --visibility local \
  --output-dir runs/mlp_visibility_demo
```

The script saves `runs/mlp_visibility_demo/visibility_mlp_local.pt`.
The experiment config supplies simulator scale, PPO rollout/update settings,
optimizer settings, action decoding, seed, tracking, and device. The visibility
example keeps only policy-specific knobs such as `--visibility` and `--sku-dim`
on the CLI.

## Distributed Train

The training script supports `torchrun` DDP. The simulator config's `num_envs`
is treated as the global environment count and is sharded across ranks.

```bash
uv run --extra torchrl torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/mlp_visibility/train.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --visibility local \
  --output-dir /shared/inventory-lab/mlp_visibility_ddp
```

## Evaluate

```bash
uv run --extra torchrl python examples/mlp_visibility/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/mlp_visibility_demo/visibility_mlp_local.pt \
  --output-dir artifacts/mlp_visibility_eval
```

The evaluator rebuilds `VisibilityConstrainedMLPPolicy` from checkpoint
metadata and passes it directly to the Monte Carlo evaluator.

## Distributed Evaluate

```bash
uv run --extra torchrl torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/mlp_visibility/evaluate.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --checkpoint /shared/inventory-lab/mlp_visibility_ddp/visibility_mlp_local.pt \
  --output-dir /shared/inventory-lab/mlp_visibility_eval
```

Rank 0 gathers, prints, and saves the final evaluation results.
