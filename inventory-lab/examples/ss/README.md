# (s, S) Policy Example

The `(s, S)` policy is a config-defined heuristic, so there is no training
script in this folder. `policy.py` contains the policy implementation, and
`evaluate.py` passes that policy explicitly into the Monte Carlo evaluator.

## Evaluate

```bash
uv run python examples/ss/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval
```

This script loads the experiment YAML, builds the config-defined `(s, S)`
policy from `policy.py`, and runs it through the existing simulator Monte Carlo
evaluator. It writes KPI summary artifacts and supports `--trajectories` for
per-step simulator traces.

## Distributed Evaluate

Monte Carlo evaluation can be sharded across ranks with `torchrun`.

```bash
uv run torchrun --nnodes=2 --node_rank=<0-or-1> --nproc_per_node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=<head_node_ip>:29500 \
  examples/ss/evaluate.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir /shared/inventory-lab/ss_eval
```

Rank 0 gathers, prints, and saves the final evaluation results.
