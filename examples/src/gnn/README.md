# Per-SKU graph policy

The GNN is an alternative policy family for the shared imitation and PPO entry
points. It uses the same packaged `constrained_economic_sku_classes` scenario.
Run from `examples/`:

```bash
uv run --frozen python src/imitation/train.py --config configs/training/gnn_imitation_smoke.yaml --prepare-data --output runs/gnn-teacher-smoke
uv run --frozen python src/imitation/train.py --config configs/training/gnn_imitation_smoke.yaml --dataset runs/gnn-teacher-smoke --output runs/gnn-imitation-smoke
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/gnn-imitation-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/gnn-eval
uv run --frozen python src/ppo/train.py --config configs/training/gnn_ppo_smoke.yaml --checkpoint runs/gnn-imitation-smoke/policy.pt --output runs/gnn-ppo-smoke
uv run --frozen python src/gnn/check.py --output runs/gnn-checks
```

Torch Geometric is installed by the examples environment. Use
`gnn_imitation.yaml` and `gnn_ppo.yaml` for development runs; see the shared
[budgets and limitations](../../README.md#train-and-reload-a-policy).

Graph aggregation delegates to PyG's `MessagePassing(aggr="mean")`; custom code
defines the inventory features, route masks and directed policy architecture.
PPO uses the shared [TorchRL collector and loss](../ppo/README.md), including
joint per-SKU likelihoods and final-state bootstrapping.
