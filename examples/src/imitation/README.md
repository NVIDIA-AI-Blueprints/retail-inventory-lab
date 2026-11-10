# Imitation learning

The shared per-SKU gated policy learns requested replenishments from the native
(s,S) teacher. Inventory Lab owns feasibility, capacity rationing and costs.
Run from `examples/`:

```bash
uv run --frozen python src/imitation/train.py --config configs/training/imitation_smoke.yaml --prepare-data --output runs/teacher-smoke
uv run --frozen python src/imitation/train.py --config configs/training/imitation_smoke.yaml --dataset runs/teacher-smoke --output runs/imitation-smoke
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/imitation-eval
uv run --frozen python src/imitation/check.py --output runs/imitation-checks
```

Use `imitation.yaml` for development training; see the shared
[budgets and limitations](../../README.md#train-and-reload-a-policy).
The selected `policy.pt` records graph/action ordering, normalization, weights
and scenario identity; curves and summaries record training progress. Teacher
datasets use the current training config with its nested `runtime` settings.
Reload requires the same scenario contents. Pass `policy.pt` to the
[PPO workflow](../ppo/README.md).
