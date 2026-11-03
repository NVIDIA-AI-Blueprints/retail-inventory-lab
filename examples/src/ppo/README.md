# PPO training

PPO starts from an explicit imitation checkpoint and optimizes its gated
per-SKU policy through native simulator rollouts. Run from `examples/` after
completing the [imitation smoke workflow](../imitation/README.md):

```bash
uv run --frozen python src/ppo/train.py --config configs/training/ppo_smoke.yaml --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-smoke
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/ppo-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/ppo-eval
uv run --frozen python src/ppo/check.py --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-checks
```

For development training, pair `ppo.yaml` with a checkpoint from the matching
non-smoke imitation recipe. See the shared [budgets, limitations and evaluation
protocols](../../README.md#train-and-reload-a-policy).
