# Imitation learning

## Abstract

This maintained workflow demonstrates policy execution on the packaged constrained retail scenario. Bounded checks establish API, artifact, and execution compatibility; this workflow does not claim a measured policy-quality improvement.

## Method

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

## Results (KPIs)

| Evidence | Result | Interpretation |
|---|---|---|
| Native cost, fill, service, SD and CVaR | Written to each evaluation's `metrics.json` | Depends on the selected policy and protocol |
| Committed policy-quality comparison | Unavailable for this workflow | See the separately recorded research experiments in the examples index |

Use a fresh output directory for validation. A completed smoke run demonstrates compatibility only; its short horizon is not comparable to the historical 365-day measurements.

## Learnings

Keep policy inputs, artifact identity, and evaluation grouping consistent. Diagnostic or training outputs alone do not establish policy quality.

## Conclusions

Use this workflow as an executable starting point. Evaluate under a declared research protocol before drawing cost or service conclusions.

## References

- [Supported commands, protocols, and experiment reports](../../README.md).
- [Report-writing guidance](../../.agents/skills/inventory-policy-development/references/experiment-report.md).
