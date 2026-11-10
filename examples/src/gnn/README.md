# Per-SKU graph policy

## Abstract

This maintained workflow demonstrates policy execution on the packaged constrained retail scenario. Bounded checks establish API, artifact, and execution compatibility; this workflow does not claim a measured policy-quality improvement.

## Method

The GNN is an alternative policy family for the shared imitation and PPO entry
points. It uses the same packaged `constrained_economic_sku_classes` scenario.
Run from `examples/`:

```bash
uv run --frozen python src/imitation/train.py --config configs/training/gnn_imitation_smoke.yaml --prepare-data --output runs/gnn-teacher-smoke
uv run --frozen python src/imitation/train.py --config configs/training/gnn_imitation_smoke.yaml --dataset runs/gnn-teacher-smoke --output runs/gnn-imitation-smoke
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/gnn-imitation-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/gnn-eval
uv run --frozen python src/ppo/train.py --config configs/training/gnn_ppo_smoke.yaml --checkpoint runs/gnn-imitation-smoke/policy.pt --output runs/gnn-ppo-smoke
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/gnn-ppo-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/gnn-ppo-eval
uv run --frozen python src/gnn/check.py --output runs/gnn-checks
```

Torch Geometric is installed by the examples environment. Use
`gnn_imitation.yaml` and `gnn_ppo.yaml` for development runs; see the shared
[budgets and limitations](../../README.md#train-and-reload-a-policy).

Newly written GNN bundles use schema version 4; loaders require this current
schema.

Graph aggregation delegates to PyG's `MessagePassing(aggr="mean")`; custom code
defines the inventory features, route masks and directed policy architecture.
PPO uses the shared [TorchRL collector and loss](../ppo/README.md), including
joint per-SKU likelihoods and final-state bootstrapping.

### Optional diagnostics

These tools use current bundles and teacher shards. Commands run from
`examples/`; use fresh output paths. CUDA checks and profiles need a GPU;
distributed profiling needs the requested number of GPUs.

| Purpose | Invocation after `uv run --frozen python` |
| --- | --- |
| Graph, gradients, bundle checks | `src/gnn/check.py --output runs/gnn-checks` |
| Fit head intercepts on training data | `src/gnn/calibrate.py --checkpoint runs/gnn-imitation-smoke/policy.pt --dataset runs/gnn-teacher-smoke --output runs/gnn-calibrated` |
| CPU/PyG reload parity on validation data | `src/gnn/check_reload.py --checkpoint runs/gnn-imitation-smoke/policy.pt --features runs/gnn-teacher-smoke/validation-rank-000.pt --max-rows 2 --output runs/gnn-reload.json` |
| Native startup and demand-cohort summaries | `src/gnn/diagnostics.py runs/gnn-eval --bundle runs/gnn-imitation-smoke/policy.pt --training-shard runs/gnn-teacher-smoke/train-rank-000.pt --output runs/gnn-diagnostics.json` |
| Model-only CUDA timing | `src/gnn/benchmark.py --output runs/gnn-benchmark.json` |
| Native rollout and model CUDA profiling | `src/gnn/profile_policy.py --checkpoint runs/gnn-imitation-smoke/policy.pt --output runs/gnn-profile.json` |

Distributed profiling needs two GPUs and a launcher. Prepare matching teacher
shards, then profile the existing GNN checkpoint from the smoke workflow above:

```bash
uv run --frozen torchrun --standalone --nproc-per-node=2 src/imitation/train.py \
  --config configs/training/gnn_imitation_smoke.yaml --device cuda --world-size 2 \
  --prepare-data --output runs/gnn-teacher-ddp-smoke
uv run --frozen torchrun --standalone --nproc-per-node=2 src/gnn/profile_distributed.py \
  --checkpoint runs/gnn-imitation-smoke/policy.pt --dataset runs/gnn-teacher-ddp-smoke \
  --world-size 2 --output runs/gnn-ddp-profile
```

This model-only profile performs no optimizer updates. It uses up to 128 rows
from each shard and reports the actual local row count and global SKU minibatch.

`export_cpu.py` exports a CPU bundle after an explicit CPU/CUDA scenario
identity audit: `--checkpoint BUNDLE --audit AUDIT.json --scenario
constrained_economic_sku_classes --output runs/gnn-cpu.pt`. The audit must
contain the reviewed device differences; this tool does not create that audit.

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
