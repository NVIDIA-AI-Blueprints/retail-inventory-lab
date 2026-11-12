# Get Started With Inventory Lab

Inventory Lab provides a multi-echelon, multi-SKU supply chain simulator,
Gymnasium-compatible environments, and Monte Carlo evaluation. Use it directly
to evaluate heuristics, train policies, or build your own discovery workflow.
Arena is optional for library users.

## Requirements

Use Python 3.11–3.13 and Git for the library. The repository examples require
Python 3.13. A CPU runs the checked-in smoke and bounded training recipes; use
an NVIDIA GPU when increasing batches or training budgets. Examples use `uv`;
package consumers can install with `pip`.

## Install the Library

```bash
python -m pip install \
  "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Use `inventory-lab[torchrl]` for TorchRL integration. The packaged scenario bundle
is included in the library; the example scripts live in the repository.

## Run a Baseline From a Checkout

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git
cd retail-inventory-lab
cd examples
uv python install 3.13
uv sync --frozen
uv run --frozen python src/s-s/evaluate.py \
  --evaluation configs/evaluation/smoke.yaml \
  --output /tmp/inventory-lab-ss
```

This untuned `(s, S)` run evaluates `constrained_economic_sku_classes` through
the native simulator. The examples environment installs TorchRL and PyG for the
learning workflows; this heuristic does not use them. `smoke.yaml` runs two
episodes with seven warm-up and fourteen measured days. It checks execution and
artifact generation; it does not establish policy quality. Run example commands
from `examples/` so their relative paths resolve correctly. See the [examples guide](../../examples/README.md)
for imitation learning and PPO workflows.

## Inspect the Results

The command prints metrics and writes `metrics.json`, `provenance.json`, and
`completion.json` under `/tmp/inventory-lab-ss/`. Native evaluation results
are saved below that directory. Open `summary.json` for aggregate results and
`episodes.parquet` for per-episode metrics.
See [evaluation](evaluation.md) before comparing candidate policies.

## Choose Your Next Step

- [Use the environment](environment.md) for a direct batched policy loop.
- [Implement a policy](policies.md) for a heuristic, model, or solver.
- [Train a policy](training.md) with imitation learning and PPO.
- [Create a scenario](scenarios.md) for a different network or operating conditions.

A scenario owns simulator truth. Runtime, policy, protocols, tracking, and output
paths remain separate caller inputs. The [library reference](reference.md)
describes those public contracts.
