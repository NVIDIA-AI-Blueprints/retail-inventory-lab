# Get Started With Inventory Lab

Inventory Lab provides a multi-echelon, multi-SKU supply chain simulator,
Gymnasium-compatible environments, and Monte Carlo evaluation. Use it directly
to evaluate heuristics, train policies, or build your own discovery workflow.
Arena is optional for library users.

## Requirements

Use Python 3.11–3.13 and Git. A CPU supports small checks; use an NVIDIA GPU for
larger batches and training. Repository examples use `uv`. Package consumers can
install with `pip`.

## Install the Library

```bash
python -m pip install \
  "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Use `inventory-lab[torchrl]` for TorchRL integration or `inventory-lab[mlflow]`
for optional MLflow tracking. Packaged scenario bundles are included in the
library; the example scripts live in the repository.

## Run a Baseline From a Checkout

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git
cd retail-inventory-lab
uv python install 3.11
uv sync --directory inventory-lab

uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario baseline \
  --policy-config examples/configs/policies/baseline_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir /tmp/inventory-lab-ss
```

This small `(s, S)` heuristic run checks the installation without TorchRL.
The `cpu_smoke.yaml` inputs are bounded validation settings, not scientific
reference protocols. Run repository commands from the repository root;
`uv run --directory inventory-lab` runs Python inside that package directory.

## Inspect the Results

The command prints summary metrics and writes a timestamped run directory under
`/tmp/inventory-lab-ss/`. Open `summary.json` for aggregate results,
`episodes.parquet` for per-episode metrics, and `manifest.json` and
`execution_identity.json` for the evaluated scenario and execution inputs.
See [evaluation](evaluation.md) before comparing candidate policies.

## Choose Your Next Step

- [Use the environment](environment.md) for a direct batched policy loop.
- [Implement a policy](policies.md) for a heuristic, model, or solver.
- [Train with TorchRL](training.md) for the maintained learned-policy workflow.
- [Create a scenario](scenarios.md) for a different network or operating conditions.

A scenario owns simulator truth. Runtime, policy, protocols, tracking, and output
paths remain separate caller inputs. The [library reference](reference.md)
describes those public contracts.
