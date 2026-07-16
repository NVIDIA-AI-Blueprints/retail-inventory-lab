# Get Started With Inventory Lab

Inventory Lab is a torch-native simulator and Gymnasium-compatible environment
for multi-echelon, multi-SKU inventory control. Use it to evaluate heuristics,
train new policies, or connect a custom policy-discovery workflow while keeping
supply-chain transitions, costs, rewards, feasibility, and KPIs in one source
of truth.

## Requirements

- Python 3.11 through 3.13.
- CPU for small checks and unit tests.
- An NVIDIA GPU for medium or large batched rollouts and training.
- `uv` for repository development, or `pip` for package consumption.

## Set Up a Repository Checkout

The maintained examples and experiment configurations live in the repository:

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git
cd retail-inventory-lab
uv python install 3.11
uv sync --directory inventory-lab
```

Verify the package:

```bash
uv run --directory inventory-lab python -c \
  "import inventory_lab; print(inventory_lab.__version__)"
```

## Install as a Package

Install directly from GitHub:

```bash
python -m pip install \
  "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git"
```

Add the TorchRL integration when needed:

```bash
python -m pip install \
  "inventory-lab[torchrl] @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git"
```

Package installations provide the Python library. Supply your own experiment
manifest and referenced scenario files, or use a repository checkout for the
maintained configurations.

## Run the Framework-Free Baseline

The maintained `(s, S)` example evaluates a heuristic policy with Monte Carlo
rollouts and does not require TorchRL:

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval
```

Use this path first to verify the selected network, demand, lead times, costs,
and evaluation settings.

## Use the Environment Directly

Create the batched Gymnasium-compatible environment with `make_vec_env(...)`:

```python
from inventory_lab import make_vec_env

env = make_vec_env(
    experiment="inventory-lab/configs/experiments/baseline_experiment.yaml",
    num_envs=8,
    episode_length=30,
    device="cpu",
    seed=42,
)

try:
    obs, info = env.reset()
finally:
    env.close()
```

Continue with [Use the Inventory Lab Environment Directly](using-the-environment-directly.md)
for observations, actions, rewards, terminal KPIs, auto-reset behavior, and a
complete policy loop.

## Train With TorchRL

Install the extra and run the maintained PPO example:

```bash
uv sync --directory inventory-lab --extra torchrl

uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/mlp_demo
```

Evaluate the saved policy bundle:

```bash
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/mlp_demo/torchrl_native_mlp_policy_bundle.pt \
  --output-dir artifacts/mlp_eval
```

TorchRL is the maintained training integration, but `make_vec_env(...)` remains
the base environment boundary for other workflows.

## Customize the Scenario

An experiment manifest composes the Network Graph, compute device, demand,
lead-time, cost, policy, simulator, training, evaluation, and tracking
configuration. Start from a maintained experiment and change one modeling
assumption at a time.

Read [Customize an Inventory Network and Scenario](customizing-inventory-networks.md)
to add locations, lanes, SKUs, capacities, or new stochastic behavior. Use the
[Configuration Schema](config_schema.md) as the complete configuration map.

## Validate Changes

See [CONTRIBUTING.md](../../CONTRIBUTING.md) for lint, type-check, unit-test,
GPU-test, and pull request guidance.
