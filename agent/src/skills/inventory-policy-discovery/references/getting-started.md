# Getting Started With Inventory Lab

## Purpose

Use this reference when setting up or orienting to `inventory-lab` in the
inventory-specialist repo.

## Source

Until `inventory-lab` is published as a normal package, use the working branch:

```text
git+https://github.com/jcoupe-nvidia/inventory-lab.git@gymnasium-rewrite-standard-api
```

With `uv`, the happy-path dependency shape is:

```bash
uv add "inventory-lab[torchrl] @ git+https://github.com/jcoupe-nvidia/inventory-lab.git@gymnasium-rewrite-standard-api"
```

Without `uv`, adapt to the user's package manager. The important package
requirement is the same direct Git dependency, with the `torchrl` extra when
training with TorchRL.

## Upstream Places To Read First

Inspect the upstream branch before inventing structure:

- `examples/README.md`: supported workflows and training expectations.
- `examples/mlp/train.py`: TorchRL PPO training entry point.
- `examples/mlp/evaluate.py`: policy-bundle evaluation entry point.
- `examples/mlp/ppo.py`: reusable PPO stack and Trainer hooks.
- `examples/mlp/policy/model.py`: actor-critic model factory pattern.
- `examples/mlp/policy/policy.py`: inference adapter pattern.
- `examples/mlp/policy/bundle.py`: self-contained policy bundle format.
- `examples/ss/`: config-defined baseline policy evaluation.
- `configs/experiments/ts1_experiment.yaml`: default serious target scenario.
- `configs/networks/test_structure_1/`: TS1 compiled network CSVs and notes.

## Public API Surface To Prefer

Prefer importing from public `inventory_lab` modules:

```python
from inventory_lab.config.experiment import load_experiment
from inventory_lab.envs import (
    make_torchrl_env,
    make_training_observation_config,
    make_vec_env,
    transform_torchrl_training_env,
)
from inventory_lab.evaluation import run_policy_evaluation
```

Use `make_vec_env(...)` for Gym-style checks and custom policy evaluation
adapters. Use `make_torchrl_env(...)` for TorchRL training rollouts.

## Graph Contract

Use `env.graph` for topology and action metadata. Important fields include:

- `num_nodes`, `num_edges`, `num_skus`, `num_actions`
- `edge_src`, `edge_dst`
- `node_types`, `retailer_mask`, `supplier_mask`
- `edge_sku_mask`
- `action_edge`, `action_sku`
- `inbound_edges`, `outbound_edges`
- `node_idx_to_name`, `node_name_to_idx`

For GNN-style policies, build from this graph contract instead of
reverse-engineering flat observations. Do not move transition, demand,
lead-time, reward, cost, feasibility, or allocation semantics out of the
simulator.

## Basic Sanity Checks

Start with imports and environment construction before training:

```bash
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
uv run python -c "from inventory_lab.config.experiment import load_experiment; load_experiment('configs/experiments/ts1.yaml')"
```

Then construct a tiny environment with overridden `num_envs` if the experiment
config is too large for local smoke testing.
