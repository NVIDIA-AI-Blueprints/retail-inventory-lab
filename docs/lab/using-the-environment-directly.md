# Use the Inventory Lab Environment Directly

Inventory Lab can run without TorchRL, Stable Baselines, or another training
framework. Use `make_vec_env(...)` when you want to write your own policy loop,
evaluate a heuristic, inspect simulator behavior, or integrate with a different
framework later.

The environment follows the Gymnasium `reset()` and `step()` contract but uses
batched PyTorch tensors so rollouts can remain on the selected CPU or GPU.

## Install

The examples below use a repository checkout because an experiment manifest
references the network, demand, lead-time, cost, simulator, and policy files
stored under `inventory-lab/configs/`.

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git
cd retail-inventory-lab
uv sync --directory inventory-lab
```

Package consumers can instead install from GitHub and provide their own
experiment manifest and referenced configuration files:

```bash
python -m pip install \
  "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git"
```

The `torchrl` extra is not required for direct environment use.

## Create an Environment

```python
from inventory_lab import make_vec_env

env = make_vec_env(
    experiment="inventory-lab/configs/experiments/baseline_experiment.yaml",
    num_envs=8,
    episode_length=30,
    device="cpu",
    seed=42,
    action_method="clamp",
    action_scale=1.0,
    action_round_to_int=True,
)
```

`make_vec_env(...)` loads and validates the experiment, compiles its Network
Graph, and constructs the simulator components. Explicit arguments override the
corresponding experiment settings for this environment instance.

## Run a Batched Episode

This example sends zero shipment quantities. Replace `_policy(obs)` with your
own function when evaluating a policy.

```python
import torch


def _policy(obs: torch.Tensor, num_actions: int) -> torch.Tensor:
    return torch.zeros(
        (obs.shape[0], num_actions),
        dtype=torch.float32,
        device=obs.device,
    )


try:
    obs, info = env.reset(seed=42)

    for _ in range(env.episode_length):
        actions = _policy(obs, env.num_actions)
        obs, reward, terminated, truncated, info = env.step(actions)

        if terminated.any():
            done = info["done_mask"]
            fill_rate = info["kpis"]["fill_rate"][done]
            total_cost = info["kpis"]["total_cost"][done]
            print(f"mean fill rate: {fill_rate.mean().item():.3f}")
            print(f"mean total cost: {total_cost.mean().item():.2f}")
finally:
    env.close()
```

The environment automatically resets completed rows after a terminal step.
The returned `obs` therefore contains the next episode's initial observations
for those rows. Use `info["final_obs"]` when you need their terminal
observations.

## Understand the API

| Value | Shape | Meaning |
| --- | --- | --- |
| `obs` | `(num_envs, observation_dim)` | Flat observation tensor on `env.device`. |
| `actions` | `(num_envs, num_actions)` | One shipment quantity for each eligible edge/SKU action. |
| `reward` | `(num_envs,)` | Negative per-step total cost. |
| `terminated` | `(num_envs,)` | Rows that completed their episode. |
| `truncated` | `(num_envs,)` | Always false; the simulator ends episodes through `terminated`. |
| `info["cost_components"]` | `(num_envs, 5)` | Current holding, lost-sales, fixed, variable, and shipping costs. |

`info["cost_components"]` is a read-only view reused by the next simulator
step. Clone it when it must outlive the current step:

```python
cost_components = info["cost_components"].clone()
```

On terminal steps, `info` also contains `done_mask`, batched KPI tensors such as
`fill_rate`, `service_level`, `total_cost`, working capital, and inventory
turns, plus aggregate VaR and CVaR tensors.

## Supply Actions

Actions are continuous raw policy outputs. The configured action decoder makes
them nonnegative, applies `action_scale`, and optionally rounds them to integer
shipment quantities. Inventory availability and other feasibility constraints
remain owned by the simulator transition.

Use `action_method="clamp"`, `action_scale=1.0`, and
`action_round_to_int=True` when your policy already emits shipment quantities.
Use the experiment's configured decoder when consuming raw neural-network
outputs.

The mapping from action columns to eligible edge/SKU pairs is available on the
compiled graph through `env.graph`. Treat `env.graph` and `env.state` as
read-only; simulator semantics belong to the package.

## Choose CPU or GPU

Pass `device="cpu"`, `device="cuda"`, or a specific CUDA device such as
`device="cuda:0"`. Keep observations, actions, and policy computation on
`env.device` during rollout. Move only final summaries or artifacts to the CPU.

Start with a small `num_envs` and episode length. Increase batching only after
the policy loop behaves correctly and the selected device has enough memory.

## Next Steps

- Read the [configuration schema](config_schema.md) to define experiments and
  scenario components.
- Read the [mathematical appendix](math_appendix.md) for transition, cost,
  reward, and constraint semantics.
- Use the maintained `(s, S)` evaluation under `inventory-lab/examples/ss/` as
  a complete framework-free policy example.
- Use `make_torchrl_env(...)` only when moving the workflow into TorchRL.
