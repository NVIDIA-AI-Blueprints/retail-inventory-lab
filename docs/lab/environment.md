# Use the Inventory Lab Environment

The batched, PyTorch-native simulator exposes observations, shipment-request
actions, rewards, and episode results through Gymnasium-compatible environments.
Use a direct policy loop for heuristics or another training framework; use the
[TorchRL adapter](training.md) for the maintained reinforcement learning path.

## Run a Batched Episode

After [installing Inventory Lab](getting-started.md), run this Python example.
It requests zero shipments; replace the action construction with your policy.

```python
import torch

from inventory_lab.config import ActionConfig, ObservationConstructionConfig, RuntimeConfig
from inventory_lab.envs import make_scenario_vec_env

env = make_scenario_vec_env(
    scenario="constrained_economic_sku_classes",
    runtime=RuntimeConfig(device="cpu", num_envs=2),
    horizon=3,
    base_seed=42,
    observation=ObservationConstructionConfig(time_scale_steps=30),
    action_decoder=ActionConfig(method="clamp", scale=1.0, round_to_int=True),
)

try:
    observations, info = env.reset()
    for _ in range(env.episode_length):
        actions = torch.zeros(
            (env.num_envs, env.graph.num_actions),
            dtype=torch.float32,
            device=env.device,
        )
        observations, reward, terminated, truncated, info = env.step(actions)

    done = info["done_mask"]
    print("mean total cost:", info["kpis"]["total_cost"][done].mean().item())
finally:
    env.close()
```

`make_scenario_vec_env` resolves the scenario, runtime, observation construction,
and action decoder. `time_scale_steps` scales the observation's time feature
independently of the runtime horizon; keep it fixed when comparing a saved
policy across evaluation horizons.

## Observations and Actions

| Value | Shape | Meaning |
| --- | --- | --- |
| `observations` | `(num_envs, observation_dim)` | Flat tensor on `env.device` |
| `actions` | `(num_envs, graph.num_actions)` | Raw outputs for eligible edge/SKU pairs |
| `reward` | `(num_envs,)` | Negative per-step total cost |
| `terminated` | `(num_envs,)` | Completed episode rows |
| `truncated` | `(num_envs,)` | Always false; horizon completion uses `terminated` |
| `info["cost_components"]` | `(num_envs, 5)` | Holding, lost-sales, fixed order, variable order, shipping |

The action decoder applies the configured nonnegative transform, scale, and
optional integer rounding. Use `clamp`, scale `1.0`, and integer rounding when
a policy already emits shipment quantities. The simulator then applies physical
feasibility. Requested actions can exceed realized shipments.

The observation includes inventory, destination/SKU pipeline totals, recent
lost sales, time, forecast moments, and shared costs. It hides realized future
arrival buckets; the flat policy interface is partially observable. See the
[observation function](mathematics.md#policy-facing-observation) for exact timing
and the [policy guide](policies.md#dynamic-decision-inputs) for forecast inputs.

## Episode Boundaries

The vector environment automatically resets completed rows after a terminal
step. Returned observations contain those rows' next initial observations.
Use `info["final_obs"]` with `info["done_mask"]` for terminal observations and
`info["kpis"]` for completed episode metrics.

`info["cost_components"]` may share storage reused by the next step. Clone it
when retaining it beyond the current step. Treat `env.graph` and `env.state` as
read-only; policies request shipments and the simulator owns state transitions.

## CPU and GPU Execution

Choose `cpu`, `cuda`, or a specific `cuda:<ordinal>` in `RuntimeConfig`. Keep
observations, actions, and policy computation on `env.device` during rollout;
materialize only final summaries on the CPU. Increase batch size after the small
loop works and the selected device has enough memory.

For comparable Monte Carlo results, use [evaluation](evaluation.md) rather than
aggregating arbitrary direct-loop episodes.
