# InventoryLab Examples

These examples are the supported user-facing workflows:

- `(s, S)` evaluation for a config-defined heuristic policy.
- MLP training/evaluation for the TorchRL-native PPO policy path.

## Baseline Training Requirements

Training examples are meant to stay easy for users and coding agents to edit,
but they still need the production basics:

- Warm restart from a saved checkpoint, at minimum by restoring model weights
  and any live normalization transform state needed for evaluation continuity.
- TensorBoard tracking through the repo tracking config, with rank 0 owning
  filesystem writes during distributed runs.
- Multi-node multi-GPU execution through `torchrun`, using the repo distributed
  helpers for device selection, rank-local env sharding, rank-offset seeds,
  collectives, barriers, and DDP wrapping.

Reusable pieces may live in `inventory_lab`, but examples should remain
copyable Python scripts where the model, training strategy, and experiment
composition are visible enough for an agent to modify.

## 1. Evaluate `(s, S)`

Folder: `examples/ss/`

The dynamic `(s, S)` policy is the easiest path. The experiment selects
`kind: dynamic_ss_policy`; the example calls `build_policy` and evaluates the
graph-only policy against the current atomic forecast-and-cost snapshot.

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval
```

Use this example when you want to see the Monte Carlo evaluation flow without
touching neural-network code.

`examples/ss/dynamic_policy_inputs_driver.py` is the maintained copyable driver
for repository-local worker-v2 treatments. Its zero-based, hold-last scale
schedules can vary demand moments, lead-time moments, and each shared cost
tensor over time. Omitted schedule fields reuse configured defaults. The driver
returns only a `policy_input_provider`, optional action-metric mask, and strict
JSON metadata; the worker constructs the config-selected policy.

## 2. Train And Evaluate MLP

Folder: `examples/mlp/`

This is the standard neural-policy path. The example owns the shared MLP
actor-critic, policy-bundle format, inference adapter, and TorchRL PPO training
stack while InventoryLab owns the simulator and environment construction. Its
train and evaluate scripts are rank-aware under `torchrun`.

```bash
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/mlp_demo
```

```bash
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/mlp_demo/torchrl_native_mlp_policy_bundle.pt \
  --output-dir artifacts/mlp_eval
```

Use this example when you want PPO training with the actor, critic, rollout,
loss, tracking, bundle, checkpoint, and inference code visible.

## Supporting Examples

The MLP train/evaluate example is written to run single-process for local checks
and under `torchrun` for single-node or multi-node scale-out. Rank 0 owns
user-facing printing and output artifacts during distributed runs.

Training examples read PPO/runtime settings from the experiment config. Their
CLI flags are limited to the experiment path, output path, checkpoint path, and
evaluation mode.

## Development Best Practices Around The Gym

Treat the Gym/TorchRL environment as an adapter over the simulator, not as a
second simulator. Policy code, training loops, and diagnostics should consume
observations, actions, rewards, done flags, and KPI outputs from
`make_vec_env(...)` or `make_torchrl_env(...)`; they should not redefine
transition order, action feasibility, costs, rewards, demand, lead times, or
inventory semantics.

Every train/evaluate script should stay config-backed. Load the experiment once,
derive the environment from that config, and keep CLI flags limited to output
paths plus policy-specific knobs. The experiment config owns simulator scale,
device, seeds, PPO/runtime settings, action decoding, and tracking backend
selection.

### Tracking Pattern

All training examples use the repo tracking factory so TensorBoard and MLflow
behavior comes from the experiment's `tracking:` config. In distributed runs,
rank 0 creates the real tracker while non-zero ranks use an empty
`CompositeTracker`; this keeps filesystem and MLflow writes single-writer while
the training loop remains the same shape on every rank.

```python
import torch

from inventory_lab.distributed import allreduce_mean, barrier
from inventory_lab.tracking import CompositeTracker, create_tracker

tracker = (
    create_tracker(env.experiment.tracking)
    if dist_info.rank == 0
    else CompositeTracker([])
)
tracker.start_run(
    run_name=f"my_policy_{env.experiment.metadata.name}",
    params=train_config,
    log_dir=config.output_dir,
)

try:
    ...
    metric_tensor = torch.stack(
        [
            loss_values["loss_objective"].detach(),
            loss_values["loss_critic"].detach(),
            loss_values["loss_entropy"].detach(),
            raw_mean_reward.detach(),
        ]
    )
    metric_tensor = allreduce_mean(metric_tensor)
    if dist_info.rank == 0:
        tracker.log_metrics(
            {
                "loss/objective": float(metric_tensor[0].item()),
                "loss/critic": float(metric_tensor[1].item()),
                "loss/entropy": float(metric_tensor[2].item()),
                "reward/mean": float(metric_tensor[3].item()),
            },
            step=update,
        )
finally:
    tracker.end_run()
    env.close()
    barrier()
```

Keep scalar conversion with `.item()` behind rank-0 logging or other infrequent
host-facing boundaries. Rollout collection, advantage computation, policy
forward passes, losses, and optimizer inputs should stay as tensors on the
selected device.

### Multi-GPU And Multi-Node Readiness

New training scripts should work as plain `python examples/.../train.py` runs
and as `torchrun` jobs. Evaluation scripts should follow the same launch shape
when they need to shard Monte Carlo episodes across ranks. Use
`init_distributed(experiment.simulator.device)` at startup to get both rank
metadata and the resolved device, shard `simulator.num_envs` with
`shard_env_batch_size(...)`, offset seeds by rank with `shard_seed(...)`, wrap
trainable `nn.Module` objects with DDP, and use repo collectives such as
`allreduce_mean(...)` before rank-0 logging.

```python
from torch.nn.parallel import DistributedDataParallel as DDP

from inventory_lab.distributed import (
    allreduce_mean,
    barrier,
    init_distributed,
    shard_env_batch_size,
    shard_seed,
)
from inventory_lab.envs import make_torchrl_env

dist_info, device = init_distributed(experiment.simulator.device)

global_num_envs = experiment.simulator.num_envs
local_num_envs = shard_env_batch_size(global_num_envs)
seed = shard_seed(experiment.metadata.seed)

env = make_torchrl_env(
    experiment=experiment,
    num_envs=local_num_envs,
    device=device,
    seed=seed,
)

policy_network = build_policy(...).to(device)
if dist_info.is_distributed:
    policy_network = DDP(
        policy_network,
        device_ids=[dist_info.local_rank],
        output_device=dist_info.local_rank,
    )
```

For single-node launch examples, use `torchrun --standalone`. For real
multi-node runs, use the same command shape on every node with matching
`--nnodes`, `--nproc_per_node`, `--rdzv-backend`, `--rdzv-endpoint`, and a
node-specific `--node_rank`. Keep the output directory mounted at the same path
on every node.

### Device And Data Movement

Keep the simulator rollout hot path GPU-native. Avoid `.cpu()`, `.numpy()`,
`.tolist()`, and `.item()` inside per-step or per-environment loops. Prefer
batched tensor operations on `env.device`, create random permutations and
temporary tensors on that same device, and reduce metrics with tensors before a
single rank-0 conversion for logging.

When a CPU boundary is necessary, make it explicit and infrequent: checkpoint
state, final evaluation reports, printed diagnostics, TensorBoard/MLflow
scalars, and JSON/CSV artifacts are reasonable host-facing boundaries. Do not
copy rollout buffers to CPU for minibatching, masking, observation construction,
action decoding, or KPI accumulation that can be done on device.

### Gym Adapter Rules

Use `make_vec_env(...)` for Gym-style interactive checks and
`make_torchrl_env(...)` for PPO/TorchRL rollouts. If you add wrappers, keep
them thin: reshape observations, adapt TensorDict/Gym API surfaces, or apply
documented observation normalization, but do not move reward, cost,
feasibility, demand, lead-time, or transition logic out of the simulator.
