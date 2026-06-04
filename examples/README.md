# InventoryLab Examples

These examples are ordered as a learning path. Start with `(s, S)` for
evaluation, move to MLP to see training, then customize the MLP policy with
visibility constraints, then use GNN for a deeper custom policy/training shape,
and finish with aggregated observations as an extra downstream pattern.

## 1. Evaluate `(s, S)`

Folder: `examples/ss/`

The `(s, S)` policy is the easiest path. It is a heuristic policy defined by the
experiment config and built directly inside the example, so there is no training
script.

```bash
uv run python examples/ss/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval
```

Use this example when you want to see the Monte Carlo evaluation flow without
touching neural-network code.

## 2. Train And Evaluate MLP

Folder: `examples/mlp/`

This is the standard neural-policy path. The example owns the MLP policy object
and uses TorchRL PPO pieces with InventoryLab's TorchRL environment adapter.
Its train and evaluate scripts are rank-aware under `torchrun`.

```bash
uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/torchrl_mlp_demo
```

```bash
uv run --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/torchrl_mlp_demo/torchrl_mlp.pt \
  --output-dir artifacts/torchrl_mlp_eval
```

Use this example when you want a normal PPO-trained MLP while keeping the actor,
critic, rollout, loss, tracking, and checkpoint code visible.

## 3. Customize The MLP Policy

Folder: `examples/mlp_visibility/`

This example keeps the idea of an MLP, but owns the policy code. Each action
gets only a restricted view of the graph state, which is useful for testing
information-sharing constraints. It uses the same TorchRL/DDP training shape as
the plain MLP example.

```bash
uv run --extra torchrl python examples/mlp_visibility/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --visibility local \
  --output-dir runs/mlp_visibility_demo
```

```bash
uv run --extra torchrl python examples/mlp_visibility/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/mlp_visibility_demo/visibility_mlp_local.pt \
  --output-dir artifacts/mlp_visibility_eval
```

Use this example when the policy should have custom observation visibility or
action-specific feature construction.

## 4. Customize Policy And Training With GNN

Folder: `examples/gnn/`

This is the most custom example. It defines a graph actor-critic policy while
TorchRL still owns rollout, advantage estimation, and PPO loss. InventoryLab
provides the environment, graph tensors, simulator, and evaluator. The train
script also supports DDP under `torchrun`.

```bash
uv run --extra torchrl python examples/gnn/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/gnn_demo
```

```bash
uv run --extra torchrl python examples/gnn/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/gnn_demo/gnn_actor_critic.pt \
  --output-dir artifacts/gnn_eval
```

Use this example when your policy needs to reason over the network topology and
you also want to own the training loop.

## 5. Aggregate The Observation Downstream

Folder: `examples/aggregated_observation/`

This example keeps the simulator and environment state truthful, then compresses
the policy input by grouping retailers before the actor-critic sees them. It
uses the same TorchRL PPO and DDP training pieces as the plain MLP example.

```bash
uv run --extra torchrl python examples/aggregated_observation/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --retailer-group-size 5 \
  --output-dir runs/aggregated_observation_demo
```

```bash
uv run --extra torchrl python examples/aggregated_observation/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/aggregated_observation_demo/aggregated_observation_actor_critic.pt \
  --output-dir artifacts/aggregated_observation_eval
```

Use this example when you want to reduce policy input dimensionality without
changing simulator state, vector observations, or action semantics.

## Supporting Examples

The custom train/evaluate examples are written to run single-process for local
checks and under `torchrun` for single-node or multi-node scale-out when their
training script initializes distributed runtime. Rank 0 owns user-facing
printing and output artifacts during distributed runs.

Training examples read PPO/runtime settings from the experiment config. Their
CLI flags are limited to the experiment path, output path, and policy-specific
customization knobs such as visibility mode, message-passing depth, or retailer
group size.

Hyperparameter tuning is intentionally left as follow-up for this cleanup pass.
The next step is to make tuning generic enough to cover multiple example
families instead of keeping a dedicated MLP-only tuning script.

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
`init_distributed(experiment.simulator.device)` at startup, bind the local
process to `cuda:{LOCAL_RANK}` when distributed, shard `simulator.num_envs` by
`WORLD_SIZE`, offset seeds by rank with `SEED_STRIDE`, wrap trainable
`nn.Module` objects with DDP, and use repo collectives such as
`allreduce_mean(...)` before rank-0 logging.

```python
from torch.nn.parallel import DistributedDataParallel as DDP

from inventory_lab.distributed import (
    SEED_STRIDE,
    allreduce_mean,
    barrier,
    init_distributed,
)
from inventory_lab.envs import make_torchrl_env

dist_info = init_distributed(experiment.simulator.device)
device = (
    f"cuda:{dist_info.local_rank}"
    if dist_info.is_distributed
    else experiment.simulator.device
)

global_num_envs = experiment.simulator.num_envs
if dist_info.is_distributed and global_num_envs % dist_info.world_size != 0:
    raise ValueError("num_envs must be divisible by WORLD_SIZE.")
local_num_envs = (
    global_num_envs // dist_info.world_size
    if dist_info.is_distributed
    else global_num_envs
)
seed = experiment.metadata.seed + dist_info.rank * SEED_STRIDE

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

For single-node launch examples, use `torchrun --standalone`; for real
multi-node launch details and troubleshooting, see `docs/multi_node.md`.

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
