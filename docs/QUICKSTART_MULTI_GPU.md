# Quickstart Multi GPU

This repo is centered on explicit environment factories and copyable example
scripts under `examples/`.

The experiment YAML is the main entrypoint for every path below. It composes
the network, simulator, demand, lead times, costs, baseline policy, training,
evaluation, tracking, seed, and compute-device config.

## Hardware

For this quickstart, it is recomended that you have a machine with 4 GPUs with at least 80GB of RAM each.

## Install

For local development:

```bash
uv python install 3.11
uv sync --extra dev --extra torchrl
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
```

For package consumers:

```bash
pip install inventory-lab
```

## Evaluate A Simple `(s, S)` Policy

```bash
uv run python examples/ss/evaluate.py \
  --experiment configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml \
  --output-dir artifacts/eval_runs
```

That script builds the config-defined `(s, S)` policy, runs simulator Monte
Carlo evaluation, prints the KPI summary, and writes artifacts under
`artifacts/eval_runs`. The experiment config supplies the network, simulator,
demand process, lead times, costs, baseline policy parameters, evaluation
settings, seed, tracking, and device.

The mean `total_cost` should be about `6,564,064.10`.

## Train The Full TS1 MLP Policy

The TS1 reproduction config uses `num_envs=16384` globally. A plain
`python examples/mlp/train.py ...` run uses one process and one GPU, so it will
try to put all 16,384 simulator worlds on one GPU and can run out of memory.
Use `torchrun` so the global batch is sharded across GPUs. If you only want one
process, keep the same command shape and set `SLURM_GPUS_ON_NODE=1`.

```bash
uv run --extra torchrl torchrun --standalone --nproc_per_node="${SLURM_GPUS_ON_NODE:-4}" \
  examples/mlp/train.py \
  --experiment configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml \
  --output-dir runs/my_run_N
```

The experiment config supplies the simulator scale, PPO rollout/update
settings, MLP architecture, optimizer, action decoding, tracking, seed, and
device. The checkpoint is written to:

```text
runs/my_run_N/torchrl_mlp.pt
```

## Monitor Training With TensorBoard

```bash
uv run --extra torchrl tensorboard --logdir runs/my_run_N --host localhost --port 6006
```

Open `http://localhost:6006`. If that URL is not reachable from where you are,
sort out the SSH tunnel, port forwarding, or other networking setup for your
environment.

## Evaluate A Learned MLP Policy

```bash
uv run --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml \
  --checkpoint runs/my_run_N/torchrl_mlp.pt \
  --output-dir artifacts/mlp_eval \
  --stochastic
```

The experiment config supplies the simulator and evaluation settings. The
checkpoint supplies the learned actor weights and the action-decoding metadata
saved during training. MLP checkpoint evaluation samples from the learned
Gaussian policy by default, matching the training-time rollout policy; use
`--deterministic` only when you specifically want to diagnose the Gaussian mean
action.

## Make An Environment In Python

```python
from inventory_lab.envs import make_vec_env

env = make_vec_env(
    experiment="configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml",
    num_envs=1,
)

obs, info = env.reset()
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

`make_vec_env(...)` loads the experiment config and builds the graph, simulator,
demand sampler, lead-time model, cost model, observation builder, action
decoder, initial inventory, seed, and device. The `num_envs=1` line is only an
interactive override for the simulator batch size.

Use `make_torchrl_env(...)` when you want TorchRL `TensorDict` rollouts:

```python
from inventory_lab.envs import make_torchrl_env

env = make_torchrl_env(
    experiment="configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml",
    num_envs=4,
)
tensordict = env.reset()
env.close()
```

`make_torchrl_env(...)` uses the same config-backed simulator construction as
`make_vec_env(...)`, then wraps it with TorchRL's `TensorDict` environment API.
The `num_envs=4` line is only an interactive batch-size override.

## More Examples

The examples are ordered as a learning path in `examples/README.md`:

- `examples/ss/`: evaluate a config-defined `(s, S)` policy.
- `examples/mlp/`: train and evaluate a basic TorchRL MLP policy.
- `examples/mlp_visibility/`: customize the MLP policy with visibility limits.
- `examples/gnn/`: customize policy structure with graph message passing.
- `examples/aggregated_observation/`: aggregate the observation downstream of
  the simulator.

For single-node or multi-node `torchrun` scale-out, see `docs/multi_node.md`.
