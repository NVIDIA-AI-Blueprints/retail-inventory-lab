# inventory-lab

`inventory-lab` is a reinforcement-learning simulator environment for
multi-echelon, multi-SKU inventory control.

For the shortest path from install to multi-GPU training, see
[`docs/QUICKSTART_MULTI_GPU.md`](docs/QUICKSTART_MULTI_GPU.md).

The simulator is the source of truth. Code in `src/inventory_lab/sim/` owns
state, stochastic demand and lead times, transition order, feasibility, costs,
rewards, and KPIs. The environment adapters in `src/inventory_lab/envs/` are
thin: they load an experiment config, compile the graph, build observations,
decode actions, and call the simulator.

## Install

```bash
uv python install 3.11
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
```

For package consumers:

```bash
pip install inventory-lab
```

During local development:

```bash
pip install -e .
```

## Make An Environment

Experiments are still defined by YAML. Users pass an experiment file at runtime;
scenarios are not built into the Python package.

```python
from inventory_lab.envs import make_vec_env

env = make_vec_env(experiment="configs/experiments/baseline_experiment.yaml")

obs, info = env.reset(seed=0)
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

For TorchRL rollouts:

```python
from inventory_lab.envs import make_torchrl_env

env = make_torchrl_env(experiment="configs/experiments/baseline_experiment.yaml")
tensordict = env.reset()
```

`InventoryVecEnv` runs a configured batch of independent simulator worlds
together. Use `num_envs=1` when you want a single simulator world.

## Examples

The old package CLI has been replaced by ordinary Python examples:

```bash
uv run python examples/ss/evaluate.py \
  --experiment configs/experiments/ts1_experiment.yaml \
  --output-dir artifacts/eval_runs

uv run --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/ts1_experiment.yaml \
  --output-dir runs/torchrl_mlp_demo

uv run --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/ts1_experiment.yaml \
  --output-dir artifacts/eval_runs \
  --checkpoint runs/torchrl_mlp_demo/torchrl_mlp.pt

uv run --extra torchrl python examples/gnn/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/gnn_demo

uv run --extra torchrl torchrun --standalone --nproc_per_node=8 \
  examples/gnn/train.py \
  --experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --output-dir runs/gnn_ddp

uv run --extra torchrl python examples/gnn/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/gnn_demo/gnn_actor_critic.pt \
  --output-dir artifacts/gnn_eval

uv run --extra torchrl python examples/mlp_visibility/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --visibility local \
  --output-dir runs/mlp_visibility_demo

uv run --extra torchrl python examples/mlp_visibility/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/mlp_visibility_demo/visibility_mlp_local.pt \
  --output-dir artifacts/mlp_visibility_eval
```

The examples are intentionally small. They show policy-family
training/evaluation entry points without hiding behavior behind a custom CLI.
The train/evaluate examples are rank-aware under `torchrun`; see
`examples/README.md` and `docs/multi_node.md` for scale-out command shapes.

## Project Layout

```text
src/inventory_lab/
  config/      validated experiment/config models
  graph/       network compilation
  sim/         simulator source of truth
  envs/        vector and TorchRL environment adapters
  evaluation/  Monte Carlo evaluation and artifacts
  tracking/    TensorBoard and MLflow tracking

examples/      runnable scripts for standard user workflows
configs/       YAML-defined experiments and sub-configs
tests/         simulator, env, evaluation, tracking, and example-policy tests
```

## Validation

```bash
uv run python -m ruff check src tests examples
uv run python -m pytest tests/unit/test_standard_gym_api.py tests/smoke/test_vec_env.py -q
uv run python -m pytest --collect-only -q
```

GPU tests and large rollouts require a CUDA-capable host.
