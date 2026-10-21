# AGENTS.md

Guidance for coding agents working in `inventory-lab/`.

`inventory-lab` is a Python 3.11-3.13 package that provides a multi-echelon,
multi-SKU inventory simulator, a Gymnasium-compatible environment layer, and
Monte Carlo evaluation utilities. It is meant to be used with training
frameworks to create and evaluate novel inventory-control policies. TorchRL is
the favored training-framework integration path in this repo.

The simulator is the source of truth. Code in `inventory_lab/sim/` owns state, demand,
lead times, transition order, feasibility, costs, rewards, and KPIs.
Environment adapters, policies, training loops, and examples should call into
the simulator instead of duplicating simulator behavior.

## Install From GitHub

For package consumers, install directly from GitHub:

```bash
python -m pip install "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Install the TorchRL extra when using TorchRL training or evaluation paths:

```bash
python -m pip install "inventory-lab[torchrl] @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

## Skills For Library Consumers

Users who install `inventory-lab` from GitHub and want an agent to build
inventory-policy experiments should also install the portable skills in
`../inventory-arena/inventory_arena/project_template/.agents/skills/` into their agent harness's skill directory. Start with
`inventory-policy-development`; use the supporting Slurm and
sequential-decision analytics skills when relevant. Experiment lifecycle and
worker delegation belong to the assistant's experiment service and subagent
manager.

Developers working inside this repository do not need to install these skills.
They are consumer-facing helpers for agentic use of the Python library, not a
required local-development dependency.

## Local Development Commands

Use `uv` from the repository root:

```bash
uv python install 3.11
uv sync --directory inventory-lab --extra dev
uv sync --directory inventory-lab --extra dev --extra torchrl
uv run --directory inventory-lab python -c "import inventory_lab; print(inventory_lab.__version__)"
```

Run checks before finishing library code changes:

```bash
uv run --directory inventory-lab python -m ruff check inventory_lab tests scripts ../examples
uv run --python 3.11 --directory inventory-lab python -m mypy inventory_lab
uv run --directory inventory-lab python -m pytest
```

For testing strategy, validation tiers, and simulator acceptance guidance, read
`tests/README.md`.

Useful focused checks:

```bash
uv run --directory inventory-lab python -m pytest tests/unit -q
uv run --directory inventory-lab python -m pytest tests/unit/test_vec_env.py -q
uv run --directory inventory-lab python -m pytest --collect-only -q
```

Run examples from the repository root:

```bash
uv run --package inventory-lab python examples/ss/evaluate.py \
  --scenario baseline --policy-config examples/configs/policies/baseline_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir artifacts/ss_eval

uv run --package inventory-lab --extra torchrl python examples/mlp/train.py \
  --scenario baseline --policy-config examples/configs/policies/mlp_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --training-protocol examples/configs/training/cpu_smoke.yaml \
  --post-training-evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir runs/mlp_demo
```

Evaluate the included trusted local Python policy with the same standalone
scenario, runtime, and evaluation APIs:

```bash
uv run --package inventory-lab python examples/policy/evaluate.py \
  --scenario baseline --policy-config examples/policy/policy.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir artifacts/local_policy_eval --trajectories
```

The policy config's parent directory is its policy root. Local source code is
trusted and unrestricted internally, while Inventory Lab strictly validates
its fixed construction signature, declared source and asset paths, and every
requested-action tensor before the simulator applies feasibility and costs.

GPU, multi-GPU, multi-node, performance, and live-service tests require the
matching runtime and may be expensive. Do not run those broad checks unless the
task calls for them or the environment clearly supports them.

## `inventory_lab/**` Layout

- `inventory_lab/` is the importable package root for the library project. Public
  convenience exports live here, and shared package modules should stay under
  this tree.
- `inventory_lab/config/` contains validated configuration models for experiments,
  simulator settings, policies, costs, demand, lead times, training, tracking,
  and runtime compute.
- `inventory_lab/sim/` contains the simulator core and should remain the source of truth
  for inventory state, transitions, stochastic processes, feasibility, costs,
  rewards, and KPIs.
- `inventory_lab/graph/` compiles network structure inputs into the graph representation
  consumed by the simulator and environments.
- `inventory_lab/envs/` contains Gym/vector and TorchRL environment adapters. These
  should stay thin and delegate simulator semantics to `sim/`.
- `inventory_lab/evaluation/` owns Monte Carlo evaluation, evaluation runners, manifests,
  and report/artifact generation.
- `inventory_lab/training/` contains reusable training utilities such as networks,
  normalization, and policy adapters.
- `inventory_lab/tracking/` provides TensorBoard, MLflow, TorchRL, and composite tracking
  integrations.

## `../examples/**` Layout

- `../examples/` contains supported user-facing workflows. Keep these scripts
  readable and copyable rather than hiding behavior behind a custom CLI.
- `../examples/ss/` is the config-defined heuristic `(s, S)` policy path. Use it
  for quick Monte Carlo evaluation without neural-network training.
- `../examples/mlp/` is the TorchRL-native PPO training and evaluation path. It
  keeps the actor, critic, rollout, loss, tracking, checkpoint, and inference
  flow visible for users and agents to modify.
- `../examples/mlp/policy/` contains the example policy implementation and bundle
  format for the MLP workflow. Move reusable library behavior into `inventory_lab/` when
  it becomes shared.

## Working Rules

- Keep simulator semantics in `inventory_lab/sim/`; do not reimplement costs, rewards,
  feasibility, transition order, demand, lead times, or KPI accumulation in
  examples, adapters, or assistant code.
- Keep simulator truth in immutable scenario bundles. Callers pass runtime,
  seeds, policy, protocol, tracking, and output inputs separately; do not add a
  composite run document or compatibility loader.
- Keep hot-path rollout logic tensorized on the selected device. Avoid
  `.cpu()`, `.numpy()`, `.tolist()`, and `.item()` inside per-step or
  per-environment loops.
- In distributed runs, rank 0 should own user-facing output, filesystem writes,
  TensorBoard writes, and MLflow writes unless an existing helper says
  otherwise.
- Add or update tests when changing simulator semantics, config validation,
  environment adapters, evaluation, tracking, training, or examples.
- Update documentation when a public command, config shape, example workflow,
  or library API changes.
