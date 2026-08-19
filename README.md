<h2><img align="center" src="https://github.com/user-attachments/assets/cbe0d62f-c856-4e0b-b3ee-6184b7c4d96f">NVIDIA AI Blueprint: Retail Inventory Lab</h2>

`inventory-lab` is a Python package that gives AI agents a sandbox for
discovering inventory-control algorithms. Agents bring or generate a
supply-chain network, interact with a Gymnasium-style environment, train through
TorchRL, and compare the policies they discover before anyone tries them in the
real world. Inventory Lab provides the GPU-native simulator for multi-echelon,
multi-SKU inventory control, plus the network-graph modeling and Monte Carlo
evaluation utilities around it.

TorchRL is the preferred training integration path in this repository. Other
RL frameworks, such as Stable Baselines, may also work through the Gymnasium
environment boundary, though the maintained training examples use TorchRL. The
package is not intended to be a full reinforcement-learning framework; it is an
agent-friendly entry point into the simulator, environment boundary, and
evaluator, while examples show copyable policy-discovery workflows.

### Shared Responsibility Model

Custom policy discovery is a bottom-up stack. Real-world data feeds the
supply-chain topology, Inventory Lab compiles it into a Network Graph and
simulates it through a Gymnasium API, an RL framework provides training
infrastructure, and the agent discovers a policy for the network.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Inter, ui-sans-serif, system-ui, sans-serif", "primaryTextColor": "#0f172a", "lineColor": "#94a3b8"}}}%%
block-beta
  columns 2

  agent_label["🤖 Agent-owned"]
  block:agent_owned
    columns 1
    policy["Policy"]
  end

  rl_framework_label["🧠 RL Framework-owned"]
  block:rl_framework_owned
    columns 1
    rl_framework["RL framework"]
  end

  inventory_lab_label["🚚 Inventory Lab-owned"]
  block:inventory_lab_owned
    columns 2
    gym_env["Gymnasium API"]:2
    sim["Simulator"]
    graph_config["Network Graph"]
  end

  data_label["🌐 Real World"]
  block:data_inputs
    columns 2
    suppliers["Suppliers"]
    warehouses["DCs / warehouses"]
    customers["Customers"]
    stores["Stores"]
  end

  classDef dataInput fill:#fef9c3,stroke:#ca8a04,color:#422006
  classDef agent fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef rlFramework fill:#dbeafe,stroke:#2563eb,color:#172554
  classDef inventoryLab fill:#f3e8ff,stroke:#7c3aed,color:#2e1065
  classDef dataLabel fill:transparent,stroke:transparent,color:#854d0e
  classDef agentLabel fill:transparent,stroke:transparent,color:#166534
  classDef rlFrameworkLabel fill:transparent,stroke:transparent,color:#1d4ed8
  classDef inventoryLabLabel fill:transparent,stroke:transparent,color:#6d28d9

  class data_label dataLabel
  class agent_label agentLabel
  class rl_framework_label rlFrameworkLabel
  class inventory_lab_label inventoryLabLabel
  class suppliers,warehouses,stores,customers dataInput
  class policy agent
  class rl_framework rlFramework
  class gym_env,sim,graph_config inventoryLab
```

| Layer | Owner | Responsibility |
| --- | --- | --- |
| Policy | 🤖 AI agent | Discover how observations become inventory actions. |
| RL framework | 🧠 RL framework (TorchRL preferred) | Provide rollouts, losses, and optimization. |
| Gymnasium API | 🚚 Inventory Lab | Expose reset/step APIs, observations, actions, rewards, and done flags. |
| Simulator | 🚚 Inventory Lab | Own inventory state, demand, lead times, transitions, costs, rewards, and KPIs. |
| Network Graph | 🚚 Inventory Lab | Compile supply-chain topology inputs into graph tensors for simulation. |
| Real-world data | 🌐 Real World | Provide locations, SKUs, suppliers, lanes, and other topology inputs that become the Network Graph. |

> **Third-Party Software Notice**  
> This project installs third-party open source Python packages, including
> PyTorch, Gymnasium, TorchRL, TensorBoard, MLflow, pandas, and PyArrow. Review
> the applicable license terms before use.

### Agentic Quickstart

If you want an agent to use Inventory Lab rather than drive the Python API by
hand, start with the skill pack in [`skills/`](skills/). Copy the skill folders
into your agent harness's skill directory, then ask the agent to
use `inventory-policy-development`.

```text
skills/
  aiq-deploy/                       upstream AI-Q deployment workflow
  aiq-deploy-opinions/              Inventory Lab AI-Q deployment profile
  inventory-policy-development/    policy development standards for this library
  operate-inventory-lab-assistant/  assistant configuration and operations
  sequential-decision-analytics/   bundled research graph for policy ideas
  run-slurm-cluster/               Slurm/SSH/rsync execution loop
```

The skill pack is meant for users who want an agent to develop experiments, run
progressive validation, move serious runs to Slurm when needed, and preserve
simulator semantics while evaluating new policies.

For repository-local matched-treatment POCs, the assistant also bundles
[`experiment-workflow`](agent/src/skills/experiment-workflow/SKILL.md). Its
generic worker runs exactly one treatment per process:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python \
  src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment-id <experiment-id> \
  --run-id <claimed-run-id>
```

The agent owns the immutable run claim, treatment selection, analysis, and
reporting. The trusted local driver returns exactly an optional complete
`policy_input_provider`, optional action-metric mask, and strict-JSON metadata.
The worker builds the frozen RunSpec-selected policy and keeps its runtime,
seeds, horizon, episode assignment, and KPI definitions authoritative.

Matched treatments require identical episode IDs plus named `demand` and
`actual_lead_time` stream provenance, which all worker-v2 rollouts emit
unconditionally. Validate-only output and the completed manifest retain the
same canonical driver reference, exact parameters, provider activation, and
metadata. This is a trusted-local, repository-checkout POC, not a sandbox,
scheduler, provider registry, remote artifact service, or production retry
system. See the
[worker contract](agent/src/skills/experiment-workflow/references/worker-contract.md)
for the exact command and artifact schemas.

If you are not using an agent harness, use the manual path below.

### Built-In Assistant

This repository also includes Inventory Lab Assistant, an ACP-backed manager for
local experiment planning and execution. Install its package from this GitHub
repository with:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/main/install.sh | bash
```

The installer installs `uv` when needed, runs `uv tool install` against the
`agent/` package on the repository's `main` branch, and warns when Docker
Compose is unavailable. Docker Compose is optional for the assistant itself but
required to enable AI-Q.

Create or edit the default configuration with validation:

```bash
inventory-lab-assistant edit config
```

Create or edit the secret placeholders, then verify readiness:

```bash
inventory-lab-assistant edit secrets
inventory-lab-assistant doctor
```

Run the terminal chat client:

```bash
inventory-lab-assistant
```

AI-Q research is optional and disabled initially. To enable it, ask the running
assistant:

```text
Install AIQ and enable research.
```

The assistant deploys and validates AI-Q, asks you to enter any missing AI-Q
secrets directly in its ignored environment file, updates the active assistant
configuration, and tells you when to restart.

Run the ACP server directly:

```bash
inventory-lab-assistant acp
```

Manage persisted LangGraph sessions:

```bash
inventory-lab-assistant status
inventory-lab-assistant session ls
inventory-lab-assistant session open THREAD_ID
inventory-lab-assistant session rm THREAD_ID
```

See [`docs/assistant_configuration.md`](docs/assistant_configuration.md) for the
complete configuration reference, [`docs/agent_acpx.md`](docs/agent_acpx.md) for acpx usage, and
[`docs/agent_vscode.md`](docs/agent_vscode.md) for VS Code setup.

### Manual Quickstart

Install from GitHub:

```bash
python -m pip install "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Install the TorchRL extra when using the TorchRL training examples:

```bash
python -m pip install "inventory-lab[torchrl] @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Create a vectorized Gymnasium-style environment from an experiment YAML:

```python
from inventory_lab.envs import make_vec_env

env = make_vec_env(experiment="configs/experiments/baseline_experiment.yaml")

obs, info = env.reset(seed=0)
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

Create a TorchRL environment for rollout/training code:

```python
from inventory_lab.envs import make_torchrl_env

env = make_torchrl_env(experiment="configs/experiments/baseline_experiment.yaml")
tensordict = env.reset()
```

### Overview

Inventory Lab separates simulator semantics from policy discovery:

```text
experiment YAML
  -> config validation
  -> graph compilation
  -> simulator rollout
  -> Gymnasium / TorchRL environment adapters
  -> policy discovery or Monte Carlo evaluation
```

The simulator is the source of truth. Code in `inventory-lab/src/sim/` owns
state, stochastic demand and lead times, transition order, feasibility, costs,
rewards, and KPIs. Environment adapters are thin: they load an experiment
config, compile the graph, build observations, decode actions, and call the
simulator.

#### Software Components

- `inventory-lab/src/sim/`: tensorized simulator state, transition, demand,
  lead times, costs, rewards, rollout, and KPIs.
- `inventory-lab/src/envs/`: Gymnasium-style vector environment and TorchRL
  adapter factories.
- `inventory-lab/src/evaluation/`: Monte Carlo evaluation, reporting,
  manifests, and result artifacts.
- `inventory-lab/src/config/`: validated configuration models for experiments
  and scenario components.
- `inventory-lab/src/graph/`: compiled network CSV loading and graph tensor
  construction.
- `examples/ss/`: config-defined `(s, S)` heuristic evaluation workflow.
- `examples/mlp/`: TorchRL-native PPO training and evaluation workflow.
- `configs/`: maintained experiment, network, demand, lead-time, cost, policy,
  simulator, training, evaluation, and tracking YAML/CSV inputs.

#### Hardware Requirements

- Python `>=3.11,<3.14`.
- CPU is sufficient for small local checks and many unit tests.
- NVIDIA GPUs are recommended for large batched rollouts and training runs.
- Multi-GPU and multi-node workflows use `torchrun`; see
  [`examples/README.md`](examples/README.md).
- Memory requirements scale with `num_envs`, horizon, node count, edge count,
  SKU count, and action count. The TS2 scaled scenario is documented in
  [`configs/networks/test_structure_2/README.md`](configs/networks/test_structure_2/README.md).

#### API Definition

Inventory Lab exposes a Python API rather than an HTTP service API.

Primary entry points:

- `inventory_lab.envs.ExperimentComponents`
- `inventory_lab.envs.load_experiment_components(...)`
- `inventory_lab.envs.make_vec_env(...)`
- `inventory_lab.envs.make_torchrl_env(...)`
- `inventory_lab.evaluation.run_monte_carlo_evaluation(...)`
- `inventory_lab.evaluation.run_policy_evaluation(...)`

Experiments are defined by YAML and passed at runtime. Scenarios are not baked
into the Python package.

#### Dynamic policy-input evaluation from an external project

The consuming project owns its experiment YAML, referenced component YAML,
compute config, compiled-network CSV inputs, and result persistence. When those
assets are outside a repository layout that Inventory Lab can discover, resolve
them with `load_experiment(path, base_dir=consumer_root)`, then pass the result
to `load_experiment_components` for one authoritative graph, device, simulator
module set, and initial-inventory function.

`build_policy(experiment.policy, graph)` is the authoritative configuration
factory. Maintained heuristic configs select `kind: dynamic_ss_policy`.
`DynamicSSPolicy` is graph-only and recomputes thresholds from
`state.policy_inputs` before every action.

An optional trusted-local provider implements
`resolve(state) -> PolicyInputs` and is supplied with
`policy_input_provider=`. Each atomic snapshot contains demand moments
`(B, N_ret, K)`, lead-time moments `(B, E)`, and the five unbatched shared cost
tensors. With no provider, configured Normal moments and configured costs are
used. The snapshot seen by action `a_t` is the snapshot charged by transition
`t`; providers cannot sample actual demand or lead times.

Flat VecEnv/TorchRL observations append demand mean, demand standard deviation,
lead-time mean, lead-time standard deviation, holding, lost-sales penalty,
fixed order, variable order, and shipping, in that order. Pass
`action_metric_mask=` when ordering KPIs should cover only selected actions.
The mask never changes policy actions, feasibility, transitions, costs,
rewards, fill rate, or service level.

```python
from inventory_lab.config import load_experiment
from inventory_lab.envs import load_experiment_components
from inventory_lab.evaluation import run_monte_carlo_evaluation
from inventory_lab.policies import build_policy

experiment = load_experiment(
    "/consumer/project/experiments/evaluation.yaml",
    base_dir="/consumer/project",
)
components = load_experiment_components(experiment)
policy = build_policy(components.experiment.policy, components.graph)
result = run_monte_carlo_evaluation(
    components.experiment,
    policy,
    graph=components.graph,
    device=components.device,
    policy_input_provider=consumer_provider,
    action_metric_mask=policy.active_action_mask,
)
```

### Deployment

#### Prerequisites

- Python 3.11 through 3.13.
- `pip` for package consumers, or `uv` for local development.
- Optional CUDA-capable NVIDIA GPU for GPU rollout/training paths.

For local development:

```bash
uv python install 3.11
uv sync --directory inventory-lab --extra dev
uv sync --directory inventory-lab --extra dev --extra torchrl
uv run --directory inventory-lab python -c "import inventory_lab; print(inventory_lab.__version__)"
```

Run the supported examples from the repository root:

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario baseline \
  --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir artifacts/ss_eval

uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py \
  --scenario baseline \
  --policy-config examples/configs/policies/mlp_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --training-protocol examples/configs/training/cpu_smoke.yaml \
  --post-training-evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir runs/mlp_demo

uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py \
  --scenario baseline \
  --checkpoint runs/mlp_demo/torchrl_native_mlp_policy_bundle.pt \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir artifacts/mlp_eval
```

### Customization

Use Inventory Lab to define a scenario, expose it through a standard
environment API, and let agents train or evaluate policies outside the
simulator core.

Common customization paths:

- Add a complete scenario bundle and select runtime, policy, and protocol inputs
  separately in the caller.
- Add network inputs under `inventory-lab/configs/networks/` using the compiled graph CSV
  contract described in
  [`inventory-lab/configs/networks/COMPILED_GRAPH_SPEC.md`](inventory-lab/configs/networks/COMPILED_GRAPH_SPEC.md).
- Add demand, lead-time, cost, policy, simulator, training, or tracking YAML
  under the matching `inventory-lab/configs/` subdirectory.
- Copy `inventory-lab/examples/ss/` for heuristic policy evaluation.
- Copy `inventory-lab/examples/mlp/` for TorchRL PPO policy discovery with model, rollout,
  loss, checkpoint, tracking, and evaluation code visible.

Keep simulator semantics in `inventory-lab/src/sim/`. Policy code, training
loops, wrappers, and diagnostics should consume simulator outputs rather than
redefining transition order, reward, costs, feasibility, demand, lead times, or
KPI logic.

### Project Layout

```text
docs/                     shared simulator, config, and agent references
inventory-lab/            inventory-lab Python package project
inventory-lab/src/        inventory-lab import package
inventory-lab/configs/    maintained scenario and experiment inputs
inventory-lab/examples/   copyable policy-discovery workflows
inventory-lab/tests/      unit, property, regression, and performance checks
agent/                    Inventory Lab Assistant Python package project
agent/src/                inventory_lab_assistant import package
skills/                   portable agent skills for library consumers
```

### Validation

```bash
uv run --directory inventory-lab --extra dev python -m ruff check src tests examples
uv run --directory inventory-lab --extra dev python -m pytest --collect-only -q
uv run --directory inventory-lab --extra dev python -m pytest tests/unit -q
```

GPU and performance-marked tests require matching hardware and may be expensive.
