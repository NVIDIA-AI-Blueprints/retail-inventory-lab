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

Matched treatments use identical frozen evaluation protocols and episode seeds;
the simulator derives the named `demand` and `actual_lead_time` streams from
those seeds. A decision-context treatment names one digest-bound workspace file
with the fixed `build_treatment` entry point. The worker writes only below the
claimed RunSpec output route, invokes the frozen tracking selection there, and
registers every produced local file in the digest-validated receipt. This is a
trusted-local, repository-checkout POC, not a sandbox, scheduler, provider
registry, remote artifact service, or production retry system. See the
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

MLflow is optional for standalone Inventory Lab; select its extra when logging
runs to MLflow (combine extras as `[torchrl,mlflow]` when needed):

```bash
python -m pip install "inventory-lab[mlflow] @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Repository users run `uv sync --directory inventory-lab --extra mlflow`.
The assistant selects the MLflow extra automatically for managed workflows.

Inventory Lab 0.2.0 ships immutable `baseline`, `retail_18n_100sku_v1`, and `retail_10n_2000sku_v1` scenario bundles;
callers supply runtime, policy, protocol, tracking, and output inputs
separately. The removed experiment-YAML APIs have no aliases, converter, or
fallback. See [`docs/config_schema.md`](docs/config_schema.md) for the complete
ownership and validation contract.

Create a vectorized Gymnasium-style environment directly from a scenario:

```python
from inventory_lab.config import RuntimeConfig
from inventory_lab.envs import make_scenario_vec_env

env = make_scenario_vec_env(
    scenario="baseline",
    runtime=RuntimeConfig(device="cpu", num_envs=2),
    horizon=30,
    base_seed=42,
)
obs, info = env.reset()
```

The simulator remains the source of truth for topology, actual demand and lead
times, constraints, feasibility, charged costs, rewards, and KPIs. Standalone
callers use the three scripts under `inventory-lab/examples/`; assistant-managed
runs instead use agent-owned immutable RunSpecs and minimal receipts. Inventory
Lab never imports the assistant.

Primary Python entry points are
`load_scenario_components`, `make_scenario_vec_env`,
`make_scenario_torchrl_env`, and `run_scenario_evaluation`.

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

- Add a complete scenario bundle under `inventory-lab/src/scenarios/`, add its
  reviewed catalog entry, and select runtime, policy, and protocol inputs
  separately in the caller.
- Copy the separate policy, evaluation, training, and tracking examples under `inventory-lab/examples/configs/`.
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
inventory-lab/src/scenarios/ packaged simulator scenario bundles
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
