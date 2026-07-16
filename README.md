# ![NVIDIA logo](docs/assets/nvidia-logo.png) NVIDIA AI Blueprint: Retail Inventory Lab

<img src="docs/assets/readme-hero-origami-atomic.png" alt="A coordinated team of AI agents optimizing a supply chain through a digital twin" width="100%">

<p align="center"><strong>Teams of specialist AI agents discovering better models for smarter inventory decisions.</strong></p>

`inventory-lab` is a Python package that gives AI agents a sandbox for
discovering inventory-control algorithms. Agents bring or generate a
supply-chain network, interact with a Gymnasium-style environment, train through
TorchRL, and compare the policies they discover before anyone tries them in the
real world. Inventory Lab provides the GPU-native simulator for multi-echelon,
multi-SKU inventory control, plus the network-graph modeling and Monte Carlo
evaluation utilities around it.

See the [Inventory Lab documentation](docs/lab/README.md) for installation,
environment usage, network customization, configuration, and simulator
semantics.

`inventory-lab-assistant` is a ready-to-run AI agent that intelligently guides
teams of specialist research and development agents through discovery—from
exploring ideas and designing experiments to building and validating new
inventory models.

See the [Inventory Lab Assistant documentation](docs/agent/README.md) for
installation, CLI and VS Code usage, configuration, operations, and
architecture.

## Quick Start

The fastest way to start is by installing the assistant. From there, the agent can handle the details.

```bash
# Install
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/main/install.sh | bash
```

Double check your model settings.  Free Nemotron models on [OpenRouter](https://openrouter.ai/) are a great way to get started. The paid models provide faster, production-grade endpoints.

```bash
# Configure
inventory-lab-assistant edit config
inventory-lab-assistant edit secrets
inventory-lab-assistant doctor
```

Launch your agent.

```bash
# Launch
inventory-lab-assistant
```

Continue setting up your agent by asking for help configuring AIQ or connecting the agent to VSCode.

Check out [Getting Started](./docs/agent/getting-started.md) for more information.

## Agent-Driven Policy Discovery

Inventory Lab Assistant coordinates specialist research and development agents
that design policies and assemble their training workflows. The Inventory Lab
Python package supplies the Network Graph, simulator, and Gymnasium API used to
train and validate those policies without redefining supply-chain semantics.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Inter, ui-sans-serif, system-ui, sans-serif", "primaryTextColor": "#0f172a", "lineColor": "#94a3b8"}}}%%
block-beta
  columns 1

  block:main
    columns 1
    agent_label["<br><br><br>Created by<br>Inventory Lab Assistant"]
    block:agent_owned
      columns 1
      policy["Policy"]
      rl_framework["RL framework"]
    end

    block:inventory_lab_owned
      columns 2
      gym_env["Gymnasium API"]:2
      space:2
      sim["Simulator"]
      graph_config["Network Graph"]
    end
    inventory_lab_label["Inventory Lab<br>Python Package<br><br><br>"]

    graph_config --> gym_env
    sim --> gym_env
  end

  classDef main fill:white,stroke:transparent
  classDef agent fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef rlFramework fill:#dbeafe,stroke:#2563eb,color:#172554
  classDef inventoryLab fill:#f3e8ff,stroke:#7c3aed,color:#2e1065
  classDef agentLabel fill:transparent,stroke:transparent,color:#166534
  classDef inventoryLabLabel fill:transparent,stroke:transparent,color:#6d28d9

  class main main
  class agent_label agentLabel
  class inventory_lab_label inventoryLabLabel
  class policy agent
  class rl_framework rlFramework
  class gym_env,sim,graph_config inventoryLab
```

| Component | Owner | Responsibility |
| --- | --- | --- |
| Policy | Inventory Lab Assistant | Guide specialist agents as they discover, implement, and validate inventory policies. |
| RL framework | Inventory Lab Assistant | Assemble the training workflow, preferably with TorchRL, around each candidate policy. |
| Gymnasium API | Inventory Lab | Expose reset/step APIs, observations, actions, rewards, and done flags. |
| Simulator | Inventory Lab | Own inventory state, demand, lead times, transitions, costs, rewards, and KPIs. |
| Network Graph | Inventory Lab | Compile supply-chain topology inputs into graph tensors for simulation. |

## Supply Chain Training Gym

Inventory Lab provides a torch-native, batched Gymnasium environment backed by
a multi-echelon, multi-SKU inventory simulator. The environment exposes
observations, shipment actions, rewards, and episode results while the simulator
owns inventory transitions, stochastic demand and lead times, feasibility,
costs, and supply-chain KPIs.

See [Get Started With Inventory Lab](docs/lab/getting-started.md) for package
installation, maintained examples, and the main environment paths.

Use the environment with TorchRL or connect it to another training workflow. To
write a custom policy loop without a training framework, see
[Use the Inventory Lab Environment Directly](docs/lab/using-the-environment-directly.md).

### Hardware Requirements

- Python `>=3.11,<3.14`.
- CPU is sufficient only for small local checks and many unit tests.
- NVIDIA GPUs are required for medium to large batched rollouts and training runs.
- Memory requirements scale with `num_envs`, horizon, node count, edge count,
  SKU count, and action count.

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
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval

uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/mlp_demo

uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/mlp_demo/torchrl_native_mlp_policy_bundle.pt \
  --output-dir artifacts/mlp_eval
```

See the [examples guide](inventory-lab/examples/README.md) for the maintained
heuristic, TorchRL, evaluation, and distributed workflow documentation.

To define a new topology or scenario, see
[Customize an Inventory Network and Scenario](docs/lab/customizing-inventory-networks.md).


### Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, validation, and
pull request guidance.
