# ![NVIDIA logo](docs/assets/nvidia-logo.png) NVIDIA AI Blueprint: Retail Inventory Lab

<img src="docs/assets/inventory-agent-learning-loop.gif" alt="A coordinated team of AI agents optimizing a supply chain through a digital twin" width="100%">

<p align="center"><strong>Teams of specialist AI agents discovering better models for smarter inventory decisions.</strong></p>

| Inventory Lab | Inventory Agent |
| --- | --- |
| `inventory-lab` is a Python package that gives AI agents a sandbox for discovering inventory-control algorithms. Agents bring or generate a supply-chain network, interact with a Gymnasium-style environment, train through TorchRL, and compare the policies they discover before anyone tries them in the real world. Inventory Lab provides the GPU-native simulator for multi-echelon, multi-SKU inventory control, plus the network-graph modeling and Monte Carlo evaluation utilities around it. | `inventory-agent` provides Arena: experiment services, managed research and development workers, judge automation, a Dashboard, and MCP tools for an external manager. |
| Learn more: [📓 Inventory Lab documentation](docs/lab/README.md) | Learn more: [📓 Inventory Agent documentation](docs/agent/README.md) |

## Quick Start

```bash
# Install
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
```

Docker with Compose v2 must already be installed, running, and accessible to
the current user. The installer checks these prerequisites without changing
the Docker installation or user permissions.

> [!WARNING]
> Until the repo is made public, you will have to manually download [install.sh](https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab/blob/main/install.sh) and run it.

> [!WARNING]
> Until the repo is made public, you will have to manually authenticate your machine with GitHub for HTTP authentication. This is easily done with the GitHub `gh` cli.

Double check your [model endpoint settings](./docs/agent/custom-model-endpoints.md).
Free Nemotron models on [OpenRouter](https://openrouter.ai/) are a great way to
get started. The paid models provide faster, production-grade endpoints.

```bash
# Configure
inventory-agent edit config
inventory-agent edit secrets
inventory-agent doctor
```

Create or initialize your workspace.

```bash
cd ~/Documents # or wherever you like to work
inventory-agent project init codex MY-NEW-PROJECT
cd MY-NEW-PROJECT
```

Project initialization creates a standalone, non-package uv project and
installs `inventory-lab` directly from this repository's remote Git package.
Run project Python commands through `uv run`.

Start the Arena services for the project, then launch the manager agent.

```bash
# Start the Dashboard, experiment services, judge automation, and MCP server
inventory-agent arena start

# Launch the selected external manager from this repository
codex
```

Continue setting up your laboratory with the optional
[AIQ](https://build.nvidia.com/nvidia/aiq) research backend:

```bash
docker login nvcr.io
inventory-agent aiq install
```
Check out [Getting Started](./docs/agent/getting-started.md) for more information.

## Agent-Driven Policy Discovery

**Inventory Agent** coordinates specialist research and development agents
that design and train inventory policies.

**Inventory Lab** is the Python package that supplies the Network Graph,
simulator, and Gymnasium API used for reinforcement learning.

**TorchRL**, [from PyTorch](https://docs.pytorch.org/rl/stable/index.html), is
the preferred reinforcement learning framework for training models in
Gymnasium environments.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "transparent", "fontFamily": "Inter, ui-sans-serif, system-ui, sans-serif", "primaryTextColor": "#111827", "lineColor": "#76B900"}}}%%
block-beta
  columns 1

  block:main
    columns 1

    block:agent_owned
      columns 2
      agent_label["Inventory Agent Workflow"]:2
      policy["Policy"]
      Report
      Training
      Evaluations
    end

    block:bridge
      columns 3
      space:3
      space
      rl_framework["TorchRL Framework"]
      space
      space:3
    end

    block:inventory_lab_owned
      columns 2
      gym_env["Gymnasium API"]:2
      sim["Simulator"]
      graph_config["Supply Chain<br>Model"]
      inventory_lab_label["Inventory Lab Python Package"]:2
    end

  end


  rl_framework <==> Evaluations
  rl_framework <==> Training
  rl_framework <==> gym_env

  classDef canvas fill:transparent,stroke:transparent
  classDef label fill:transparent,stroke:transparent
  classDef framework fill:#DCE6F1,stroke:#64748B,stroke-width:2px
 %%  classDef gym fill:#D9ECF7,stroke:#2785B5,stroke-width:2px
 %%  classDef simulator fill:#DDF2E1,stroke:#3A8F50,stroke-width:2px
  classDef model fill:#F4E4C1,stroke:#C17A18,stroke-width:2px
  classDef spacer fill:transparent,stroke:transparent
  classDef policy fill:#EAF5D5,stroke:#76B900,stroke-width:2px

  class main canvas
  class bridge spacer
  class agent_label,inventory_lab_label label
  class policy,Evaluations,Report,Training policy
  class rl_framework framework
  class graph_config,sim,gym_env model
```

## Simulator and Evaluation

![Inventory Lab simulator architecture](docs/assets/inventory-lab-architecture.png)

Think of each simulated supply chain as a game board, with the **Custom Policy**
as the player choosing how to play to try and get the most points (lowest cost). The
experiment configuration selects both a **Supply Chain Model** and a
**Scenario**. The model defines the facilities, lanes, SKUs, connectivity, and
physical constraints. The scenario defines the operating conditions, including
demand, lead times, costs, supplier behavior, and initial-condition rules.

Together, the model and scenario initialize the mutable **Simulator State**,
which tracks inventory, in-transit shipments, and the current period. The policy
interacts with that state only through the Gymnasium environment: actions flow
down through TorchRL and Gymnasium to the simulator, while observations flow
back through the same stack to the policy.

Each period, arrivals land and the policy observes the current state before
requesting shipments. The simulator enforces inventory, lane, storage, and
capacity constraints; advances the shipment pipeline; samples demand; fulfills
sales; and computes holding, lost-sales, ordering, and shipping costs. The
reward is the negative total cost, while the full cost breakdown and
supply-chain KPIs remain available for diagnosis.

Evaluation plays many fixed-horizon games across deterministic seeds. These
Monte Carlo episodes run in parallel, then aggregate total cost, fill rate,
lost sales, inventory, and node/SKU results. Policies may change; the simulator,
scenario, seeds, and KPI definitions remain the common rules, making policy
comparisons reproducible and meaningful.

Read [Supply Chain Training Gym](docs/lab/supply-chain-training-gym.md) for the
environment boundary and [the mathematical appendix](docs/lab/math_appendix.md)
for exact simulator semantics.

### Use Inventory Lab Directly

Install the standalone package from GitHub, adding the `torchrl` or `mlflow`
extras when those integrations are needed:

```bash
python -m pip install "inventory-lab[torchrl] @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Inventory Lab ships immutable `baseline`, `retail_18n_100sku_v1`, and
`retail_10n_2000sku_v1` scenario bundles. Callers select a scenario and supply
runtime, policy, protocol, tracking, and output inputs separately:

```python
from inventory_lab.config import RuntimeConfig
from inventory_lab.envs import make_scenario_vec_env

env = make_scenario_vec_env(
    scenario="baseline",
    runtime=RuntimeConfig(device="cpu", num_envs=2),
    horizon=30,
    base_seed=42,
)
observations, info = env.reset()
```

The primary APIs are `load_scenario_components`, `make_scenario_vec_env`,
`make_scenario_torchrl_env`, and `run_scenario_evaluation`. The maintained
heuristic, TorchRL, and trusted-local-policy workflows live under
`inventory-lab/examples/`. See the
[Inventory Lab getting-started guide](docs/lab/getting-started.md) and
[configuration schema](docs/lab/config_schema.md) for installation, examples,
and the complete ownership contract.


## Agent-Driven Workflow

```mermaid
---
config:
  theme: neo
  look: neo
  layout: elk
---
flowchart LR
    User(["User"])
    ManagerAgent(("Manager Agent"))

    subgraph ArenaApplication["Arena Application"]
        APIService["API Service"]
        ExperimentService["Experiment Service"]
        SubAgentService["Subagent Service"]
        JudgeAgent(("Judge Agent"))
        EventBus@{ shape: das, label: "Event Bus" }
    end

    subgraph ExternalSubAgents["External Subagents"]
        Researchers(("Research<br>Agents"))
        Developers(("Developer<br>Agents"))
    end

    User --> ManagerAgent & APIService
    ManagerAgent --> APIService

    APIService --> ExperimentService & SubAgentService & JudgeAgent
    ExperimentService --> SubAgentService

    ExperimentService & SubAgentService -.- EventBus -.- JudgeAgent & APIService
    JudgeAgent --> ExperimentService & SubAgentService

    SubAgentService --> Researchers & Developers
```

The external manager agent is the conversational control point between you and
the automated research-and-development pipeline. Work with it from its CLI or
editor integration to explore ideas, inspect existing work,
define experiment plans, start a pipeline, review evidence, and recover blocked
work. The Dashboard provides the project board, results leaderboard, current
activity, other experiment metrics, and approval controls when a subagent asks
permission to run a tool. A flashing yellow activity light marks experiments
waiting for that user decision.

Arena runs separately from the manager and owns experiment state, subagent
lifecycle, judge automation, the API, Dashboard, and MCP tools. The manager
collaborates with the user on a plan and dispatches the first researcher or
developer job. After that, the judge evaluates every completed job and advances
the experiment through Arena services until it succeeds, fails, or requires
human intervention.

Research can be delegated to a configured research assistant, including the
optional [NVIDIA AIQ](https://build.nvidia.com/nvidia/aiq) backend.
Implementation, evaluation, and technical execution go to a developer agent
such as Codex, Claude, or OpenCode.

Each experiment is intended to produce one **Custom Policy**. When that policy
must learn, the developer connects it to the Gymnasium environment and runs it
through the **RL Training Loop** described above. Training is optional, but
every policy—learned, heuristic, or solver-backed—is evaluated with the
**Supply Chain Simulator Core** against the selected Supply Chain Model and
Scenario.

*Many experiments can be run at once for accelerated discovery!*

Every completed experiment leaves durable results: policy code, a pass/fail
outcome, a detailed experiment report, and trained model weights when
applicable. The project workspace contains experiment plans in `plans/`, source
and experiment reports in `src/`, shared research reports in `research/`,
results in `runs/`, and the scripts needed to reproduce training and simulator
evaluation.

*These scripts can be run locally, remotely, or in a Slurm environment. Just ask your agent!*

Using the same simulator, scenario, and KPI definitions keeps policy comparisons
reproducible across researchers, developers, machines, and experiment attempts.

Continue with the [Inventory Agent documentation](docs/agent/README.md), read
the [technical architecture](docs/agent/architecture.md) for implementation
details, or follow the [experiment process](docs/agent/experiment-process.md)
for the complete discovery workflow.

## Contributing

Contributions to Inventory Agent and Inventory Lab are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for workspace setup, validation commands,
project boundaries, and pull request guidance.
