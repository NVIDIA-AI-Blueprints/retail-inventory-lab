# Inventory Simulation and Optimization Blueprint

<img src="docs/assets/inventory-agent-learning-loop.gif" alt="A coordinated team of AI agents optimizing a supply chain through a digital twin" width="100%">

The Inventory Simulation and Optimization Blueprint is an NVIDIA AI Blueprint
for algorithmic discovery under uncertainty. AI agents propose solutions, test
them under controlled simulation conditions, and use the results to refine
their approach.

The example asks a practical question: how much of each product should move
from suppliers through distribution centers to stores when customer demand and
delivery times are uncertain? Keeping more stock can prevent lost sales, but
holding and shipping it costs money, and dispatch capacity is limited.

The simulator models several supply-chain stages (**multi-echelon**) and many
distinct products (**multi-SKU**, where SKU means stock-keeping unit). See the
[inventory concepts guide](docs/lab/getting-started.md#inventory-concepts) for
the terms used throughout the examples. The goal is to show how coordinated
agents and reproducible simulation can work together to discover and evaluate
solutions before real-world deployment.

The blueprint consists of two components:

- **[Arena](inventory-arena/README.md)** orchestrates AI-agent experiments
  through development, official evaluation, and a read-only judge review, with
  a Dashboard for tracking progress and results.
- **[Inventory Lab](inventory-lab/README.md)** provides GPU-native inventory
  simulation, policy training interfaces, and Monte Carlo evaluation.

The repository packages one ready-to-run scenario,
[`constrained_economic_sku_classes`](inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md):
10 nodes, 2,000 SKUs, shared dispatch limits, a weekly capacity calendar, and
three economic SKU classes. Its complete inputs ship with the library.
The name means that dispatch is **constrained**, costs differ by product
**economics**, and products fall into three cost **classes**. See the
[scenario introduction](inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md#the-problem-in-plain-language)
for what those choices mean for a policy.

## Quick Start

Your **manager** is the coding agent you use directly, such as Codex or Claude
Code. Arena launches separate **developer** and **judge** agents; their settings
are independent of your manager choice.

Choose a project: follow this quick start to explore `examples/`, or
[create a standalone project](docs/arena/getting-started.md#option-b-create-a-new-project)
for your own experiments. Run Arena and your manager from that project directory.
The default port supports one running Arena instance at a time. Before switching
projects, run `inventory-arena stop` from the old project.

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

See [Third-Party Notices](THIRD-PARTY.md) for package-specific license texts
and copyright attributions.

1. **Install Arena**

    The arena tracks the experiments and manages the subagents.

    ```bash
    curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
    ```

    It is recommended that you say *yes* to installing [NVIDIA OpenShell](https://docs.nvidia.com/openshell/latest/about/overview) as well as the required dependencies.

    > **NOTE:** By default, *Codex* is used for subagents, this can be changed. See [Getting Started](docs/arena/getting-started.md) for more information.

2. **Download the example project**

    Detailed examples are provided to help you get acquainted with the blueprint.

    ```bash
    git clone https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git
    cd retail-inventory-lab/examples
    uv sync --python 3.13 --frozen
    ```

    Refresh the example project from `examples/`:

    ```bash
    # Both managers
    inventory-arena project update
    ```

    ```bash
    # Claude Code manager only (once on a fresh checkout)
    claude mcp add --transport http arena --scope project http://127.0.0.1:57341/mcp
    mkdir -p .claude
    ln -s ../.agents/skills .claude/skills
    ```

    Codex already has its MCP connection configured. Skip `ln -s` if the skills
    link already exists. These commands refresh project guidance and skills and
    install missing evaluation files. See [manager setup files](docs/arena/getting-started.md#manager-setup-files)
    for both agents' configuration paths.

3. **Start Arena from `examples/`**

    ```bash
    inventory-arena start
    inventory-arena status
    ```

    The status command reports API health, readiness, and where agents run.

    Open [http://localhost:57341](http://localhost:57341) to monitor projects with Arena.

4. **Sign in the subagents, if needed**

    If status shows agents in sandboxes and you are not using API keys or
    OpenShell providers, sign them in once for this project while Arena runs:

    ```bash
    inventory-arena sandbox login
    ```

    Agents on the host use your host logins. See [Getting Started](docs/arena/getting-started.md#sign-in-the-agents) for credential options.

5. **Start your manager from `examples/`**, choosing one:

    ```bash
    # Codex manager
    codex
    ```

    ```bash
    # Claude Code manager
    claude
    ```

    In your first manager message, ask it to read `AGENTS.md` and follow the
    `inventory-agent-manager` skill. See [model recommendations](docs/arena/getting-started.md#choose-models-for-each-role)
    to select manager, developer, and judge models explicitly.

From `examples/`, use `inventory-arena logs --tail 100` to diagnose startup,
`inventory-arena restart` after configuration changes, and `inventory-arena stop`
to stop the service. Closing your manager does not stop Arena.

See [Arena getting started](docs/arena/getting-started.md) for configuration details and the
[examples guide](examples/README.md) for the included experiments.

## Choose Your Path

| Goal | Start here |
| --- | --- |
| 🤖 Coordinate policy discovery with AI agents | [Get started with Arena](docs/arena/getting-started.md) |
| 🧪 Use the simulator and evaluation library directly | [Get started with Inventory Lab](docs/lab/getting-started.md) |
| 📈 Explore recorded experiments and rerun them with agents | [Arena experiment walkthrough](examples/README.md) |
| 📚 Explore Documentation | [Documentation](docs/README.md) |
| 🚀 Deploy a preconfigured environment | [Nebius](deploy/nebius/README.md) |
| 🛠️ Develop this project | [Contributing](CONTRIBUTING.md) |

## Inventory Lab Software Stack

![A decision-making policy sends daily orders and shipments to a multi-echelon, multi-SKU stochastic simulator configured from a scenario, observes stock, demand, and cost across many potential simulated futures, and is scored on cumulative policy performance.](docs/assets/simulator-software-stack.png)

Inventory Lab represents multi-echelon, multi-SKU supply chains with a network
model and scenario-defined demand, lead times, costs, and initial conditions.
Its batched, PyTorch-native simulator exposes observations, shipment-request
actions, rewards, and episode results through Gymnasium-compatible environments.

The simulator enforces inventory, lane, and shared dispatch capacity constraints,
advances shipments, samples demand, and computes holding, lost-sales, ordering,
and shipping costs. Rewards are the negative total cost. Heuristic policies run
directly; learned policies can train with PyTorch or TorchRL. The
[examples project](examples/README.md) demonstrates imitation learning, PPO,
and NVIDIA cuOpt policies against native simulator evaluations.

GPU execution accelerates larger batches and Monte Carlo rollouts. Shared
scenarios, deterministic seeds, and consistent KPI definitions support
reproducible comparisons of total cost, fill rate, lost sales, and inventory.
Exact replay also requires a fixed execution topology and runtime; see
[evaluation](docs/lab/evaluation.md#reproducibility).

## Arena Architecture

![A manager plans an inventory policy experiment, developer agents build candidate policies, a judge reviews results, and Monte Carlo evaluation measures performance in the supply chain simulator.](docs/assets/agent-architecture.png)

The manager turns your inventory strategy into an experiment plan
and starts a developer through Arena’s Model Context Protocol (MCP) tools.
Developer agents implement policy code, validate it, and train models when
needed. Official evaluation runs the project's `evaluation/run.sh` against the
final candidate in `runs/<slug>/policy-bundle/`, with settings shared across the
project. See [evaluation runners](docs/arena/evaluation-runners.md) to customize
the tool or run locally, through SSH, or on Slurm.
Arena manages experiment state, worker execution, permissions, and artifacts,
and moves each experiment from development to evaluation to review on its own.
A read-only judge agent checks each evaluated candidate's integrity, then
finishes the experiment, sends it back for more development, fails it, or
pauses it for human intervention. 

When [OpenShell](docs/arena/sandboxes.md) is
installed, the developer and judge each run in their own sandbox, which limits
the files, network, and credentials they can reach; Arena, the stage pipeline,
and evaluation stay on your machine.

The agents use hosted AI models, such as Codex or Claude, and you choose which
one each agent uses; the models named in the diagram are only examples. The
simulations and training the agents start run on your own hardware. See
[architecture](docs/development/architecture.md) for how Arena's services fit
together.

## Arena Dashboard

![Arena Dashboard board with inventory-policy experiments in Develop and Evaluate, live activity indicators, and finished example policies in Success with their mean total cost, fill rate, service level, cost variability, and CVaR.](docs/assets/arena-dashboard.png)

*Example Dashboard: the finished experiments are the blueprint's example solutions with their recorded metrics; the experiments in progress are illustrative.*

Use the Arena Dashboard to manage swarms of specialist subagents at scale for
algorithmic discovery in inventory optimization. Track parallel experiments,
monitor subagent activity, compare outcomes, and identify work that needs human
intervention.

The **Board** organizes experiments across **Draft**, **Develop**, **Evaluate**,
**Judge**, **Success**, and **Fail** columns. Each card shows activity and evaluation metrics,
including mean total cost, fill rate, service level, cost variability, and conditional
value at risk (CVaR). Use the **Leaderboard** to compare successful experiments and the
**Lineage** and **Metrics** views to explore experiment history and performance.
Open an experiment to inspect its plan, linked jobs, and reports.

Move a card to another column to start that stage's work, pause it in Draft, or
finish the experiment, and move a blocked card onto its own column to retry.
**Success** normally follows a valid evaluation and the judge's review.

Each experiment retains policy code, evaluation reports, reproduction scripts,
and trained weights when applicable. Follow the [experiment guide](docs/arena/experiments.md)
to run your first discovery workflow.
