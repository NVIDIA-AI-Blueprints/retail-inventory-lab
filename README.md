# NVIDIA AI Blueprint for Retail Inventory Lab

This NVIDIA AI Blueprint demonstrates how swarms of AI agents can tackle hard
decision problems under uncertainty through algorithmic discovery. A simulator
grounds the process: agents propose solutions, test them under controlled
conditions, and use the results to refine their approach.

Retail inventory optimization provides the example, with a multi-echelon,
multi-SKU supply chain simulator capturing uncertain demand, lead times, and
operational constraints. The goal is to show how coordinated agents and
reproducible simulation can work together to discover and evaluate solutions
before real-world deployment.

## Choose Your Path

| Goal | Start here |
| --- | --- |
| Coordinate policy discovery with AI agents | [Get started with Arena](docs/arena/getting-started.md) |
| Use the simulator and evaluation library directly | [Get started with Inventory Lab](docs/lab/getting-started.md) |
| Find a guide or reference | [Documentation](docs/README.md) |
| Develop this project | [Contributing](CONTRIBUTING.md) |

## Simulator Software Stack

![Heuristic and learned policies interact with the same supply chain simulator through Gymnasium environments; TorchRL supplies the learning framework.](docs/assets/simulator-software-stack.png)

Inventory Lab represents multi-echelon, multi-SKU supply chains with a network
model and scenario-defined demand, lead times, costs, and initial conditions.
Its batched, PyTorch-native simulator exposes observations, shipment-request
actions, rewards, and episode results through Gymnasium-compatible environments.

The simulator enforces inventory, lane, storage, and capacity constraints,
advances shipments, samples demand, and computes holding, lost-sales, ordering,
and shipping costs. Rewards are the negative total cost. Heuristic policies run
directly; learned policies train through TorchRL. Custom optimization policies
can use NVIDIA cuOpt through the same policy interface.

GPU execution accelerates larger batches and Monte Carlo rollouts. Shared
scenarios, deterministic seeds, and consistent KPI definitions support
reproducible comparisons of total cost, fill rate, lost sales, and inventory.
Exact replay also requires a fixed execution topology and runtime; see
[evaluation](docs/lab/evaluation.md#reproducibility).

## Agent Architecture

![A strategy becomes a draft plan, policy development, and evaluation; hosted models support agent reasoning while distributed compute runs simulation and policy updates.](docs/assets/agent-architecture.png)

An external manager agent turns your inventory strategy into an experiment plan
and dispatches a developer through Arena’s Model Context Protocol (MCP) tools.
Developer agents implement policy code, run simulator evaluations, and train
models when needed. Arena manages experiment state, worker execution,
permissions, and artifacts. An automated judge reviews completed jobs and
requests follow-up work, records success or failure, or pauses for human
intervention.

Hosted models support agent reasoning, while simulation and training jobs can
run locally, remotely, or on a Slurm cluster. Model labels in the diagram are
illustrative; configure the judge and external agents for your chosen endpoints.
See [architecture](docs/development/architecture.md) for service boundaries.

## Experiment Dashboard

Use the Arena Dashboard to manage swarms of specialist subagents at scale for
algorithmic discovery in inventory optimization. Track parallel experiments,
monitor subagent activity, compare outcomes, and identify work that needs human
intervention.

The **Board** organizes experiments across **Draft**, **Develop**, **Success**,
and **Fail** states. Each card shows activity and evaluation metrics, including
mean total cost, fill rate, service level, cost variability, and conditional
value at risk (CVaR). Use the **Leaderboard** to compare results and the
**Lineage** and **Metrics** views to explore experiment history and performance.
Open an experiment to inspect its plan, linked jobs, and reports.

Each experiment retains policy code, evaluation reports, reproduction scripts,
and trained weights when applicable. Follow the [experiment guide](docs/arena/experiments.md)
to run your first discovery workflow.

## Software and Terms

PyTorch, Gymnasium, and optional TorchRL support simulation and policy training.
Arena connects external coding agents through MCP and manages ACP-compatible
developer workers. Project initialization installs NVIDIA cuOpt workflow skills;
solver packages and services are configured separately. Custom policies can
bring other model architectures and training integrations.

Use of the source software is governed by [Apache License 2.0](LICENSE).
NVIDIA components, models, third-party software, and hosted services remain
subject to their respective licenses and terms. External model services and
agent clients require their own credentials. See [COMPONENTS.md](COMPONENTS.md)
for the component inventory and license links, and [SECURITY.md](SECURITY.md)
for reporting security issues.
