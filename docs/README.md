# Documentation

The [Inventory Simulation and Optimization Blueprint](../README.md) consists of
Arena for agent orchestration and Inventory Lab for simulation and evaluation.
Start with the overview to see how coordinated agents and reproducible
simulation support algorithmic discovery.

## Discover Policies With Arena

1. [Get started](arena/getting-started.md): install, configure, and start Arena.
2. [Run experiments](arena/experiments.md): plan, dispatch, review, and compare policies.
3. [Configure Slurm connections](arena/slurm.md): access requirements and a manager-agent setup prompt.
4. [Operate Arena](arena/operations.md): services, tracing, permissions, failures, and recovery.
5. [Arena reference](arena/reference.md): CLI commands, configuration, model endpoints, and MCP tools.
6. [Evaluation runners](arena/evaluation-runners.md): Inventory Lab settings and an example using another tool.

## Deployment

- [Nebius](../deploy/nebius/README.md): Soperator compute, a Serverless AI Devlab, and cluster-user access.
- [Docker](../deploy/docker/README.md): Run Arena and a manager in a local container.
- [OpenShell](../deploy/openshell/README.md): Run the Docker image with an OpenShell policy and persistent volumes.

## Use Inventory Lab Directly

1. [Get started](lab/getting-started.md): install and evaluate a baseline.
2. [Use the environment](lab/environment.md): observations, actions, rewards, and episode boundaries.
3. [Implement a policy](lab/policies.md): heuristics, trusted local code, and decision inputs.
4. [Train a policy](lab/training.md): imitation learning, PPO, and TorchRL integration.
5. [Evaluate policies](lab/evaluation.md): protocols, metrics, reproducibility, and artifacts.
6. [Create a scenario](lab/scenarios.md): bundles, network topology, and operating conditions.
7. [Edit a network](lab/network-editing.md): locations, lanes, SKU eligibility, and capacity pools.
8. [Library reference](lab/reference.md): public APIs, configuration models, and provenance contracts.
9. [Simulator mathematics](lab/mathematics.md): state, transition order, constraints, costs, and KPIs.

## Contribute

- [Contributing](../CONTRIBUTING.md): workspace setup, checks, and pull requests.
- [Architecture](development/architecture.md): package and service ownership.
- [Testing](../inventory-lab/tests/README.md): simulator validation and acceptance criteria.
- [Performance](development/performance.md): reproducible profiling and memory measurement.

Coding-agent instructions live in the root and package `AGENTS.md` files.
The [project skills](../inventory-arena/inventory_arena/project_template/.agents/skills/) own the
manager and policy-development operating instructions installed by Arena.
