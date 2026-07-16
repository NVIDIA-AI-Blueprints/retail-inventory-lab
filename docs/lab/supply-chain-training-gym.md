# Supply Chain Training Gym

Inventory Lab exposes its multi-echelon, multi-SKU simulator through a batched,
torch-native Gymnasium interface. Policies receive observations, request
shipments, and receive rewards and episode results; the simulator remains the
source of truth for transitions, constraints, costs, and KPIs.

Use the Gym with TorchRL, another training framework, or a direct policy loop.
CPU is sufficient for small checks. Use an NVIDIA GPU for larger batches,
training runs, and Monte Carlo evaluation. Compute and memory scale with the
number of environments, periods, nodes, lanes, SKUs, and actions.

- [Get started](getting-started.md) to install the package and run a baseline.
- [Use the environment directly](using-the-environment-directly.md) for the
  observation, action, reset, and step contracts.
- [Customize the network](customizing-inventory-networks.md) to define the game
  board and scenario.
- [Read the mathematical appendix](math_appendix.md) for exact simulator rules.
- [Run the maintained examples](../../inventory-lab/examples/README.md) for
  heuristic evaluation and TorchRL training.
