# Inventory Lab

Python package for multi-echelon, multi-SKU inventory simulation,
Gymnasium-compatible environments, and Monte Carlo evaluation. Heuristic
policies run directly; learned policies can train through TorchRL.

- [Install and run a baseline](../docs/lab/getting-started.md)
- [Use the environment](../docs/lab/environment.md)
- [Implement a policy](../docs/lab/policies.md)
- [Train a policy](../docs/lab/training.md)
- [Explore policy examples](../examples/README.md)
- [Evaluate policies](../docs/lab/evaluation.md)
- [Create a scenario](../docs/lab/scenarios.md)
- [API reference](../docs/lab/reference.md) and [simulator mathematics](../docs/lab/mathematics.md)

The simulator owns transitions, feasibility, costs, rewards, and KPIs. Immutable
scenario bundles own simulator configuration; callers supply runtime, policies,
protocols, tracking, and output routing separately.

For source development, see [Contributing](../CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).
